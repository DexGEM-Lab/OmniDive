#!/usr/bin/env python3
"""Paired synchronous vs full-duplex Cosmos3-Edge LIBERO rollouts.

The streamed path uses SkyDive ClientSession, not a direct policy websocket.
Run with PYTHONPATH pointing at the engine checkout (revision 3287ac8 or newer
with synchronized_cameras). The model lives in a separate HTTP server process.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import functools
import hashlib
import io
import json
from pathlib import Path
import time

import aiohttp
import numpy as np
from PIL import Image
from lerobot.envs import make_env
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.utils.io_utils import write_video
from skydive.client import ClientSession

CAMERAS = {"agentview": "image", "wrist": "image2"}
PERIOD = 0.05


def now_ms():
    return time.monotonic_ns() // 1_000_000


def jpeg_pair(obs):
    result = {}
    for camera, key in CAMERAS.items():
        buffer = io.BytesIO()
        Image.fromarray(obs["pixels"][key][0]).save(buffer, format="JPEG", quality=95, subsampling=0)
        result[camera] = buffer.getvalue()
    return result


def copy_obs(obs):
    return {"pixels": {key: value.copy() for key, value in obs["pixels"].items()}}


def percentiles(values):
    if not values:
        return {"median": None, "p95": None}
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def distribution(values):
    return {**percentiles(values), "min": min(values) if values else None,
            "max": max(values) if values else None,
            "counts": {str(value): values.count(value) for value in sorted(set(values))}}


@dataclass(frozen=True)
class PendingAction:
    action: list[float]
    seq: int
    capture_ms: int
    capture_step: int
    inference_ms: float
    action_index: int


class Rollout:
    def __init__(self, args, env, env_worker, http, task_id, episode, trace):
        self.args, self.env, self.env_worker, self.http = args, env, env_worker, http
        self.task_id, self.episode, self.trace = task_id, episode, trace
        self.queue = deque()
        self.latest = None
        self.captures = {}
        self.steps = 0
        self.received = 0
        self.dropped = 0
        self.fully_stale = 0
        self.remaining_actions = []
        self.plan_ages_steps, self.first_plan_ages_steps = [], []
        self.replaced_actions = 0
        self.provenance_violations = 0
        self.inference_ms = []
        self.ages_ms, self.ages_steps = [], []
        self.first_ages_ms, self.first_ages_steps = [], []
        self.executed_chunks = set()
        self.tasks = []
        self.session = None
        self.stalls = 0
        self.initial_stalls = 0
        self.missed_deadlines = 0
        self.env_step_ms = []
        self.first_action_time = None
        self.done = False

    async def env_call(self, fn, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            self.env_worker, functools.partial(fn, *args, **kwargs))

    def log(self, kind, **fields):
        self.trace.write(json.dumps({"kind": kind, "task_id": self.task_id, "episode": self.episode,
                                     "t": time.perf_counter() - self.start, **fields}) + "\n")

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.append(task)
        return task

    async def request_chunk(self, obs, capture_ms, capture_step):
        payload = {"images": {key: base64.b64encode(value).decode("ascii")
                              for key, value in jpeg_pair(obs).items()}, "prompt": self.prompt, "state": None}
        start = time.perf_counter()
        async with self.http.post(f"{self.args.policy_url}/act?steps={self.args.inference_steps}",
                                  json=payload) as response:
            response.raise_for_status()
            result = await response.json()
        self.captures[capture_ms] = {"step": capture_step, "frame_ids": [capture_step, capture_step]}
        self.accept({"seq": self.received, "actions": result["actions"], "obs_t_capture_ms": capture_ms,
                     "inference_ms": (time.perf_counter() - start) * 1000})

    def accept(self, chunk):
        capture_ms = chunk["obs_t_capture_ms"]
        capture = self.captures.get(capture_ms)
        # The engine emits capture time, not camera IDs. Assert that this time
        # names one locally published, same-ID camera pair; synchronization itself
        # is enforced by the negotiated engine config, never guessed here.
        if capture is None or capture["frame_ids"] != [capture["step"], capture["step"]]:
            self.provenance_violations += 1
            raise AssertionError(f"Chunk has no synchronized published observation: {chunk}")
        age_ms = now_ms() - capture_ms
        elapsed = max(0, self.steps - capture["step"])
        actions = chunk["actions"]
        if not actions or np.asarray(actions).shape != (len(actions), 7) or not np.isfinite(actions).all():
            raise ValueError("Expected finite seven-dimensional environment actions")
        if self.args.align == "elapsed" and len(actions) != 16:
            raise ValueError("Elapsed alignment requires the full native16-action chunk from the engine")
        # Align at arrival using COMPLETED control steps, not wall time: empty
        # ticks don't advance physics. Never clip a fully expired chunk to a15.
        start_index = min(elapsed, 16) if self.args.align == "elapsed" else 0
        fully_stale = self.args.align == "elapsed" and elapsed >= 16
        remaining = max(0, len(actions) - start_index)
        self.remaining_actions.append(remaining)
        self.received += 1
        self.inference_ms.append(chunk["inference_ms"])
        stale = age_ms > self.args.max_chunk_age_ms
        self.log("chunk", seq=chunk["seq"], capture_step=capture["step"], capture_ms=capture_ms,
                 arrival_age_ms=age_ms, arrival_age_steps=elapsed,
                 inference_ms=chunk["inference_ms"], stale=stale, fully_stale=fully_stale,
                 start_index=start_index, remaining_actions=remaining, actions=len(actions))
        if stale or fully_stale:
            self.dropped += 1
            self.fully_stale += int(fully_stale)
            return
        retained = list(self.queue)[:self.args.keep]
        self.replaced_actions += len(self.queue) - len(retained)
        horizon = self.args.exec_horizon if self.args.mode == "streamed" or self.args.sync_prefix_control else 16
        selected = actions[start_index:start_index + horizon]
        self.queue = deque(retained + [PendingAction(action, chunk["seq"], capture_ms, capture["step"],
                                                     chunk["inference_ms"], start_index + index)
                                      for index, action in enumerate(selected)])

    async def producer(self):
        previous_capture = None
        while True:
            obs, capture_ms, capture_step = self.latest
            if capture_ms != previous_capture:
                images = jpeg_pair(obs)
                self.captures[capture_ms] = {"step": capture_step, "frame_ids": [capture_step, capture_step]}
                for camera, jpeg in images.items():
                    await self.session.send_frame(capture_step, capture_ms, jpeg, camera=camera,
                                                  width=256, height=256)
                previous_capture = capture_ms
            # A single latest snapshot, no producer-side frame FIFO or catch-up.
            await asyncio.sleep(1 / self.args.publish_hz)

    async def receiver(self):
        async for event in self.session:
            if event["type"] == "policy.chunk":
                self.accept(event)
            elif event["type"] == "error":
                raise RuntimeError(event["message"])
        if not self.done:
            raise RuntimeError("Engine closed before the episode finished")

    async def run(self):
        seed = self.args.seed + self.episode

        def reset():
            # Read the pinned native wrapper's actual index, not a guessed index.
            base = self.env.envs[0].unwrapped
            index = base.init_state_id
            initial_state = np.asarray(base._init_states[index % len(base._init_states)])
            observation, info = self.env.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
            return observation, {"init_state_index": index,
                "init_state_sha256": hashlib.sha256(initial_state.tobytes()).hexdigest(),
                "settled_sim_state_sha256": hashlib.sha256(base._env.get_sim_state().tobytes()).hexdigest()}

        obs, reset_info = await self.env_call(reset)
        self.prompt = list(await self.env_call(self.env.call, "task_description"))[0]
        initial_hash = hashlib.sha256(b"".join(obs["pixels"][key].tobytes() for key in CAMERAS.values())).hexdigest()
        # Reset occurs after previous session close. The server's single worker
        # drains any canceled HTTP inference before resetting policy RNG/state.
        async with self.http.post(f"{self.args.policy_url}/reset", json={"seed": seed}) as response:
            response.raise_for_status()
        if self.args.mode == "streamed":
            self.session = ClientSession(self.args.engine_url)
            ready = await self.session.start(self.prompt, mode="policy", config={
                "max_inflight": 1, "exec_horizon": 16 if self.args.align == "elapsed" else self.args.exec_horizon,
                "synchronized_cameras": list(CAMERAS), "require_state": False})
            if ready["config"].get("synchronized_cameras") != list(CAMERAS) or ready["config"].get("require_state") is not False:
                raise RuntimeError("Engine does not support synchronized vision-only observations")
        # Exclude reset/connection setup, but include the first inference stall.
        self.start = time.perf_counter()
        self.latest = (copy_obs(obs), now_ms(), 0)
        frames = [np.ascontiguousarray(obs["pixels"]["image"][0, ::-1, ::-1])] if self.episode == 0 and self.args.video else []
        if self.args.mode == "streamed":
            self.spawn(self.producer())
            self.spawn(self.receiver())
        request = None
        next_tick = self.start
        tick = 0
        success = False
        try:
            while self.steps < self.args.episode_length and time.perf_counter() - self.start < self.args.max_wall_s:
                for task in self.tasks:
                    if task.done() and not task.cancelled():
                        task.result()  # Surface asynchronous HTTP/WS failures immediately.
                if self.args.mode == "sync" and not self.queue and (request is None or request.done()):
                    request = self.spawn(self.request_chunk(*self.latest))
                await asyncio.sleep(max(0, next_tick - time.perf_counter()))
                tick_start = time.perf_counter()
                # Do not execute a catch-up burst when physics/rendering overran.
                lateness = tick_start - next_tick
                if lateness > PERIOD:
                    self.missed_deadlines += int(lateness / PERIOD)
                next_tick = tick_start + PERIOD
                if not self.queue:
                    self.stalls += 1
                    self.initial_stalls += int(self.steps == 0)
                    self.log("tick", tick=tick, step=self.steps, empty=True, queue_length=0,
                             chunk_drops=self.dropped, inference_ms=None, obs_age_ms=None, obs_age_steps=None)
                    tick += 1
                    continue
                item = self.queue.popleft()
                action_time = time.perf_counter()
                if self.first_action_time is None:
                    self.first_action_time = action_time
                age_ms = now_ms() - item.capture_ms
                age_steps = self.steps - item.capture_step
                self.ages_ms.append(age_ms)
                self.ages_steps.append(age_steps)
                plan_age = age_steps - item.action_index
                self.plan_ages_steps.append(plan_age)
                if item.seq not in self.executed_chunks:
                    self.executed_chunks.add(item.seq)
                    self.first_ages_ms.append(age_ms)
                    self.first_ages_steps.append(age_steps)
                    self.first_plan_ages_steps.append(plan_age)
                before_step = self.steps
                obs, _, terminated, truncated, info = await self.env_call(
                    self.env.step, np.asarray([item.action], dtype=np.float32))
                duration_ms = (time.perf_counter() - action_time) * 1000
                self.env_step_ms.append(duration_ms)
                self.steps += 1
                self.latest = (copy_obs(obs), now_ms(), self.steps)
                success = bool(info.get("final_info", info).get("is_success", [False])[0])
                self.log("tick", tick=tick, step=before_step, empty=False, seq=item.seq,
                         capture_step=item.capture_step, obs_age_ms=age_ms, obs_age_steps=age_steps,
                         action_index=item.action_index, plan_age_steps=plan_age,
                         queue_length=len(self.queue), inference_ms=item.inference_ms,
                         chunk_drops=self.dropped, env_step_ms=duration_ms, action=item.action, success=success)
                if frames:
                    frames.append(np.ascontiguousarray(obs["pixels"]["image"][0, ::-1, ::-1]))
                tick += 1
                if terminated[0] or truncated[0]:
                    break
            wall_s = time.perf_counter() - self.start
        finally:
            self.done = True
            for task in self.tasks:
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
            if self.session:
                await self.session.close()
        result = {"task_id": self.task_id, "episode": self.episode, "seed": seed,
                  **reset_info, "initial_observation_sha256": initial_hash,
                  "success": success, "steps": self.steps, "wall_s": wall_s,
                  "steps_per_s": self.steps / wall_s,
                  "first_action_delay_s": self.first_action_time - self.start if self.first_action_time else None,
                  "steady_steps_per_s": self.steps / (wall_s - (self.first_action_time - self.start)) if self.first_action_time else 0,
                  "ticks": tick, "stalls": self.stalls,
                  "initial_stalls": self.initial_stalls, "steady_stalls": self.stalls - self.initial_stalls,
                  "missed_deadlines": self.missed_deadlines,
                  "chunks": self.received, "inference_hz": self.received / wall_s,
                  "chunk_drops": self.dropped, "fully_stale": self.fully_stale,
                  "remaining_actions_per_chunk": distribution(self.remaining_actions),
                  "plan_age_steps": percentiles(self.plan_ages_steps),
                  "first_action_plan_age_steps": percentiles(self.first_plan_ages_steps),
                  "replaced_actions": self.replaced_actions,
                  "provenance_violations": self.provenance_violations,
                  "obs_age_ms": percentiles(self.ages_ms), "obs_age_steps": percentiles(self.ages_steps),
                  "first_action_obs_age_ms": percentiles(self.first_ages_ms),
                  "first_action_obs_age_steps": percentiles(self.first_ages_steps),
                  "inference_ms": percentiles(self.inference_ms), "env_step_ms": percentiles(self.env_step_ms)}
        if frames:
            video = self.args.output / f"task{self.task_id}_episode{self.episode}.mp4"
            write_video(str(video), np.stack(frames), 20)
            result["video"] = video.name
        return result


async def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    episodes, ages_ms, ages_steps, first_steps = [], [], [], []
    remaining_actions, plan_ages, first_plan_ages = [], [], []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="libero-egl") as worker:
        loop = asyncio.get_running_loop()
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
            # Exclude cold GPU kernels from timing using a separate warmup env,
            # so all measured configurations still start at init state index0.
            def create(task_id):
                cfg = LiberoEnv(task="libero_spatial", task_ids=[task_id], obs_type="pixels",
                                episode_length=args.episode_length, observation_height=256, observation_width=256)
                return make_env(cfg, n_envs=1)["libero_spatial"][task_id]
            env = await loop.run_in_executor(worker, create, args.tasks[0])
            try:
                obs, _ = await loop.run_in_executor(worker, functools.partial(env.reset, seed=[args.seed],
                                                        options={NEW_ROLLOUT_OPTION: True}))
                prompt = list(await loop.run_in_executor(worker, env.call, "task_description"))[0]
                payload = {"images": {k: base64.b64encode(v).decode("ascii") for k, v in jpeg_pair(obs).items()},
                           "prompt": prompt, "state": None}
                for _ in range(args.warmup):
                    async with http.post(f"{args.policy_url}/act?steps={args.inference_steps}", json=payload) as response:
                        response.raise_for_status()
                        await response.json()
            finally:
                await loop.run_in_executor(worker, env.close)
            with (args.output / "trace.jsonl").open("w", buffering=1) as trace:
                for task_id in args.tasks:
                    env = await loop.run_in_executor(worker, create, task_id)
                    try:
                        for episode in range(args.episodes):
                            rollout = Rollout(args, env, worker, http, task_id, episode, trace)
                            result = await rollout.run()
                            episodes.append(result)
                            ages_ms.extend(rollout.ages_ms)
                            ages_steps.extend(rollout.ages_steps)
                            first_steps.extend(rollout.first_ages_steps)
                            remaining_actions.extend(rollout.remaining_actions)
                            plan_ages.extend(rollout.plan_ages_steps)
                            first_plan_ages.extend(rollout.first_plan_ages_steps)
                            (args.output / "episodes.json").write_text(json.dumps(episodes, indent=2) + "\n")
                            print(json.dumps(result), flush=True)
                    finally:
                        await loop.run_in_executor(worker, env.close)
    wall_s = sum(e["wall_s"] for e in episodes)
    summary = {"mode": args.mode, "inference_steps": args.inference_steps, "exec_horizon": args.exec_horizon,
               "sync_prefix_control": args.sync_prefix_control, "align": args.align,
               "keep": args.keep, "publish_hz": args.publish_hz, "max_chunk_age_ms": args.max_chunk_age_ms,
               "engine_revision": args.engine_revision, "fps": 20, "jpeg_quality": 95,
               "episodes": episodes, "n_success": sum(e["success"] for e in episodes), "n_episodes": len(episodes),
               "steps_per_s": sum(e["steps"] for e in episodes) / wall_s,
               "steady_steps_per_s": sum(e["steps"] for e in episodes) / sum(
                   e["wall_s"] - (e["first_action_delay_s"] or 0) for e in episodes),
               "wall_s": wall_s, "obs_age_ms": percentiles(ages_ms), "obs_age_steps": percentiles(ages_steps),
               "first_action_obs_age_steps": percentiles(first_steps),
               "first_action_plan_age_steps": percentiles(first_plan_ages),
               "plan_age_steps": percentiles(plan_ages),
               "remaining_actions_per_chunk": distribution(remaining_actions),
               "fully_stale": sum(e["fully_stale"] for e in episodes),
               "stalls": sum(e["stalls"] for e in episodes),
               "initial_stalls": sum(e["initial_stalls"] for e in episodes),
               "steady_stalls": sum(e["steady_stalls"] for e in episodes),
               "chunk_drops": sum(e["chunk_drops"] for e in episodes),
               "provenance_violations": sum(e["provenance_violations"] for e in episodes),
               "inference_hz": sum(e["chunks"] for e in episodes) / wall_s}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "episodes"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sync", "streamed"], required=True)
    parser.add_argument("--policy-url", default="http://127.0.0.1:8201")
    parser.add_argument("--engine-url", default="ws://127.0.0.1:8202")
    parser.add_argument("--engine-revision", default="unspecified")
    parser.add_argument("--inference-steps", type=int, default=30,
                        help="Must match the engine's HTTP backend ?steps= value in streamed mode")
    parser.add_argument("--exec-horizon", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--keep", type=int, default=0)
    parser.add_argument("--align", choices=["zero", "elapsed"], default="zero",
                        help="elapsed skips already elapsed control-step indices; zero executes a0 first")
    parser.add_argument("--sync-prefix-control", action="store_true",
                        help="Diagnostic only: sync executes exec-horizon instead of the full16-action chunk")
    parser.add_argument("--max-chunk-age-ms", type=int, default=2000)
    parser.add_argument("--publish-hz", type=float, default=10)
    parser.add_argument("--tasks", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-length", type=int, default=210)
    parser.add_argument("--max-wall-s", type=float, default=120)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--video", action="store_true", help="Save episode0 agentview at20fps per task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.publish_hz <= 10 or args.keep < 0 or args.episodes < 1:
        parser.error("publish-hz must be (0,10], keep>=0, episodes>=1")
    if args.mode == "sync" and args.exec_horizon != 16 and not args.sync_prefix_control:
        parser.error("sync executes the full native16-action chunk; use --sync-prefix-control for the ablation")
    if args.sync_prefix_control and args.mode != "sync":
        parser.error("--sync-prefix-control requires --mode sync")
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
