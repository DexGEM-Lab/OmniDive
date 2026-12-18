#!/usr/bin/env python3
"""Compare blocking and receding-horizon LIBERO control via SkyDive/OpenPI.

Run with the official Cosmos3 bridge already serving on port 8000. The script
starts a policy-mode EngineServer with a model-specific OpenPI request encoder;
all observations and chunks traverse its normal WebSocket session protocol.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vllm_omni"))
from cosmos3_libero_client import build_prompt, load_quantile_stats, normalize_actions, postprocess_actions, preprocess_images
from skydive.backends.policy import OpenPIWSBackend, StreamingOpenPIWSBackend
from skydive.backends.coalescing import CoalescingPolicy, TriggerCoalescer
from skydive.backends.rtc import DEFAULT_RTC_POLICY, POLICY_PROFILES, RTCPolicyConfig
from skydive.server import EngineServer
from sim_positions import position_layout, read_positions


def now_ms():
    return time.monotonic_ns() // 1_000_000


class LiberoOpenPIBackend(OpenPIWSBackend):
    """Encode the two raw LIBERO views using the official client transforms."""

    def __init__(self, uri, steps):
        super().__init__(uri)
        self.steps = steps
        self.request_log = []

    async def act(self, obs):
        chunk = await super().act(obs)
        self.request_log.append({'request_id': f'legacy-{len(self.request_log)}',
            'captured_ms': obs.t_capture_ms, 'inference_ms': chunk.inference_ms,
            'queue_wait_ms': None, 'status': 'completed', 'gpu_work_wasted_ms': 0.0})
        return chunk

    def build_request(self, obs):
        expected = {"image_resolution": [256, 512], "action_space": "frame_wise_relative_rot6d",
                    "action_horizon": 16, "action_dim": 10, "domain_id": 5,
                    "normalized_actions": True, "policy_variant": "official"}
        if not isinstance(self.handshake, dict) or any(self.handshake.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"Unexpected Cosmos3 LIBERO handshake: {self.handshake!r}")
        image = preprocess_images(np.asarray(obs.images["agentview"].image),
                                  np.asarray(obs.images["wrist"].image))
        return {"endpoint": "infer", "observation/image": image,
                "prompt": build_prompt(obs.prompt, source="official"),
                "sampling_params": {"num_inference_steps": self.steps}}


def auto_admission(*, elapsed_ms, inference_ms, drain_ms, old_age_ticks,
                   fresh_age_ticks, coverage_ticks, horizon, restarted):
    """Cold replacement only if it restores a usable horizon without a hold."""
    remaining = max(0.0, inference_ms - elapsed_ms)
    old_first_age = old_age_ticks + remaining / 50.0
    fresh_first_age = fresh_age_ticks + (drain_ms + inference_ms) / 50.0
    return (not restarted and 16 - old_first_age < horizon
            and 16 - fresh_first_age >= horizon and remaining > drain_ms
            and fresh_first_age < old_first_age
            and coverage_ticks * 50.0 >= drain_ms + inference_ms)


class LiberoPolicyStreamBackend(StreamingOpenPIWSBackend):
    def build_request(self, obs):
        req = LiberoOpenPIBackend.build_request(self, obs)
        sampling = req['sampling_params']
        if self.controller and self.controller.packet_size:
            req['seed'] = 104729 + self.controller.capture_steps[obs.t_capture_ms]
        if self.warm_start_ratio:
            sampling['warm_start_ratio'] = self.warm_start_ratio
        if self.reuse_text_kv is not None:
            sampling['reuse_text_kv'] = self.reuse_text_kv
        if self.prefix_policy:
            tick = self.controller.capture_steps[obs.t_capture_ms]
            target = self.controller.committed_rows(tick)
            if not target:
                raise RuntimeError('prefix policy received a capture without a committed command')
            sampling.update(committed_actions=target, rtc_anchors=self.rtc_anchors)
        return req

    def __init__(self, uri, steps=DEFAULT_RTC_POLICY.denoise_steps, admission="urgent", *, policy: RTCPolicyConfig | None = None):
        super().__init__(uri)
        cfg = policy if policy is not None else RTCPolicyConfig(denoise_steps=int(steps))
        self.steps, self.admission = cfg.denoise_steps, admission
        self.controller = None
        self.active = None
        self.observations = {}
        self.request_log = []
        self.inference_estimate = 40.0 + 29.3 * self.steps
        self.drain_estimate = 19.0
        self.restarted = False
        self.stopping = False
        self.warm_start_ratio = cfg.warm_start_ratio
        self.reuse_text_kv = cfg.reuse_text_kv
        self.prefix_policy = cfg.prefix_policy
        self.rtc_anchors = cfg.rtc_anchors
        self.stale_replacement = False
        self.replay_obs = None
        self.active_obs = None
        self.pending_obs = {}
        self.coalescer = None

    def coalesced_admission(self, controller):
        """Let the coalescing rule decide whether a trigger may supersede now."""
        now = now_ms()
        elapsed = remaining = None
        if self.active is not None:
            elapsed = max(0.0, now - self.active['started_ms'])
            remaining = max(0.0, self.inference_estimate - elapsed)
        if getattr(controller, 'pending_trigger', False):
            delta = controller.pending_trigger_delta or 0.0
            controller.pending_trigger = False
            controller.pending_trigger_delta = None
            fired = self.coalescer.trigger(now, elapsed_ms=elapsed, remaining_ms=remaining,
                                           state_delta_m=delta)
        else:
            fired = self.coalescer.poll(now, elapsed_ms=elapsed, remaining_ms=remaining)
        if fired:
            return True, self.coalescer.last_reason or 'coalesced_trigger'
        return False, None

    async def finish_rollout(self):
        self.stopping = True
        if self._obs_seq:
            await self.abort(self._obs_seq-1)
        if self.active:
            await self.abort(self.active['obs_seq'])
        deadline = time.monotonic()+3
        while self.active and time.monotonic() < deadline:
            await asyncio.sleep(.005)
        if self.active: raise RuntimeError('rollout retirement timed out')

    async def observe(self, obs, *, capture_step, capture_age_ticks, urgent=False):
        if self.stopping: return
        controller = self.controller
        step = controller.capture_steps[obs.t_capture_ms] if controller else capture_step
        age = max(0.0, (now_ms() - obs.t_capture_ms) / 50.0)
        reason = None
        if controller and self.admission != 'off' and self.coalescer is not None:
            urgent, reason = self.coalesced_admission(controller)
        elif controller and self.admission != 'off' and controller.urgent_pending:
            urgent, reason = True, 'disturbance_state_delta'
            controller.urgent_pending = False
        elif controller and self.admission == 'auto' and self.active is not None:
            if auto_admission(elapsed_ms=now_ms()-self.active['started_ms'],
                    inference_ms=self.inference_estimate, drain_ms=self.drain_estimate,
                    old_age_ticks=controller.current_step-self.active['capture_step'],
                    fresh_age_ticks=age, coverage_ticks=controller.coverage_ticks(),
                    horizon=controller.horizon, restarted=self.restarted):
                urgent, reason = True, 'predicted_unusable_completion'
                self.restarted = True
        if urgent and self.active is not None:
            self.active['superseded_by_reason'] = reason
            self.active['superseded_by_obs_seq'] = self._obs_seq
        if self.stale_replacement and urgent and self.active_obs is not None:
            # Re-run the retired request's *actual pixels and timestamp*. Keep
            # replaying in the coalescing mailbox until replacement admission.
            self.replay_obs = self.active_obs
        replay = self.replay_obs is not None
        if replay:
            obs = self.replay_obs
            step = controller.capture_steps[obs.t_capture_ms]
            age = max(0., (now_ms() - obs.t_capture_ms) / 50.)
        if self.stale_replacement:
            self.pending_obs[self._obs_seq] = obs
        self.observations[self._obs_seq] = {'capture_step': step, 'captured_ms': obs.t_capture_ms,
                                             'replayed': replay}
        await super().observe(obs, capture_step=step, capture_age_ticks=age, urgent=urgent)

    async def events(self):
        async for message in super().events():
            kind, seq = message['type'], message.get('obs_seq')
            if kind == 'accepted':
                if self.stale_replacement:
                    self.active_obs = self.pending_obs[seq]
                    if self.observations[seq]['replayed']:
                        self.replay_obs = None
                    self.pending_obs = {k:v for k,v in self.pending_obs.items() if k > seq}
                self.active = {**self.observations[seq], 'request_id': message['request_id'],
                               'obs_seq': seq, 'started_ms': now_ms(), 'superseded_by_reason': None}
                self.request_log.append(self.active)
                if self.coalescer is not None:
                    self.coalescer.admit(now_ms())
                self.observations = {k:v for k,v in self.observations.items() if k >= seq}
            elif kind == 'actions':
                message['replayed'] = self.active['replayed']
                timing = message['timing']
                self.inference_estimate = .8*self.inference_estimate + .2*timing['inference_ms']
                if self.controller and self.controller.current_step-message['capture_step'] < 16:
                    self.restarted = False
            elif kind == 'done':
                if self.active and self.active['request_id'] == message['request_id']:
                    self.active.update(status=message['status'], **message['timing'])
                    self.active['gpu_work_wasted_ms'] = (message['timing'].get('worker_gpu_ms')
                        if message['status'] in ('superseded','aborted') else 0.0)
                    drain = message['timing'].get('abort_to_worker_exit_ms')
                    if drain is not None: self.drain_estimate = max(1.0, drain)
                    self.active = None
                    self.active_obs = None
                    if self.coalescer is not None:
                        self.coalescer.complete()
            yield message


def encode_png(frame):
    output = io.BytesIO()
    # Lossless PNG at level 1 avoids spending most of a 50 ms control period
    # compressing images that are sent over a local connection.
    Image.fromarray(frame).save(output, format="PNG", compress_level=1)
    return base64.b64encode(output.getvalue()).decode("ascii")


def cameras(obs):
    return (np.array(obs["agentview_image"], copy=True),
            np.array(obs["robot0_eye_in_hand_image"], copy=True))


class PolicyStream:
    def __init__(self, ws, stats, horizon, max_age_ms, align="elapsed"):
        self.ws, self.stats, self.horizon, self.max_age_ms = ws, stats, horizon, max_age_ms
        if align not in ("zero", "elapsed"):
            raise ValueError(f"Invalid chunk alignment: {align}")
        self.align = align
        self.actions = deque()
        self.chunk_executed = 0
        self.current_step = 0
        self.fully_stale = 0
        self.updated = asyncio.Event()
        self.error = None
        self.inferences = []
        self.chunk_events = []
        self.capture_steps = {}
        self.replacements = 0
        self.stale_chunks = 0
        self.needs_refresh = False
        self.frame_id = 0
        self.latest = None
        self.sent_version = -1
        self.version = 0
        self.sent_observations = 0
        self.superseded_before_send = 0
        self.urgent_pending = False
        self.coalescing = False
        self.pending_trigger = False
        self.pending_trigger_delta = None
        self.trigger_deltas = []
        self.disturbance = None
        self.normal_state_deltas = []
        self.previous_object_state = None
        self.false_triggers = 0
        self.missed_triggers = 0
        self.first_post_disturbance_action = None
        self.stale_actions_after_disturbance = 0
        self.trigger_threshold = .06
        self.enable_disturbance_trigger = False
        self.invalidate_actions = False
        self.packet_size = 0
        self.ledger = {}
        self.last_gripper = -1.

    def issue_packet(self, step):
        """Actually reserve these ticks. A later completion/invalidation cannot rewrite them."""
        if not self.packet_size or step in self.ledger:
            return
        self.ledger = {k:v for k,v in self.ledger.items() if k >= step-64}
        candidates = {self.capture_steps[item[2]]+item[0]:item for item in self.actions}
        remaining = self.horizon - self.chunk_executed
        gripper = self.last_gripper
        for tick in range(step, step+self.packet_size):
            item = candidates.get(tick) if remaining > 0 else None
            if item is not None:
                index, action, _, _, event = item
                norm = event['normalized_rows'][index]
                gripper = float(action[-1]); remaining -= 1
            else:
                # Exact zero relative rotation, and unchanged simulator gripper.
                raw = np.array([0,0,0, 1,0,0, 0,1,0, (1-gripper)/2], dtype=np.float32)
                norm = normalize_actions(raw, self.stats).tolist()
            self.ledger[tick] = (item, norm)

    def committed_rows(self, tick):
        # Bounded by issued packet end, not arbitrary predicted future rows.
        result = []
        while tick in self.ledger and len(result) < self.packet_size:
            result.append(self.ledger[tick][1]); tick += 1
        return result

    def observe(self, obs, step):
        captured = now_ms()
        self.latest = (cameras(obs), captured)
        positions = [np.asarray(obs[k]).reshape(-1)[:3] for k in sorted(obs)
                     if k.endswith('_pos') and not k.startswith('robot') and np.asarray(obs[k]).size == 3]
        state = np.concatenate(positions) if positions else np.array([])
        if self.previous_object_state is not None and state.shape == self.previous_object_state.shape:
            delta = float(np.max(np.abs(state-self.previous_object_state), initial=0))
            triggered = delta > self.trigger_threshold
            injected = self.disturbance is not None and self.disturbance['step'] == step
            if injected:
                self.disturbance.update(observed_state_delta=delta, triggered=triggered,
                                        threshold=self.trigger_threshold)
                self.missed_triggers += not triggered
            else:
                self.normal_state_deltas.append(delta)
                self.false_triggers += triggered
            if triggered:
                self.trigger_deltas.append(round(delta, 4))
            if triggered and self.enable_disturbance_trigger:
                if self.coalescing:
                    # Keep the largest pending delta: material triggers keep their rank.
                    self.pending_trigger = True
                    self.pending_trigger_delta = max(self.pending_trigger_delta or 0.0, delta)
                else:
                    self.urgent_pending = True
                if self.invalidate_actions: self.actions.clear()
        self.issue_packet(step)
        self.previous_object_state = state
        self.current_step = step
        self.capture_steps[captured] = step
        self.version += 1

    async def send_latest(self):
        if self.latest is None or self.sent_version == self.version:
            return
        version = self.version
        (agentview, wrist), captured = self.latest
        encoded = await asyncio.to_thread(lambda: (encode_png(agentview), encode_png(wrist)))
        # A newer observation arriving during encoding supersedes this one.
        if self.version != version:
            self.superseded_before_send += 1
            return
        self.frame_id += 1
        for name, data in zip(("agentview", "wrist"), encoded):
            await self.ws.send(json.dumps({"type": "video.frame", "frame_id": self.frame_id,
                                           "camera": name, "t_capture_ms": captured, "data": data}))
        self.sent_version = version
        self.sent_observations += 1

    async def producer(self):
        deadline = time.monotonic()
        while True:
            await self.send_latest()
            deadline = max(deadline + 0.05, time.monotonic())
            await asyncio.sleep(max(0.0, deadline - time.monotonic()))

    def coverage_ticks(self):
        if not self.actions: return 0
        elapsed = self.current_step-self.capture_steps[self.actions[0][2]]
        eligible = sum(index >= elapsed for index, *_ in self.actions)
        return min(eligible, self.horizon-self.chunk_executed)

    async def receive(self):
        try:
            async for raw in self.ws:
                event = json.loads(raw)
                if event["type"] == "error":
                    raise RuntimeError(event.get("message", str(event)))
                if event["type"] != "policy.chunk":
                    continue
                self.inferences.append(float(event["inference_ms"]))
                captured = event["obs_t_capture_ms"]
                capture_step = self.capture_steps.get(captured)
                if capture_step is None:
                    raise RuntimeError(f"Unknown capture timestamp {captured}")
                chunk_event = {"request_id": event.get('request_id'),
                               "timing": event.get('timing', {}), "t_emit_ms": event["t_emit_ms"], "obs_t_capture_ms": captured,
                               "inference_ms": float(event["inference_ms"]), "capture_step": capture_step,
                               "first_executed_action_step_age": None, "first_executed_action_index": None,
                               "remaining_actions_on_first_execution": None, "executed_actions": 0,
                               "fully_stale": False}
                self.chunk_events.append(chunk_event)
                if (self.invalidate_actions and self.disturbance is not None
                        and capture_step < self.disturbance['step'] and not event.get('replayed')):
                    chunk_event['invalidated_by_disturbance'] = True
                    continue
                if self.align == "elapsed" and self.current_step - capture_step >= 16:
                    self.fully_stale += 1
                    chunk_event["fully_stale"] = True
                    continue
                if now_ms() - captured > self.max_age_ms:
                    self.stale_chunks += 1
                    if not self.actions:
                        self.needs_refresh = True
                        self.updated.set()
                    continue
                raw_actions = np.asarray(event["actions"], dtype=np.float32)
                if raw_actions.shape != (16, 10) or not np.isfinite(raw_actions).all():
                    raise ValueError(f"Expected finite normalized [16,10] chunk, got {raw_actions.shape}")
                commands = postprocess_actions(raw_actions, self.stats)
                if self.packet_size:
                    chunk_event['normalized_rows'] = raw_actions.tolist()
                if self.actions:
                    self.replacements += 1
                self.chunk_executed = 0
                self.actions = deque((index, action, captured, event["inference_ms"], chunk_event)
                                     for index, action in enumerate(commands))
                self.updated.set()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.error = exc
            self.updated.set()

    def take_action(self, step):
        if not self.actions:
            return None
        _, _, captured, _, chunk_event = self.actions[0]
        elapsed = max(0, step - self.capture_steps[captured])
        if self.align == "elapsed":
            if elapsed >= 16:
                self.actions.clear()
                if not chunk_event["executed_actions"]:
                    self.fully_stale += 1
                    chunk_event["fully_stale"] = True
                return None
            while self.actions and self.actions[0][0] < elapsed:
                self.actions.popleft()
        if not self.actions:
            return None
        index, action, captured, inference, chunk_event = self.actions.popleft()
        return self.record_play(step, index, action, captured, inference, chunk_event)

    def take_committed(self, step):
        item, _ = self.ledger[step]
        if item is None:
            return None
        return self.record_play(step, *item)

    def record_play(self, step, index, action, captured, inference, chunk_event):
        elapsed = step-self.capture_steps[captured]
        self.last_gripper = float(action[-1])
        if chunk_event["first_executed_action_index"] is None:
            chunk_event["first_executed_action_index"] = index
            chunk_event["first_executed_action_step_age"] = elapsed
            chunk_event["remaining_actions_on_first_execution"] = 16 - index
        if self.disturbance is not None and step >= self.disturbance['step']:
            if self.capture_steps[captured] < self.disturbance['step']:
                self.stale_actions_after_disturbance += 1
            elif self.first_post_disturbance_action is None:
                self.first_post_disturbance_action = {'ticks': step-self.disturbance['step'],
                    'ms': now_ms()-self.disturbance['t_ms']}
        chunk_event["executed_actions"] += 1
        if not self.packet_size or (self.actions and chunk_event is self.actions[0][4]):
            self.chunk_executed += 1
            if self.chunk_executed >= self.horizon:
                self.actions.clear()
        return action, captured, inference

    async def next_action(self, step):
        while True:
            action = self.take_action(step)
            if action is not None:
                return action
            if self.error:
                raise self.error
            if self.needs_refresh:
                self.needs_refresh = False
                return None
            self.updated.clear()
            await asyncio.wait_for(self.updated.wait(), timeout=180)


def configure_visual_geometries(env):
    # Some cp312 MuJoCo 2.3.7 bindings expose geomgroup as a COPY. Robosuite's
    # indexed assignment then silently leaves collision meshes visible. Assign
    # the entire property and verify the native renderer accepted the mask.
    context = env.env.sim._render_context_offscreen
    groups = np.array(context.vopt.geomgroup, copy=True)
    groups[0], groups[1] = 0, 1
    context.vopt.geomgroup = groups
    if context.vopt.geomgroup[0] != 0 or context.vopt.geomgroup[1] != 1:
        raise RuntimeError('MuJoCo visual-only geometry mask was not applied')


def make_env(task, init):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init)
    configure_visual_geometries(env)
    calibration = []
    previous = None
    for _ in range(10):
        obs, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
        positions = np.concatenate([np.asarray(obs[k]).reshape(-1) for k in sorted(obs)
            if k.endswith('_pos') and not k.startswith('robot') and np.asarray(obs[k]).size == 3])
        if previous is not None: calibration.append(float(np.max(np.abs(positions-previous),initial=0)))
        previous = positions
    env._pr2_normal_delta_max = max(calibration,default=0)
    return env, obs


def refresh_observation(env):
    """Re-render the current simulator state without advancing physics."""
    env.env._update_observables(force=True)
    return env.env._get_observations()


def disturb_object(env, instruction):
    """Paired, deterministic 12 cm object jump, without advancing physics."""
    sim = env.env.sim
    candidates = []
    for joint in range(sim.model.njnt):
        if sim.model.jnt_type[joint] != 0: continue  # free object, not arm joints
        name = sim.model.joint_id2name(joint) or ''
        if 'robot' in name: continue
        score = sum(word in name.lower() for word in instruction.lower().split() if len(word) > 3)
        candidates.append((score, name, joint))
    if not candidates: raise RuntimeError('No free task object available for disturbance')
    _, name, joint = max(candidates)
    adr = sim.model.jnt_qposadr[joint]
    before = np.array(sim.data.qpos[adr:adr+3], copy=True)
    sim.data.qpos[adr] += .12
    vadr = sim.model.jnt_dofadr[joint]
    sim.data.qvel[vadr:vadr+6] = 0
    sim.forward()
    obs = refresh_observation(env)
    return obs, {'object_joint': name, 'before': before.tolist(),
                 'after': np.array(sim.data.qpos[adr:adr+3]).tolist(), 'magnitude_m': .12}


def save_video(path, frames):
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "256x256", "-r", "20", "-i", "-", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame[::-1, ::-1]).tobytes())
        process.stdin.close()
        rc = process.wait()
        if rc:
            raise RuntimeError(f"ffmpeg exited {rc}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


async def run_episode(engine_url, task, init, stats, mode, args, env_thread, record):
    loop = asyncio.get_running_loop()
    run_env = lambda fn, *a: loop.run_in_executor(env_thread, fn, *a)
    env, obs = await run_env(make_env, task, init)
    layout = await run_env(position_layout, env) if getattr(args, 'positions', False) else None
    producer = receiver = None
    started = time.monotonic()
    steps, frames, rows, positions = 0, [], [], []
    success = False
    try:
        async with websockets.connect(engine_url, max_size=None, compression=None) as ws:
            await ws.send(json.dumps({"type": "session.start", "mode": "policy", "task": task.language,
                                      "config": {"max_inflight": 1, "require_state": False,
                                                 "synchronized_cameras": ["agentview", "wrist"]}}))
            ready = json.loads(await ws.recv())
            if ready.get("type") != "session.ready":
                raise RuntimeError(f"Engine did not start session: {ready}")
            stream = PolicyStream(ws, stats, 16 if mode == "blocking" else args.exec_horizon,
                                  args.max_chunk_age_ms, align="zero" if mode == "blocking" else args.align)
            normal_calibration = getattr(env, '_pr2_normal_delta_max', 0.0)
            if normal_calibration >= .12: raise RuntimeError('12cm disturbance is not separable from calibration motion')
            stream.trigger_threshold = (.12+normal_calibration)/2
            stream.packet_size = getattr(args, "commit_packet", 0)
            stream.coalescing = bool(getattr(args, 'trigger_coalescing', False))
            stream.enable_disturbance_trigger = getattr(args, 'disturbance', False)
            stream.invalidate_actions = (getattr(args, 'backend', 'legacy') == 'policy-stream'
                and getattr(args, 'admission', 'off') != 'off')
            backend = getattr(args, 'backend_instances', [None])[-1]
            if isinstance(backend, LiberoPolicyStreamBackend): backend.controller = stream
            receiver = asyncio.create_task(stream.receive())
            stream.observe(obs, steps)
            if mode == "streamed":
                producer = asyncio.create_task(stream.producer())
            deadline = time.monotonic()
            last_gripper = -1.0
            while steps < args.max_steps:
                if mode == "blocking":
                    if not stream.actions:
                        await stream.send_latest()
                    next_item = await stream.next_action(steps)
                    if next_item is None:
                        obs = await run_env(refresh_observation, env)
                        stream.observe(obs, steps)
                        continue
                delay = deadline - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                if mode == "streamed":
                    if stream.error:
                        raise stream.error
                    next_item = stream.take_committed(steps) if stream.packet_size else stream.take_action(steps)
                if next_item is None:
                    # Maintain the simulator clock while inference is in flight.
                    # Zero relative pose preserves position; retain the gripper.
                    action = np.array([0., 0., 0., 0., 0., 0., last_gripper])
                    captured = inference = None
                else:
                    action, captured, inference = next_item
                    last_gripper = float(action[-1])
                action_started = time.monotonic()
                obs, _, done, _ = await run_env(env.step, action.tolist())
                steps += 1
                if layout is not None:
                    positions.append(await run_env(read_positions, env, layout, steps))
                capture_step = stream.capture_steps.get(captured) if captured is not None else None
                if captured is not None and capture_step is None:
                    raise RuntimeError(f"Unknown capture timestamp {captured}")
                rows.append({"step": steps, "obs_age_ms": now_ms() - captured if captured is not None else None,
                             "obs_age_control_steps": steps - 1 - capture_step if capture_step is not None else None,
                             "inference_ms": inference, "hold": next_item is None,
                             "queue_length": min(len(stream.actions), stream.horizon - stream.chunk_executed),
                             "chunk_replacements": stream.replacements})
                if record:
                    frames.append(np.array(obs["agentview_image"], copy=True))
                disturbance_tick = getattr(args, 'disturbance_tick', None)
                if getattr(args, 'disturbance', False) and steps == disturbance_tick:
                    obs, disturbance = await run_env(disturb_object, env, task.language)
                    stream.disturbance = {**disturbance, 'step': steps, 't_ms': now_ms()}
                    if layout is not None:
                        # The jump does not advance physics: replace this tick's row
                        # so the logged trajectory shows the post-jump state.
                        positions[-1] = await run_env(read_positions, env, layout, steps)
                stream.observe(obs, steps)
                if done:
                    success = True
                    break
                deadline = max(deadline + 0.05, action_started + 0.05)
            elapsed = time.monotonic() - started
            if isinstance(backend, LiberoPolicyStreamBackend):
                await backend.finish_rollout()
            ages = [row["obs_age_ms"] for row in rows if row["obs_age_ms"] is not None]
            step_ages = [row["obs_age_control_steps"] for row in rows if row["obs_age_control_steps"] is not None]
            result = {"success": success, "steps": steps, "wall_s": elapsed,
                      "control_hz": steps / elapsed, "inference_hz": len(stream.inferences) / elapsed,
                      "median_obs_age_ms": float(np.median(ages)) if ages else None,
                      "median_obs_age_control_steps": float(np.median(step_ages)) if step_ages else None,
                      "hold_steps": sum(row["hold"] for row in rows),
                      "sent_observations": stream.sent_observations,
                      "superseded_before_send": stream.superseded_before_send,
                      "inference_ms": stream.inferences, "chunk_events": stream.chunk_events,
                      "chunk_replacements": stream.replacements, "fully_stale": stream.fully_stale,
                      "stale_chunks": stream.stale_chunks, "step_log": rows,
                      "admission": getattr(args, 'admission', 'off'),
                      "backend": getattr(args, 'backend', 'legacy'),
                      "hold_fraction": sum(row['hold'] for row in rows)/max(1, steps),
                      "first_action_age_median": float(np.median([c['first_executed_action_step_age'] for c in stream.chunk_events if c['first_executed_action_step_age'] is not None])) if any(c['first_executed_action_step_age'] is not None for c in stream.chunk_events) else None,
                      "first_action_age_p95": float(np.percentile([c['first_executed_action_step_age'] for c in stream.chunk_events if c['first_executed_action_step_age'] is not None],95)) if any(c['first_executed_action_step_age'] is not None for c in stream.chunk_events) else None,
                      "request_log": getattr(backend, 'request_log', []),
                      "supersessions": sum(r.get('status') == 'superseded' for r in backend.request_log) if isinstance(backend, LiberoPolicyStreamBackend) else 0,
                      "gpu_work_wasted_ms": sum((r.get('gpu_work_wasted_ms') or 0) for r in backend.request_log if r.get('status') == 'superseded') if isinstance(backend, LiberoPolicyStreamBackend) else 0,
                      "rollout_cleanup_gpu_ms": sum((r.get('gpu_work_wasted_ms') or 0) for r in backend.request_log if r.get('status') == 'aborted') if isinstance(backend, LiberoPolicyStreamBackend) else None,
                      "disturbance": stream.disturbance,
                      "disturbance_to_fresh_action": stream.first_post_disturbance_action,
                      "stale_actions_after_disturbance": stream.stale_actions_after_disturbance,
                      "trigger_threshold_m": stream.trigger_threshold,
                      "calibration_normal_delta_max_m": normal_calibration,
                      "normal_state_delta_max": max(stream.normal_state_deltas, default=0),
                      "false_triggers": stream.false_triggers, "missed_triggers": stream.missed_triggers,
                      "trigger_coalescing": bool(getattr(args, 'trigger_coalescing', False)),
                      "trigger_deltas": stream.trigger_deltas,
                      "coalescer": ({'coalesced': coalescer.coalesced, 'granted': coalescer.granted,
                                     'superseded': coalescer.superseded}
                                    if (coalescer := getattr(backend, 'coalescer', None)) is not None else None)}
            if layout is not None:
                result['positions'] = {'columns': layout['columns'], 'rows': positions}
            return result, frames
    finally:
        for worker in (producer, receiver):
            if worker is not None:
                worker.cancel()
        await asyncio.gather(*(w for w in (producer, receiver) if w is not None), return_exceptions=True)
        await run_env(env.close)


def summarize(results):
    chunks = [c for r in results for c in r['chunk_events'] if c['first_executed_action_step_age'] is not None]
    ages = [c['first_executed_action_step_age'] for c in chunks]
    steps = sum(r['steps'] for r in results)
    return {'episodes':len(results),'successes':sum(r['success'] for r in results),
        'control_hz':steps/sum(r['wall_s'] for r in results),
        'first_action_age_median':float(np.median(ages)) if ages else None,
        'first_action_age_p95':float(np.percentile(ages,95)) if ages else None,
        'hold_fraction':sum(r['hold_steps'] for r in results)/max(1,steps),
        'supersessions_per_episode':sum(r['supersessions'] for r in results)/len(results),
        'gpu_work_wasted_ms_per_episode':sum(r['gpu_work_wasted_ms'] for r in results)/len(results),
        'disturbance_to_fresh_action':[r['disturbance_to_fresh_action'] for r in results],
        'stale_actions_after_disturbance':[r['stale_actions_after_disturbance'] for r in results],
        'coalesced_triggers':sum((r.get('coalescer') or {}).get('coalesced', 0) for r in results),
        'coalesced_supersessions':sum((r.get('coalescer') or {}).get('superseded', 0) for r in results),
        'false_triggers':sum(r['false_triggers'] for r in results),
        'missed_triggers':sum(r['missed_triggers'] for r in results)}


async def main(args):
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    stats = load_quantile_stats(args.stats, source="official")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    args.backend_instances = []
    def backend_factory():
        backend = (LiberoPolicyStreamBackend(args.base_url, args.steps, args.admission)
                   if args.backend == 'policy-stream' else LiberoOpenPIBackend(args.base_url, args.steps))
        if isinstance(backend, LiberoPolicyStreamBackend):
            backend.warm_start_ratio = args.warm_start_ratio
            backend.stale_replacement = args.stale_replacement
            backend.reuse_text_kv = args.reuse_text_kv
            backend.prefix_policy = args.prefix_policy
            backend.rtc_anchors = args.rtc_anchors
            if args.trigger_coalescing:
                backend.coalescer = TriggerCoalescer(CoalescingPolicy(
                    reserve_ms=args.coalesce_reserve_ms, tail_ms=args.coalesce_tail_ms,
                    min_age_ms=args.min_replacement_age_ms, refractory_ms=args.coalesce_refractory_ms,
                    material_delta_m=args.material_delta_m))
        args.backend_instances.append(backend)
        return backend
    server = EngineServer(host="127.0.0.1", port=args.engine_port, mode="policy",
                          backend_factory=backend_factory,
                          trace_dir=str(output / "traces"))
    results = []
    if args.resume and (output / 'results.json').exists():
        # Continue an interrupted arm: episodes already recorded are kept.
        results = json.loads((output / 'results.json').read_text())
        print(f'RESUMED {len(results)} episodes from {output}', flush=True)
    (output / 'positions').mkdir(exist_ok=True)
    await server.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as env_thread:
            modes = ("blocking", "streamed") if args.mode == "both" else (args.mode,)
            for mode in modes:
                for task_id in range(args.task_start, args.task_start + args.tasks):
                    task = suite.get_task(task_id)
                    initial_states = suite.get_task_init_states(task_id)
                    for episode in range(args.episode_start, args.episode_start + args.episodes):
                        state = episode % args.state_cycle if args.state_cycle else episode
                        if any(r['task_id'] == task_id and r['episode'] == episode and r['mode'] == mode
                               for r in results):
                            print(f'SKIP recorded task={task_id} episode={episode}', flush=True)
                            continue
                        args.disturbance_tick = int(np.random.default_rng(1000*task_id+episode).integers(40,151))
                        result, frames = await run_episode(server.url, task, initial_states[state], stats,
                                                           mode, args, env_thread, not args.no_video and task_id == 0 and episode == 0)
                        positions = result.pop('positions', None)
                        result.update(mode=mode, policy_profile=getattr(args, "policy_profile", None),
                                      denoising_steps=args.steps,
                                      warm_start_ratio=args.warm_start_ratio, stale_replacement=args.stale_replacement,
                                      reuse_text_kv=args.reuse_text_kv, commit_packet=args.commit_packet,
                                      prefix_policy=args.prefix_policy, rtc_anchors=args.rtc_anchors,
                                      exec_horizon=16 if mode == "blocking" else args.exec_horizon,
                                      align="zero" if mode == "blocking" else args.align,
                                      task_id=task_id, episode=episode, init_state=state, task=task.language,
                                      disturbance_tick=args.disturbance_tick)
                        results.append(result)
                        checkpoint = output / "results.json.tmp"
                        checkpoint.write_text(json.dumps(results, indent=2))
                        checkpoint.replace(output / "results.json")
                        (output/'summary.json').write_text(json.dumps(summarize(results),indent=2))
                        if positions is not None:
                            positions.update(task_id=task_id, episode=episode, init_state=state,
                                             task=task.language, success=result['success'],
                                             disturbance=result['disturbance'])
                            path = output / 'positions' / f'{task_id}_{episode}.json'
                            path.write_text(json.dumps(positions, separators=(',', ':')))
                            positions = (path, f'positions/{task_id}_{episode}.json')
                        if args.checkpoint_s3:
                            import boto3
                            from urllib.parse import urlsplit
                            target=urlsplit(args.checkpoint_s3)
                            client=boto3.client('s3',endpoint_url=__import__('os').environ.get('AWS_ENDPOINT_URL'))
                            uploads = [('results.json','results.json'), ('summary.json','summary.json')]
                            if positions is not None:
                                uploads.append((str(positions[0]), positions[1]))
                            for name, remote in uploads:
                                await asyncio.to_thread(client.upload_file,str(output/name),target.netloc,
                                    target.path.strip('/')+'/'+remote)
                        print(json.dumps({k: v for k, v in result.items()
                                          if k not in ("step_log", "inference_ms", "chunk_events", "request_log")}), flush=True)
                        if frames:
                            await asyncio.to_thread(save_video, output / f"{mode}.mp4", frames)
    finally:
        await server.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-profile', choices=sorted(POLICY_PROFILES), default=None,
                        help='RTC policy preset for policy-stream (default: rtc = full-range N3 + 2-tick packet; '
                             'legacy = cold N8 + 4-tick packet; env OMNIDIVE_RTC_PROFILE)')
    parser.add_argument('--prefix-policy', action='store_true')
    parser.add_argument('--trigger-coalescing', action='store_true',
                        help='arbitrate state-delta triggers against the in-flight replacement')
    parser.add_argument('--coalesce-reserve-ms', type=float, default=150.0)
    parser.add_argument('--coalesce-tail-ms', type=float, default=55.0)
    parser.add_argument('--min-replacement-age-ms', type=float, default=120.0)
    parser.add_argument('--coalesce-refractory-ms', type=float, default=100.0)
    parser.add_argument('--material-delta-m', type=float, default=0.105)
    parser.add_argument('--commit-packet', type=int, choices=range(0,9), default=None,
                        help='committed action packet ticks (policy-stream elapsed default: 2 for rtc, 4 for legacy; '
                             'env OMNIDIVE_RTC_COMMIT_PACKET)')
    parser.add_argument('--rtc-anchors', type=int, default=0)
    parser.add_argument('--reuse-text-kv', action=argparse.BooleanOptionalAction, default=None,
                        help='reuse prompt text KV cache (policy-stream default: true; env OMNIDIVE_RTC_REUSE_TEXT_KV)')
    parser.add_argument('--warm-start-ratio', type=float, default=0.)
    parser.add_argument('--stale-replacement', action='store_true')
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--positions', action='store_true',
                        help='log per-tick EE, free-object and container positions')
    parser.add_argument('--state-cycle', type=int, default=0,
                        help='init state index = episode %% N (replicate design); 0 means episode')
    parser.add_argument('--resume', action='store_true', help='append to an existing results.json')
    parser.add_argument('--checkpoint-s3',help='<your-storage-uri>; upload each episode checkpoint')
    parser.add_argument('--backend', choices=['legacy','policy-stream'], default='legacy')
    parser.add_argument('--admission', choices=['off','urgent','auto'], default='off')
    parser.add_argument('--disturbance', action='store_true', help='Paired seeded object jump at tick40–150; explicit state-delta trigger')
    parser.add_argument("--base-url", default="ws://127.0.0.1:8000")
    parser.add_argument("--engine-port", type=int, default=8100)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, choices=range(1,33), default=None,
                        help='denoising step count N (policy-stream default: 3 for rtc, 8 for legacy; '
                             'legacy backend default: 30; env OMNIDIVE_RTC_DENOISE_STEPS)')
    parser.add_argument("--mode", choices=["both", "blocking", "streamed"], default="both")
    parser.add_argument("--align", choices=["zero", "elapsed"], default="elapsed")
    parser.add_argument("--exec-horizon", type=int, default=8)
    parser.add_argument("--max-chunk-age-ms", type=int, default=1500)
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument("--task-start", type=int, default=0,
                        help="First LIBERO task index (held-out task sets)")
    parser.add_argument("--episode-start", type=int, default=0, help="First LIBERO init-state index and disturbance seed")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=520)
    return parser


def parse_options(argv=None, env=None):
    parser = build_parser()
    options = parser.parse_args(argv)
    if options.backend == 'policy-stream':
        try:
            rtc = RTCPolicyConfig.resolve(
                profile=options.policy_profile,
                denoise_steps=options.steps,
                commit_packet=options.commit_packet,
                reuse_text_kv=options.reuse_text_kv,
                warm_start_ratio=options.warm_start_ratio,
                prefix_policy=options.prefix_policy,
                rtc_anchors=options.rtc_anchors,
                env=env,
            )
        except ValueError as exc:
            parser.error(str(exc))
        options.policy_profile = rtc.profile
        options.steps = rtc.denoise_steps
        options.reuse_text_kv = rtc.reuse_text_kv
        if options.commit_packet is None:
            options.commit_packet = rtc.commit_packet if (options.mode == 'streamed' and options.align == 'elapsed') else 0
        else:
            options.commit_packet = rtc.commit_packet
    else:
        if options.policy_profile is not None:
            parser.error('--policy-profile requires --backend policy-stream')
        options.steps = 30 if options.steps is None else options.steps
        options.commit_packet = 0 if options.commit_packet is None else options.commit_packet

    if not (1 <= options.exec_horizon <= 16 and options.max_chunk_age_ms > 0
            and 1 <= options.tasks <= 10 and 0 <= options.task_start <= 10
            and options.task_start + options.tasks <= 10
            and options.episode_start >= 0 and options.episodes > 0 and options.max_steps > 0):
        parser.error("invalid horizon, age, task, episode, or step count")
    if options.prefix_policy and (not options.commit_packet or options.backend != 'policy-stream' or options.mode != 'streamed'):
        parser.error('prefix guidance needs a streaming backend and actual committed packet rows')
    if options.state_cycle < 0 or (options.state_cycle and options.state_cycle > 50):
        parser.error('state-cycle must be 0 (episode index) or 1..50 init states per task')
    if options.trigger_coalescing and (options.admission == 'off' or options.backend != 'policy-stream'):
        parser.error('trigger coalescing needs streaming replacement admission')
    if options.rtc_anchors and not options.prefix_policy:
        parser.error('GEN refinement needs a prefix')
    if options.commit_packet and (options.mode != 'streamed' or options.align != 'elapsed'):
        parser.error('packets require elapsed streaming control')
    if not 0 <= options.warm_start_ratio <= 1 or (options.reuse_text_kv and options.backend != "policy-stream"):
        parser.error('invalid warm/KV setting')
    if (options.warm_start_ratio or options.stale_replacement) and (options.backend != 'policy-stream' or options.admission == 'off'):
        parser.error('warm/replay requires policy-stream replacement admission')
    return options


if __name__ == "__main__":
    asyncio.run(main(parse_options()))
