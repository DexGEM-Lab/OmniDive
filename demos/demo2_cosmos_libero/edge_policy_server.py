#!/usr/bin/env python3
"""Serialized native LeRobot Cosmos3-Edge policy over SkyDive's HTTP JSON API.

Requires the pinned LeRobot/LIBERO environment documented in README.md. Camera
pixels are the *raw* LIBERO observations; the native env processor owns rotation.
No canvas, prompt template, quantile stats, or action decoder is reimplemented.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import time

from aiohttp import web, ClientSession
import numpy as np
from PIL import Image
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.processor import bind_relative_anchor
from lerobot.utils.constants import ACTION
from lerobot.utils.random_utils import set_seed

CAMERAS = {"agentview": "image", "wrist": "image2"}
RUN_INFERENCE = web.AppKey("run_inference", object)


def env_config(task_id=0, episode_length=210):
    return LiberoEnv(task="libero_spatial", task_ids=[task_id], obs_type="pixels",
                     episode_length=episode_length, observation_height=256, observation_width=256)


def encode_observation(obs, prompt):
    """Preserve raw sensor orientation; native LiberoProcessorStep rotates it."""
    images = {}
    for camera, key in CAMERAS.items():
        buffer = io.BytesIO()
        Image.fromarray(obs["pixels"][key][0]).save(buffer, format="JPEG", quality=95, subsampling=0)
        images[camera] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"images": images, "prompt": prompt, "state": None}


def decode_observation(payload):
    pixels = {}
    for camera, key in CAMERAS.items():
        with Image.open(io.BytesIO(base64.b64decode(payload["images"][camera], validate=True))) as image:
            pixels[key] = np.asarray(image.convert("RGB"), dtype=np.uint8)[None].copy()
    return {"pixels": pixels}


class EdgePolicy:
    def __init__(self, checkpoint, steps):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.steps = steps
        self.latencies = []
        self.config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=["--dtype=bfloat16"])
        self.config.save_predicted_video = False
        self.config.num_inference_steps = steps
        cfg = env_config()
        self.policy = make_policy(cfg=self.config, env_cfg=cfg, rename_map={}).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.config, pretrained_path=self.config.pretrained_path,
            preprocessor_overrides={"device_processor": {"device": str(self.config.device)},
                                   "rename_observations_processor": {"rename_map": {}}})
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=cfg, policy_cfg=self.config)
        bind_relative_anchor(self.policy, self.pre)
        if self.config.use_state:
            raise ValueError("This adapter requires the vision-only LIBERO checkpoint (use_state=false)")
        if self.config.chunk_size != 16 or self.config.original_action_dim != 10:
            raise ValueError("Expected native 16x10 Cosmos3-Edge LIBERO actions")
        self.reset(0)

    def reset(self, seed):
        self.policy.reset()
        for processor in (self.pre, self.post, self.env_pre, self.env_post):
            processor.reset()
        set_seed(seed)

    def prepare(self, obs, prompt):
        batch = preprocess_observation(obs)
        batch["task"] = [prompt or ""]
        return self.pre(self.env_pre(batch))

    def env_action(self, raw):
        return self.env_post({ACTION: self.post(raw)})[ACTION].cpu().float().numpy()

    @torch.inference_mode()
    def infer(self, payload, steps):
        if not 1 <= steps <= 100:
            raise ValueError("steps must be in [1,100]")
        self.config.num_inference_steps = steps
        torch.cuda.synchronize()
        start = time.perf_counter()
        batch = self.prepare(decode_observation(payload), payload.get("prompt"))
        torch.cuda.synchronize()
        prepared = time.perf_counter()
        raw = self.policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        predicted = time.perf_counter()
        # Native processors are batchwise: treat the 16 rows as one batch.
        # This loads checkpoint QUANTILES, then rot6d->axis-angle/gripper, without
        # sixteen small CPU transfers. The smoke checks against per-action eval.
        actions = self.env_action(raw[0])
        torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - start) * 1000
        if actions.shape != (16, 7) or not np.isfinite(actions).all():
            raise RuntimeError(f"Invalid environment actions: {actions.shape}")
        self.latencies.append(inference_ms)
        return {"actions": actions.tolist(), "inference_ms": inference_ms, "raw_dim": raw.shape[-1],
                "preprocess_ms": (prepared - start) * 1000, "model_ms": (predicted - prepared) * 1000,
                "postprocess_ms": inference_ms - (predicted - start) * 1000}

    @torch.inference_mode()
    def native_actions(self, obs, prompt, seed):
        self.reset(seed)
        # The reference is select_action's own queue, not predict_action_chunk.
        actions = []
        for _ in range(16):
            batch = self.prepare(obs, prompt)
            actions.append(self.env_action(self.policy.select_action(batch))[0])
        return np.stack(actions)


def make_app(model):
    app = web.Application(client_max_size=4 * 1024**2)
    lock = asyncio.Lock()
    # A single worker also preserves serialization if an HTTP client disconnects
    # while CUDA inference is still running; cancellation cannot stop CUDA work.
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-inference")

    async def run(fn, *args):
        async with lock:
            return await asyncio.get_running_loop().run_in_executor(worker, fn, *args)

    async def health(request):
        return web.json_response({"status": "ok", "policy": "cosmos3-edge-libero", "chunk": 16,
                                  "act_dim_env": 7, "steps": model.steps})

    async def act(request):
        try:
            payload = await request.json()
            steps = int(request.query.get("steps", model.steps))
            if not 1 <= steps <= 100:
                raise ValueError("steps must be in [1,100]")
            if set(payload["images"]) != set(CAMERAS):
                raise ValueError("images must contain agentview and wrist")
            result = await run(model.infer, payload, steps)
            return web.json_response(result)
        except (ValueError, KeyError, TypeError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

    async def reset(request):
        payload = await request.json()
        await run(model.reset, int(payload["seed"]))
        return web.json_response({"status": "ok"})

    async def metrics(request):
        samples = list(model.latencies)
        return web.json_response({"count": len(samples), "p50_ms": float(np.median(samples)) if samples else None,
                                  "p95_ms": float(np.percentile(samples, 95)) if samples else None,
                                  "max_inflight": 1})

    async def cleanup(app):
        worker.shutdown(wait=True)

    app[RUN_INFERENCE] = run
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/act", act)
    app.router.add_post("/reset", reset)
    app.on_cleanup.append(cleanup)
    return app


async def smoke(model, output):
    """Exercise the actual HTTP endpoint and compare to native select_action."""
    env = make_env(env_config(), n_envs=1)["libero_spatial"][0]
    app = make_app(model)
    run_inference = app[RUN_INFERENCE]
    runner = web.AppRunner(app)
    try:
        obs, _ = env.reset(seed=[0], options={NEW_ROLLOUT_OPTION: True})
        prompt = list(env.call("task_description"))[0]
        payload = encode_observation(obs, prompt)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        async with ClientSession() as client:
            # Warm up both transport and GPU before the equality measurement.
            for _ in range(3):
                async with client.post(f"http://127.0.0.1:{port}/act", json=payload) as response:
                    response.raise_for_status()
                    await response.json()
            async with client.post(f"http://127.0.0.1:{port}/reset", json={"seed": 123}) as response:
                response.raise_for_status()
            async with client.post(f"http://127.0.0.1:{port}/act", json=payload) as response:
                response.raise_for_status()
                result = await response.json()
        decoded = decode_observation(payload)
        reference = await run_inference(model.native_actions, decoded, prompt, 123)
        main_thread_reference = model.native_actions(decoded, prompt, 123)
        max_diff = float(np.max(np.abs(np.asarray(result["actions"]) - reference)))
        # JPEG is lossy: report it separately rather than pretending exact parity
        # with the uncompressed sensor images. Both benchmark modes use JPEG95.
        raw_reference = await run_inference(model.native_actions, obs, prompt, 123)
        report = {"shape": list(reference.shape), "steps": model.steps, "seed": 123,
                  "http_vs_select_action_max_abs_diff": max_diff,
                  "worker_vs_main_thread_max_abs_diff": float(np.max(np.abs(reference - main_thread_reference))),
                  "jpeg_vs_raw_select_action_max_abs_diff": float(np.max(np.abs(reference - raw_reference))),
                  "input": "real LIBERO task0 reset; identical decoded JPEG95 for HTTP/native parity",
                  "inference_ms": result["inference_ms"],
                  "timing_ms": {key: result[key] for key in ("preprocess_ms", "model_ms", "postprocess_ms")},
                  "passed": max_diff <= 1e-5}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        if not report["passed"]:
            raise AssertionError(report)
    finally:
        env.close()
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT", "lerobot/Cosmos3-Edge-Policy-LIBERO"))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("EDGE_INFERENCE_STEPS", 30)))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8201)
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args()
    model = EdgePolicy(args.checkpoint, args.steps)
    if args.smoke_output:
        asyncio.run(smoke(model, args.smoke_output))
    else:
        web.run_app(make_app(model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
