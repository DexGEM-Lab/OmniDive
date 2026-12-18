"""Exercise actual engine WebSocket sessions against a deterministic OpenPI peer."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import websockets

from skydive.backends.policy import _pack_message, _unpack_message
from skydive.server import EngineServer

spec = importlib.util.spec_from_file_location("streamed_eval", Path(__file__).resolve().parents[2] / "streamed_eval.py")
eval_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_module)


def test_fast_png_producer_is_lossless():
    frame = np.random.default_rng(4).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    encoded = eval_module.encode_png(frame)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        np.testing.assert_array_equal(np.asarray(image), frame)


class FakeEnv:
    def __init__(self):
        self.steps = 0

    def step(self, action):
        assert len(action) == 7
        self.steps += 1
        return fake_obs(self.steps), 0, self.steps == 8, {}

    def close(self):
        pass


def fake_obs(step):
    return {"agentview_image": np.full((256, 256, 3), step, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.full((256, 256, 3), 255-step, dtype=np.uint8)}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["blocking", "streamed"])
async def test_full_engine_session(mode, monkeypatch):
    requests = []

    async def openpi(ws):
        await ws.send(_pack_message({"image_resolution": [256, 512], "action_space": "frame_wise_relative_rot6d",
                                     "action_horizon": 16, "action_dim": 10, "domain_id": 5,
                                     "normalized_actions": True, "policy_variant": "official"}))
        async for frame in ws:
            request = _unpack_message(frame)
            requests.append(request)
            await asyncio.sleep(0.03)
            # Cosmos3's native adapter returns a singleton batch dimension.
            await ws.send(_pack_message({"actions": np.zeros((1, 16, 10), dtype=np.float32)}))

    monkeypatch.setattr(eval_module, "make_env", lambda task, init: (FakeEnv(), fake_obs(0)))
    # Official action quantiles, shaped like the actual decoded stats object.
    from cosmos3_libero_client import QuantileStats
    stats = QuantileStats(np.full(10, -1, dtype=np.float32), np.full(10, 2, dtype=np.float32))
    args = SimpleNamespace(exec_horizon=8, max_chunk_age_ms=2000, max_steps=12, align="zero")
    async with websockets.serve(openpi, "127.0.0.1", 0, max_size=None) as upstream:
        port = upstream.sockets[0].getsockname()[1]
        engine = EngineServer(host="127.0.0.1", port=0, mode="policy", trace_dir=None,
                              backend_factory=lambda: eval_module.LiberoOpenPIBackend(f"ws://127.0.0.1:{port}", 30))
        await engine.start()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                result, frames = await eval_module.run_episode(engine.url, SimpleNamespace(language="pick up bowl"),
                                                                None, stats, mode, args, pool, True)
        finally:
            await engine.stop()
    assert result["success"] and result["steps"] == 8 and len(frames) == 8
    assert requests and requests[0]["observation/image"].shape == (256, 512, 3)
    assert requests[0]["sampling_params"] == {"num_inference_steps": 30}
    caption, end = json.JSONDecoder().raw_decode(requests[0]["prompt"])
    assert caption["actions"][0]["description"].startswith("pick up bowl")
    assert requests[0]["prompt"][end:].endswith("20 FPS.")
    assert all(row["obs_age_ms"] >= 0 for row in result["step_log"] if row["obs_age_ms"] is not None)
    assert all(row["obs_age_control_steps"] >= 0 for row in result["step_log"]
               if row["obs_age_control_steps"] is not None)
    assert result["chunk_events"]
    if mode == "streamed":
        assert result["hold_steps"] >= 1  # control ticks continue before first chunk
    else:
        assert result["hold_steps"] == 0
