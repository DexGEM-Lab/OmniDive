"""Async client for the DexGEM manipulation model HTTP policy.

Requires httpx, numpy and Pillow. act() returns (float32 actions, elapsed_ms),
where elapsed_ms is end-to-end client latency including response decoding.
"""
from __future__ import annotations

import asyncio
import base64
import io
import time

import httpx
import numpy as np
from PIL import Image


def jpeg_b64(rgb_uint8: np.ndarray, quality: int = 95) -> str:
    rgb = np.asarray(rgb_uint8)
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("rgb_uint8 must have shape (224, 224, 3) and dtype uint8")
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Gen2ActClient:
    def __init__(self, base_url: str):
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    async def aclose(self):
        await self._http.aclose()

    async def health(self) -> dict:
        response = await self._http.get("/healthz")
        response.raise_for_status()
        return response.json()

    async def act(self, prompt, state86, head_jpeg_b64, left_wrist_b64, right_wrist_b64,
                  timeout_s=5.0) -> tuple[np.ndarray, float]:
        state = np.asarray(state86, dtype=np.float32)
        if state.shape != (86,) or not np.isfinite(state).all():
            raise ValueError("state86 must contain 86 finite float32 values")
        payload = {"prompt": prompt, "state": state.tolist(), "images": {
            "base_0_rgb": head_jpeg_b64,
            "left_wrist_0_rgb": left_wrist_b64,
            "right_wrist_0_rgb": right_wrist_b64,
        }}
        start = time.perf_counter()
        response = await self._http.post("/act", json=payload, timeout=timeout_s)
        response.raise_for_status()
        actions = np.asarray(response.json()["actions"], dtype=np.float32)
        if actions.shape != (50, 56) or not np.isfinite(actions).all():
            raise ValueError("server returned invalid actions; expected finite (50, 56)")
        return actions, (time.perf_counter() - start) * 1000


async def _smoke():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url", nargs="?", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    frame = jpeg_b64(np.zeros((224, 224, 3), dtype=np.uint8))
    async with Gen2ActClient(args.base_url) as client:
        print("health:", await client.health())
        actions, latency_ms = await client.act("pick up the red block", np.zeros(86), frame, frame, frame)
        print(f"actions: shape={actions.shape}, dtype={actions.dtype}, latency_ms={latency_ms:.1f}")


if __name__ == "__main__":
    asyncio.run(_smoke())
