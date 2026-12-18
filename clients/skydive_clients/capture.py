"""Pull-based capture; CDP replaces any unread observation with the latest."""
from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from PIL import Image

from .client import now_ms

if TYPE_CHECKING:
    from playwright.async_api import CDPSession


@dataclass(frozen=True)
class Frame:
    frame_id: int
    t_capture_ms: int
    jpeg_bytes: bytes
    width: int
    height: int
    change_score: float


class Capture(Protocol):
    def __aiter__(self) -> AsyncIterator[Frame]: ...


class _Frames:
    """Normalized mean gray pixel difference versus the last emitted frame."""

    def __init__(self, threshold: float, heartbeat_fps: float, quality: int) -> None:
        self.threshold = threshold
        self.heartbeat_ms = 1000 / heartbeat_fps
        self.quality = quality
        self.previous: np.ndarray | None = None
        self.last_ms = 0
        self.next_id = 1

    def make(self, image: Image.Image, stamp: int, jpeg: bytes | None = None) -> Frame | None:
        gray = np.asarray(image.convert("L").resize((96, 54)), dtype=np.int16)
        score = (1.0 if self.previous is None else
                 float(np.abs(gray - self.previous).mean() / 255))
        if score < self.threshold and stamp - self.last_ms < self.heartbeat_ms:
            return None
        if jpeg is None:
            buf = BytesIO()
            image.convert("RGB").save(buf, "JPEG", quality=self.quality)
            jpeg = buf.getvalue()
        frame = Frame(self.next_id, stamp, jpeg, image.width, image.height, score)
        self.previous, self.last_ms = gray, stamp
        self.next_id += 1
        return frame


def _validate_rates(fps: float, heartbeat_fps: float) -> None:
    if not (0 < fps < float("inf") and 0 < heartbeat_fps < float("inf")):
        raise ValueError("fps and heartbeat_fps must be finite and positive")


class X11Capture:
    def __init__(self, display: str | None = None, region: Mapping[str, int] | None = None,
                 fps: float = 10, out_size: tuple[int, int] = (1280, 720), jpeg_quality: int = 75,
                 heartbeat_fps: float = 1.0, change_threshold: float = 0.002) -> None:
        _validate_rates(fps, heartbeat_fps)
        self.display, self.region, self.fps, self.out_size = display, region, fps, out_size
        self.quality, self.heartbeat, self.threshold = jpeg_quality, heartbeat_fps, change_threshold

    async def __aiter__(self) -> AsyncIterator[Frame]:
        import mss  # Only X11 capture needs libX11.

        frames = _Frames(self.threshold, self.heartbeat, self.quality)
        sct: Any = None

        def grab() -> Frame | None:
            nonlocal sct
            if sct is None:
                sct = mss.MSS(display=self.display)
            stamp = now_ms()
            shot = sct.grab(self.region if self.region is not None else sct.monitors[0])
            rgb = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            return frames.make(rgb.resize(self.out_size, Image.Resampling.LANCZOS), stamp)

        def close() -> None:
            if sct is not None:
                sct.close()

        # mss's X11 resources stay on one thread. There is at most one outstanding grab.
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as worker:
            try:
                while True:
                    due = monotonic() + 1 / self.fps
                    frame = await loop.run_in_executor(worker, grab)
                    if frame is not None:
                        yield frame
                    await asyncio.sleep(max(0, due - monotonic()))
            finally:
                await loop.run_in_executor(worker, close)


class CDPCapture:
    """Full-size viewport frames; launch the browser with device_scale_factor=1."""

    def __init__(self, cdp_session: CDPSession, fps: float = 10, jpeg_quality: int = 75,
                 heartbeat_fps: float = 1.0, change_threshold: float = 0.002,
                 *, snapshots: bool = False) -> None:
        _validate_rates(fps, heartbeat_fps)
        self.cdp, self.fps, self.quality = cdp_session, fps, jpeg_quality
        self.heartbeat, self.threshold = heartbeat_fps, change_threshold
        self.snapshots = snapshots

    async def _screenshot(self) -> tuple[int, str]:
        stamp = now_ms()
        reply = await self.cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": self.quality})
        return stamp, reply["data"]

    async def __aiter__(self) -> AsyncIterator[Frame]:
        frames = _Frames(0 if self.snapshots else self.threshold, self.heartbeat, self.quality)

        def decode(stamp: int, data: str) -> Frame | None:
            raw = base64.b64decode(data)
            with Image.open(BytesIO(raw)) as image:
                return frames.make(image, stamp, raw if image.format == "JPEG" else None)

        if self.snapshots:
            # In baseline mode take exactly one fresh snapshot on each executor pull.
            due = monotonic()
            while True:
                await asyncio.sleep(max(0, due - monotonic()))
                due = monotonic() + 1 / self.fps
                frame = await asyncio.to_thread(decode, *await self._screenshot())
                assert frame is not None
                yield frame

        available = asyncio.Event()
        latest: tuple[int, str] | None = None
        acks: set[asyncio.Task[dict[str, Any]]] = set()
        ack_error: Exception | None = None
        due = monotonic()

        def acked(task: asyncio.Task[dict[str, Any]]) -> None:
            nonlocal ack_error
            acks.discard(task)
            if not task.cancelled() and (err := task.exception()) is not None:
                ack_error = err
                available.set()

        def receive(event: dict[str, Any]) -> None:
            nonlocal latest
            latest = now_ms(), event["data"]
            ack = asyncio.create_task(self.cdp.send("Page.screencastFrameAck",
                                                   {"sessionId": event["sessionId"]}))
            acks.add(ack)
            ack.add_done_callback(acked)
            available.set()

        event_name = "Page.screencastFrame"
        self.cdp.on(event_name, receive)
        try:
            await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": self.quality})
            while True:
                await asyncio.sleep(max(0, due - monotonic()))
                if latest is None:
                    timeout = (frames.last_ms + frames.heartbeat_ms - now_ms()) / 1000
                    try:
                        await asyncio.wait_for(available.wait(), max(0.01, timeout)
                                               if frames.last_ms else 1 / self.fps)
                    except asyncio.TimeoutError:
                        pass
                if ack_error is not None:
                    raise ack_error
                sample, latest = latest, None
                available.clear()
                # Chromium stops producing screencast events while the page is idle.
                if sample is None:
                    sample = await self._screenshot()
                    if latest is not None:
                        sample, latest = latest, None
                        available.clear()
                due = monotonic() + 1 / self.fps
                frame = await asyncio.to_thread(decode, *sample)
                if frame is not None:
                    yield frame
        finally:
            try:
                await self.cdp.send("Page.stopScreencast")
            finally:
                self.cdp.remove_listener(event_name, receive)
                await asyncio.gather(*acks, return_exceptions=True)


FrameSource = Frame | str | Path | Image.Image


class FakeCapture:
    def __init__(self, frames: Iterable[FrameSource] | AsyncIterable[FrameSource]
                 | Callable[[], Iterable[FrameSource]], fps: float = 10) -> None:
        _validate_rates(fps, fps)
        self.frames, self.fps = frames, fps

    async def __aiter__(self) -> AsyncIterator[Frame]:
        state = _Frames(0, self.fps, 75)

        def frame_from(item: FrameSource) -> Frame:
            if isinstance(item, Frame):
                return item
            if isinstance(item, Image.Image):
                result = state.make(item, now_ms())
            else:
                with Image.open(item) as image:
                    result = state.make(image, now_ms())
            assert result is not None
            return result

        if isinstance(self.frames, AsyncIterable):
            async for item in self.frames:
                yield await asyncio.to_thread(frame_from, item)
        else:
            for item in self.frames() if callable(self.frames) else self.frames:
                start = monotonic()
                yield await asyncio.to_thread(frame_from, item)
                await asyncio.sleep(max(0, start + 1 / self.fps - monotonic()))
