"""Bounded, non-blocking-ingest storage for decoded observation frames."""

from __future__ import annotations

import asyncio
import io
import logging
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageChops, UnidentifiedImageError

from .protocol import wall_time_ms

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredFrame:
    frame_id: int
    t_capture_ms: int
    t_recv_ms: int
    change_score: float
    image: Image.Image
    jpeg_bytes: bytes
    camera: str = "image"
    media_type: str = "image/jpeg"
    # Optional logical CSS dimensions from explicit video.frame css_width/css_height
    # metadata (width/height remain physical capture dimensions). Their ratio to
    # the decoded image is the capture's retina scale.
    css_width: int | None = None
    css_height: int | None = None

    async def has_new_pixels(self, previous: StoredFrame | None) -> bool:
        """Detect new boundary work even when the grayscale signature collides."""
        if previous is None or self.change_score > 0 or self.image.size != previous.image.size:
            return True
        if self.jpeg_bytes == previous.jpeg_bytes:
            return False
        # Same small signature, different encoding. Compare RGB off-loop;
        # re-encoding identical pixels alone must not schedule a new turn.
        return await asyncio.to_thread(
            lambda: ImageChops.difference(self.image, previous.image).getbbox() is not None
        )

    @property
    def data_url(self) -> str:
        import base64

        encoded = base64.b64encode(self.jpeg_bytes).decode("ascii")
        return f"data:{self.media_type};base64,{encoded}"


class FrameDecodeError(ValueError):
    """The supplied frame is not a decodable image."""


class FrameStore:
    """Keep at most ``max_frames`` frames, dropping the oldest on insertion."""

    def __init__(self, max_frames: int = 32, *, max_pixels: int | None = None) -> None:
        if max_frames < 1:
            raise ValueError("max_frames must be at least one")
        self.max_frames = max_frames
        self.max_pixels = max_pixels
        self._frames: deque[StoredFrame] = deque()
        self._last_signature: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._frames)

    def _decode(self, data: bytes) -> tuple[Image.Image, str, np.ndarray]:
        try:
            with Image.open(io.BytesIO(data)) as source:
                if self.max_pixels is not None and source.width * source.height > self.max_pixels:
                    raise ValueError(f"frame exceeds {self.max_pixels} pixels")
                media_type = Image.MIME.get(source.format or "", "image/jpeg")
                image = source.convert("RGB")
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
            raise FrameDecodeError(f"invalid image: {exc}") from exc
        signature = np.asarray(image.resize((32, 18), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
        return image, media_type, signature

    async def add(
        self,
        frame_id: int,
        t_capture_ms: int,
        data: bytes,
        *,
        t_recv_ms: int | None = None,
        camera: str = "image",
        css_width: int | None = None,
        css_height: int | None = None,
    ) -> StoredFrame:
        """Decode off the event loop and append one frame.

        There is intentionally no inference or planner await in this method.
        """
        if not data:
            raise FrameDecodeError("empty image")
        if (css_width is None) != (css_height is None):
            raise FrameDecodeError("CSS width and height must be supplied together")
        if css_width is not None and (
            type(css_width) is not int or type(css_height) is not int
            or css_width < 1 or css_height < 1
        ):
            raise FrameDecodeError("CSS width and height must be positive integers")
        received = wall_time_ms() if t_recv_ms is None else t_recv_ms
        image, media_type, signature = await asyncio.to_thread(self._decode, data)
        previous = self._last_signature
        change_score = 0.0 if previous is None else float(np.mean(np.abs(signature - previous)))
        frame = StoredFrame(
            frame_id=frame_id,
            t_capture_ms=t_capture_ms,
            t_recv_ms=received,
            change_score=change_score,
            image=image,
            jpeg_bytes=bytes(data),
            camera=camera,
            media_type=media_type,
            css_width=css_width,
            css_height=css_height,
        )
        self._frames.append(frame)
        self._last_signature = signature
        while len(self._frames) > self.max_frames:
            dropped = self._frames.popleft()
            logger.debug("dropped old frame %s from %s store", dropped.frame_id, camera)
        return frame

    ingest = add

    def latest(self, camera: str | None = None) -> StoredFrame | None:
        """Return the most recently stored frame, optionally for one camera."""
        if camera is None:
            return self._frames[-1] if self._frames else None
        return next((frame for frame in reversed(self._frames) if frame.camera == camera), None)

    def since(self, frame_id: int, camera: str | None = None) -> list[StoredFrame]:
        """Return stored frames newer than ``frame_id``, oldest first."""
        return [
            frame
            for frame in self._frames
            if frame.frame_id > frame_id and (camera is None or frame.camera == camera)
        ]

    def newest(self, n: int, camera: str | None = None) -> list[StoredFrame]:
        """Return up to ``n`` newest frames in oldest-to-newest order."""
        if n <= 0:
            return []
        frames = [frame for frame in self._frames if camera is None or frame.camera == camera]
        return frames[-n:]
