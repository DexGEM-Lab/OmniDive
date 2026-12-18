"""Native-resolution second-look crops for position-critical click grounding."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw

from .framestore import StoredFrame
from .parsers.actions import Action

PRIMARY_CSS_SIZE = (320, 180)
FALLBACK_CSS_SIZE = (480, 270)
FOVEA_RADIUS_PX = 64
FOVEA_PROMPT = """Foveated second look for the original task: {task}
The only image is a native-resolution crop around the coarse click. The red crosshair at the center marks that coarse click; its four ticks deliberately leave the center pixel visible. Select only the element under or nearest the crosshair that satisfies the original task; never reselect a different element elsewhere in the crop. If no matching element is within {radius} CSS px of the crosshair, return `done` alone. Otherwise return `click X,Y` at that element's exact center; `{confirm}` is also accepted when the crosshair is already exact. {coordinates}"""
FOVEA_COORDINATES = {
    "pixel": "X,Y are pixels in this crop, with 0,0 at its top-left.",
    "norm1000": "X,Y are integers on a 0-1000 grid in this crop, with 0,0 at its top-left and 1000,1000 at its bottom-right.",
}


def image_point(action: Action, size: tuple[int, int], coord_space: str) -> tuple[float, float]:
    """Convert one click/confirm action to coordinates in the supplied image."""
    if action.name not in ("click", "confirm"):
        raise ValueError("fovea requires a click or confirm action")
    if action.args.get("x") is None or action.args.get("y") is None:
        raise ValueError("fovea action requires X,Y")
    x, y = float(action.args["x"]), float(action.args["y"])
    if coord_space == "norm1000":
        return x * size[0] / 1000, y * size[1] / 1000
    if coord_space == "pixel":
        return x, y
    raise ValueError(f"unsupported coordinate space {coord_space!r}")


@dataclass(frozen=True)
class FoveaCrop:
    """A padded native crop plus its exact transform back to the source frame."""

    frame: StoredFrame
    source_left: int
    source_top: int
    native_size: tuple[int, int]
    source_size: tuple[int, int]

    @property
    def send_size(self) -> tuple[int, int]:
        return self.frame.image.size

    def to_source_action(self, refined: Action, coarse: Action, coord_space: str,
                         radius_px: float = FOVEA_RADIUS_PX) -> Action | None:
        """Map a crop-local click back to the original model coordinate space.

        ``source_left/source_top`` are the crop-window offset in native source
        pixels. Retina scaling is already represented by ``native_size`` versus
        the configured CSS crop size; it must not be applied a second time here.
        """
        try:
            x, y = image_point(refined, self.send_size, coord_space)
        except (TypeError, ValueError, OverflowError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if x < 0 or y < 0 or x > self.send_size[0] or y > self.send_size[1]:
            return None
        native_x = self.source_left + x * self.native_size[0] / self.send_size[0]
        native_y = self.source_top + y * self.native_size[1] / self.send_size[1]
        # Padding beyond a screen edge is not a valid physical click target.
        if not (0 <= native_x < self.source_size[0] and 0 <= native_y < self.source_size[1]):
            return None
        coarse_x, coarse_y = image_point(coarse, self.source_size, coord_space)
        coarse_x = min(max(coarse_x, 0), self.source_size[0] - 1)
        coarse_y = min(max(coarse_y, 0), self.source_size[1] - 1)
        scale_x = self.native_size[0] / (self.frame.css_width or self.native_size[0])
        scale_y = self.native_size[1] / (self.frame.css_height or self.native_size[1])
        distance_css = math.hypot((native_x - coarse_x) / scale_x,
                                  (native_y - coarse_y) / scale_y)
        if distance_css > radius_px:
            return None
        if coord_space == "norm1000":
            out_x = round(native_x * 1000 / self.source_size[0])
            out_y = round(native_y * 1000 / self.source_size[1])
        else:
            out_x, out_y = round(native_x), round(native_y)
        args: dict[str, Any] = {**coarse.args, "x": out_x, "y": out_y}
        raw = f"click {out_x},{out_y}"
        if args.get("button", "left") != "left":
            raw += f" {args['button']}"
        if args.get("count", 1) != 1:
            raw += f" {args['count']}"
        return Action(name="click", args=args, raw=raw)


def _retina_scales(frame: StoredFrame, override: float | None) -> tuple[float, float]:
    if override is not None:
        return override, override
    if frame.css_width is not None and frame.css_height is not None:
        return frame.image.width / frame.css_width, frame.image.height / frame.css_height
    return 1.0, 1.0


def make_fovea_crop(
    frame: StoredFrame,
    coarse: Action,
    *,
    coord_space: str,
    css_width: int = PRIMARY_CSS_SIZE[0],
    css_height: int = PRIMARY_CSS_SIZE[1],
    retina_scale: float | None = None,
    max_pixels: int = 230400,
) -> FoveaCrop:
    """Crop around a coarse click, padding edges so the crosshair stays centered.

    CSS dimensions are multiplied by the capture's retina scale before cropping.
    The crop is magnified or reduced to fit the budget; no full-frame downsampled pixels are
    reused. The returned JPEG is a new observation and is never inserted into
    the session's frame store, so it cannot trigger another planning turn.
    """
    source = frame.image
    source_size = source.size
    coarse_x, coarse_y = image_point(coarse, source_size, coord_space)
    coarse_x = min(max(coarse_x, 0), source.width - 1)
    coarse_y = min(max(coarse_y, 0), source.height - 1)
    scale_x, scale_y = _retina_scales(frame, retina_scale)
    native_width = max(1, round(css_width * scale_x))
    native_height = max(1, round(css_height * scale_y))
    left = round(coarse_x - native_width / 2)
    top = round(coarse_y - native_height / 2)
    native = Image.new("RGB", (native_width, native_height), "white")
    source_left, source_top = max(0, left), max(0, top)
    source_right = min(source.width, left + native_width)
    source_bottom = min(source.height, top + native_height)
    if source_left < source_right and source_top < source_bottom:
        native.paste(
            source.crop((source_left, source_top, source_right, source_bottom)),
            (source_left - left, source_top - top),
        )
    native_size = native.size
    ratio = math.sqrt(max_pixels / (native_width * native_height))
    send_width = max(1, min(max_pixels, int(native_width * ratio)))
    send_height = max(1, min(max_pixels // send_width, int(native_height * ratio)))
    if (send_width, send_height) != native_size:
        native = native.resize((send_width, send_height), Image.Resampling.LANCZOS)
    cross_x = (coarse_x - left) * send_width / native_width
    cross_y = (coarse_y - top) * send_height / native_height
    draw = ImageDraw.Draw(native)
    # Four ticks mark the point without painting over a small central icon.
    for start, end in (
        ((cross_x - 10, cross_y), (cross_x - 3, cross_y)),
        ((cross_x + 3, cross_y), (cross_x + 10, cross_y)),
        ((cross_x, cross_y - 10), (cross_x, cross_y - 3)),
        ((cross_x, cross_y + 3), (cross_x, cross_y + 10)),
    ):
        draw.line((*start, *end), fill=(220, 30, 30), width=1)
    out = io.BytesIO()
    native.save(out, format="JPEG", quality=95)
    cropped = StoredFrame(
        frame_id=frame.frame_id,
        t_capture_ms=frame.t_capture_ms,
        t_recv_ms=frame.t_recv_ms,
        change_score=0.0,
        image=native,
        jpeg_bytes=out.getvalue(),
        camera=frame.camera,
        media_type="image/jpeg",
        css_width=css_width,
        css_height=css_height,
    )
    return FoveaCrop(cropped, left, top, native_size, source_size)
