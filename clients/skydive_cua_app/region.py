"""Capture geometry and observation-bound input validation."""
from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from skydive_clients.actuator import Actuator
    from skydive_clients.capture import Frame
    from skydive_clients.client import Event


def _unsupported(message: str) -> Exception:
    # Deferred so importing this module (and thus the CLI entry) does not pull
    # the actuator stack (websockets) before the window picker is even shown.
    from skydive_clients.actuator import UnsupportedAction

    return UnsupportedAction(message)


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if min(self.width, self.height) <= 0:
            raise ValueError("rectangle must have positive dimensions")

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def has(self, x: float, y: float) -> bool:
        return self.x <= x < self.right and self.y <= y < self.bottom

    def encloses(self, other: Rect) -> bool:
        return self.has(other.x, other.y) and self.has(other.right - 1, other.bottom - 1)

    def overlaps(self, other: Rect) -> bool:
        return (self.x < other.right and other.x < self.right and
                self.y < other.bottom and other.y < self.bottom)

    def mss(self) -> dict[str, int]:
        return {"left": self.x, "top": self.y, "width": self.width, "height": self.height}

    def __str__(self) -> str:
        return f"{self.width}x{self.height}{self.x:+d}{self.y:+d}"


def parse_rect(value: str) -> Rect:
    match = re.fullmatch(r"([0-9]+)x([0-9]+)(\+-?[0-9]+|-[0-9]+)(\+-?[0-9]+|-[0-9]+)", value)
    if not match:
        raise ValueError("expected WxH+X+Y (e.g. 800x600+80+100 or 800x600-800+100)")
    w, h, x, y = (int(s.removeprefix("+")) for s in match.groups())
    return Rect(x, y, w, h)


@dataclass(frozen=True)
class Target:
    rect: Rect
    window: int | None = None
    pid: int | None = None


class Region:
    def __init__(self, resolve: Callable[[], Awaitable[Target | None]]) -> None:
        self.resolve = resolve
        self.target: Target | None = None
        self.revision = 0
        self.changed: Callable[[], None] = lambda: None
        self._lock = asyncio.Lock()
        self._observations: OrderedDict[int, tuple[int, int]] = OrderedDict()

    async def refresh(self) -> Target | None:
        async with self._lock:
            target = await self.resolve()
            if target != self.target:
                self.revision += 1
                self.target = target
                self.changed()
            return target

    def sent(self, frame: Frame, revision: int) -> None:
        self._observations[frame.frame_id] = frame.t_capture_ms, revision
        if len(self._observations) > 256:
            self._observations.popitem(last=False)

    def forget_observations(self) -> None:
        self._observations.clear()

    def check_observation(self, action: Event) -> None:
        if (self.target is None or self._observations.get(action["frame_id"]) !=
                (action["obs_t_capture_ms"], self.revision)):
            raise _unsupported("observation belongs to an unavailable or changed region")


_COORDS = {"move": ("",), "click": ("",), "confirm": ("",), "drag": ("1", "2")}
_INPUT = {*_COORDS, "scroll", "down", "up", "type", "key"}


def absolute_action(action: Event, rect: Rect) -> Event:
    """Validate the 0..1000 grid, then map to half-open OS pixel/point bounds."""
    name, args = action["name"], dict(action["args"])
    if name not in _INPUT | {"sleep", "wait", "done"}:
        raise _unsupported(f"unknown action: {name}")
    pairs = _COORDS.get(name, ())
    if name == "scroll" and (args.get("x") is not None or args.get("y") is not None):
        pairs = ("",)
    allowed_coords = {axis + suffix for axis in ("x", "y") for suffix in pairs}
    if any(k in args and args[k] is not None and k not in allowed_coords
           for k in ("x", "y", "x1", "y1", "x2", "y2")):
        raise _unsupported("unexpected pointer coordinate for this action")
    for suffix in pairs:
        xk, yk = "x" + suffix, "y" + suffix
        x, y = args.get(xk), args.get(yk)
        if not (type(x) is int and type(y) is int and 0 <= x <= 1000 and 0 <= y <= 1000):
            raise _unsupported("pointer coordinate outside region (expected integer norm1000)")
        args[xk] = rect.x + round(x * (rect.width - 1) / 1000)
        args[yk] = rect.y + round(y * (rect.height - 1) / 1000)
    return {**action, "args": args, "coord_space": "pixel"}


class GuardedActuator:
    def __init__(self, inner: Actuator, region: Region, *, dry_run: bool = False,
                 allow_type: bool = False, allow_keys: bool = False,
                 admit: Callable[[], None] = lambda: None,
                 before: Callable[[], None] = lambda: None,
                 release_log: Callable[[Event], None] = lambda _: None) -> None:
        self.inner, self.region = inner, region
        self.dry_run, self.allow_type, self.allow_keys = dry_run, allow_type, allow_keys
        self.admit, self.before, self.release_log = admit, before, release_log

    async def execute(self, action: Event) -> None:
        self.admit()
        name = action["name"]
        if name == "type" and not self.allow_type:
            raise _unsupported("type disabled; enable --allow-type")
        if name == "key" and not self.allow_keys:
            raise _unsupported("key disabled; enable --allow-keys")
        target = await self.region.refresh()
        self.before()  # Stops/pauses may arrive during the geometry lookup.
        self.region.check_observation(action)
        assert target is not None
        translated = absolute_action(action, target.rect)
        if not self.dry_run and name != "done":
            await self.inner.execute(translated)

    async def release_all(self) -> None:
        if not self.dry_run:
            try:
                await self.inner.release_all()
            except Exception as exc:
                self.release_log({"type": "input.release", "ok": False, "detail": str(exc)})
                raise
            else:
                self.release_log({"type": "input.release", "ok": True})
