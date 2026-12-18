"""X11 region discovery and last-mile guards for the existing input backend."""
from __future__ import annotations

import asyncio
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image
from skydive_clients.actuator import Step, UnsupportedAction, X11Actuator
from skydive_clients.capture import X11Capture
from skydive_clients.client import Event

from .region import Rect, Region, Target


def fields(output: str) -> dict[str, str]:
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


@dataclass(frozen=True)
class X11Desktop:
    display: str | None
    desktop: Rect
    monitors: tuple[Rect, ...]

    @classmethod
    def open(cls, display: str | None) -> X11Desktop:
        import mss

        display = display or os.getenv("DISPLAY")
        if not display:
            raise ValueError("no X11 display; set DISPLAY or pass --display")
        with mss.MSS(display=display) as screen:
            rects = tuple(Rect(m["left"], m["top"], m["width"], m["height"])
                          for m in screen.monitors)
        return cls(display, rects[0], rects[1:])

    def _query(self, *argv: str) -> str:
        return subprocess.check_output(argv, env=dict(os.environ, DISPLAY=self.display or ""),
                                       stderr=subprocess.DEVNULL, timeout=0.5, text=True)

    def _target_for_id(self, window: int) -> Target | None:
        geo = fields(self._query("xdotool", "getwindowgeometry", "--shell", str(window)))
        details = self._query("xwininfo", "-id", str(window))
        # xdotool's X/Y can include reparenting WM offsets; use X root client coordinates.
        def value(field: str) -> int:
            return int(re.search(rf"^\s*{field}:\s*(-?\d+)\s*$", details, re.M)[1])

        if ("IsViewable" not in details or value("Width") != int(geo["WIDTH"]) or
                value("Height") != int(geo["HEIGHT"])):
            return None
        rect = Rect(value("Absolute upper-left X"), value("Absolute upper-left Y"),
                    int(geo["WIDTH"]), int(geo["HEIGHT"]))
        return Target(rect, window) if self.desktop.encloses(rect) else None

    def _window(self, title: str) -> Target | None:
        # xdotool matches case-insensitively; confirm the actual title explicitly.
        pattern = f"^{re.escape(title)}$"
        ids = self._query("xdotool", "search", "--onlyvisible", "--name", "--", pattern).splitlines()
        ids = [wid for wid in ids if self._query("xdotool", "getwindowname", wid).removesuffix("\n") == title]
        if len(ids) != 1:
            return None  # An ambiguous title is not a safe target.
        return self._target_for_id(int(ids[0]))

    async def window(self, title: str | None) -> Target | None:
        if not title:
            return None
        try:
            return await asyncio.to_thread(self._window, title)
        except (subprocess.SubprocessError, KeyError, TypeError, ValueError):
            return None

    async def window_by_id(self, window: int) -> Target | None:
        try:
            return await asyncio.to_thread(self._target_for_id, window)
        except (subprocess.SubprocessError, KeyError, TypeError, ValueError):
            return None

    def list_windows(self):
        from .picker import WindowChoice

        # One subprocess for the whole listing: search feeds its window stack to
        # getwindowname and getwindowgeometry via %@ chaining (xdotool ≥ 2011),
        # replacing 1 + 3N round trips per window.
        try:
            out = self._query("xdotool", "search", "--onlyvisible", "--name", ".",
                              "getwindowname", "%@", "getwindowgeometry", "--shell", "%@")
        except subprocess.SubprocessError:
            return self._list_windows_per_window()
        lines = out.splitlines()
        starts = [i for i, line in enumerate(lines) if line.startswith("WINDOW=")]
        if not starts:
            return self._list_windows_per_window()
        names = [line.strip() for line in lines[:starts[0]]]
        if len(names) != len(starts):
            return self._list_windows_per_window()
        choices: list[WindowChoice] = []
        seen: set[int] = set()
        for pos, (title, start) in enumerate(zip(names, starts)):
            end = starts[pos + 1] if pos + 1 < len(starts) else len(lines)
            try:
                geo = dict(line.split("=", 1) for line in lines[start:end] if "=" in line)
                wid, x, y = int(geo["WINDOW"]), int(geo["X"]), int(geo["Y"])
                width, height = int(geo["WIDTH"]), int(geo["HEIGHT"])
            except (KeyError, ValueError):
                return self._list_windows_per_window()
            if not title or title in {"OmniDive CUA", "OmniDive Window Picker"} or wid in seen:
                continue
            seen.add(wid)
            rect = Rect(x, y, width, height)
            if self.desktop.encloses(rect):
                choices.append(WindowChoice(wid, title, rect))
        return choices

    def _list_windows_per_window(self):
        """Fallback for xdotool builds without WINDOW STACK chaining."""
        from .picker import WindowChoice

        try:
            ids = self._query("xdotool", "search", "--onlyvisible", "--name", ".").splitlines()
        except subprocess.SubprocessError:
            return []
        choices: list[WindowChoice] = []
        seen: set[int] = set()
        for raw in ids:
            try:
                wid = int(raw)
            except ValueError:
                continue
            if wid in seen:
                continue
            seen.add(wid)
            try:
                title = self._query("xdotool", "getwindowname", str(wid)).strip()
            except subprocess.SubprocessError:
                continue
            if not title or title in {"OmniDive CUA", "OmniDive Window Picker"}:
                continue
            try:
                target = self._target_for_id(wid)
            except (subprocess.SubprocessError, KeyError, TypeError, ValueError):
                target = None
            if target is not None:
                choices.append(WindowChoice(wid, title, target.rect))
        return choices

    def activate_window(self, window: int, warn) -> None:
        """Raise the picked window after the picker closes so the terminal cannot occlude it."""
        try:
            self._query("xdotool", "windowactivate", str(window))
        except subprocess.SubprocessError:
            try:
                self._query("xdotool", "windowraise", str(window))
            except subprocess.SubprocessError:
                warn(f"could not raise window {window}; click it once if input is rejected")

    def select_window_click(self):
        from .picker import WindowChoice

        out = subprocess.check_output(
            ("xdotool", "selectwindow"),
            env=dict(os.environ, DISPLAY=self.display or ""),
            stderr=subprocess.DEVNULL,
            timeout=30,
            text=True,
        ).strip()
        wid = int(out)
        target = self._target_for_id(wid)
        if target is None:
            return None
        try:
            title = self._query("xdotool", "getwindowname", str(wid)).strip() or f"Window {wid}"
        except subprocess.SubprocessError:
            title = f"Window {wid}"
        return WindowChoice(wid, title, target.rect)

    def capture(self, rect: Rect, fps: float, size: tuple[int, int]) -> X11Capture:
        return X11Capture(self.display, rect.mss(), fps, size)

    def snapshot(self, rect: Rect) -> Image.Image:
        import mss

        with mss.MSS(display=self.display) as screen:
            shot = screen.grab(rect.mss())
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


class ScopedX11Actuator(X11Actuator):
    """Absolute X coordinates, checked again before each injected native step."""

    def __init__(self, display: str | None, region: Region, before: Callable[[], None]) -> None:
        super().__init__(display)
        self.scope, self.before = region, before
        self._revision: int | None = None
        self._releasing = False

    async def execute(self, action: Event) -> None:
        self._revision = self.scope.revision
        try:
            await super().execute(action)
        finally:
            self._revision = None

    async def _apply(self, step: Step) -> None:
        if not self._releasing:
            target = await self.scope.refresh()
            if target is None or self._revision != self.scope.revision:
                raise UnsupportedAction("region changed before X11 input")
            rect = target.rect
            if step.op == "move":
                if not rect.has(*step.args):
                    raise UnsupportedAction("interpolated move outside region; use a fast move first")
            elif step.op in {"down", "up", "scroll"}:
                pointer = fields((await self._command(["getmouselocation", "--shell"], output=True)).decode())
                if not rect.has(int(pointer["X"]), int(pointer["Y"])):
                    raise UnsupportedAction("current pointer is outside the capture region")
                if target.window is not None and int(pointer["WINDOW"]) != target.window:
                    raise UnsupportedAction("pointer is not over the selected X11 window")
            elif target.window is not None and step.op in {"keydown", "keyup", "type"}:
                focus = await self._command(["getwindowfocus"], output=True)
                if int(focus) != target.window:
                    raise UnsupportedAction("selected X11 window does not have keyboard focus")
            if self._revision != self.scope.revision:
                raise UnsupportedAction("region changed during X11 input validation")
            self.before()
        await super()._apply(step)

    async def release_all(self) -> None:
        self._releasing = True
        try:
            await super().release_all()
        finally:
            self._releasing = False
