"""Quartz display capture in global logical points (imports are lazy)."""
from __future__ import annotations

import asyncio
import math
import subprocess
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from PIL import Image
from skydive_clients.capture import Frame, _Frames
from skydive_clients.client import now_ms

from .region import Rect, Target


def quartz() -> Any:
    import Quartz

    return Quartz


def screen_recording_allowed() -> bool:
    return bool(quartz().CGPreflightScreenCaptureAccess())


def accessibility_allowed() -> bool:
    from ApplicationServices import AXIsProcessTrusted

    return bool(AXIsProcessTrusted())


def activate_pid(pid: int | None, warn: Callable[[str], None]) -> None:
    """Bring the target application frontmost (after the HUD opens, which would
    otherwise steal focus). NSRunningApplication first; osascript fallback for
    environments such as tmux where the NSApplication bridge cannot activate."""
    if pid is None:
        return
    activated = False
    try:
        from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication

        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is not None:
            activated = bool(app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps))
    except Exception:
        activated = False
    if not activated:
        try:
            subprocess.run(["osascript", "-e",
                            f'tell application "System Events" to set frontmost of '
                            f'(first application process whose unix id is {pid}) to true'],
                           check=True, timeout=5, capture_output=True)
        except (OSError, subprocess.SubprocessError) as exc:
            warn(f"could not activate pid {pid} ({type(exc).__name__}); "
                 f"click the target window once if keyboard input is rejected")


def require_capture_session() -> None:
    q = quartz()
    session = q.CGSessionCopyCurrentDictionary()
    # The lock marker is advisory. Even if it is absent, display discovery
    # and the actual grab can still fail and trigger the offline fallback.
    if (not session or session.get("CGSSessionScreenIsLocked") or
            not session.get(q.kCGSessionOnConsoleKey, True) or
            not session.get(q.kCGSessionLoginDoneKey, True)):
        raise RuntimeError("no unlocked macOS console session")


def check_screen_recording() -> None:
    if not screen_recording_allowed():
        raise PermissionError("grant Screen Recording (Screen & System Audio Recording) to this launcher and relaunch")


def check_accessibility() -> None:
    q = quartz()
    # Event-posting preflight is tied to the Accessibility permission.
    if not q.CGPreflightPostEventAccess():
        raise PermissionError("grant Accessibility to this launcher and relaunch")


def logical_rect(x: float, y: float, width: float, height: float) -> Rect:
    left, top = math.ceil(x), math.ceil(y)
    return Rect(left, top, math.floor(x + width) - left, math.floor(y + height) - top)


def window_rect(q: Any, info: Mapping[str, Any]) -> Rect:
    bounds = info[q.kCGWindowBounds]
    return logical_rect(bounds["X"], bounds["Y"], bounds["Width"], bounds["Height"])


def onscreen_windows(q: Any):
    return q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly |
                                       q.kCGWindowListExcludeDesktopElements, q.kCGNullWindowID) or ()


def _pil_image(q: Any, image: Any) -> Image.Image:
    info = q.CGImageGetBitmapInfo(image)
    # Most screen captures are little-endian BGRA/BGRX. Preserve the row stride.
    if (q.CGImageGetBitsPerPixel(image) == 32 and q.CGImageGetBitsPerComponent(image) == 8 and
            info & q.kCGBitmapByteOrderMask == q.kCGBitmapByteOrder32Little and
            q.CGImageGetAlphaInfo(image) in {q.kCGImageAlphaPremultipliedFirst,
                                            q.kCGImageAlphaNoneSkipFirst, q.kCGImageAlphaFirst}):
        data = q.CGDataProviderCopyData(q.CGImageGetDataProvider(image))
        return Image.frombytes("RGB", (q.CGImageGetWidth(image), q.CGImageGetHeight(image)), bytes(data),
                               "raw", "BGRX", q.CGImageGetBytesPerRow(image), 1)
    # ImageIO handles the less common channel layouts and color depths.
    from CoreFoundation import CFDataCreateMutable

    data = CFDataCreateMutable(None, 0)
    output = q.CGImageDestinationCreateWithData(data, "public.png", 1, None)
    if output is None:
        raise RuntimeError("Quartz ImageIO could not create a destination")
    q.CGImageDestinationAddImage(output, image, None)
    if not q.CGImageDestinationFinalize(output):
        raise RuntimeError("Quartz ImageIO could not encode the screen image")
    with Image.open(BytesIO(bytes(data))) as decoded:
        return decoded.convert("RGB")


@dataclass(frozen=True)
class MacOSDesktop:
    desktop: Rect
    displays: tuple[tuple[int, Rect], ...]
    display = None  # Tk uses its native Aqua session.

    @property
    def monitors(self) -> tuple[Rect, ...]:
        return tuple(rect for _, rect in self.displays)

    @classmethod
    def open(cls, *, require_input: bool = False, check_permissions: bool = True) -> MacOSDesktop:
        q = quartz()
        if check_permissions:
            check_screen_recording()
            if require_input:
                check_accessibility()
        err, ids, _ = q.CGGetActiveDisplayList(64, None, None)
        if err or not ids:
            raise RuntimeError(f"no active Quartz display (CGError {err})")
        displays = []
        for display in sorted(ids, key=lambda d: d != q.CGMainDisplayID()):
            box = q.CGDisplayBounds(display)
            displays.append((display, logical_rect(*box.origin, *box.size)))
        left, top = min(r.x for _, r in displays), min(r.y for _, r in displays)
        right, bottom = max(r.right for _, r in displays), max(r.bottom for _, r in displays)
        return cls(Rect(left, top, right - left, bottom - top), tuple(displays))

    async def window(self, title: str | None) -> Target | None:
        if not title:
            return None

        def resolve() -> Target | None:
            q = quartz()
            matches = [info for info in onscreen_windows(q) if info.get(q.kCGWindowLayer) == 0 and
                       info.get(q.kCGWindowName) == title]
            if len(matches) != 1:
                return None
            info, = matches
            try:
                rect = window_rect(q, info)
            except ValueError:
                return None
            if self.desktop.encloses(rect):
                return Target(rect, int(info[q.kCGWindowNumber]), int(info[q.kCGWindowOwnerPID]))
            return None

        return await asyncio.to_thread(resolve)

    async def window_by_id(self, window: int) -> Target | None:
        def resolve() -> Target | None:
            q = quartz()
            for info in onscreen_windows(q):
                if info.get(q.kCGWindowLayer) == 0 and int(info.get(q.kCGWindowNumber, -1)) == window:
                    try:
                        rect = window_rect(q, info)
                    except ValueError:
                        return None
                    if self.desktop.encloses(rect):
                        return Target(rect, window, int(info[q.kCGWindowOwnerPID]))
                    return None
            return None

        return await asyncio.to_thread(resolve)

    def list_windows(self):
        from .picker import WindowChoice

        q = quartz()
        choices: list[WindowChoice] = []
        for info in onscreen_windows(q):
            if info.get(q.kCGWindowLayer) != 0:
                continue
            owner = str(info.get(q.kCGWindowOwnerName) or "").strip()
            title = str(info.get(q.kCGWindowName) or "").strip()
            if not (title or owner) or title in {"OmniDive CUA", "OmniDive Window Picker"}:
                continue
            try:
                rect = window_rect(q, info)
                wid = int(info[q.kCGWindowNumber])
                pid = int(info[q.kCGWindowOwnerPID])
            except (KeyError, TypeError, ValueError):
                continue
            if self.desktop.encloses(rect):
                choices.append(WindowChoice(wid, title or owner, rect, owner=owner, pid=pid))
        return choices

    def capture(self, rect: Rect, fps: float, size: tuple[int, int]) -> MacOSCapture:
        return MacOSCapture(rect, self.displays, fps, size)

    def snapshot(self, rect: Rect) -> Image.Image:
        require_capture_session()
        return MacOSCapture(rect, self.displays, 1, (rect.width, rect.height)).snapshot()


class MacOSCapture:
    def __init__(self, rect: Rect, displays: tuple[tuple[int, Rect], ...], fps: float,
                 size: tuple[int, int]) -> None:
        self.rect, self.displays, self.fps, self.size = rect, displays, fps, size
        self._method = 0

    def snapshot(self) -> Image.Image:
        q, r = quartz(), self.rect
        if self._method == 0:
            try:
                if capture := getattr(q, "CGWindowListCreateImage", None):
                    image = capture(((r.x, r.y), (r.width, r.height)), q.kCGWindowListOptionOnScreenOnly,
                                    q.kCGNullWindowID, q.kCGWindowImageDefault | getattr(q, "kCGWindowImageBestResolution", 0))
                    if image is not None:
                        return _pil_image(q, image)
            except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
                pass  # Legacy API is absent or disabled on some macOS/PyObjC combinations.
            self._method = 1
        if self._method == 1:
            try:
                if capture := getattr(q, "CGDisplayCreateImageForRect", None):
                    for display, area in self.displays:
                        if area.encloses(r):
                            image = capture(display, ((r.x - area.x, r.y - area.y), (r.width, r.height)))
                            if image is not None:
                                return _pil_image(q, image)
                            break
            except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
                pass
            self._method = 2
        with TemporaryDirectory(prefix="omnidive-cua-") as directory:
            path = Path(directory) / "frame.png"
            try:
                subprocess.run(["/usr/sbin/screencapture", "-x", "-R", f"{r.x},{r.y},{r.width},{r.height}",
                                str(path)], check=True, timeout=2, capture_output=True)
                with Image.open(path) as image:
                    return image.convert("RGB")
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"macOS screencapture -R failed for {r}; check Screen Recording permission") from exc

    async def __aiter__(self) -> AsyncIterator[Frame]:
        frames = _Frames(threshold=0.002, heartbeat_fps=1, quality=75)

        def grab() -> Frame | None:
            stamp = now_ms()
            image = self.snapshot().resize(self.size, Image.Resampling.LANCZOS)
            return frames.make(image, stamp)

        loop = asyncio.get_running_loop()
        while True:
            due = loop.time() + 1 / self.fps
            frame = await asyncio.to_thread(grab)
            if frame is not None:
                yield frame
            await asyncio.sleep(max(0, due - loop.time()))
