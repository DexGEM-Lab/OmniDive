"""Cancellable Quartz input posting with held-state and region validation."""
from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable, Mapping
from typing import Any

from skydive_clients.actuator import ALIASES, MODIFIERS, Step, UnsupportedAction, _Actuator
from skydive_clients.client import Event

from .capture_macos import onscreen_windows, quartz, window_rect
from .region import Rect, Region, Target

# Apple's ANSI physical key codes. Unicode text bypasses the selected layout.
VKEY = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "enter": 36, "l": 37,
    "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46,
    ".": 47, "tab": 48, "space": 49, "`": 50, "backspace": 51, "escape": 53, "meta": 55,
    "shift": 56, "capslock": 57, "alt": 58, "ctrl": 59, "f17": 64, "f18": 79, "f19": 80,
    "f20": 90, "f5": 96, "f6": 97, "f7": 98, "f3": 99, "f8": 100, "f9": 101, "f11": 103,
    "f13": 105, "f16": 106, "f14": 107, "f10": 109, "f12": 111, "f15": 113, "insert": 114,
    "home": 115, "pageup": 116, "delete": 117, "f4": 118, "end": 119, "f2": 120,
    "pagedown": 121, "f1": 122, "left": 123, "right": 124, "down": 125, "up": 126,
}
_MAC_ALIASES = {**ALIASES, "command": "meta", "option": "alt"}
_FLAGS = {"ctrl": "kCGEventFlagMaskControl", "alt": "kCGEventFlagMaskAlternate",
          "meta": "kCGEventFlagMaskCommand", "shift": "kCGEventFlagMaskShift"}
_MOUSE = {"left": ("Left", "Left"), "right": ("Right", "Right"), "middle": ("Center", "Other")}
_SYSTEM_OVERLAY_OWNERS = frozenset({
    "Dock", "Notification Center", "Window Server", "Control Center", "SystemUIServer", "Cursor",
})
_SYSTEM_OVERLAY_LAYERS = frozenset({20, 21, 25})
_CURSOR_WINDOW_LEVEL = 2147483630  # kCGCursorWindowLevel for Window Server "Cursor" overlay.
_SCREENCAPTURE_BUNDLE_IDS = frozenset({"com.apple.screencaptureui", "com.apple.screencapture"})
_SCREENCAPTURE_PATHS = frozenset({
    "/usr/sbin/screencapture",
    "/System/Library/CoreServices/screencaptureui.app/Contents/MacOS/screencaptureui",
})
_WINDOW_SERVER_PATHS = frozenset({
    "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer",
    "/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/Resources/WindowServer",
    "/System/Library/Frameworks/CoreGraphics.framework/Resources/WindowServer",
    "/System/Library/Frameworks/CoreGraphics.framework/Versions/A/Resources/WindowServer",
})


def chord_keys(chord: str) -> tuple[str, ...]:
    names = tuple(_MAC_ALIASES.get(key, key) for key in (k.strip().lower() for k in chord.split("+")))
    if (any(key not in MODIFIERS for key in names[:-1]) or len(set(names)) != len(names)
            or any(key not in VKEY for key in names)):
        raise UnsupportedAction("expected a supported macOS [modifier+]key chord")
    return names


def chord_codes(chord: str) -> tuple[int, ...]:
    return tuple(VKEY[key] for key in chord_keys(chord))


def mouse_event(q: Any, source: Any, op: str, point: tuple[float, float],
                button: str = "left", count: int = 1) -> Any:
    physical, kind = _MOUSE[button]
    event_type = (q.kCGEventMouseMoved if op == "move" else
                  getattr(q, f"kCGEvent{kind}Mouse{op.title()}" + ("ged" if op == "drag" else "")))
    event = q.CGEventCreateMouseEvent(source, event_type, point, getattr(q, f"kCGMouseButton{physical}"))
    if event is not None and op in {"down", "up"}:
        q.CGEventSetIntegerValueField(event, q.kCGMouseEventClickState, count)
    return event


def probe_event_construction(q: Any = None) -> None:
    q = quartz() if q is None else q
    events = [mouse_event(q, None, "move", (0, 0)), mouse_event(q, None, "down", (0, 0)),
              mouse_event(q, None, "up", (0, 0)),
              q.CGEventCreateKeyboardEvent(None, VKEY["a"], True),
              q.CGEventCreateKeyboardEvent(None, VKEY["a"], False),
              q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitPixel, 1, 1)]
    if any(event is None for event in events):
        raise RuntimeError("Quartz failed to construct an input event")
    q.CGEventKeyboardSetUnicodeString(events[3], 1, "a")
    # Intentionally never call CGEventPost, including if Accessibility is granted.


def _window_field(q: Any, window: Mapping[str, Any], attr: str) -> Any:
    key = getattr(q, attr, attr)
    if key in window:
        return window[key]
    return window.get(attr)


def _bundle_id_for_pid(pid: Any) -> str | None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        from AppKit import NSRunningApplication

        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is None:
            return None
        bid = app.bundleIdentifier()
        return str(bid).lower() if bid else None
    except Exception:
        return None


def _process_path_for_pid(pid: Any) -> str | None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if sys.platform == "darwin":
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            lib.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
            lib.proc_pidpath.restype = ctypes.c_int
            buf = ctypes.create_string_buffer(4096)
            if lib.proc_pidpath(pid, buf, len(buf)) > 0:
                return buf.value.decode("utf-8", errors="surrogateescape")
        except Exception:
            pass
    try:
        from AppKit import NSRunningApplication

        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is not None:
            url = getattr(app, "executableURL", lambda: None)()
            path = getattr(url, "path", lambda: None)() if url is not None else None
            if path:
                return str(path)
    except Exception:
        pass
    return None


def _is_window_server_pid(pid: Any) -> bool:
    path = _process_path_for_pid(pid)
    return path in _WINDOW_SERVER_PATHS


def _is_screencapture_overlay(q: Any, window: Mapping[str, Any]) -> bool:
    pid = _window_field(q, window, "kCGWindowOwnerPID")
    if _bundle_id_for_pid(pid) in _SCREENCAPTURE_BUNDLE_IDS:
        return True
    return _process_path_for_pid(pid) in _SCREENCAPTURE_PATHS


def _is_pointer_overlay(q: Any, window: Mapping[str, Any]) -> bool:
    if _is_screencapture_overlay(q, window):
        return True
    owner = _window_field(q, window, "kCGWindowOwnerName")
    name = _window_field(q, window, "kCGWindowName")
    layer = _window_field(q, window, "kCGWindowLayer")
    pid = _window_field(q, window, "kCGWindowOwnerPID")
    if (owner == "Window Server" and name == "Cursor" and
            layer == _CURSOR_WINDOW_LEVEL and _is_window_server_pid(pid)):
        return True
    return owner in _SYSTEM_OVERLAY_OWNERS and layer in _SYSTEM_OVERLAY_LAYERS


def _pointer_target(q: Any, point: tuple[float, float], target: Target) -> bool:
    # Quartz lists windows front-to-back. Ignore known compositor overlays,
    # not other raised windows such as the Screen Recording authorization modal.
    for window in onscreen_windows(q):
        if not window.get(q.kCGWindowIsOnscreen, True) or window.get(q.kCGWindowAlpha, 1) <= 0.01:
            continue
        if _is_pointer_overlay(q, window):
            continue
        try:
            if window_rect(q, window).has(*point):
                return window.get(q.kCGWindowNumber) == target.window
        except ValueError:
            continue
    return False


def _frontmost_pid(q: Any) -> int | None:
    """PID of the frontmost application. NSWorkspace returns None inside tmux
    (Ghostty + tmux), so fall back to Quartz: windows are listed front-to-back,
    and the first non-overlay layer-0 window names the frontmost app."""
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is not None:
            bid = getattr(app, "bundleIdentifier", lambda: None)()
            if str(bid or "").lower() not in _SCREENCAPTURE_BUNDLE_IDS:
                return int(app.processIdentifier())
    except (ImportError, AttributeError):
        pass  # No AppKit bridge, or NSWorkspace cannot answer in this session.
    mine = os.getpid()
    for window in onscreen_windows(q):
        if window.get(q.kCGWindowLayer) != 0 or not window.get(q.kCGWindowIsOnscreen, True):
            continue
        if window.get(q.kCGWindowOwnerName) in _SYSTEM_OVERLAY_OWNERS or _is_screencapture_overlay(q, window):
            continue
        pid = window.get(q.kCGWindowOwnerPID)
        if pid is not None and int(pid) != mine:
            return int(pid)
    return None


def _key_target(q: Any, target: Target) -> bool:
    """True when the target window can receive keys. Same-PID layer-0 child
    windows (Chrome's omnibox dropdown and similar transient popups) share the
    app's input focus; a different-PID window in front of the target is real
    focus loss or an overlay and must still be rejected."""
    if target.pid is None or _frontmost_pid(q) != target.pid:
        return False
    for window in onscreen_windows(q):
        if not window.get(q.kCGWindowIsOnscreen, True) or window.get(q.kCGWindowAlpha, 1) <= 0.01:
            continue
        if window.get(q.kCGWindowOwnerName) in _SYSTEM_OVERLAY_OWNERS or _is_screencapture_overlay(q, window):
            continue
        pid = window.get(q.kCGWindowOwnerPID)
        if pid is not None and int(pid) == os.getpid():
            continue  # Our own HUD/picker dialog.
        if pid is not None and int(pid) == target.pid:
            if window.get(q.kCGWindowNumber) == target.window:
                return True  # Reached the target window past its own popups.
            continue
        return False  # A foreign window sits above the target.
    return False


class MacOSActuator(_Actuator):
    def __init__(self, *, scope: Region | None = None, monitors: tuple[Rect, ...] = (),
                 before: Callable[[], None] = lambda: None, q: Any = None) -> None:
        super().__init__()
        self.scope, self.monitors, self.before = scope, monitors, before
        self.q = q if q is not None else quartz()
        self.source = self.q.CGEventSourceCreate(self.q.kCGEventSourceStateCombinedSessionState)
        self._revision: int | None = None
        self._releasing = False
        self._positioned = False

    def _position(self) -> tuple[float, float]:
        event = self.q.CGEventCreate(None)
        if event is None:
            raise RuntimeError("Quartz could not sample the cursor")
        return tuple(self.q.CGEventGetLocation(event))

    async def execute(self, action: Event) -> None:
        if action["name"] == "key":
            action = {**action, "args": {**action["args"],
                                        "chord": "+".join(chord_keys(action["args"]["chord"]))}}
        if action["name"] == "move" and action["args"].get("speed", "fast").lower() != "fast":
            self.state.position = self._position()
        self._positioned = False
        if self.scope:
            self._revision = self.scope.revision
        try:
            await super().execute(action)
        finally:
            self._revision = None

    def _post(self, event: Any, keys=None) -> None:
        if event is None:
            raise RuntimeError("Quartz failed to construct an input event")
        q = self.q
        flags = 0
        for key in self.state.keys if keys is None else keys:
            if key in _FLAGS:
                flags |= getattr(q, _FLAGS[key])
        q.CGEventSetFlags(event, flags)
        q.CGEventPost(q.kCGHIDEventTap, event)

    async def _apply(self, step: Step) -> None:
        op, args = step.op, step.args
        q = self.q
        target = None
        if self.scope is not None and not self._releasing:
            target = await self.scope.refresh()
            if target is None or self._revision != self.scope.revision:
                raise UnsupportedAction("region changed before Quartz input")
        if op in {"move", "down", "up", "scroll"}:
            if op == "move":
                point = args
            elif self._releasing or self._positioned:
                # Quartz posts asynchronously; use the explicit move from this
                # action rather than depending on a just-posted move arriving first.
                point = self.state.position
            else:
                point = self._position()
            held = self.state.buttons
            if target is not None:
                if not target.rect.has(*point) or (self.monitors and not any(m.has(*point) for m in self.monitors)):
                    raise UnsupportedAction("pointer is outside the capture region or display")
                if (target.window is not None and (op != "move" or held) and
                        not _pointer_target(q, point, target)):
                    raise UnsupportedAction("pointer is not over the selected macOS window")
            if op == "scroll":
                dy, dx = args
                event = q.CGEventCreateScrollWheelEvent(self.source, q.kCGScrollEventUnitPixel, 2, -dy, -dx)
                if event is not None:
                    q.CGEventSetLocation(event, point)
            elif op == "move":
                button = "left" if not held or "left" in held else sorted(held)[0]
                event = mouse_event(q, self.source, "drag" if held else "move", point, button)
            else:
                event = mouse_event(q, self.source, op, point, *args)
                self.state.position = point
            if not self._releasing:
                self.before()
            if op == "down":
                self.state.update(step)
            self._post(event)
            self.state.update(step)
            if op == "move":
                self._positioned = True
        elif op in {"keydown", "keyup", "type"}:
            if target is not None and target.window is not None and not _key_target(q, target):
                raise UnsupportedAction("selected macOS window does not have keyboard focus")
            if not self._releasing:
                self.before()
            if op == "type":
                text, = args
                event_pair = [q.CGEventCreateKeyboardEvent(self.source, 0, state) for state in (True, False)]
                if any(e is None for e in event_pair):
                    raise RuntimeError("Quartz failed to construct Unicode input")
                length = len(text.encode("utf-16-le")) // 2
                for event in event_pair:
                    q.CGEventKeyboardSetUnicodeString(event, length, text)
                self._post(event_pair[0], keys=())
                self._post(event_pair[1], keys=())
            else:
                key, = args
                event = q.CGEventCreateKeyboardEvent(self.source, VKEY[key], op == "keydown")
                if op == "keydown":
                    self.state.update(step)
                self._post(event, keys=(k for k in self.state.keys if op == "keydown" or k != key))
                self.state.update(step)

    async def release_all(self) -> None:
        self._releasing = True
        try:
            await super().release_all()
        finally:
            self._releasing = False
