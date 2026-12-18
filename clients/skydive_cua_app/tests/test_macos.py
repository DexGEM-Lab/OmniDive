from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from PIL import Image
from skydive_clients.actuator import UnsupportedAction

from skydive_cua_app import capture_macos
from skydive_cua_app import actuator_macos
from skydive_cua_app.actuator_macos import MacOSActuator, _frontmost_pid, _key_target, chord_codes, mouse_event, probe_event_construction
from skydive_cua_app.region import Rect, Region, Target


def quartz_mock():
    q = MagicMock()
    names = ("LeftMouseDown LeftMouseUp LeftMouseDragged OtherMouseDragged MouseMoved FlagMaskShift "
             "FlagMaskCommand FlagMaskAlternate FlagMaskControl SourceStateCombinedSessionState").split()
    for i, name in enumerate(names):
        setattr(q, "kCGEvent" + name, 1 << i)
    q.kCGMouseButtonLeft, q.kCGMouseButtonRight, q.kCGMouseButtonCenter = 0, 1, 2
    q.kCGScrollEventUnitPixel = 0
    q.kCGHIDEventTap = 0
    q.kCGMouseEventClickState = 1
    q.CGEventGetLocation.return_value = (12, 34)
    return q


def test_chord_map_and_mouse_construction():
    assert chord_codes("Command+Shift+A") == (55, 56, 0)
    assert chord_codes("control+option+Left") == (59, 58, 123)
    assert chord_codes("Return") == (36,)
    for value in ("", "a+b", "ctrl+Control+1", "cmd+nope"):
        with pytest.raises(UnsupportedAction):
            chord_codes(value)
    q = quartz_mock()
    mouse_event(q, None, "down", (10, 12), "left", 2)
    q.CGEventCreateMouseEvent.assert_called_once_with(None, q.kCGEventLeftMouseDown, (10, 12), 0)
    q.CGEventSetIntegerValueField.assert_called_once_with(q.CGEventCreateMouseEvent.return_value,
                                                        q.kCGMouseEventClickState, 2)
    mouse_event(q, None, "drag", (5, 7), "middle")
    q.CGEventCreateMouseEvent.assert_called_with(None, q.kCGEventOtherMouseDragged, (5, 7), 2)


@pytest.mark.asyncio
async def test_quartz_drag_scroll_key_unicode_and_release():
    q = quartz_mock()
    actuator = MacOSActuator(q=q)
    await actuator.execute({"name": "drag", "args": {"x1": 12, "y1": 34, "x2": 22, "y2": 34, "ms": 40}})
    source = q.CGEventSourceCreate.return_value
    assert q.CGEventCreateMouseEvent.call_args_list == [
        call(source, q.kCGEventMouseMoved, (12, 34), 0),
        call(source, q.kCGEventLeftMouseDown, (12, 34), 0),
        call(source, q.kCGEventLeftMouseDragged, (17, 34), 0),
        call(source, q.kCGEventLeftMouseDragged, (22, 34), 0),
        call(source, q.kCGEventLeftMouseUp, (22, 34), 0),
    ]
    assert not actuator.state.buttons
    await actuator.execute({"name": "scroll", "args": {"dy": 120, "dx": -5}})
    q.CGEventCreateScrollWheelEvent.assert_called_once_with(source, q.kCGScrollEventUnitPixel, 2, -120, 5)
    await actuator.execute({"name": "type", "args": {"text": "a🚀"}})
    assert [c.args[1:] for c in q.CGEventKeyboardSetUnicodeString.call_args_list] == [(3, "a🚀"), (3, "a🚀")]
    await actuator.execute({"name": "down", "args": {}})
    assert actuator.state.buttons == {"left"}
    chord = asyncio.create_task(actuator.execute({"name": "key", "args": {"chord": "cmd+s", "hold_ms": 1000}}))
    await asyncio.sleep(0)
    assert list(actuator.state.keys) == ["meta", "s"]
    chord.cancel()
    with pytest.raises(asyncio.CancelledError):
        await chord
    await actuator.release_all()
    assert not actuator.state.buttons and not actuator.state.keys
    assert q.CGEventCreateKeyboardEvent.call_args_list[-4:] == [
        call(source, 55, True), call(source, 1, True), call(source, 1, False), call(source, 55, False),
    ]
    assert [c.args[1] for c in q.CGEventSetFlags.call_args_list][-4:] == [q.kCGEventFlagMaskCommand] * 3 + [0]


@pytest.mark.asyncio
async def test_quartz_implicit_action_uses_actual_pointer():
    q = quartz_mock()

    async def resolve():
        return Target(Rect(60, 60, 30, 30))

    region = Region(resolve)
    await region.refresh()
    actuator = MacOSActuator(scope=region, q=q)
    with pytest.raises(UnsupportedAction, match="outside"):
        await actuator.execute({"name": "down", "args": {}})
    q.CGEventPost.assert_not_called()


def _quartz_window(number, *, layer=0, alpha=1.0, owner="Other App", onscreen=None,
                   bounds=(0, 0, 1920, 1080), name=None, pid=None):
    x, y, width, height = bounds
    window = {"kCGWindowNumber": number, "kCGWindowLayer": layer, "kCGWindowAlpha": alpha,
              "kCGWindowOwnerName": owner,
              "kCGWindowBounds": {"X": x, "Y": y, "Width": width, "Height": height}}
    if onscreen is not None:
        window["kCGWindowIsOnscreen"] = onscreen
    if name is not None:
        window["kCGWindowName"] = name
    if pid is not None:
        window["kCGWindowOwnerPID"] = pid
    return window


@pytest.mark.asyncio
@pytest.mark.parametrize("above,below,expected", [
    pytest.param([_quartz_window(1, owner="Dock", layer=20, alpha=0.99),
                  _quartz_window(2, owner="Notification Center", layer=21, alpha=0.0)],
                 [], True, id="jack-fullscreen-overlays"),
    pytest.param([_quartz_window(1, owner="UserNotificationCenter", layer=8, onscreen=True)],
                 [], False, id="screen-recording-modal"),
    pytest.param([_quartz_window(1, layer=20)], [], False, id="foreign-owner-at-overlay-layer"),
    pytest.param([_quartz_window(1, owner="Cursor", layer=25)], [], True, id="cursor-overlay"),
    pytest.param([_quartz_window(1, alpha=0.01)], [], True, id="effectively-transparent"),
    pytest.param([_quartz_window(1, onscreen=False)], [], True, id="explicitly-offscreen"),
    pytest.param([_quartz_window(1, owner="Control Center", layer=8)],
                 [], False, id="overlay-owner-at-modal-layer"),
    pytest.param([_quartz_window(1, onscreen=True)], [], False, id="opaque-normal-window"),
    pytest.param([_quartz_window(1, alpha=0.3)], [], False, id="translucent-normal-window"),
    pytest.param([_quartz_window(1, owner="Window Server", name="Cursor", layer=2147483630,
                                 onscreen=True, pid=150, bounds=(86, 80, 28, 40))],
                 [], True, id="cursor-overlay-window-server-verified"),
    pytest.param([_quartz_window(1, owner="Window Server", name="Cursor", layer=2147483630,
                                 onscreen=True, pid=666, bounds=(86, 80, 28, 40))],
                 [], False, id="cursor-overlay-spoofed-pid-rejected"),
    pytest.param([_quartz_window(1, owner="Window Server", name="SystemDialog", layer=2147483630,
                                 onscreen=True, pid=150)],
                 [], False, id="window-server-non-cursor-at-cursor-layer-rejected"),
    pytest.param([_quartz_window(1, owner="Window Server", name="Cursor", layer=2147483600,
                                 onscreen=True, pid=150)],
                 [], False, id="window-server-cursor-wrong-high-layer-rejected"),
    pytest.param([_quartz_window(1, owner="SystemDialog", layer=2147483630, onscreen=True, pid=666)],
                 [], False, id="foreign-system-dialog-at-high-layer-rejected"),
    pytest.param([_quartz_window(1, owner="Notes", layer=0, onscreen=True, pid=500)],
                 [], False, id="notes-layer-0-on-top-rejected"),
    pytest.param([_quartz_window(1, owner="Other App", name="screencapture", layer=0,
                                 onscreen=True, pid=666)],
                 [], False, id="spoofed-screencapture-title-rejected"),
    pytest.param([_quartz_window(1, owner="screencapture", name="screencapture", layer=0,
                                 onscreen=True, pid=666)],
                 [], False, id="spoofed-screencapture-owner-without-pid-identity-rejected"),
    pytest.param([_quartz_window(1, owner="screencapture", layer=0, onscreen=True, pid=778)],
                 [], True, id="verified-screencapture-binary-ignored"),
    pytest.param([_quartz_window(1, bounds=(300, 0, 100, 100))], [], True, id="nonoverlapping-window-above"),
    pytest.param([], [_quartz_window(1)], True, id="overlapping-window-behind"),
])
async def test_quartz_click_respects_normal_window_occlusion(monkeypatch, above, below, expected):
    proc_paths = {
        150: "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer",
        778: "/usr/sbin/screencapture",
        500: "/System/Applications/Notes.app/Contents/MacOS/Notes",
        666: "/Applications/Untrusted.app/Contents/MacOS/Untrusted",
    }
    monkeypatch.setattr(actuator_macos, "_process_path_for_pid", lambda pid: proc_paths.get(pid))
    q = quartz_mock()
    for key in ("Bounds", "Number", "Layer", "Alpha", "IsOnscreen", "OwnerName", "Name", "OwnerPID"):
        key = "kCGWindow" + key
        setattr(q, key, key)
    bounds = (50, 50, 200, 100)
    window_id = 42
    q.CGWindowListCopyWindowInfo.return_value = [
        *above, _quartz_window(window_id, owner="Target App", onscreen=True, bounds=bounds), *below,
    ]

    async def resolve():
        return Target(Rect(*bounds), window=window_id)

    region = Region(resolve)
    await region.refresh()
    actuator = MacOSActuator(scope=region, q=q)
    click = {"name": "click", "args": {"x": 100, "y": 100}}
    if expected:
        await actuator.execute(click)
    else:
        with pytest.raises(UnsupportedAction, match="pointer is not over the selected macOS window"):
            await actuator.execute(click)
    # A rejected click can move the cursor, but must never post a press or release.
    events = [q.kCGEventMouseMoved, q.kCGEventLeftMouseDown, q.kCGEventLeftMouseUp] if expected else [q.kCGEventMouseMoved]
    assert [args[1] for args, _ in q.CGEventCreateMouseEvent.call_args_list] == events
    assert q.CGEventPost.call_count == len(events)
    assert not actuator.state.buttons


def test_capture_resolves_rect_and_falls_back(tmp_path, monkeypatch):
    rect = Rect(15, 20, 30, 40)
    capture = capture_macos.MacOSCapture(rect, ((1, Rect(0, 0, 100, 100)),), 10, (30, 40))
    q = SimpleNamespace(CGWindowListCreateImage=lambda *args: None,
                        kCGWindowListOptionOnScreenOnly=1, kCGNullWindowID=0, kCGWindowImageDefault=0,
                        CGDisplayCreateImageForRect=MagicMock(return_value=None))
    monkeypatch.setattr(capture_macos, "quartz", lambda: q)
    requests = []

    def screencapture(argv, **kwargs):
        requests.append(argv)
        Image.new("RGB", (30, 40), "yellow").save(argv[-1])

    monkeypatch.setattr(capture_macos.subprocess, "run", screencapture)
    assert capture.snapshot().getpixel((0, 0)) == (255, 255, 0)
    assert q.CGDisplayCreateImageForRect.call_args.args == (1, ((15, 20), (30, 40)))
    assert requests[0][1:-1] == ["-x", "-R", "15,20,30,40"]
    assert not Path(requests[0][-1]).exists()
    assert capture_macos.logical_rect(3.2, -5.2, 40, 28) == Rect(4, -5, 39, 27)


def test_quartz_diagnostic_constructs_without_posting():
    q = quartz_mock()
    probe_event_construction(q)
    assert q.CGEventCreateMouseEvent.call_count == 3
    assert q.CGEventCreateKeyboardEvent.call_count == 2
    q.CGEventCreateScrollWheelEvent.assert_called_once()
    q.CGEventPost.assert_not_called()


_KEY_Q = SimpleNamespace(**{name: name for name in (
    "kCGWindowNumber kCGWindowLayer kCGWindowAlpha kCGWindowOwnerName kCGWindowOwnerPID kCGWindowIsOnscreen".split())})


def _key_window(number, pid, *, owner="Target App", layer=0, alpha=1.0, onscreen=True):
    return {"kCGWindowNumber": number, "kCGWindowOwnerPID": pid, "kCGWindowOwnerName": owner,
            "kCGWindowLayer": layer, "kCGWindowAlpha": alpha, "kCGWindowIsOnscreen": onscreen}


def _appkit(monkeypatch, *, frontmost_pid=None, app_found=True, activate=True):
    """Stub the PyObjC AppKit bridge: NSWorkspace for _key_target/_frontmost_pid,
    NSRunningApplication for activate_pid. Returns recorded activation state."""
    state = {"flags": None}
    app = SimpleNamespace(processIdentifier=lambda: frontmost_pid,
                          activateWithOptions_=lambda flags: state.update(flags=flags) or activate)
    workspace = SimpleNamespace(frontmostApplication=lambda: app if app_found else None)
    monkeypatch.setitem(sys.modules, "AppKit", SimpleNamespace(
        NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace),
        NSRunningApplication=SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: app if app_found else None),
        NSApplicationActivateIgnoringOtherApps=1 << 1,
    ))
    return state


def test_activate_pid_uses_nsrunning_application(monkeypatch):
    state = _appkit(monkeypatch, frontmost_pid=4242, activate=True)
    ran, warns = [], []
    monkeypatch.setattr(capture_macos.subprocess, "run", lambda *a, **k: ran.append(a))
    capture_macos.activate_pid(4242, warns.append)
    assert state["flags"] == 1 << 1  # NSApplicationActivateIgnoringOtherApps
    assert ran == [] and warns == []


def test_activate_pid_osascript_fallback(monkeypatch):
    _appkit(monkeypatch, frontmost_pid=4242, activate=False)
    ran, warns = [], []

    def fake_run(argv, **kwargs):
        ran.append(argv)
        return 0

    monkeypatch.setattr(capture_macos.subprocess, "run", fake_run)
    capture_macos.activate_pid(4242, warns.append)
    assert ran and ran[0][0] == "osascript" and "4242" in ran[0][2]
    assert "System Events" in ran[0][2] and warns == []


def test_activate_pid_osascript_without_appkit(monkeypatch):
    monkeypatch.setitem(sys.modules, "AppKit", None)  # Import of the bridge fails.
    ran, warns = [], []
    monkeypatch.setattr(capture_macos.subprocess, "run", lambda argv, **k: ran.append(argv) or 0)
    capture_macos.activate_pid(4242, warns.append)
    assert ran and "4242" in ran[0][2] and warns == []


def test_activate_pid_warns_when_both_paths_fail(monkeypatch):
    monkeypatch.setitem(sys.modules, "AppKit", None)

    def missing(*args, **kwargs):
        raise FileNotFoundError("osascript")

    monkeypatch.setattr(capture_macos.subprocess, "run", missing)
    warns = []
    capture_macos.activate_pid(4242, warns.append)
    assert warns and "could not activate" in warns[0]
    capture_macos.activate_pid(None, warns.append)  # No pid: nothing to activate.
    assert len(warns) == 1


@pytest.mark.parametrize("windows,frontmost,pid,expected", [
    pytest.param([_key_window(5, 999, owner="Chrome"), _key_window(4, 999, owner="Chrome"),
                  _key_window(7, 200, owner="Terminal")], None, 999, True,
                 id="tmux-frontmost-none-cg-fallback"),
    pytest.param([_key_window(5, 999, owner="Chrome"), _key_window(4, 999, owner="Chrome")],
                 999, 999, True, id="same-pid-dropdown-above-main"),
    pytest.param([_key_window(8, 300, owner="OverlayTool"), _key_window(4, 999)],
                 999, 999, False, id="different-pid-overlay-above"),
    pytest.param([_key_window(4, 999)], 200, 999, False, id="other-app-is-frontmost"),
    pytest.param([_key_window(2, os.getpid()), _key_window(4, 999)], None, 999, True,
                 id="own-hud-window-skipped"),
    pytest.param([_key_window(9, 50, owner="Notification Center", layer=25),
                  _key_window(5, 999), _key_window(4, 999)], 999, 999, True,
                 id="system-overlay-skipped"),
    pytest.param([_key_window(5, 999)], 999, 999, False, id="target-window-gone"),
])
def test_key_target_scenarios(monkeypatch, windows, frontmost, pid, expected):
    _appkit(monkeypatch, frontmost_pid=frontmost, app_found=frontmost is not None)
    monkeypatch.setattr(actuator_macos, "onscreen_windows", lambda _q: windows)
    target = Target(Rect(50, 60, 400, 300), 4, pid)
    assert _key_target(_KEY_Q, target) is expected


def test_frontmost_pid_ignores_overlays_and_own_windows(monkeypatch):
    _appkit(monkeypatch, app_found=False)  # NSWorkspace returns None (tmux).
    windows = [_key_window(1, 40, owner="Dock", layer=20),
               _key_window(2, os.getpid(), owner="Python"),
               _key_window(3, 40, owner="Window Server"),
               _key_window(4, 999, owner="Chrome"),
               _key_window(5, 200, owner="Terminal")]
    monkeypatch.setattr(actuator_macos, "onscreen_windows", lambda _q: windows)
    assert _frontmost_pid(_KEY_Q) == 999


@pytest.mark.asyncio
async def test_screencapture_bundle_id_overlay_ignored_for_click_and_keys(monkeypatch):
    bundle_by_pid = {777: "com.apple.screencaptureui", 999: "com.apple.Safari"}
    apps = {
        pid: SimpleNamespace(processIdentifier=lambda p=pid: p, bundleIdentifier=lambda b=bid: b)
        for pid, bid in bundle_by_pid.items()
    }
    # Even if macOS reports screencaptureui as frontmostApplication, fall through to Safari.
    workspace = SimpleNamespace(frontmostApplication=lambda: apps[777])
    monkeypatch.setitem(sys.modules, "AppKit", SimpleNamespace(
        NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace),
        NSRunningApplication=SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: apps.get(pid)),
    ))
    bounds = (50, 50, 200, 100)
    q = quartz_mock()
    for key in ("Bounds", "Number", "Layer", "Alpha", "IsOnscreen", "OwnerName", "Name", "OwnerPID"):
        setattr(q, "kCGWindow" + key, "kCGWindow" + key)
    windows = [
        _quartz_window(1, owner="Screenshot", layer=0, onscreen=True, pid=777, bounds=bounds),
        _quartz_window(42, owner="Safari", layer=0, onscreen=True, pid=999, bounds=bounds),
    ]
    q.CGWindowListCopyWindowInfo.return_value = windows
    monkeypatch.setattr(actuator_macos, "onscreen_windows", lambda _q: windows)

    target = Target(Rect(*bounds), window=42, pid=999)
    assert _frontmost_pid(q) == 999
    assert _key_target(q, target) is True

    async def resolve():
        return target

    region = Region(resolve)
    await region.refresh()
    actuator = MacOSActuator(scope=region, q=q)
    await actuator.execute({"name": "click", "args": {"x": 100, "y": 100}})
    assert q.CGEventPost.call_count == 3
