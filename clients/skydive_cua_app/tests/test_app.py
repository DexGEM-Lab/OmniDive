from __future__ import annotations

import asyncio
from itertools import repeat
import shutil
import subprocess
import sys
import threading
import time

import pytest
from PIL import Image
from skydive_clients.actuator import FakeActuator, UnsupportedAction
from skydive_clients.capture import FakeCapture, Frame
from skydive_clients.client import now_ms
from skydive_clients.testing import FakeServer

from skydive_cua_app import app as app_module, capture_macos, hud as hud_module, picker as picker_module
from skydive_cua_app.app import run, run_session
from skydive_cua_app.backend_x11 import ScopedX11Actuator, X11Desktop
from skydive_cua_app.capture_loop import LatestCapture
from skydive_cua_app.config import DEFAULT_ENDPOINT, config_dir, endpoint_url, load_config, parse_args
from skydive_cua_app.controls import Controls, Status, escape_callback, format_action_detail, format_action_line
from skydive_cua_app.hud import hud_position
from skydive_cua_app.picker import WindowChoice, pick_window
from skydive_cua_app.region import GuardedActuator, Rect, Region, Target, absolute_action, parse_rect

REGION = Rect(120, 81, 77, 42)


def action(name, **args):
    return {"name": name, "args": args}


def test_config_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for prefix in ("OMNIDIVE_", "SKYDIVE_"):
        for key in ("ENDPOINT", "API_KEY"):
            monkeypatch.delenv(prefix + key, raising=False)
    assert config_dir() == tmp_path / ".config" / "omnidive-cua"
    config_dir().mkdir(parents=True)
    path = config_dir() / "config.toml"
    path.write_text('endpoint = "wss://gateway.test"\napi_key = "key"\nwindow_title = "Fixture"\nfps = 8\nhud = false\n')
    assert load_config(path)["window_title"] == "Fixture"
    args = parse_args(["--task", "click test", "--region", "30x40-5+6", "--hud", "--allow-type"])
    assert args.endpoint == "wss://gateway.test/v1/skydive/session"
    assert args.api_key == "key" and args.hud and args.allow_type and not args.allow_keys
    assert args.window_title is None and args.region == Rect(-5, 6, 30, 40)
    assert (args.fps, args.max_seconds, args.max_actions) == (8, 600, 200)
    monkeypatch.setenv("OMNIDIVE_API_KEY", "env")
    assert parse_args(["--task", "click"]).api_key == "env"
    assert parse_args(["doctor", "--endpoint", "https://gateway.test"]).doctor
    assert endpoint_url("ws://gateway.test/foo", health=True) == "http://gateway.test/healthz"
    for extra in (["--max-actions", "0"], ["--max-seconds", "nan"], ["--fps", "-1"],
                  ["--region", "unparseable"], ["--region", "4x5+0+0", "--fullscreen"],
                  ["--endpoint", "ftp://gateway.test"], ["--endpoint", "https://gateway.test", "--transport", "bogus"]):
        with pytest.raises(SystemExit) as exc:
            parse_args(["--task", "click", *extra])
        assert exc.value.code == 2
    path.write_text('region = "4x5+0+0"\nfullscreen = true')
    with pytest.raises(ValueError, match="region policy"):
        load_config(path)


def test_region_edges_and_hud():
    rect = parse_rect("77x42+120+81")
    assert absolute_action(action("click", x=0, y=0), rect)["args"] == {"x": 120, "y": 81}
    assert absolute_action(action("click", x=1000, y=1000), rect)["args"] == {"x": 196, "y": 122}
    assert absolute_action(action("scroll", dy=120), rect)["args"] == {"dy": 120}
    invalid = [action("click", x=1001, y=1000), action("move", x=-1, y=500), action("scroll", dy=3, y=1),
               action("drag", x1=33, y1=44, x2=55, y2=1001), action("click", x=0.5, y=1), action("down", x=-1)]
    for event in invalid:
        with pytest.raises(UnsupportedAction):
            absolute_action(event, rect)
    screen = Rect(0, 0, 400, 400)
    hud = hud_position((screen,), rect, (120, 80))
    assert hud is not None and screen.encloses(hud) and not hud.overlaps(rect)
    assert hud_position((screen,), screen, (120, 80)) is None


def test_controls_deadline_starts_on_arm():
    """The --max-seconds budget must not start until the session target exists."""
    now = {"t": 100.0}
    controls = Controls(5, 25, clock=lambda: now["t"])
    assert controls.deadline is None
    now["t"] = 200.0  # A slow picker runs with no budget ticking.
    controls.check()
    assert not controls.stopped.is_set()
    controls.arm_deadline()
    assert controls.deadline == 225.0
    now["t"] = 224.9
    controls.check()
    assert not controls.stopped.is_set()
    now["t"] = 225.0
    with pytest.raises(UnsupportedAction):  # check() raises once the deadline stops the session.
        controls.check()
    assert controls.stopped.is_set() and controls.reason == "timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["macos", "x11"])
async def test_deadline_and_activation_order_after_pick(tmp_path, monkeypatch, backend):
    """pick → HUD → activate → arm: 20 s inside --pick-window must not eat the
    --max-seconds budget, and the target is raised only after the HUD exists."""
    configure(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for prefix in ("OMNIDIVE_", "SKYDIVE_"):
        for key in ("ENDPOINT", "API_KEY"):
            monkeypatch.delenv(prefix + key, raising=False)
    events = []
    created = []
    state = {"offset": 0.0, "armed_at": None}

    def clock():
        return asyncio.get_running_loop().time() + state["offset"]

    class RecordingControls(Controls):
        def __init__(self, max_actions, max_seconds):
            super().__init__(max_actions, max_seconds, clock=clock)
            created.append(self)

        def arm_deadline(self):
            if self.deadline is None:
                events.append("arm")
                super().arm_deadline()
                state["armed_at"] = clock()

    class FakeDesktop:
        display = None

        def __init__(self):
            self.desktop = Rect(0, 0, 1920, 1080)
            self.monitors = (Rect(0, 0, 1920, 1080),)

        async def window_by_id(self, window):
            return Target(REGION, window, 4242)

        def capture(self, rect, fps, size):
            return FakeCapture(repeat(Image.new("RGB", (REGION.width, REGION.height))), fps=20)

        def activate_window(self, window, warn):
            events.append(("x11_activate", window))

    def fake_pick(desktop, *, display=None, prefer_gui=True):
        events.append("pick")
        state["offset"] += 20.0  # The operator spends 20 s inside the picker.
        return WindowChoice(101, "Calculator", REGION, owner="Calculator", pid=4242)

    desktop = FakeDesktop()
    monkeypatch.setattr(app_module, "Controls", RecordingControls)
    monkeypatch.setattr(picker_module, "pick_window", fake_pick)
    monkeypatch.setattr(app_module, "_desktop",
                        lambda _args: (desktop, lambda _t: None, lambda _r, _c: FakeActuator([])))
    monkeypatch.setattr(hud_module, "open_hud", lambda *a, **k: events.append("hud"))
    if backend == "macos":
        monkeypatch.setattr(capture_macos, "activate_pid", lambda pid, warn: events.append(("activate", pid)))

    async def script(peer, event):
        if event["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(event, action("done"))

    async with FakeServer(script) as server:
        args = parse_args(["--pick-window", "--backend", backend, "--endpoint", server.url,
                           "--task", "Fixture test", "--config", str(tmp_path / "test.toml"),
                           "--api-key", "k", "--max-seconds", "25", "--max-actions", "20"])
        assert await run(args) == "done"
    expected_activation = ("activate", 4242) if backend == "macos" else ("x11_activate", 101)
    assert events == ["pick", "hud", expected_activation, "arm"]
    controls, = created
    assert controls.deadline - state["armed_at"] == pytest.approx(25.0, abs=1e-3)
    # The full 25 s budget still stands after the 20 s pick; the old code would
    # have had only ~5 s left (or already timed out) at this point.
    assert controls.deadline - asyncio.get_running_loop().time() > 40


@pytest.mark.asyncio
async def test_region_movement_invalidates_old_actions():
    target = Target(REGION, 1)

    async def resolve():
        return target

    region = Region(resolve)
    await region.refresh()
    stamp = now_ms()
    region.sent(Frame(1, stamp, b"jpeg", 4, 4, 1), region.revision)
    inner = FakeActuator([])
    guard = GuardedActuator(inner, region)
    request = {**action("click", x=50, y=50), "frame_id": 1, "obs_t_capture_ms": stamp}
    await guard.execute(request)
    target = Target(Rect(125, 81, 77, 42), 1)
    with pytest.raises(UnsupportedAction, match="changed region"):
        await guard.execute(request)
    assert len(inner.log) == 1


@pytest.mark.asyncio
async def test_x11_implicit_pointer_and_motion_guards(monkeypatch):
    async def resolve():
        return Target(REGION, 17)

    injected = []
    pointer_x = 81
    under_window = 17
    region = Region(resolve)
    native = ScopedX11Actuator(":0", region, lambda: None)

    async def command(argv, **kwargs):
        if argv[0] == "getmouselocation":
            return f"X={pointer_x}\nY=90\nWINDOW={under_window}\n".encode()
        injected.append(argv)
        return b""

    monkeypatch.setattr(native, "_command", command)
    await region.refresh()
    for args in (action("down"), action("scroll", dy=120), action("move", x=30, y=30)):
        with pytest.raises(UnsupportedAction, match="outside"):
            await native.execute(args)
    pointer_x = 125
    under_window = 20
    with pytest.raises(UnsupportedAction, match="over the selected"):
        await native.execute(action("down"))
    under_window = 17
    await native.execute(action("down"))
    pointer_x = 81  # Cleanup releases a hold even if the operator moved the mouse.
    await native.release_all()
    assert injected == [["mousedown", "1"], ["mouseup", "1"]]


@pytest.mark.asyncio
async def test_capture_slot_replaces_unsent_frames():
    async def resolve():
        return Target(REGION)

    latest = LatestCapture(lambda _: FakeCapture(repeat(Image.new("RGB", (4, 4))), fps=60), Region(resolve))
    iterator = aiter(latest)
    producer = asyncio.create_task(latest.produce())
    try:
        first = await asyncio.wait_for(anext(iterator), 1)
        async def wait_replacement():
            while latest.replaced < 2:
                await asyncio.sleep(0.015)
        await asyncio.wait_for(wait_replacement(), 1)
        second = await asyncio.wait_for(anext(iterator), 1)
        assert first.frame_id == 1 and second.frame_id >= 4
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)
        await iterator.aclose()


@pytest.mark.asyncio
async def test_hotkey_is_threadsafe():
    controls = Controls(2, 3)
    esc = object()
    callback = escape_callback(asyncio.get_running_loop(), controls, esc)
    assert callback(object()) is None
    t = threading.Thread(target=callback, args=(esc,))
    t.start()
    await asyncio.wait_for(controls.stopped.wait(), 1)
    t.join()
    assert controls.reason == "escape"


async def start_session(server, tmp_path, actuator, events, *, max_seconds=3, max_actions=20, **flags):
    args = parse_args(["--endpoint", server.url, "--task", "Fixture test", "--region", str(REGION),
                       "--config", str(tmp_path / "test.toml"), "--api-key", "fixture-key",
                       "--max-seconds", str(max_seconds), "--max-actions", str(max_actions), *flags.get("cli", [])])
    controls = Controls(args.max_actions, args.max_seconds)
    status = Status()

    async def resolve():
        return Target(REGION)

    region = Region(resolve)
    await region.refresh()
    image = Image.new("RGB", (REGION.width, REGION.height))
    task = asyncio.create_task(run_session(args, region, lambda _: FakeCapture(repeat(image), fps=20),
                                           actuator, controls, status, events.append,
                                           stop_path=tmp_path / "STOP"))
    return task, controls


def configure(tmp_path):
    (tmp_path / "test.toml").write_text("")


@pytest.mark.asyncio
async def test_fake_ws_loop_rejects_out_of_region_and_unapproved_keyboard(tmp_path):
    configure(tmp_path)
    events, actuated, auth = [], [], []
    inner = FakeActuator(actuated)

    async def script(peer, event):
        if event["type"] == "session.start":
            auth.append((peer.socket.request.headers["Authorization"], peer.socket.request.headers["X-OmniDive-Key"]))
        if event["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(event, action("click", x=1000, y=0), action("click", x=1200, y=10),
                            action("type", text="no"), action("key", chord="ctrl+s"), action("done"))

    async with FakeServer(script) as server:
        task, controls = await start_session(server, tmp_path, inner, events)
        assert await task == "done"
        await server.wait_for("session.end")
        start, = await server.wait_for("session.start")
        assert start["mode"] == "text" and start["config"]["coord_space"] == "norm1000"
    assert auth == [("Bearer fixture-key", "fixture-key")]
    assert [(a["name"], a["args"]) for a in actuated] == [("click", {"x": 196, "y": 81})]
    assert [e["name"] for e in events if e["type"] == "action.dropped"] == ["click", "type", "key"]
    assert inner.releases and controls.attempts == 5


@pytest.mark.asyncio
async def test_max_actions_stops_and_cancels_queued_actions(tmp_path):
    configure(tmp_path)
    events, actuated = [], []
    inner = FakeActuator(actuated)

    async def script(peer, event):
        if event["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(event, *(action("click", x=10, y=10) for _ in range(6)))

    async with FakeServer(script) as server:
        task, controls = await start_session(server, tmp_path, inner, events, max_actions=2)
        assert await task == "max_actions"
        await server.wait_for("session.end")
    assert len(actuated) == 2 and controls.attempts == 2 and inner.releases
    assert [e["seq"] for e in events if e["type"] == "action.cancelled"] == [3, 4, 5, 6]


class Blocking(FakeActuator):
    def __init__(self):
        super().__init__([])
        self.started = asyncio.Event()
        self.cancelled = False

    async def execute(self, event):
        await super().execute(event)
        self.started.set()
        try:
            await asyncio.Future()
        finally:
            self.cancelled = True


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["timeout", "stop_file"])
async def test_stop_mid_action_releases_and_sends_end(tmp_path, reason):
    configure(tmp_path)
    inner = Blocking()
    events = []

    async def script(peer, event):
        if event["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(event, action("drag", x1=30, y1=30, x2=90, y2=90), action("click", x=10, y=10))

    async with FakeServer(script) as server:
        task, _ = await start_session(server, tmp_path, inner, events,
                                      max_seconds=0.45 if reason == "timeout" else 3)
        await asyncio.wait_for(inner.started.wait(), 1)
        if reason == "stop_file":
            (tmp_path / "STOP").touch()
        assert await task == reason
        await server.wait_for("session.end")
    assert inner.cancelled and inner.releases and len(inner.log) == 1
    assert {e["name"] for e in events if e["type"] == "action.cancelled"} == {"drag", "click"}


@pytest.mark.asyncio
async def test_existing_stop_file_blocks_connection(tmp_path):
    configure(tmp_path)
    (tmp_path / "STOP").touch()
    async with FakeServer() as server:
        task, _ = await start_session(server, tmp_path, FakeActuator([]), [])
        assert await task == "stop_file"
        assert not server.received


@pytest.mark.asyncio
async def test_pause_releases_and_resume_uses_fresh_frames(tmp_path):
    configure(tmp_path)
    events = []
    resume = asyncio.Event()

    class DragBlocking(Blocking):
        async def execute(self, event):
            if event['name'] == 'drag':
                await super().execute(event)
            else:
                await FakeActuator.execute(self, event)

    inner = DragBlocking()

    async def script(peer, event):
        if event['type'] == 'video.frame' and peer.seq == 0:
            await peer.plan(event, action('drag', x1=20, y1=20, x2=80, y2=80))
        elif event['type'] == 'video.frame' and resume.is_set() and peer.seq == 1:
            await peer.plan(event, action('click', x=200, y=200), action('done'))

    async with FakeServer(script) as server:
        task, controls = await start_session(server, tmp_path, inner, events)
        await asyncio.wait_for(inner.started.wait(), 1)
        controls.pause()
        interrupt, = await server.wait_for('interrupt')
        assert interrupt['reason'] == 'user' and inner.cancelled and inner.releases
        before = sum(e['type'] == 'video.frame' for e in server.received)
        await asyncio.sleep(0.12)
        assert before == sum(e['type'] == 'video.frame' for e in server.received)
        resume.set()
        controls.resume()
        assert await task == 'done'
    assert [event['name'] for event in inner.log] == ['drag', 'click']


@pytest.mark.asyncio
async def test_done_wait_closes_session_before_hud_stop(tmp_path):
    configure(tmp_path)
    events = []
    inner = FakeActuator([])

    async def script(peer, event):
        if event['type'] == 'video.frame' and peer.seq == 0:
            await peer.plan(event, action('click', x=200, y=300), action('done'))

    async with FakeServer(script) as server:
        task, controls = await start_session(server, tmp_path, inner, events,
                                             cli=['--on-done', 'wait'])
        await server.wait_for('session.end')

        async def wait_for_hud():
            while not any(e['type'] == 'run.waiting' for e in events):
                await asyncio.sleep(0.005)
        await asyncio.wait_for(wait_for_hud(), 1)
        assert not task.done()
        controls.stop('hud_stop')
        assert await task == 'done'
    assert [event['name'] for event in inner.log] == ['click'] and inner.releases
    assert [e['name'] for e in events if e['type'] == 'action.executed'] == ['click', 'done']


@pytest.mark.asyncio
async def test_pick_window_cli_and_x11_listing(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for prefix in ("OMNIDIVE_", "SKYDIVE_"):
        for key in ("ENDPOINT", "API_KEY"):
            monkeypatch.delenv(prefix + key, raising=False)
    monkeypatch.setenv("OMNIDIVE_API_KEY", "omd-picked")
    args = parse_args(["--pick-window", "--task", "Click counter"])
    assert args.pick_window is True
    assert args.endpoint == endpoint_url(DEFAULT_ENDPOINT)
    assert args.api_key == "omd-picked"
    with pytest.raises(SystemExit):
        parse_args(["--pick-window", "--fullscreen", "--task", "Click counter"])

    desktop = X11Desktop(":0", Rect(0, 0, 1920, 1080), (Rect(0, 0, 1920, 1080),))

    def fake_query(*argv):
        if argv[:2] == ("xdotool", "search"):
            return "101\n102\n"
        if argv[:2] == ("xdotool", "getwindowname"):
            return "OmniDive CUA\n" if argv[2] == "101" else "Calculator\n"
        if argv[:2] == ("xdotool", "getwindowgeometry"):
            return "WINDOW=102\nX=50\nY=60\nWIDTH=400\nHEIGHT=300\n"
        if argv[0] == "xwininfo":
            return "  Absolute upper-left X:  50\n  Absolute upper-left Y:  60\n  Width: 400\n  Height: 300\n  Map State: IsViewable\n"
        raise AssertionError(argv)

    monkeypatch.setattr(X11Desktop, "_query", lambda _self, *argv: fake_query(*argv))
    windows = desktop.list_windows()
    assert windows == [WindowChoice(102, "Calculator", Rect(50, 60, 400, 300))]
    chosen = pick_window(desktop, prefer_gui=False, input_fn=lambda _p: "1")
    assert chosen.window == 102 and "Calculator (400x300)" in chosen.label()
    resolved = await desktop.window_by_id(chosen.window)
    assert resolved == Target(Rect(50, 60, 400, 300), 102)
    with pytest.raises(ValueError, match="cancelled or invalid"):
        pick_window(desktop, prefer_gui=False, input_fn=lambda _p: "9")


def test_pick_window_tty_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    args = parse_args(["--pick-window-tty", "--task", "Click counter"])
    assert args.pick_window_tty is True and args.pick_window is None
    with pytest.raises(SystemExit):
        parse_args(["--pick-window", "--pick-window-tty", "--task", "Click counter"])
    config = tmp_path / "c.toml"
    config.write_text('pick_window_tty = true\n')
    assert load_config(config)["pick_window_tty"] is True


def test_tty_picker_skips_tk_and_queries_once(monkeypatch):
    queries = []

    class Desktop:
        display = None

        def list_windows(self):
            queries.append(1)
            return [WindowChoice(102, "Calculator", Rect(50, 60, 400, 300))]

    monkeypatch.delitem(sys.modules, "tkinter", raising=False)
    start = time.perf_counter()
    chosen = pick_window(Desktop(), prefer_gui=False, input_fn=lambda _p: "1")
    elapsed = time.perf_counter() - start
    assert chosen.window == 102
    assert "tkinter" not in sys.modules  # The fast terminal list never loads Tk.
    assert len(queries) == 1             # One window-list query feeds the whole picker.
    assert elapsed < 0.5                 # Synthetic latency bound: no Tk, no second scan.


class _FakeTclError(Exception):
    pass


class _FakeRoot:
    last = None

    def __init__(self, screenName=None, className=None):
        self.afters = []
        self.destroyed = self.lifted = self.focused = False
        _FakeRoot.last = self

    def title(self, _t):
        pass

    def attributes(self, *_a):
        pass

    def update_idletasks(self):
        pass

    def lift(self):
        self.lifted = True

    def focus_force(self):
        self.focused = True

    def bind(self, *_a):
        pass

    def withdraw(self):
        pass

    def deiconify(self):
        pass

    def after(self, _ms, fn):
        self.afters.append(fn)
        return len(self.afters)

    def destroy(self):
        self.destroyed = True

    def mainloop(self):
        for fn in self.afters:  # Fast-forward: the scheduled timeout fires immediately.
            fn()


class _FakeTTK:
    class Frame:
        def __init__(self, master, **kw):
            pass

        def pack(self, **kw):
            pass

    Label = Frame

    class Button:
        def __init__(self, master, **kw):
            pass

        def pack(self, **kw):
            pass


def test_tk_timeout_and_foreground_then_tty_fallback(monkeypatch):
    """Synthetic picker-latency: an unused Tk dialog foregrounds itself, then the
    terminal list takes over after the timeout instead of blocking forever."""
    import types

    calls = []

    class Desktop:
        display = None

        def list_windows(self):
            calls.append(1)
            return [WindowChoice(102, "Calculator", Rect(50, 60, 400, 300))]

    fake_tkinter = types.SimpleNamespace(
        Tk=_FakeRoot, Listbox=lambda master, **kw: types.SimpleNamespace(
            delete=lambda *a: None, insert=lambda *a: None, selection_set=lambda *a: None,
            activate=lambda *a: None, curselection=lambda: (), bind=lambda *a: None,
            focus_set=lambda: None, pack=lambda **k: None),
        TclError=_FakeTclError, ttk=_FakeTTK)
    monkeypatch.setitem(sys.modules, "tkinter", fake_tkinter)
    start = time.perf_counter()
    chosen = pick_window(Desktop(), input_fn=lambda _p: "1")
    elapsed = time.perf_counter() - start
    root = _FakeRoot.last
    assert root.lifted and root.focused  # The dialog fought for the foreground.
    assert root.destroyed                # The timeout destroyed it.
    assert chosen.window == 102          # The TTY fallback still completes the pick.
    assert elapsed < 0.5                 # Bounded fallback, no real display needed.


def test_x11_list_windows_single_batched_query(monkeypatch):
    desktop = X11Desktop(":0", Rect(0, 0, 1920, 1080), (Rect(0, 0, 1920, 1080),))
    batch = ("Calculator\nHidden\n"
             "WINDOW=102\nX=50\nY=60\nWIDTH=400\nHEIGHT=300\nSCREEN=0\n"
             "WINDOW=103\nX=800\nY=100\nWIDTH=200\nHEIGHT=150\nSCREEN=0\n")

    def fake_query(*argv):
        if argv[:2] == ("xdotool", "search") and "getwindowname" in argv:
            return batch  # One chained call: names, then per-window geometry blocks.
        raise AssertionError(f"unexpected fan-out query: {argv}")

    monkeypatch.setattr(X11Desktop, "_query", lambda _self, *argv: fake_query(*argv))
    assert desktop.list_windows() == [WindowChoice(102, "Calculator", Rect(50, 60, 400, 300)),
                                      WindowChoice(103, "Hidden", Rect(800, 100, 200, 150))]


def test_x11_list_windows_falls_back_when_chaining_fails(monkeypatch):
    desktop = X11Desktop(":0", Rect(0, 0, 1920, 1080), (Rect(0, 0, 1920, 1080),))

    def fake_query(*argv):
        if argv[:2] == ("xdotool", "search") and "getwindowname" in argv:
            raise subprocess.SubprocessError(2, "xdotool")  # Old xdotool without %@ chaining.
        if argv[:2] == ("xdotool", "search"):
            return "101\n102\n"
        if argv[:2] == ("xdotool", "getwindowname"):
            return "OmniDive CUA\n" if argv[2] == "101" else "Calculator\n"
        if argv[:2] == ("xdotool", "getwindowgeometry"):
            return "WINDOW=102\nX=50\nY=60\nWIDTH=400\nHEIGHT=300\n"
        if argv[0] == "xwininfo":
            return "  Absolute upper-left X:  50\n  Absolute upper-left Y:  60\n  Width: 400\n  Height: 300\n  Map State: IsViewable\n"
        raise AssertionError(argv)

    monkeypatch.setattr(X11Desktop, "_query", lambda _self, *argv: fake_query(*argv))
    assert desktop.list_windows() == [WindowChoice(102, "Calculator", Rect(50, 60, 400, 300))]


def test_status_monotonic_latency_no_wall_clock_skew():
    tick = [1000]
    status = Status(clock_ms=lambda: tick[0])
    status.state = "Live"
    # Deliberately skewed wall-clock t_capture_ms and cross-host server timestamps.
    frame = Frame(frame_id=1, t_capture_ms=1_797_598_965_000, jpeg_bytes=b"", width=100, height=100, change_score=1.0)
    status.log({"type": "frame.sent", "frame": frame})
    tick[0] = 1185
    status.log({"type": "action", "seq": 0, "name": "key", "args": {"chord": "meta+l"},
                "raw": "key cmd+l", "frame_id": 1, "t_emit_ms": 2_518_537_213,
                "obs_t_capture_ms": 1_797_598_965_000})
    tick[0] = 1216
    status.log({"type": "action.executed", "seq": 0, "name": "key", "frame_id": 1,
                "t_exec_ms": 1_797_598_999_999, "ok": True})
    expected = "Live | Frame → action: 185 ms | Change → action: 216 ms"
    assert status.text() == expected
    assert "Obs age" not in status.text()
    # Advancing the local clock without new events never ticks the HUD line.
    tick[0] = 17_216
    assert status.text() == expected


@pytest.mark.parametrize("close_event", [
    {"type": "action", "seq": 5, "name": "done", "args": {}, "raw": "done", "frame_id": 2},
    {"type": "session.closed"},
])
def test_status_freezes_timers_on_done_or_session_closed(close_event):
    tick = [5000]
    status = Status(clock_ms=lambda: tick[0])
    status.state = "Live"
    f1 = Frame(frame_id=1, t_capture_ms=10, jpeg_bytes=b"", width=100, height=100, change_score=1.0)
    status.log({"type": "frame.sent", "frame": f1})
    tick[0] = 5185
    status.log({"type": "action", "seq": 0, "name": "key", "args": {"chord": "enter"}, "frame_id": 1})
    tick[0] = 5210
    status.log({"type": "action.executed", "seq": 0, "name": "key", "frame_id": 1, "t_exec_ms": 0, "ok": True})
    status.log({"type": "action.delta", "text": "partial"})
    status.log(close_event)
    assert status.frozen is True
    assert status.delta == ""
    snapshot_frame = status.frame_latency
    snapshot_change = status.latency
    status.state = "Done (session closed)"
    expected = f"Done (session closed) | Frame → action: {snapshot_frame} ms | Change → action: {snapshot_change} ms"
    assert status.text() == expected
    # Clock climbs 16 seconds and stray late events arrive: timers remain frozen.
    tick[0] = 21_210
    f2 = Frame(frame_id=2, t_capture_ms=20, jpeg_bytes=b"", width=100, height=100, change_score=1.0)
    status.log({"type": "frame.sent", "frame": f2})
    status.log({"type": "action.delta", "text": "late"})
    status.log({"type": "action.executed", "seq": 1, "name": "click", "frame_id": 2, "t_exec_ms": 0, "ok": True})
    assert status.delta == ""
    assert status.text() == expected


def test_status_action_formatting_no_dup_prefix_key_names_and_drop_empty():
    status = Status(clock_ms=lambda: 100)
    # Multi-action burst matching the macOS recording where #1 duplicated "type" and #2 lost "enter".
    status.log({"type": "plan.start"})
    status.log({"type": "action.delta", "text": "key cmd+l"})
    status.log({"type": "action", "seq": 0, "name": "key", "args": {"chord": "meta+l"}, "raw": "key cmd+l"})
    assert status.action_lines() == ["#0 key cmd+l"]

    status.log({"type": "plan.start"})
    status.log({"type": "action.delta", "text": "type https://docs.vllm.ai/en/latest/getting_started/quickstart/\nkey enter"})
    status.log({"type": "action", "seq": 1, "name": "type",
                "args": {"text": "https://docs.vllm.ai/en/latest/getting_started/quickstart/"},
                "raw": "type https://docs.vllm.ai/en/latest/getting_started/quickstart/"})
    status.log({"type": "action", "seq": 2, "name": "key", "args": {"chord": "enter"}, "raw": "key enter"})
    status.log({"type": "action", "seq": 3, "name": "key", "args": {"chord": "Return"}})
    status.log({"type": "action", "seq": 4, "name": "key", "args": {"chord": "pagedown"}})
    status.log({"type": "action", "seq": 5, "name": "done", "args": {}, "raw": "done"})
    assert status.action_lines() == [
        "#1 type https://docs.vllm.ai/en/latest/getting_started/quickstart/",
        "#2 key enter",
        "#3 key enter",
        "#4 key pagedown",
        "#5 done",
    ]

    # Empty / blank rows are dropped; dropped reason appends cleanly at the end.
    s2 = Status(clock_ms=lambda: 100)
    s2.log({"type": "action", "seq": 0, "name": "", "args": {}})
    s2.log({"type": "action", "seq": 1, "name": "key", "args": {}, "raw": ""})
    s2.log({"type": "action", "seq": 2, "name": "type", "args": {"text": "   "}, "raw": ""})
    s2.log({"type": "action", "seq": 3, "name": "click", "args": {"x": 500, "y": 300}})
    s2.log({"type": "action.dropped", "seq": 3, "name": "click", "reason": "stale"})
    assert s2.action_lines() == ["#3 click (500, 300) [stale]"]
    assert format_action_line(1, "type", "type hello") == "#1 type hello"
    assert format_action_detail({"name": "key", "args": {"chord": "Chord(Command+L)"}}) == "cmd+l"
