from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from skydive_cua_app import app, capture_macos, offline, transport
from skydive_cua_app.backend_x11 import X11Desktop
from skydive_cua_app.config import parse_args


@pytest.fixture(autouse=True)
def offline_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("OMNIDIVE_ENDPOINT", "OMNIDIVE_API_KEY", "SKYDIVE_ENDPOINT", "SKYDIVE_API_KEY", "DISPLAY"):
        monkeypatch.delenv(name, raising=False)

    def forbidden(*_args, **_kwargs):
        pytest.fail("an offline command attempted to create a transport or live backend")

    monkeypatch.setattr(transport, "make_client", forbidden)
    monkeypatch.setattr(app, "_desktop", forbidden)


def test_headless_dry_run_limits_frames_and_logs_only_would_actions(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.toml"
    config.write_text('endpoint = "ftp://unusable.example"\napi_key = "never-used"\n')
    record = tmp_path / "preview"
    monkeypatch.setattr(sys, "argv", ["omnidive-cua", "--backend", "x11", "--dry-run", "--record", str(record),
                                     "--config", str(config), "--max-frames", "3", "--max-seconds", "2"])
    assert app.main() == 0
    out, err = capsys.readouterr()
    assert "no capture display; using synthetic frames" in err
    assert "Offline: 3 would-send frame(s); no data sent and no input injected" in out
    assert "Stopped: max_frames" in out
    entries = [json.loads(line) for line in (record / "timeline.jsonl").read_text().splitlines()]
    frames = [e for e in entries if e["type"] == "frame.would_send"]
    actions = [e for e in entries if e["type"] == "action.would_execute"]
    assert [e["frame_id"] for e in frames] == [1, 2, 3]
    assert all(e["source"] == "synthetic" and e["data"] for e in frames)
    assert [e["name"] for e in actions] == ["move", "click"]
    assert all(e["source"] == "local example" for e in actions)
    assert not any(e["type"] in {"frame.sent", "action.executed", "session.start"} for e in entries)
    assert "never-used" not in (record / "timeline.jsonl").read_text()


@pytest.mark.asyncio
async def test_offline_dry_run_times_out_without_endpoint(monkeypatch):
    args = parse_args(["--dry-run", "--backend", "x11", "--max-seconds", "0.18", "--max-frames", "1000"])
    assert args.endpoint is None
    assert await app.run(args) == "timeout"


def test_linux_self_test_uses_native_resolution_and_only_xdotool_version(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DISPLAY", ":fixture")
    shot = SimpleNamespace(size=(20, 10), bgra=b"\x01\x02\x03\x00" * 200)
    operations = []

    class MSS:
        def __init__(self, *, display):
            assert display == ":fixture"
            self.monitors = [dict(left=0, top=0, width=100, height=100)] * 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def grab(self, region):
            operations.append(region)
            return shot

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(MSS=MSS))
    xdotool = Mock(return_value="xdotool version 3.fixture\n")
    monkeypatch.setattr(offline.subprocess, "check_output", xdotool)
    monkeypatch.setattr(sys, "argv", ["omnidive-cua", "--backend", "x11", "--self-test", "--region", "20x10+3+4",
                                     "--record", str(tmp_path)])
    assert app.main() == 0
    assert xdotool.call_args.args == (["xdotool", "--version"],)
    assert operations == [dict(left=3, top=4, width=20, height=10)]
    with Image.open(tmp_path / "selftest.png") as image:
        assert (image.size, image.getpixel((0, 0))) == ((20, 10), (3, 2, 1))
    assert "Image: 20x10 px; logical region: 20x10 px; scale: 1.00x" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_x11_capture_failure_degrades_after_open(tmp_path, monkeypatch, capsys):
    def broken_grab(_self, _rect):
        raise RuntimeError("display disappeared")

    from skydive_cua_app.region import Rect

    desktop = X11Desktop(":fixture", Rect(0, 0, 100, 100), (Rect(0, 0, 100, 100),))
    monkeypatch.setattr(X11Desktop, "open", lambda _: desktop)
    monkeypatch.setattr(X11Desktop, "snapshot", broken_grab)
    args = parse_args(["--backend", "x11", "--dry-run", "--no-hud", "--max-frames", "1", "--max-seconds", "2"])
    assert await app.run(args) == "max_frames"
    assert "no capture display; using synthetic frames (display disappeared)" in capsys.readouterr().err


def test_locked_macos_selftest_does_not_attempt_desktop_capture(tmp_path, monkeypatch, capsys):
    q = SimpleNamespace(CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": True},
                        CGPreflightScreenCaptureAccess=lambda: False,
                        kCGSessionOnConsoleKey="console", kCGSessionLoginDoneKey="login")
    monkeypatch.setattr(capture_macos, "quartz", lambda: q)
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace(AXIsProcessTrusted=lambda: True))
    from skydive_cua_app import actuator_macos

    construction = Mock()
    monkeypatch.setattr(actuator_macos, "probe_event_construction", construction)
    monkeypatch.setattr(capture_macos.MacOSDesktop, "open", lambda: pytest.fail("locked desktop opened"))
    monkeypatch.setattr(sys, "argv", ["omnidive-cua", "--backend", "macos", "--self-test", "--record", str(tmp_path)])
    assert app.main() == 0
    construction.assert_called_once_with()
    with Image.open(tmp_path / "selftest.png") as png:
        assert png.size == (640, 360)
    out, err = capsys.readouterr()
    assert "Accessibility (AXIsProcessTrusted): granted" in out
    assert "Screen Recording (CGPreflightScreenCaptureAccess): denied" in out
    assert "synthetic" in out and "no capture display; using synthetic frames" in err
