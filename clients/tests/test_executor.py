import asyncio
from itertools import repeat

import pytest
from PIL import Image

from skydive_clients.actuator import FakeActuator
from skydive_clients.capture import FakeCapture
from skydive_clients.client import SkyDiveClient, now_ms
from skydive_clients.executor import Executor
from skydive_clients.testing import FakeServer


async def run(server, *, capture=None, actuator=None, **options):
    events, log = [], []
    if capture is None:
        capture = FakeCapture(repeat(Image.new("RGB", (16, 12))), fps=100)
    if actuator is None:
        actuator = FakeActuator(log)
    async with server:
        async with SkyDiveClient(server.url, "testing", {"max_plan_ahead": 2}) as client:
            outcome = await Executor(client, capture, actuator, record=events.append, **options).run(2)
        assert client.summary is not None
        await server.wait_for("session.end")
    assert outcome == "done"
    return events, log


@pytest.mark.asyncio
async def test_duplex_pacing_drops_at_execution_not_receipt(tmp_path):
    frame = tmp_path / "test.png"
    Image.new("RGB", (16, 12)).save(frame)

    async def script(peer, e):
        if e["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(e, {"name": "type", "args": {"text": "hi"}},
                            {"name": "click", "args": {"x": 2, "y": 3}})
        if e["type"] == "video.frame" and peer.seq == 2:
            newest[:] = [e]
        if e["type"] == "interrupt":
            await peer.send("actions.cancel", from_seq=3, reason="stale")
            await peer.plan(newest[-1], {"name": "done"})

    newest = []
    server = FakeServer(script)
    events, log = await run(server, capture=FakeCapture(repeat(frame), fps=100),
                            max_obs_age_ms=80, min_action_interval_ms=140)
    assert [action["name"] for action in log] == ["type", "done"]
    arrivals = [e for e in events if e["type"] == "action"]
    assert arrivals[1]["t_ms"] - arrivals[1]["obs_t_capture_ms"] < 80
    drops = [e for e in server.received if e["type"] == "action.dropped"]
    assert drops == [{"type": "action.dropped", "seq": 2, "reason": "stale", "queue_empty": True}]
    executed = [e for e in server.received if e["type"] == "action.executed"]
    assert executed[1]["t_exec_ms"] - executed[0]["t_exec_ms"] >= 140
    frames = [e for e in server.received if e["type"] == "video.frame"]
    assert len(frames) > 2
    assert all("data" in e and e["width"] == 16 and e["height"] == 12 for e in frames)


@pytest.mark.asyncio
async def test_cancel_stops_active_motion_and_fences_queue():
    started, stopped = asyncio.Event(), asyncio.Event()
    executed = []

    class Slow(FakeActuator):
        async def execute(self, action):
            await super().execute(action)
            if action["name"] == "drag":
                started.set()
                try:
                    await asyncio.sleep(5)
                finally:
                    stopped.set()

    async def script(peer, e):
        if e["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(e, {"name": "drag"}, {"name": "click"})
            await asyncio.wait_for(started.wait(), 1)
            await peer.send("actions.cancel", from_seq=1, reason="scene_change")
            await peer.plan(e, {"name": "done"})

    actuator = Slow(executed)
    events, _ = await run(FakeServer(script), actuator=actuator)
    assert stopped.is_set() and actuator.releases >= 2
    assert [e["name"] for e in executed] == ["drag", "done"]
    assert {e["seq"] for e in events if e["type"] == "action.cancelled"} == {1, 2}


@pytest.mark.asyncio
async def test_baseline_one_frame_one_action_and_settle():
    async def script(peer, e):
        if e["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(e, {"name": "type"}, {"name": "click"})
        elif e["type"] == "video.frame":
            await peer.plan(e, {"name": "done"})

    server = FakeServer(script)
    _, log = await run(server, baseline=True, settle_ms=65)
    assert [e["name"] for e in log] == ["type", "done"]
    frames = [e for e in server.received if e["type"] == "video.frame"]
    assert len(frames) == 2 and frames[1]["t_capture_ms"] - frames[0]["t_capture_ms"] >= 65
    assert all(e["queue_empty"] for e in server.received if e["type"] == "action.executed")


@pytest.mark.asyncio
async def test_timeout_releases_during_input():
    class Slow(FakeActuator):
        async def execute(self, action):
            await super().execute(action)
            await asyncio.sleep(5)

    async def script(peer, e):
        if e["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(e, {"name": "sleep", "args": {"ms": 5000}})

    actuator = Slow([])
    capture = FakeCapture([Image.new("RGB", (16, 12))])
    async with FakeServer(script) as server, SkyDiveClient(server.url, "test") as client:
        start = now_ms()
        assert await Executor(client, capture, actuator).run(0.2) == "timeout"
        assert now_ms() - start < 600
    assert actuator.log and actuator.releases == 1


@pytest.mark.asyncio
async def test_baseline_retries_after_empty_burst():
    async def script(peer, e):
        if e["type"] == "video.frame":
            if peer.burst == 0:
                await peer.plan(e)
            else:
                await peer.plan(e, {"name": "done"})

    server = FakeServer(script)
    _, log = await run(server, baseline=True, settle_ms=30)
    assert [a["name"] for a in log] == ["done"]
    assert len([e for e in server.received if e["type"] == "video.frame"]) == 2


@pytest.mark.asyncio
async def test_baseline_limits_window_history_to_one_frame(tmp_path):
    from skydive_clients.recorder import Recorder
    from skydive_clients.run import _session, parse_args

    async def script(peer, event):
        if event["type"] == "video.frame" and peer.seq == 0:
            await peer.plan(event, {"name": "done"})

    async with FakeServer(script) as server:
        args = parse_args(["--url", server.url, "--out", str(tmp_path), "--baseline",
                           "--width", "16", "--height", "12"])
        with Recorder(tmp_path / "timeline.jsonl") as recorder:
            result = await _session(args, FakeCapture(repeat(Image.new("RGB", (16, 12))), fps=100),
                                    FakeActuator([]), "test", recorder)
        assert result["stop_reason"] == "done"
        start = next(e for e in server.received if e["type"] == "session.start")
        assert start["config"]["window_frames"] == 1
        assert start["config"]["frames_per_burst"] == 1
