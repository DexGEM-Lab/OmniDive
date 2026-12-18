import asyncio

from skydive.backends.mock import MockBackend
from skydive.session import Session

from .conftest import frame_event, next_event


async def test_dispatcher_enforces_start_and_returns_summary(tmp_path):
    session = Session(backend=MockBackend(), trace_dir=str(tmp_path), session_id="test")
    await session.handle({"type": "interrupt", "reason": "early"})
    assert (await next_event(session))["type"] == "error"
    await session.handle({"type": "bad"})
    assert (await next_event(session))["type"] == "error"
    await session.handle({"type": "session.start", "mode": "text", "task": "task", "config": {}})
    ready = await next_event(session)
    assert ready["type"] == "session.ready"
    await session.handle(frame_event())
    while (await next_event(session))["type"] != "plan.end":
        pass
    await session.handle({"type": "session.end"})
    summary = await next_event(session)
    assert summary["type"] == "trace.summary"
    stats = summary["stats"]
    assert stats["bursts"] == 1 and stats["actions"] == 1
    assert stats["decision_ms"]["p50"] is not None
    assert stats["first_action_ms"]["p95"] is not None
    assert stats["token_usage"][0]["cached_tokens"] == 4
    assert (tmp_path / "test.jsonl").exists()
    await session.close()
