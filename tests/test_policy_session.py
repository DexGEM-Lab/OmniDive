import asyncio

from skydive.backends.policy import MockPolicyBackend
from skydive.session import PolicySession

from .conftest import frame_event, next_event, until


async def test_policy_waits_for_complete_observation_and_emits_chunk():
    backend = MockPolicyBackend([[[1.0, 2.0], [3.0, 4.0]]])
    session = PolicySession(backend, "pick", {"exec_horizon": 1})
    try:
        await session.handle(frame_event(1, capture=50))
        assert (await next_event(session))["type"] == "frame.stored"
        await session.handle({"type": "obs.state", "t_capture_ms": 60, "state": [0, 1]})
        chunk = await next_event(session)
        assert chunk["type"] == "policy.chunk"
        assert chunk["actions"] == [[1.0, 2.0]]
        assert chunk["obs_t_capture_ms"] == 60
        assert chunk["inference_ms"] >= 0
        assert backend.observations[0].prompt == "pick"
        assert backend.observations[0].state == [0.0, 1.0]
        assert set(backend.observations[0].images) == {"image"}
    finally:
        await session.close()


async def test_policy_keeps_latest_observation_and_allows_configured_overlap():
    backend = MockPolicyBackend(delay=0.02)
    session = PolicySession(backend, "pick", {"max_inflight": 2})
    try:
        await session.handle({"type": "obs.state", "t_capture_ms": 1, "state": []})
        await session.handle(frame_event(1, capture=1, camera="front"))
        await session.handle(frame_event(1, capture=2, camera="wrist"))
        await session.handle({"type": "obs.state", "t_capture_ms": 3, "state": [3], "instruction": "new"})
        await session.handle(frame_event(2, capture=4, camera="front"))
        first = await until(session, "policy.chunk")
        second = await until(session, "policy.chunk")
        third = await until(session, "policy.chunk")
        assert first[-1]["seq"] == 0
        assert second[-1]["seq"] == 1
        assert third[-1]["seq"] == 2
        assert len(backend.observations) == 3
        assert backend.max_active == 2
        assert max(call.t_capture_ms for call in backend.observations) == 4
        assert set(backend.observations[-1].images) == {"front", "wrist"}
        assert backend.observations[-1].prompt == "new"
    finally:
        await session.close()
