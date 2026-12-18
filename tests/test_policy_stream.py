import asyncio

import numpy as np
import pytest
import websockets

from skydive.backends.policy import PolicyObservation, StreamingOpenPIWSBackend, _pack_message, _unpack_message
from skydive.session import PolicySession
from .conftest import frame_event, until


async def test_stream_offers_protocol_and_preserves_identity_and_done():
    observations = []
    async def server(ws):
        assert ws.subprotocol == "policy_stream_v1"
        await ws.send(_pack_message({"protocol": "policy_stream_v1", "epoch": 0}))
        assert _unpack_message(await ws.recv()) == {"type": "handshake", "protocol": "policy_stream_v1"}
        async for data in ws:
            message = _unpack_message(data)
            observations.append(message)
            identity = {"request_id": "real-id", "epoch": message["epoch"], "obs_seq": message["obs_seq"]}
            await ws.send(_pack_message({"type": "accepted", **identity}))
            await ws.send(_pack_message({"type": "actions", **identity, "capture_step": message["capture_step"],
                                         "actions": np.array([[[1, 2], [3, 4], [5, 6]]]),
                                         "timing": {"inference_ms": 7, "queue_wait_ms": 2}}))
            await ws.send(_pack_message({"type": "done", **identity, "status": "completed", "timing": {"inference_ms": 7}}))

    async with websockets.serve(server, "127.0.0.1", 0, subprotocols=["policy_stream_v1"]) as srv:
        backend = StreamingOpenPIWSBackend(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}")
        session = PolicySession(backend, "pick", {"require_state": False, "exec_horizon": 1})
        try:
            await session.handle(frame_event(12, capture=123))
            chunk = (await until(session, "policy.chunk"))[-1]
            done = (await until(session, "policy.done"))[-1]
            assert chunk["actions"] == [[1, 2], [3, 4], [5, 6]]  # no pre-alignment truncation
            assert chunk["capture_step"] == 12
            assert chunk["obs_t_capture_ms"] == 123
            assert chunk["request_id"] == "real-id"
            assert chunk["timing"]["queue_wait_ms"] == 2
            assert done["status"] == "completed"
            assert observations[0]["capture_age_ticks"] >= 0
            assert backend.latest_actions["request_id"] == "real-id"
        finally:
            await session.close()


async def test_stream_forwards_new_observations_during_active_inference():
    received, all_seen = [], asyncio.Event()
    async def server(ws):
        await ws.send(_pack_message({"protocol": "policy_stream_v1", "epoch": 0}))
        await ws.recv()
        async for data in ws:
            received.append(_unpack_message(data))
            if len(received) == 3:
                all_seen.set()
            # Deliberately no inference replies: max_inflight cannot gate send.
    async with websockets.serve(server, "127.0.0.1", 0, subprotocols=["policy_stream_v1"]) as srv:
        backend = StreamingOpenPIWSBackend(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}")
        session = PolicySession(backend, "pick", {"require_state": False, "max_inflight": 0})
        try:
            for step in range(3):
                await session.handle(frame_event(step, capture=100 + step))
                async with asyncio.timeout(1):
                    while len(received) <= step:
                        await asyncio.sleep(0)
            await asyncio.wait_for(all_seen.wait(), 1)
            assert [m["capture_step"] for m in received] == [0, 1, 2]
            assert [m["obs_seq"] for m in received] == [0, 1, 2]
            assert not session._inflight
        finally:
            await session.close()


async def test_stream_rejects_legacy_server_without_sending_observe():
    received = []
    async def server(ws):
        await ws.send(_pack_message({"action_dim": 7}))
        async for data in ws:
            received.append(data)
    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        backend = StreamingOpenPIWSBackend(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}")
        try:
            with pytest.raises(RuntimeError, match="did not enable"):
                await backend.observe(PolicyObservation({}, [], "x", 0), capture_step=0, capture_age_ticks=0)
            assert received == []
        finally:
            await backend.aclose()


async def test_stream_reset_waits_for_ack_and_forwards_abort_status():
    done_messages = []
    reset_seen = asyncio.Event()
    async def server(ws):
        await ws.send(_pack_message({"protocol": "policy_stream_v1", "epoch": 0}))
        await ws.recv()
        message = _unpack_message(await ws.recv())
        identity = {"request_id": "old-id", "epoch": 0, "obs_seq": message["obs_seq"]}
        await ws.send(_pack_message({"type": "accepted", **identity}))
        reset = _unpack_message(await ws.recv())
        assert reset["type"] == "reset"
        reset_seen.set()
        await ws.send(_pack_message({"type": "done", **identity, "status": "aborted", "timing": {}}))
        await ws.send(_pack_message({"type": "reset", "epoch": 1}))
        async for data in ws:
            message = _unpack_message(data)
            assert message["epoch"] == 1 and message["obs_seq"] == 0
    async with websockets.serve(server, "127.0.0.1", 0, subprotocols=["policy_stream_v1"]) as srv:
        backend = StreamingOpenPIWSBackend(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}")
        async def read():
            async for message in backend.events():
                done_messages.append(message)
        reader = asyncio.create_task(read())
        try:
            observation = PolicyObservation({}, [], "x", 100)
            await backend.observe(observation, capture_step=0, capture_age_ticks=0)
            await backend.reset()
            assert reset_seen.is_set() and backend.epoch == 1
            assert done_messages[0]["status"] == "aborted"
            await backend.observe(observation, capture_step=1, capture_age_ticks=0)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await backend.aclose()


async def test_stream_disconnect_surfaces_session_error_and_stops_sender():
    async def server(ws):
        await ws.send(_pack_message({"protocol": "policy_stream_v1", "epoch": 0}))
        await ws.recv()
        await ws.close()
    async with websockets.serve(server, "127.0.0.1", 0, subprotocols=["policy_stream_v1"]) as srv:
        backend = StreamingOpenPIWSBackend(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}")
        session = PolicySession(backend, "pick", {"require_state": False})
        try:
            failure = (await until(session, "error"))[-1]
            assert "disconnected" in failure["message"]
            assert failure["recoverable"] is False
            await asyncio.wait_for(session._worker, 1)
        finally:
            await session.close()
