import asyncio
import json
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn

from skydive.backends.mock import FakeModelServer, MockBackend
from skydive.backends.openai_chat import OpenAIChatBackend
from skydive.protocol import EVENT_PATH
from skydive.transport_http import HTTPSessions, create_http_app

from .conftest import frame_event


@asynccontextmanager
async def live_app(app, **uvicorn_options):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", **uvicorn_options))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            for _ in range(200):
                if server.started:
                    break
                if task.done():
                    await task
                    raise RuntimeError("test server failed to start")
                await asyncio.sleep(0.01)
            assert server.started
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)


async def sse_events(response):
    event_id = None
    async for line in response.aiter_lines():
        if line.startswith("id: "):
            event_id = int(line[4:])
        elif line.startswith("data: "):
            yield event_id, json.loads(line[6:])
            event_id = None


async def next_of(events, kind):
    async def read():
        async for event_id, value in events:
            if value["type"] == kind:
                return event_id, value
        pytest.fail(f"stream closed before {kind}")
    return await asyncio.wait_for(read(), 3)


async def create(client, **kwargs):
    response = await client.post(EVENT_PATH, json={"mode": "text", "task": "click target", **kwargs})
    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["protocol"] == "sse"
    return f"{EVENT_PATH}/{payload['session_id']}", payload["events_url"]


async def roundtrip(backend, *, xy):
    app = create_http_app(HTTPSessions({"text": backend}))
    async with live_app(app) as url, httpx.AsyncClient(base_url=url) as client:
        route, stream = await create(client, session_id="roundtrip")
        async with client.stream("GET", stream, headers={"Accept-Encoding": "gzip"}) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            assert response.headers["content-encoding"] == "none"
            assert response.headers["x-accel-buffering"] == "no"
            events = sse_events(response)
            assert (await next_of(events, "session.ready"))[0] == 1
            result = await client.post(route + "/input", json={"events": [frame_event()]})
            assert result.status_code == 202 and result.json() == {"accepted": 1}
            action = (await next_of(events, "action"))[1]
            assert action["name"] == "click"
            assert (action["args"]["x"], action["args"]["y"]) == xy
            assert (await client.post(route + "/input", json={"type": "interrupt", "reason": "barge-in"})).status_code == 202
            assert (await next_of(events, "actions.cancel"))[1]["reason"] == "barge-in"
            assert (await client.delete(route)).status_code == 204
            assert (await next_of(events, "trace.summary"))[1]["stats"]["actions"] >= 1
            with pytest.raises(StopAsyncIteration):
                await events.__anext__()
        assert (await client.get("/healthz")).json() == {"ok": True, "sessions": 0}


async def test_http_sse_mock():
    await roundtrip(lambda: MockBackend([["click 5,6\n"]]), xy=(5, 6))


@pytest.mark.parametrize(
    "requested,expected",
    [(100, 230400), (230400, 230400), (393216, 393216), (515424, 515424), (9999999, 786432)],
)
async def test_image_max_pixels_is_client_configurable_and_clamped(requested, expected):
    """A session may pick its own vision budget; the ingress clamps it to the
    safe range instead of rejecting, and the clamp reaches the engine config."""
    sessions = HTTPSessions({"text": MockBackend}, config={"image_max_pixels": 230400})
    async with live_app(create_http_app(sessions)) as url, httpx.AsyncClient(base_url=url) as client:
        response = await client.post(EVENT_PATH, json={
            "mode": "text", "task": "click target", "session_id": f"budget{requested}",
            "config": {"image_max_pixels": requested},
        })
        assert response.status_code == 201, response.text
        payload = response.json()
        async with client.stream("GET", payload["events_url"]) as stream:
            ready = (await next_of(sse_events(stream), "session.ready"))[1]
            assert ready["config"]["image_max_pixels"] == expected
        assert (await client.delete(f"{EVENT_PATH}/{payload['session_id']}")).status_code == 204


async def test_http_sse_openai_backend():
    async with FakeModelServer([["click 7,", "8\n"]]) as model:
        await roundtrip(lambda: OpenAIChatBackend(model.url, "qwen-test"), xy=(7, 8))
        assert model.requests[0]["messages"][2]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


async def test_replay_after_disconnect_and_end():
    sessions = HTTPSessions({"text": MockBackend})
    async with live_app(create_http_app(sessions)) as url, httpx.AsyncClient(base_url=url) as client:
        route, stream = await create(client)
        async with client.stream("GET", stream) as response:
            cursor, _ = await next_of(sse_events(response), "session.ready")
        await client.post(route + "/input", json=frame_event())
        await client.delete(route)
        async with client.stream("GET", stream, headers={"Last-Event-ID": str(cursor)}) as response:
            assert response.status_code == 200
            events = [pair async for pair in sse_events(response)]
        assert events[0][0] == cursor + 1 and events[0][1]["type"] == "frame.stored"
        assert events[-1][1]["type"] == "trace.summary"
        assert (await client.get(stream, headers={"Last-Event-ID": "9999"})).status_code == 410


async def test_cap_ttl_and_heartbeat(monkeypatch):
    monkeypatch.setenv("SKYDIVE_MAX_SESSIONS", "1")
    sessions = HTTPSessions({"text": MockBackend}, idle_ttl_s=0.3, keep_alive_s=0.03)
    async with live_app(create_http_app(sessions)) as url, httpx.AsyncClient(base_url=url) as client:
        route, stream = await create(client)
        too_many = await client.post(EVENT_PATH, json={"mode": "text", "task": "other"})
        assert too_many.status_code == 429 and too_many.headers["retry-after"] == "2"
        async with client.stream("GET", stream) as response:
            lines = [line async for line in response.aiter_lines()]
        assert lines[0] == "retry: 2000" and ": keep-alive" in lines
        assert any('"trace.summary"' in line for line in lines)
        assert (await client.post(route + "/input", json=frame_event())).status_code == 404
        await create(client)


async def test_invalid_input_body_and_frame_limits():
    sessions = HTTPSessions({"text": MockBackend}, max_session_frames=1, max_body_bytes=2048)
    async with live_app(create_http_app(sessions)) as url, httpx.AsyncClient(base_url=url) as client:
        route, stream = await create(client)
        async with client.stream("GET", stream) as response:
            events = sse_events(response)
            assert (await client.post(route + "/input", content=b"[no")).status_code == 400
            assert "valid JSON" in (await next_of(events, "error"))[1]["message"]

            async def chunks():
                yield b"{" + b" " * 1024
                yield b" " * 1024

            assert (await client.post(route + "/input", content=chunks())).status_code == 413
            assert "too large" in (await next_of(events, "error"))[1]["message"]
            assert (await client.post(route + "/input", json=frame_event())).status_code == 202
            assert (await client.post(route + "/input", json=frame_event(frame_id=2))).status_code == 400
            assert "limit" in (await next_of(events, "error"))[1]["message"]
            assert (await client.post(route + "/input", json={"type": "session.end"})).status_code == 202
            await next_of(events, "trace.summary")


async def test_http_and_legacy_ws_have_identical_window_model_requests():
    from skydive.client import ClientSession
    from skydive.server import EngineServer
    from .conftest import jpeg_bytes
    from .test_server_client import until_client

    config = {'history': 'window', 'window_frames': 2, 'max_tokens_per_burst': 24,
              'max_plan_ahead': 2, 'max_obs_age_ms': 1000, 'coord_space': 'norm1000',
              'image_max_pixels': 230400}
    async with FakeModelServer([['click 750,722 left\n']]) as model:
        def backend():
            return OpenAIChatBackend(model.url, 'qwen-test', extra_body={
                'chat_template_kwargs': {'enable_thinking': False},
            })
        ws = EngineServer(host='127.0.0.1', port=0, backend_factory=backend, config=config)
        await ws.start()
        try:
            async with live_app(create_http_app(HTTPSessions({'text': backend}, config=config))) as http_url:
                for url in (ws.url, http_url):
                    async with ClientSession(url) as client:
                        await client.start('Click the blue SAVE button', config={'coord_space': 'norm1000'})
                        await client.send_frame(1, 100, jpeg_bytes())
                        action = (await until_client(client, 'action'))[-1]
                        assert action['name'] == 'click'
                        assert (action['args']['x'], action['args']['y']) == (750, 722)
            assert len(model.requests) == 2
            assert model.requests[0] == model.requests[1]
            request = model.requests[0]
            assert request['max_tokens'] == 24
            assert request['mm_processor_kwargs'] == {'max_pixels': 230400}
            assert request['chat_template_kwargs'] == {'enable_thinking': False}
            assert len(request['messages']) == 2
            parts = request['messages'][1]['content']
            assert parts[0]['type'] == 'text' and 'SAVE' in parts[0]['text']
            assert 'Emit only action DSL lines' in parts[0]['text']
            assert parts[1]['image_url']['url'].startswith('data:image/jpeg;base64,')
        finally:
            await ws.stop()
