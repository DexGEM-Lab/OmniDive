import asyncio

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from skydive.backends.mock import MockBackend
from skydive.client import ClientSession
from skydive.protocol import EVENT_PATH
from skydive.transport_http import HTTPSessions, create_http_app

from .conftest import jpeg_bytes
from .test_server_client import until_client
from .test_transport_http import live_app


async def test_client_over_http():
    app = create_http_app(HTTPSessions({"text": lambda: MockBackend([["click 3,4\n"]])}))
    async with live_app(app) as url, ClientSession(url) as client:
        await client.start("task")
        await client.send_frame(1, 100, jpeg_bytes())
        action = (await until_client(client, "action"))[-1]
        assert action["args"]["x"] == 3
        await client.feedback(action["seq"], queue_empty=True)
        await client.interrupt("testing")
        assert (await until_client(client, "actions.cancel"))[-1]["reason"] == "testing"
        await client.close()
        assert (await until_client(client, "trace.summary"))[-1]["stats"]["actions"] >= 1


async def test_client_resumes_and_authenticates_requests():
    app = FastAPI()
    seen_cursors = []
    seen_methods = []
    resumed = asyncio.Event()
    stream_path = EVENT_PATH + "/abc/events"

    @app.middleware("http")
    async def check_key(request, call_next):
        assert request.headers["Authorization"] == "Bearer unit-key"
        assert request.headers["X-OmniDive-Key"] == "unit-operator-key"
        seen_methods.append((request.method, request.url.path))
        return await call_next(request)

    @app.post(EVENT_PATH)
    async def create():
        return {"session_id": "abc", "events_url": stream_path, "protocol": "sse"}

    @app.post(EVENT_PATH + "/abc/input")
    async def send():
        return {"accepted": 1}

    @app.delete(EVENT_PATH + "/abc", status_code=204)
    async def delete():
        return None

    @app.get(stream_path)
    async def events(request: Request):
        cursor = request.headers.get("Last-Event-ID")
        seen_cursors.append(cursor)

        async def stream():
            yield b"retry: 10\n\n"
            if cursor is None:
                yield b'id: 1\ndata: {"type":"session.ready","session_id":"abc"}\n\n'
                yield b'id: 2\ndata: {"type":"truncated"}\n'  # No blank line => not delivered.
            else:
                resumed.set()
                yield b'id: 2\ndata: {"type":"trace.summary"}\n\n'

        return StreamingResponse(stream(), media_type="text/event-stream")

    async with live_app(app) as url, ClientSession(
        url + EVENT_PATH, api_key="unit-key", headers={"X-OmniDive-Key": "unit-operator-key"},
    ) as client:
        assert (await client.start("test"))["session_id"] == "abc"
        await client.send_frame(1, 100, jpeg_bytes())
        await asyncio.wait_for(resumed.wait(), 2)
        result = [event["type"] async for event in client]
        assert result == ["session.ready", "trace.summary"]
    assert seen_cursors == [None, "1"]
    assert ("DELETE", EVENT_PATH + "/abc") in seen_methods
    assert ("POST", EVENT_PATH + "/abc/input") in seen_methods


async def test_https_keeps_gateway_prefix_and_retries_are_bounded(monkeypatch):
    real_async_client = httpx.AsyncClient
    prefix = "/route"
    requests = []

    def upstream(request):
        requests.append(request)
        assert request.url.scheme == "https"
        if request.method == "POST":
            return httpx.Response(201, json={"session_id": "abc", "events_url": EVENT_PATH + "/abc/events"})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"retry: 10\n\n")

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_async_client(transport=httpx.MockTransport(upstream), **kwargs))
    async with ClientSession("https://gateway.test" + prefix, api_key="trial", sse_retries=2) as client:
        try:
            await client.start("test")
        except RuntimeError as exc:
            assert "disconnected" in str(exc)
        else:
            raise AssertionError("expected finite retries with no session.ready")
    assert [request.method for request in requests] == ["POST", "GET", "GET", "GET", "DELETE"]
    assert all(request.url.path.startswith(prefix + EVENT_PATH) for request in requests)
    assert all(request.headers["Authorization"] == "Bearer trial" for request in requests)


async def test_remote_protocol_cut_resumes_last_event_id_without_duplicate(monkeypatch):
    real = httpx.AsyncClient
    cursors = []

    class CutStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'retry: 10\n\nid: 1\ndata: {"type":"session.ready","session_id":"abc"}\n\n'
            raise httpx.RemoteProtocolError('gateway closed incomplete chunked response')

    def upstream(request):
        if request.method == 'POST':
            return httpx.Response(201, json={'session_id': 'abc', 'events_url': EVENT_PATH + '/abc/events'})
        if request.method == 'DELETE':
            return httpx.Response(204)
        cursors.append(request.headers.get('Last-Event-ID'))
        if len(cursors) == 1:
            return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=CutStream())
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=(
            b'id: 1\ndata: {"type":"session.ready","session_id":"abc"}\n\n'
            b'id: 2\ndata: {"type":"trace.summary"}\n\n'))

    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: real(transport=httpx.MockTransport(upstream), **kw))
    async with ClientSession('https://gateway.test', sse_retries=2) as client:
        await client.start('test')
        assert [e['type'] async for e in client] == ['session.ready', 'trace.summary']
    assert cursors == [None, '1']
