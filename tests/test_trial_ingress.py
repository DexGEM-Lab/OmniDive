import asyncio
import json
from contextlib import asynccontextmanager
from io import BytesIO

import httpx
import pytest
import websockets
from fastapi import FastAPI

from skydive.backends.mock import MockBackend
from skydive.protocol import EVENT_PATH
from skydive.transport_http import HTTPSessions, router
from skydive.trial_keys import TrialKeys, _mutate, install_auth

from .conftest import frame_event
from .test_transport_http import create, live_app, next_of, sse_events

ONE = "omd-" + "one" * 10
TWO = "omd-" + "two" * 10


def trial_entry(key=ONE, name="Alice", max_sessions=1):
    return {"key": key, "name": name, "max_sessions": max_sessions,
            "created": "2024-01-01T00:00:00Z", "expires": "2099-01-01T00:00:00Z"}


def secured_app(entries, *, refresh_s=1, idle_ttl_s=120):
    registry = TrialKeys(lambda: list(entries), refresh_s=refresh_s)
    sessions = HTTPSessions(
        {"text": lambda: MockBackend([["click 4,5\n"]])},
        key_is_valid=lambda digest: registry.current(digest) is not None,
        keep_alive_s=0.03, idle_ttl_s=idle_ttl_s,
    )

    @asynccontextmanager
    async def lifespan(app):
        app.state.trial_keys = registry
        app.state.skydive = sessions
        async with registry.lifespan(), sessions.lifespan():
            yield

    app = FastAPI(lifespan=lifespan)
    install_auth(app)
    app.include_router(router)
    return app


@pytest.mark.parametrize("header", ["Authorization", "X-Client-Authorization", "X-OmniDive-Key", "X-SkyDive-Key"])
async def test_key_header_forms_and_health(header):
    app = secured_app([trial_entry()])
    async with live_app(app) as url, httpx.AsyncClient(base_url=url) as client:
        assert (await client.get("/healthz")).status_code == 200
        assert (await client.get("/healthz")).headers["Vary"] == "Origin"
        assert (await client.post(EVENT_PATH, headers={"Authorization": "Bearer proxy_test"})).status_code == 401
        assert (await client.post(EVENT_PATH + "?key=" + ONE)).status_code == 401
        value = ONE if header.endswith("-Key") else "Bearer " + ONE
        headers = {"Authorization": "Bearer proxy_test", header: value}
        result = await client.post(EVENT_PATH, headers=headers, json={"mode": "text", "task": "test"})
        assert result.status_code == 201, result.text


async def test_cors_origin_and_preflight():
    app = secured_app([trial_entry()])
    async with live_app(app) as url, httpx.AsyncClient(base_url=url) as client:
        for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
            response = await client.options(EVENT_PATH, headers={
                "Origin": origin, "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,x-client-authorization,x-omnidive-key,x-skydive-key,last-event-id",
            })
            assert response.status_code == 200
            assert response.headers["Access-Control-Allow-Origin"] == origin
            assert "Origin" in response.headers["Vary"].split(", ")
            assert "X-OmniDive-Key" in response.headers["Access-Control-Allow-Headers"]
        denied = await client.get("/healthz", headers={"Origin": "https://evil.example.org"})
        assert "access-control-allow-origin" not in denied.headers
        assert denied.headers["Vary"] == "Origin"


async def test_owner_quota_shared_by_sse_and_ws():
    app = secured_app([trial_entry(), trial_entry(TWO, "Bob")])
    async with live_app(app) as url, httpx.AsyncClient(base_url=url, headers={"X-OmniDive-Key": ONE}) as client:
        route, stream = await create(client)
        headers = {"X-OmniDive-Key": TWO}
        assert (await client.get(stream, headers=headers)).status_code == 404
        assert (await client.post(route + "/input", json=frame_event(), headers=headers)).status_code == 404
        assert (await client.delete(route, headers=headers)).status_code == 404
        second = await client.post(EVENT_PATH, json={"mode": "text", "task": "more"})
        assert second.status_code == 429 and second.headers["Retry-After"] == "2"

        ws_url = url.replace("http://", "ws://") + EVENT_PATH
        start = {"type": "session.start", "mode": "text", "task": "test", "config": {}}
        async with websockets.connect(ws_url + "?key=" + ONE) as ws:
            await ws.send(json.dumps(start))
            event = json.loads(await asyncio.wait_for(ws.recv(), 2))
            assert event["type"] == "error" and "trial key session limit" in event["message"]
        async with websockets.connect(ws_url + "?key=" + TWO, origin="http://localhost:3000") as ws:
            await ws.send(json.dumps(start))
            assert json.loads(await asyncio.wait_for(ws.recv(), 2))["type"] == "session.ready"
            await ws.send(json.dumps(frame_event()))

            async def read(kind):
                while True:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 2))
                    if event["type"] == kind:
                        return event

            assert (await read("action"))["args"]["x"] == 4
            await ws.send('{"type":"interrupt","reason":"WS test"}')
            assert (await read("actions.cancel"))["reason"] == "WS test"
            await ws.send('{"type":"session.end"}')
            await read("trace.summary")
        with pytest.raises(websockets.InvalidStatus):
            async with websockets.connect(ws_url + "?key=" + TWO, origin="https://elsewhere.org"):
                pytest.fail("cross-origin WS was accepted")


async def test_registry_refresh_revokes_session_and_echo_supports_both_transports():
    entries = [trial_entry()]
    # Rapid cleanup to exercise real live connection termination without a long test.
    app = secured_app(entries, refresh_s=0.025, idle_ttl_s=0.25)
    async with live_app(app) as url, httpx.AsyncClient(base_url=url, headers={"X-OmniDive-Key": ONE}) as client:
        echo = "/v1/skydive/echo"
        async with client.stream("GET", echo) as response:
            lines = response.aiter_lines()
            assert await lines.__anext__() == "retry: 2000"
            assert await lines.__anext__() == ""
            assert '"transport":"sse"' in await lines.__anext__()
            assert await lines.__anext__() == ""
            assert await lines.__anext__() == ": keep-alive"
        async with websockets.connect(url.replace("http://", "ws://") + echo + "?key=" + ONE) as ws:
            await ws.send("ping")
            assert await asyncio.wait_for(ws.recv(), 2) == "ping"
            assert json.loads(await asyncio.wait_for(ws.recv(), 2))["type"] == "keep-alive"

        _, stream = await create(client)
        async with client.stream("GET", stream) as response:
            events = sse_events(response)
            await next_of(events, "session.ready")
            entries.clear()
            await next_of(events, "trace.summary")
        assert (await client.get(stream)).status_code == 401
        assert (await client.get("/healthz")).json()["sessions"] == 0


def test_keyset_admin_updates_compare_etag():
    pytest.importorskip("boto3")

    class Store:
        def get_object(self, *, Bucket, Key):
            return {"Body": BytesIO(json.dumps([trial_entry()]).encode()), "ETag": '"unit-etag"'}

        def put_object(self, **request):
            assert request["IfMatch"] == '"unit-etag"'
            self.put = json.loads(request["Body"])

    s3 = Store()
    uri = "s3://example-bucket/api/keys.json"
    assert _mutate(s3, uri, add=trial_entry(TWO, "Bob")) == 1
    assert [entry["name"] for entry in s3.put] == ["Alice", "Bob"]
    assert _mutate(s3, uri, revoke="Alice") == 1
    assert s3.put == []


async def test_platform_bearer_exception_is_dexathlon_only():
    app = secured_app([trial_entry()])

    @app.get("/dexathlon/health")
    async def internal_health():
        return {"ok": True}

    async with live_app(app) as url, httpx.AsyncClient(base_url=url) as client:
        headers = {"Authorization": "Bearer platform-key"}
        assert (await client.get("/dexathlon/health", headers=headers)).status_code == 200
        assert (await client.get("/dexathlon/health")).status_code == 401
        assert (await client.get("/v1/skydive/echo", headers=headers)).status_code == 401
        assert (await client.get("/dexathlon-other/health", headers=headers)).status_code == 401
        async with client.stream("GET", "/v1/skydive/echo", headers={
            **headers, "X-OmniDive-Key": ONE, "X-Client-Authorization": "Bearer not-a-key",
        }) as response:
            events = sse_events(response)
            _, echo = await next_of(events, "echo")
            assert {"authorization", "x-client-authorization", "x-omnidive-key"} <= set(echo["header_names"])
            assert ONE not in json.dumps(echo)
            assert "platform-key" not in json.dumps(echo)


async def test_s3_registry_client_is_closed_without_context_manager(monkeypatch):
    from skydive import trial_keys

    class Client:
        closed = False

        def get_object(self, **kwargs):
            return {"Body": BytesIO(json.dumps([trial_entry()]).encode()), "ETag": '"test"'}

        def close(self):
            self.closed = True

    client = Client()
    monkeypatch.setattr(trial_keys, "make_s3_client", lambda: client)
    monkeypatch.setenv("SKYDIVE_TRIAL_KEYS_URI", "s3://example-bucket/api/keys.json")
    registry = TrialKeys.from_s3()
    await registry.reload()
    assert registry.lookup(ONE) is not None
    assert client.closed
