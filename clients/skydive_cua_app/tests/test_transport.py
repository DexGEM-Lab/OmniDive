from __future__ import annotations

import asyncio
from itertools import repeat
import json
import os
import shutil
import socket
import ssl
import struct
import subprocess
import urllib.request

import pytest
from PIL import Image, ImageDraw
from skydive.backends.mock import FakeModelServer, MockBackend
from skydive.backends.openai_chat import OpenAIChatBackend
from skydive.transport_http import HTTPSessions, create_http_app
from skydive_clients.actuator import FakeActuator
from skydive_clients.capture import FakeCapture
from skydive_clients.client import SkyDiveClient, resolve_ws_proxy
from skydive_clients.testing import FakeServer, SESSION_PATH
from websockets.asyncio.server import serve as ws_serve


class BoundedCloseModelServer(FakeModelServer):
    """aclose() can block forever when an OpenAI chat SSE stream from the app
    under test is still open at server shutdown: wait_closed waits on the handler
    task, and the far end may never send FIN (seen when uvicorn outlives the
    session). Bound the close so the test fails fast instead of wedging pytest."""

    async def aclose(self) -> None:
        try:
            await asyncio.wait_for(super().aclose(), 8)
        except asyncio.TimeoutError:
            self._server = None  # Cancelled mid-close; drop the handles.
            self._writers.clear()

from skydive_cua_app.app import run_session
from skydive_cua_app.config import coerce_transport, endpoint_transport, parse_args
from skydive_cua_app.controls import Controls, Status
from skydive_cua_app.region import Rect, Region, Target
from skydive_cua_app.transport import WSClient
from tests.test_transport_http import live_app


@pytest.mark.parametrize(("scheme", "expected"), [("https", "sse"), ("http", "sse"), ("wss", "ws"), ("ws", "ws")])
def test_transport_selection(tmp_path, scheme, expected):
    config = tmp_path / "empty.toml"
    config.touch()
    endpoint = f"{scheme}://gateway.test"
    args = parse_args(["--config", str(config), "--endpoint", endpoint, "--task", "test", "--fullscreen"])
    assert args.transport == expected
    assert endpoint_transport(endpoint, expected) == expected
    with pytest.raises(ValueError, match="unsupported endpoint scheme"):
        endpoint_transport("ftp://gateway.test")


@pytest.mark.parametrize(("endpoint", "requested", "url", "transport"), [
    pytest.param("https://gateway.test", "ws", "wss://gateway.test", "ws", id="docs-form-https-ws"),
    pytest.param("http://gateway.test", "ws", "ws://gateway.test", "ws", id="http-ws"),
    pytest.param("wss://gateway.test", "sse", "https://gateway.test", "sse", id="wss-sse"),
    pytest.param("ws://gateway.test", "sse", "http://gateway.test", "sse", id="ws-sse-loopback"),
    pytest.param("https://gateway.test", "sse", "https://gateway.test", "sse", id="matching-sse"),
    pytest.param("wss://gateway.test", "ws", "wss://gateway.test", "ws", id="matching-ws"),
    pytest.param("https://gateway.test", "auto", "https://gateway.test", "sse", id="auto-https"),
    pytest.param("ws://gateway.test", "auto", "ws://gateway.test", "ws", id="auto-ws"),
])
def test_transport_coercion_matrix(tmp_path, endpoint, requested, url, transport):
    assert coerce_transport(endpoint, requested) == (url, transport)
    config = tmp_path / "empty.toml"
    config.touch()
    args = parse_args(["--config", str(config), "--endpoint", endpoint, "--transport", requested,
                       "--task", "test", "--fullscreen"])
    assert args.transport == transport
    assert args.endpoint == f"{url.split('://')[0]}://{url.split('://')[1]}/v1/skydive/session"
    # doctor resolves the same way so /healthz checks match the session transport.
    doctor_args = parse_args(["doctor", "--config", str(config), "--endpoint", endpoint,
                              "--transport", requested])
    assert doctor_args.transport == transport and doctor_args.endpoint == url


def test_transport_coercion_default_endpoint(tmp_path):
    config = tmp_path / "empty.toml"
    config.touch()
    args = parse_args(["--config", str(config), "--task", "test", "--fullscreen", "--transport", "ws"])
    assert args.endpoint == "ws://127.0.0.1:8100/v1/skydive/session" and args.transport == "ws"
    args = parse_args(["--config", str(config), "--task", "test", "--fullscreen", "--transport", "sse",
                       "--endpoint", "ws://127.0.0.1:8100"])
    assert args.endpoint == "http://127.0.0.1:8100/v1/skydive/session" and args.transport == "sse"


@pytest.mark.asyncio
async def test_app_https_sse_roundtrip(tmp_path, monkeypatch):
    if shutil.which("openssl") is None:
        pytest.skip("openssl required for a live TLS loopback certificate")
    cert, key = tmp_path / "localhost.crt", tmp_path / "localhost.key"
    openssl_config = tmp_path / "openssl.cnf"
    # macOS ships LibreSSL; a config file also works where req lacks -addext.
    openssl_config.write_text("[req]\ndistinguished_name=dn\nprompt=no\nx509_extensions=ext\n"
                              "[dn]\nCN=localhost\n[ext]\nsubjectAltName=IP:127.0.0.1\n")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-config", str(openssl_config), "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    config = tmp_path / "empty.toml"
    config.touch()
    app = create_http_app(HTTPSessions({"text": lambda: MockBackend([["click 250,500\ndone\n"]])}))
    requests = []

    @app.middleware("http")
    async def inspect(request, call_next):
        assert request.url.scheme == "https"
        assert request.headers["Authorization"] == "Bearer fixture-key"
        assert request.headers["X-OmniDive-Key"] == "fixture-key"
        payload = await request.json() if request.method == "POST" else {}
        requests.append((request.method, request.url.path, payload))
        return await call_next(request)

    rect = Rect(10, 20, 101, 101)
    image = Image.new("RGB", (101, 101))

    async def resolve():
        return Target(rect)

    region = Region(resolve)
    await region.refresh()
    actuator = FakeActuator([])
    events = []
    async with live_app(app, ssl_certfile=str(cert), ssl_keyfile=str(key)) as base:
        endpoint = base.replace("http://", "https://", 1)
        args = parse_args(["--config", str(config), "--endpoint", endpoint, "--task", "click center",
                           "--api-key", "fixture-key", "--region", str(rect), "--max-seconds", "5"])
        result = await run_session(args, region, lambda _: FakeCapture(repeat(image), fps=20), actuator,
                                   Controls(args.max_actions, args.max_seconds), Status(), events.append,
                                   stop_path=tmp_path / "STOP")
        assert result == "done"
    assert [(a["args"]["x"], a["args"]["y"]) for a in actuator.log] == [(35, 70)]
    assert any(m == "GET" and p.endswith("/events") for m, p, _ in requests)
    assert any(m == "DELETE" for m, _, _ in requests)
    assert any(v.get("type") == "action.executed" for _, _, v in requests)
    start = requests[0][2]
    assert start["mode"] == "text" and start["config"]["coord_space"] == "norm1000"
    assert any(event["type"] == "trace.summary" for event in events)


@pytest.mark.asyncio
async def test_action_cap_stops_model_that_keeps_clicking(tmp_path):
    config = tmp_path / "empty.toml"
    config.touch()
    rect = Rect(0, 0, 160, 80)
    actuator = FakeActuator([])
    events = []

    def frames():
        while True:
            image = Image.new("RGB", (rect.width, rect.height), "white")
            draw = ImageDraw.Draw(image)
            draw.text((8, 8), f"Clicks: {len(actuator.log)}", fill="black")
            draw.rectangle((40, 28, 120, 60), fill="#3366aa")
            yield image

    async def resolve():
        return Target(rect)

    region = Region(resolve)
    await region.refresh()
    async with BoundedCloseModelServer([["click 500,550\n"]]) as model:
        app = create_http_app(HTTPSessions({"text": lambda: OpenAIChatBackend(model.url, "counter-fixture")},
                                            config={"history": "window", "window_frames": 2}))
        async with live_app(app) as endpoint:
            args = parse_args(["--config", str(config), "--endpoint", endpoint, "--task", "Click the counter once",
                               "--region", str(rect), "--max-seconds", "5", "--max-actions", "3"])
            reason = await run_session(args, region, lambda _: FakeCapture(frames, fps=20), actuator,
                                       Controls(args.max_actions, args.max_seconds), Status(), events.append,
                                       stop_path=tmp_path / "STOP")
        assert len(model.requests) >= 3
    assert reason == "max_actions"
    assert [action["name"] for action in actuator.log] == ["click"] * 3
    assert any(event["type"] == "trace.summary" for event in events)


_PROXY_ENV_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "WS_PROXY", "WSS_PROXY", "SOCKS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "ws_proxy", "wss_proxy", "socks_proxy", "all_proxy", "no_proxy",
)


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key in _PROXY_ENV_KEYS or key.lower().endswith("_proxy"):
            monkeypatch.delenv(key, raising=False)


async def _relay(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
    try:
        while chunk := await src.read(65536):
            dst.write(chunk)
            await dst.drain()
    except (OSError, asyncio.CancelledError):
        pass
    finally:
        try:
            if dst.can_write_eof():
                dst.write_eof()
        except OSError:
            pass


class _TunnelStub:
    """Base local TCP proxy stub that tracks active client handlers for clean close."""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        self.aliases = dict(aliases or {})
        self.server: asyncio.Server
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def port(self) -> int:
        assert self.server.sockets
        return self.server.sockets[0].getsockname()[1]

    async def __aenter__(self):
        self.server = await asyncio.start_server(self._spawn, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.server.close()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.server.wait_closed()

    def _spawn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._run(reader, writer))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await self._handle(reader, writer)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def _pipe_to(self, host: str, port: int, reader: asyncio.StreamReader,
                       writer: asyncio.StreamWriter, reply: bytes) -> None:
        target = self.aliases.get(host, host)
        up_reader, up_writer = await asyncio.open_connection(target, port)
        try:
            writer.write(reply)
            await writer.drain()
            t1 = asyncio.create_task(_relay(reader, up_writer))
            t2 = asyncio.create_task(_relay(up_reader, writer))
            try:
                await asyncio.gather(t1, t2)
            finally:
                for t in (t1, t2):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(t1, t2, return_exceptions=True)
        finally:
            up_writer.close()
            try:
                await up_writer.wait_closed()
            except OSError:
                pass

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raise NotImplementedError


class Socks5Stub(_TunnelStub):
    """Minimal RFC 1928 SOCKS5 proxy stub (no-auth CONNECT) for unit tests."""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        super().__init__(aliases)
        self.connects: list[tuple[int, str, int]] = []

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        header = await reader.readexactly(2)
        assert header[0] == 5
        methods = await reader.readexactly(header[1])
        assert 0 in methods
        writer.write(b"\x05\x00")
        await writer.drain()

        ver, cmd, _rsv, atyp = await reader.readexactly(4)
        assert ver == 5 and cmd == 1
        if atyp == 1:
            host = socket.inet_ntop(socket.AF_INET, await reader.readexactly(4))
        elif atyp == 3:
            (length,) = await reader.readexactly(1)
            host = (await reader.readexactly(length)).decode("ascii")
        elif atyp == 4:
            host = socket.inet_ntop(socket.AF_INET6, await reader.readexactly(16))
        else:
            raise AssertionError(f"unsupported ATYP {atyp}")
        (port,) = struct.unpack("!H", await reader.readexactly(2))
        self.connects.append((atyp, host, port))
        await self._pipe_to(host, port, reader, writer, b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x00")


class HttpConnectStub(_TunnelStub):
    """Minimal HTTP/1.1 CONNECT proxy stub for unit tests."""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        super().__init__(aliases)
        self.connects: list[tuple[str, int]] = []

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request_line = (await reader.readline()).decode("ascii").strip()
        method, target, _version = request_line.split(" ", 2)
        assert method == "CONNECT"
        while True:
            line = await reader.readline()
            if line in (b"\r\n", b"\n", b""):
                break
        host, port_str = target.rsplit(":", 1)
        host = host.strip("[]")
        port = int(port_str)
        self.connects.append((host, port))
        await self._pipe_to(host, port, reader, writer, b"HTTP/1.1 200 Connection Established\r\n\r\n")


def test_resolve_ws_proxy_env_matrix(monkeypatch):
    _clear_proxy_env(monkeypatch)
    # Direct connection when no proxy is configured.
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    assert resolve_ws_proxy("wss://api.example.org/v1/skydive/session") is None
    assert resolve_ws_proxy("ws://127.0.0.1:8100/v1/skydive/session") is None

    # Scheme-specific mapping: wss -> HTTPS_PROXY, ws -> HTTP_PROXY.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8443")
    assert resolve_ws_proxy("wss://api.example.org/v1/skydive/session") == "http://127.0.0.1:8443"
    assert resolve_ws_proxy("ws://api.example.org/v1/skydive/session") is None

    monkeypatch.setenv("HTTP_PROXY", "127.0.0.1:8080")
    assert resolve_ws_proxy("ws://api.example.org/v1/skydive/session") == "http://127.0.0.1:8080"

    # ALL_PROXY covers both ws:// and wss://, normalizing socks5:// -> socks5h:// for remote DNS.
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1080")
    assert resolve_ws_proxy("wss://api.example.org/v1/skydive/session") == "socks5h://127.0.0.1:1080"
    assert resolve_ws_proxy("ws://api.example.org/v1/skydive/session") == "socks5h://127.0.0.1:1080"

    # HTTPS_PROXY / WSS_PROXY take precedence over ALL_PROXY.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8443")
    assert resolve_ws_proxy("wss://api.example.org/v1/skydive/session") == "http://127.0.0.1:8443"
    monkeypatch.setenv("WSS_PROXY", "socks5h://127.0.0.1:1081")
    assert resolve_ws_proxy("wss://api.example.org/v1/skydive/session") == "socks5h://127.0.0.1:1081"

    # macOS sysconf returns SOCKS proxies with an http:// prefix under key "socks".
    _clear_proxy_env(monkeypatch)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"socks": "http://127.0.0.1:1080"})
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)
    assert resolve_ws_proxy("wss://api.example.org/v1/skydive/session") == "socks5h://127.0.0.1:1080"


@pytest.mark.parametrize(("no_proxy", "url", "bypassed"), [
    ("127.0.0.1", "ws://127.0.0.1:8100/v1/skydive/session", True),
    ("127.0.0.0/8", "ws://127.0.0.1:8100/v1/skydive/session", True),
    ("127.0.0.1:8100", "ws://127.0.0.1:8100/v1/skydive/session", True),
    ("127.0.0.1:9999", "ws://127.0.0.1:8100/v1/skydive/session", False),
    ("::1", "ws://[::1]:8100/v1/skydive/session", True),
    ("localhost", "ws://localhost:8100/v1/skydive/session", True),
    ("example.org", "wss://api.example.org/v1/skydive/session", True),
    (".example.org", "wss://api.example.org/v1/skydive/session", True),
    ("*.example.org", "wss://api.example.org/v1/skydive/session", True),
    ("example.org", "wss://notexample.org/v1/skydive/session", False),
    ("https://gateway.test", "wss://gateway.test/v1/skydive/session", True),
    ("http://gateway.test", "wss://gateway.test/v1/skydive/session", False),
    ("*", "wss://api.example.org/v1/skydive/session", True),
])
def test_resolve_ws_proxy_no_proxy(monkeypatch, no_proxy, url, bypassed):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("ALL_PROXY", "socks5h://127.0.0.1:1080")
    monkeypatch.setenv("NO_PROXY", no_proxy)
    expected = None if bypassed else "socks5h://127.0.0.1:1080"
    assert resolve_ws_proxy(url) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["socks5h", "socks5"])
async def test_ws_client_upgrades_through_socks5_proxy_with_remote_dns(monkeypatch, scheme):
    """WSClient honours ALL_PROXY=socks5(h)://, forwards the WS upgrade and
    auth headers through the SOCKS5 stub, and resolves unresolvable domains
    remotely (ATYP=DOMAIN) just like httpx[socks]."""
    _clear_proxy_env(monkeypatch)
    seen_headers: list[dict[str, str]] = []

    async def ws_handler(socket):
        seen_headers.append({k.lower(): v for k, v in socket.request.headers.raw_items()})
        async for raw in socket:
            msg = json.loads(raw)
            if msg["type"] == "session.start":
                await socket.send(json.dumps({"type": "session.ready", "session_id": "proxied"}))
            elif msg["type"] == "session.end":
                await socket.send(json.dumps({"type": "trace.summary", "frames": 0}))
                return

    async with ws_serve(ws_handler, "127.0.0.1", 0) as server:
        ws_port = server.sockets[0].getsockname()[1]
        async with Socks5Stub(aliases={"gateway.test": "127.0.0.1"}) as stub:
            monkeypatch.setenv("ALL_PROXY", f"{scheme}://127.0.0.1:{stub.port}")
            monkeypatch.setenv("NO_PROXY", "")
            async with WSClient(f"ws://gateway.test:{ws_port}{SESSION_PATH}",
                                "fixture-key", "click", {"coord_space": "norm1000"}) as client:
                ready = await anext(client.events())
                assert ready == {"type": "session.ready", "session_id": "proxied"}
            assert client.summary == {"type": "trace.summary", "frames": 0}
            assert stub.connects == [(3, "gateway.test", ws_port)]
    assert seen_headers[0]["authorization"] == "Bearer fixture-key"
    assert seen_headers[0]["x-omnidive-key"] == "fixture-key"


@pytest.mark.asyncio
async def test_ws_client_upgrades_through_http_connect_proxy(monkeypatch):
    """WSClient honours HTTP_PROXY via an HTTP CONNECT tunnel."""
    _clear_proxy_env(monkeypatch)
    async with FakeServer() as server:
        ws_port = server.server.sockets[0].getsockname()[1]
        async with HttpConnectStub(aliases={"gateway.test": "127.0.0.1"}) as stub:
            monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{stub.port}")
            monkeypatch.setenv("NO_PROXY", "")
            async with WSClient(f"ws://gateway.test:{ws_port}{SESSION_PATH}",
                                "fixture-key", "click", {}) as client:
                ready = await anext(client.events())
                assert ready["type"] == "session.ready"
            assert client.summary == {"type": "trace.summary", "frames": 0}
            assert stub.connects == [("gateway.test", ws_port)]


@pytest.mark.asyncio
@pytest.mark.parametrize(("env_var", "proxy_kind"), [
    ("ALL_PROXY", "socks5h"),
    ("HTTPS_PROXY", "http"),
])
async def test_wss_client_tls_over_proxy_stubs(tmp_path, monkeypatch, env_var, proxy_kind):
    """wss:// upgrades over TLS end-to-end through both SOCKS5 and HTTP CONNECT proxies."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl required for a live TLS loopback certificate")
    _clear_proxy_env(monkeypatch)
    cert, key = tmp_path / "gateway.crt", tmp_path / "gateway.key"
    openssl_config = tmp_path / "openssl.cnf"
    openssl_config.write_text("[req]\ndistinguished_name=dn\nprompt=no\nx509_extensions=ext\n"
                              "[dn]\nCN=gateway.test\n[ext]\nsubjectAltName=DNS:gateway.test,IP:127.0.0.1\n")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-config", str(openssl_config), "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))

    server_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ssl.load_cert_chain(certfile=str(cert), keyfile=str(key))

    async def ws_handler(socket):
        assert socket.request.headers["X-OmniDive-Key"] == "fixture-key"
        async for raw in socket:
            msg = json.loads(raw)
            if msg["type"] == "session.start":
                await socket.send(json.dumps({"type": "session.ready", "session_id": "tls-proxied"}))
            elif msg["type"] == "session.end":
                await socket.send(json.dumps({"type": "trace.summary", "frames": 0}))
                return

    stub_cls = Socks5Stub if proxy_kind == "socks5h" else HttpConnectStub
    async with ws_serve(ws_handler, "127.0.0.1", 0, ssl=server_ssl) as server:
        ws_port = server.sockets[0].getsockname()[1]
        async with stub_cls(aliases={"gateway.test": "127.0.0.1"}) as stub:
            monkeypatch.setenv(env_var, f"{proxy_kind}://127.0.0.1:{stub.port}")
            monkeypatch.setenv("NO_PROXY", "")
            async with WSClient(f"wss://gateway.test:{ws_port}{SESSION_PATH}",
                                "fixture-key", "click", {}) as client:
                ready = await anext(client.events())
                assert ready == {"type": "session.ready", "session_id": "tls-proxied"}
            assert client.summary == {"type": "trace.summary", "frames": 0}
            assert len(stub.connects) == 1


@pytest.mark.asyncio
async def test_ws_client_no_proxy_bypasses_proxy(monkeypatch):
    """NO_PROXY bypasses ALL_PROXY for both WSClient and SkyDiveClient."""
    _clear_proxy_env(monkeypatch)
    async with FakeServer() as server:
        async with Socks5Stub() as stub:
            monkeypatch.setenv("ALL_PROXY", f"socks5h://127.0.0.1:{stub.port}")
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")
            async with WSClient(server.url, "fixture-key", "click", {}) as client:
                ready = await anext(client.events())
                assert ready["type"] == "session.ready"
            async with SkyDiveClient(server.url, "click") as base_client:
                ready = await anext(base_client.events())
                assert ready["type"] == "session.ready"
            assert stub.connects == []

            # Removing NO_PROXY routes SkyDiveClient through the SOCKS5 stub.
            monkeypatch.setenv("NO_PROXY", "")
            async with SkyDiveClient(server.url, "click") as base_client:
                ready = await anext(base_client.events())
                assert ready["type"] == "session.ready"
            assert len(stub.connects) == 1
