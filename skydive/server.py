"""WebSocket server and ``python -m skydive.server`` entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import websockets
from websockets.http11 import Request, Response

from .backends.base import TextActionBackend
from .backends.mock import MockBackend
from .backends.openai_chat import OpenAIChatBackend
from .backends.policy import HTTPJSONBackend, MockPolicyBackend, OpenPIWSBackend, PolicyBackend, StreamingOpenPIWSBackend
from .protocol import EVENT_PATH
from .session import SessionHost

logger = logging.getLogger(__name__)
BackendFactory = Callable[[], TextActionBackend | PolicyBackend]


class EngineServer:
    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8100,
        mode: str = "text",
        backend_factory: BackendFactory,
        config: dict[str, Any] | None = None,
        trace_dir: str | None = "traces",
    ) -> None:
        self.host = host
        self.port = port
        self.mode = mode
        self.backend_factory = backend_factory
        self.config = config or {}
        self.trace_dir = trace_dir
        self._server: Any = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("server is not running")
        socket = self._server.sockets[0]
        host = socket.getsockname()[0]
        return f"ws://{host}:{socket.getsockname()[1]}{EVENT_PATH}"

    @property
    def http_url(self) -> str:
        return "http" + self.url[2:].removesuffix(EVENT_PATH)

    def _process_request(self, connection: Any, request: Request) -> Response | None:
        path = urlsplit(request.path).path
        if path == "/healthz":
            # websockets <=16 only parses GET and doesn't expose a method;
            # newer versions retain it on Request.
            if getattr(request, "method", "GET") != "GET":
                return connection.respond(405, '{"ok":false}')
            response = connection.respond(200, '{"ok":true}')
            response.headers["Content-Type"] = "application/json"
            return response
        return None

    async def start(self) -> "EngineServer":
        self._server = await websockets.serve(
            self._handle,
            self.host,
            self.port,
            process_request=self._process_request,
            max_size=64 * 1024 * 1024,
        )
        # Resolve an ephemeral test port immediately.
        if self.port == 0:
            self.port = self._server.sockets[0].getsockname()[1]
        logger.info("SkyDive listening on %s in %s mode", self.url, self.mode)
        return self

    async def _send_events(self, ws: Any, session: SessionHost) -> None:
        try:
            async for value in session.events():
                await ws.send(json.dumps(value, separators=(",", ":")))
        except websockets.ConnectionClosed:
            return

    async def _handle(self, ws: Any) -> None:
        if urlsplit(ws.request.path).path != EVENT_PATH:
            await ws.close(1008, f"use {EVENT_PATH}")
            return
        session = SessionHost(
            mode=self.mode,
            backend=self.backend_factory(),
            config=self.config,
            trace_dir=self.trace_dir,
        )
        sender = asyncio.create_task(self._send_events(ws, session), name="skydive-ws-sender")
        try:
            async for raw in ws:
                try:
                    value = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                    session.report_error("client message must be valid JSON")
                    continue
                await session.handle(value)
                if session.closed:
                    break
        except websockets.ConnectionClosed:
            pass
        except Exception:
            logger.exception("WebSocket session failed")
        finally:
            await session.close()
            try:
                await asyncio.wait_for(sender, timeout=3.0)
            except (asyncio.TimeoutError, websockets.ConnectionClosed):
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
            await ws.close()
            logger.info("session %s closed", session.session_id)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def __aenter__(self) -> "EngineServer":
        return await self.start()

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.stop()


def parse_config(values: list[str]) -> dict[str, Any]:
    """Parse CLI ``key=value`` items, using JSON for non-string values."""
    result: dict[str, Any] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"config must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        if not key:
            raise ValueError("config key cannot be empty")
        try:
            result[key] = json.loads(raw)
        except json.JSONDecodeError:
            result[key] = raw
    return result


def _backend_factory(args: argparse.Namespace, config: dict[str, Any]) -> BackendFactory:
    if args.mode == "text":
        if args.backend == "mock":
            return lambda: MockBackend()
        if args.backend != "openai":
            raise ValueError("text mode backend must be openai or mock")
        extra_body = config.get("extra_body", {})
        if config.get("image_max_pixels") is not None:
            mm_kwargs = dict(extra_body.get("mm_processor_kwargs", {}))
            mm_kwargs.setdefault("max_pixels", config["image_max_pixels"])
            extra_body = {**extra_body, "mm_processor_kwargs": mm_kwargs}
        return lambda: OpenAIChatBackend(
            args.base_url,
            args.model,
            max_tokens=int(config.get("max_tokens_per_burst", 96)),
            temperature=float(config.get("temperature", 0.0)),
            top_p=float(config.get("top_p", 1.0)),
            stop=config.get("stop"),
            extra_body=extra_body,
            image_detail=config.get("image_detail"),
            connect_timeout=float(config.get("connect_timeout", 5.0)),
        )
    if args.backend in ("mock", "mock-policy"):
        return lambda: MockPolicyBackend()
    if args.backend == "openpi":
        uri = args.base_url.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
        return lambda: OpenPIWSBackend(uri)
    if args.backend == "http-json":
        return lambda: HTTPJSONBackend(args.base_url)
    raise ValueError("policy mode backend must be mock-policy, openpi, or http-json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SkyDive-Omni full-duplex inference engine")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--trace-dir", default="traces")
    parser.add_argument("--mode", choices=("text", "policy"), default="text")
    parser.add_argument("--backend", choices=("openai", "mock", "openpi", "http-json", "mock-policy"), default="openai")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--config", nargs="*", default=[], metavar="KEY=VALUE")
    return parser


async def _run(args: argparse.Namespace) -> None:
    config = parse_config(args.config)
    server = EngineServer(
        host=args.host,
        port=args.port,
        trace_dir=args.trace_dir,
        mode=args.mode,
        config=config,
        backend_factory=_backend_factory(args, config),
    )
    await server.start()
    try:
        await asyncio.Future()
    finally:
        await server.stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
