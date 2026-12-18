"""Scripted text backend and a tiny OpenAI SSE server for tests and demos."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from typing import Any, AsyncIterator, Callable, Sequence

from ..context import PromptContext
from .base import Burst, Latency, Usage

logger = logging.getLogger(__name__)


class MockBurst:
    def __init__(self, chunks: Sequence[str], delay: float, usage: Usage | None = None) -> None:
        self.chunks = list(chunks)
        self.delay = delay
        self.finish_reason = "stop"
        self.usage = usage or Usage(prompt_tokens=10, completion_tokens=sum(len(c) for c in chunks), cached_tokens=4)
        self.latency = Latency()
        self.error_message: str | None = None
        self._aborted = asyncio.Event()
        self._started = asyncio.Event()
        self._done = False

    def __aiter__(self) -> AsyncIterator[str]:
        return self._iterate()

    async def abort(self) -> None:
        if not self._done:
            self.finish_reason = "abort"
            self._aborted.set()

    async def _iterate(self) -> AsyncIterator[str]:
        started = time.perf_counter()
        self._started.set()
        try:
            for chunk in self.chunks:
                if self.delay:
                    try:
                        await asyncio.wait_for(self._aborted.wait(), timeout=self.delay)
                    except asyncio.TimeoutError:
                        pass
                if self._aborted.is_set():
                    break
                if self.latency.ttft_ms is None:
                    self.latency.ttft_ms = (time.perf_counter() - started) * 1000
                yield chunk
        finally:
            if self._aborted.is_set():
                self.finish_reason = "abort"
            self.latency.total_ms = (time.perf_counter() - started) * 1000
            self._done = True


class MockBackend:
    """Return scripted chunks in order, repeating the final burst if needed."""

    def __init__(
        self,
        script: Sequence[Sequence[str]] | None = None,
        *,
        delay: float = 0.0,
        usage: Usage | None = None,
    ) -> None:
        self.script = [list(burst) for burst in (script or [["done\n"]])]
        self.delay = delay
        self.usage = usage
        self.contexts: list[PromptContext] = []
        self.requests: list[list[dict[str, Any]]] = []
        self.bursts: list[MockBurst] = []

    def start_burst(self, ctx: PromptContext) -> Burst:
        self.contexts.append(ctx)
        self.requests.append(copy.deepcopy(ctx.messages))
        index = min(len(self.bursts), len(self.script) - 1)
        burst = MockBurst(self.script[index], self.delay, self.usage)
        self.bursts.append(burst)
        return burst

    async def aclose(self) -> None:
        for burst in self.bursts:
            await burst.abort()


class FakeModelServer:
    """Small asyncio HTTP server implementing the streaming chat SSE subset."""

    def __init__(
        self,
        scripts: Sequence[Sequence[str]] | None = None,
        *,
        delay: float = 0.0,
        usage: dict[str, Any] | None = None,
        finish_reason: str = "stop",
        respond: Callable[[dict[str, Any]], Sequence[str]] | None = None,
    ) -> None:
        self.scripts = [list(script) for script in (scripts or [["done\n"]])]
        self.respond = respond
        self.delay = delay
        self.usage = usage or {
            "prompt_tokens": 123,
            "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 100},
        }
        self.finish_reason = finish_reason
        self.requests: list[dict[str, Any]] = []
        self.disconnects = 0
        self._server: asyncio.AbstractServer | None = None
        self._request_count = 0
        self._writers: set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("fake model server is not running")
        socket = self._server.sockets[0]
        return f"http://{socket.getsockname()[0]}:{socket.getsockname()[1]}"

    async def start(self) -> "FakeModelServer":
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        return self

    async def aclose(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for writer in list(self._writers):
            writer.close()
        if self._writers:
            await asyncio.gather(*(writer.wait_closed() for writer in self._writers), return_exceptions=True)

    async def __aenter__(self) -> "FakeModelServer":
        return await self.start()

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()

    async def _read_request(self, reader: asyncio.StreamReader) -> dict[str, Any]:
        header_data = await reader.readuntil(b"\r\n\r\n")
        lines = header_data.decode("latin1").split("\r\n")
        method, path, _ = lines[0].split(" ", 2)
        headers = {}
        for line in lines[1:]:
            if line:
                key, value = line.split(":", 1)
                headers[key.lower()] = value.strip()
        body = await reader.readexactly(int(headers.get("content-length", "0")))
        request = json.loads(body or b"{}")
        request["_method"] = method
        request["_path"] = path
        return request

    async def _send(self, writer: asyncio.StreamWriter, payload: dict[str, Any] | str) -> None:
        data = payload if isinstance(payload, str) else json.dumps(payload)
        writer.write(f"data: {data}\r\n\r\n".encode())
        await writer.drain()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        disconnected = False
        self._writers.add(writer)
        try:
            request = await self._read_request(reader)
            self.requests.append(request)
            index = min(self._request_count, len(self.scripts) - 1)
            self._request_count += 1
            chunks = self.respond(request) if self.respond is not None else self.scripts[index]
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            for text in chunks:
                if self.delay:
                    disconnected_reader = asyncio.create_task(reader.read(1))
                    done, _ = await asyncio.wait((disconnected_reader,), timeout=self.delay)
                    if not done:
                        disconnected_reader.cancel()
                        await asyncio.gather(disconnected_reader, return_exceptions=True)
                    else:
                        raise ConnectionError("model client disconnected")
                await self._send(
                    writer,
                    {"choices": [{"delta": {"content": text}, "finish_reason": None}]},
                )
            await self._send(
                writer,
                {"choices": [{"delta": {}, "finish_reason": self.finish_reason}]},
            )
            await self._send(writer, {"choices": [], "usage": self.usage})
            await self._send(writer, "[DONE]")
        except (asyncio.IncompleteReadError, ConnectionError, BrokenPipeError):
            disconnected = True
        except Exception:
            logger.exception("fake model request failed")
        finally:
            if disconnected:
                self.disconnects += 1
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            self._writers.discard(writer)
