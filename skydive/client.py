"""Async client for the SkyDive session protocol."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
import websockets

from .protocol import EVENT_PATH, error_event, monotonic_ms


class ClientSession:
    """A concurrent sender and queued async iterator of server events."""

    def __init__(self, uri: str, *, api_key: str | None = None, sse_retries: int = 3,
                 headers: dict[str, str] | None = None) -> None:
        parts = urlsplit(uri)
        if parts.scheme not in {"http", "https", "ws", "wss"} or not parts.hostname:
            raise ValueError("uri must use http://, https://, ws:// or wss://")
        if sse_retries < 0:
            raise ValueError("sse_retries must be non-negative")
        self._uses_http = parts.scheme in {"http", "https"}
        path = parts.path.rstrip("/")
        if not path or (self._uses_http and not path.endswith(EVENT_PATH)):
            path += EVENT_PATH
        self.uri = urlunsplit(parts._replace(path=path, fragment=""))
        self._headers = dict(headers or {})
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
            self._headers.setdefault("X-OmniDive-Key", api_key)
        self._sse_retries = sse_retries
        self._ws: Any = None
        self._http: httpx.AsyncClient | None = None
        self._session_url: str | None = None
        self._events_url: str | None = None
        self._connect_lock = asyncio.Lock()
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._reader: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[dict[str, Any]] | None = None
        self._started = False
        self._closed = False

    async def connect(self) -> "ClientSession":
        async with self._connect_lock:
            if self._closed:
                raise RuntimeError("client session is closed")
            if self._uses_http:
                if self._http is None:
                    self._http = httpx.AsyncClient(headers=self._headers, timeout=httpx.Timeout(45, connect=10))
            elif self._ws is None:
                self._ws = await websockets.connect(self.uri, max_size=None, additional_headers=self._headers)
                self._reader = asyncio.create_task(self._read_events(), name="skydive-client-reader")
        return self

    async def _raw_sse(self) -> AsyncIterator[str]:
        assert self._http is not None and self._events_url is not None
        last_id: str | None = None
        retry = 2.0
        failures = 0
        while True:
            headers = {"Accept": "text/event-stream", "Accept-Encoding": "identity"}
            if last_id is not None:
                headers["Last-Event-ID"] = last_id
            try:
                async with self._http.stream("GET", self._events_url, headers=headers) as response:
                    response.raise_for_status()
                    if not response.headers.get("content-type", "").startswith("text/event-stream"):
                        raise RuntimeError("events URL did not return an SSE stream")
                    data: list[str] = []
                    event_id: str | None = None
                    async for line in response.aiter_lines():
                        if not line:
                            if data:
                                raw = "\n".join(data)
                                if event_id is None or event_id != last_id:
                                    last_id = event_id if event_id is not None else last_id
                                    failures = 0
                                    yield raw
                            data = []
                            event_id = None
                            continue
                        field, _, value = line.partition(":")
                        value = value.removeprefix(" ")
                        if field == "id" and "\x00" not in value:
                            event_id = value
                        elif field == "data":
                            data.append(value)
                        elif field == "retry" and value.isascii() and value.isdigit() and len(value) <= 8:
                            retry = min(5.0, max(0.01, int(value) / 1000))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {408, 409, 429, 500, 502, 503, 504}:
                    raise
            except httpx.TransportError:
                pass
            if failures >= self._sse_retries:
                raise RuntimeError("events stream disconnected; create a new session")
            failures += 1
            await asyncio.sleep(retry)

    async def _read_events(self) -> None:
        try:
            source = self._raw_sse() if self._uses_http else self._ws
            async for raw in source:
                try:
                    value = json.loads(raw)
                    if not isinstance(value, dict):
                        raise ValueError("not an object")
                except (ValueError, TypeError):
                    value = error_event("server sent invalid JSON", recoverable=False)
                self._events.put_nowait(value)
                event_type = value.get("type")
                fatal = event_type == "error" and not value.get("recoverable", True)
                if self._ready is not None and not self._ready.done():
                    if event_type == "session.ready":
                        self._ready.set_result(value)
                    elif fatal:
                        self._ready.set_exception(RuntimeError(value.get("message", "session rejected")))
                if self._uses_http and (event_type == "trace.summary" or fatal):
                    break
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if self._ready is not None and not self._ready.done():
                self._ready.set_exception(exc)
            elif not self._closed:
                self._events.put_nowait(error_event(str(exc), recoverable=False))
        finally:
            if self._uses_http:
                await source.aclose()
            if self._ready is not None and not self._ready.done():
                self._ready.set_exception(RuntimeError("session stream closed before session.ready"))
            self._events.put_nowait(None)

    async def _send(self, value: dict[str, Any]) -> None:
        await self.connect()
        if self._uses_http:
            if self._session_url is None or self._http is None:
                raise RuntimeError("call start() before sending events")
            response = await self._http.post(self._session_url + "/input", json=value)
            response.raise_for_status()
        else:
            await self._ws.send(json.dumps(value, separators=(",", ":")))

    async def start(self, task: str, *, mode: str = "text", config: dict[str, Any] | None = None) -> dict[str, Any]:
        await self.connect()
        if self._ready is not None:
            raise RuntimeError("session is already starting or started")
        ready = self._ready = asyncio.get_running_loop().create_future()
        payload = {"mode": mode, "task": task, "config": config or {}}
        try:
            if self._http is None:
                await self._send({"type": "session.start", **payload})
            else:
                response = await self._http.post(self.uri, json=payload)
                response.raise_for_status()
                result = response.json()
                sid = result["session_id"]
                if not isinstance(sid, str) or not sid or not sid.isascii() or not sid.replace("-", "").replace("_", "").isalnum():
                    raise ValueError("server returned an invalid session ID")
                parts = urlsplit(self.uri)
                self._session_url = urlunsplit(parts._replace(path=f"{parts.path}/{sid}", query=""))
                events_url = urlsplit(urljoin(self.uri, result["events_url"]))
                if (events_url.scheme, events_url.netloc) != (parts.scheme, parts.netloc):
                    raise ValueError("server returned a cross-origin events URL")
                if not events_url.path.endswith(f"{EVENT_PATH}/{sid}/events"):
                    raise ValueError("server returned an invalid events URL")
                # A gateway may strip its prefix before routing to the app.
                if events_url.path == f"{EVENT_PATH}/{sid}/events":
                    events_url = events_url._replace(path=f"{parts.path}/{sid}/events")
                self._events_url = urlunsplit(events_url)
                self._reader = asyncio.create_task(self._read_events(), name="skydive-client-reader")
            result = await asyncio.wait_for(ready, timeout=60)
        except BaseException:
            ready.cancel()
            if self._session_url is None and (self._reader is None or not self._reader.done()):
                self._ready = None
            raise
        self._started = True
        return result

    async def send_frame(
        self,
        frame_id: int,
        t_capture_ms: int,
        jpeg_bytes: bytes,
        camera: str | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        value: dict[str, Any] = {
            "type": "video.frame",
            "frame_id": frame_id,
            "t_capture_ms": t_capture_ms,
            "data": base64.b64encode(jpeg_bytes).decode("ascii"),
        }
        if camera is not None:
            value["camera"] = camera
        if width is not None:
            value["width"] = width
        if height is not None:
            value["height"] = height
        await self._send(value)

    async def send_state(
        self,
        t_capture_ms: int,
        state: Sequence[float],
        *,
        instruction: str | None = None,
    ) -> None:
        value: dict[str, Any] = {
            "type": "obs.state",
            "t_capture_ms": t_capture_ms,
            "state": [float(item) for item in state],
        }
        if instruction is not None:
            value["instruction"] = instruction
        await self._send(value)

    async def feedback(
        self,
        seq: int,
        *,
        ok: bool = True,
        t_exec_ms: int | None = None,
        dropped: bool = False,
        reason: str = "error",
        queue_empty: bool = False,
    ) -> None:
        if dropped:
            await self._send({"type": "action.dropped", "seq": seq, "reason": reason})
        else:
            await self._send(
                {
                    "type": "action.executed",
                    "seq": seq,
                    "t_exec_ms": monotonic_ms() if t_exec_ms is None else t_exec_ms,
                    "ok": ok,
                    "queue_empty": queue_empty,
                }
            )

    async def interrupt(self, reason: str) -> None:
        await self._send({"type": "interrupt", "reason": reason})

    async def set_task(self, task: str) -> None:
        await self._send({"type": "task.set", "task": task})

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        if not self._closed:
            await self.connect()
        while True:
            value = await self._events.get()
            if value is None:
                return
            yield value

    def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        return self.events()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._http is not None and self._session_url is not None:
                await self._http.delete(self._session_url, timeout=3.0)
            elif self._ws is not None and self._started:
                await self._ws.send('{"type":"session.end"}')
            if self._reader is not None and (self._session_url is not None or self._started):
                await asyncio.wait_for(asyncio.shield(self._reader), timeout=3.0)
        except (asyncio.TimeoutError, websockets.ConnectionClosed, httpx.TransportError):
            pass
        finally:
            if self._reader is None:
                self._events.put_nowait(None)
            elif not self._reader.done():
                self._reader.cancel()
                await asyncio.gather(self._reader, return_exceptions=True)
            if self._http is not None:
                await self._http.aclose()
            if self._ws is not None:
                await self._ws.close()

    async def __aenter__(self) -> "ClientSession":
        return await self.connect()

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()
