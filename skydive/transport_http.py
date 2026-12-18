"""HTTP ingress for the SkyDive protocol. Authentication belongs to the gateway."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import (
    APIRouter,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse, StreamingResponse

from .backends.base import TextActionBackend
from .backends.policy import PolicyBackend
from .protocol import EVENT_PATH, error_event, validate_event
from .session import SessionHost
from .trial_keys import TrialKey

BackendFactory = Callable[[], TextActionBackend | PolicyBackend]
BODY_LIMIT = 8 * 1024 * 1024
# Per-session vision budget bounds: 640x360 minimum, 1024x768 maximum.
IMAGE_BUDGET_MIN = 230400
IMAGE_BUDGET_MAX = 786432
REPLAY_SIZE = 256
SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Content-Encoding": "none",
    "X-Accel-Buffering": "no",
}
_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
# Ignore extensions not consumed by the engine; in particular don't hold
# arbitrary client-supplied blobs in the engine's trace records.
_FIELDS = {
    "video.frame": ("frame_id", "t_capture_ms", "data", "camera", "width", "height",
                    "css_width", "css_height"),
    "obs.state": ("state", "t_capture_ms", "instruction"),
    "action.executed": ("seq", "t_exec_ms", "ok", "queue_empty"),
    "action.dropped": ("seq", "reason"),
    "interrupt": ("reason",),
    "task.set": ("task",),
    "session.end": (),
}


async def read_body(request: Request, limit: int) -> bytes:
    """Bound even chunked requests (don't trust Content-Length alone)."""
    size = request.headers.get("content-length")
    if size is not None:
        try:
            declared = int(size)
        except ValueError:
            raise HTTPException(400, "invalid Content-Length") from None
        if declared > limit:
            raise HTTPException(413, "request body is too large")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "request body is too large")
        body.extend(chunk)
    return bytes(body)


def _finite_number(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


async def _json_body(request: Request, limit: int) -> dict[str, Any]:
    body = await read_body(request, limit)
    return _decode_json(body)


def _decode_json(body: bytes | str) -> dict[str, Any]:
    try:
        value = json.loads(
            body, parse_float=_finite_number, parse_constant=_finite_number
        )
    except (ValueError, RecursionError):
        raise HTTPException(400, "request must contain valid JSON") from None
    if not isinstance(value, dict):
        raise HTTPException(400, "request must be a JSON object")
    return value


def _encode_event(payload: str, event_id: int | None = None) -> bytes:
    prefix = "" if event_id is None else f"id: {event_id}\n"
    return f"{prefix}data: {payload}\n\n".encode()


def _dump(value: dict[str, Any]) -> str:
    return json.dumps(value, separators=(",", ":"))


@dataclass
class _Slot:
    host: SessionHost | None = None
    owner: bytes | None = None
    inputs: asyncio.Lock = field(default_factory=asyncio.Lock)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    replay: deque[tuple[int, str]] = field(
        default_factory=lambda: deque(maxlen=REPLAY_SIZE)
    )
    last_id: int = 0
    last_input: float = field(default_factory=time.monotonic)
    frames: int = 0
    cameras: set[str] = field(default_factory=set)
    streaming: bool = False
    ended: float | None = None
    start_error: str = "invalid session configuration"

    def publish(self, value: dict[str, Any]) -> None:
        if value["type"] == "error":
            self.start_error = value["message"]
        self.last_id += 1
        self.replay.append((self.last_id, _dump(value)))
        self.changed.set()

    def cursor_valid(self, cursor: int) -> bool:
        return cursor <= self.last_id and (
            not self.replay or cursor >= self.replay[0][0] - 1
        )

    async def messages(
        self, cursor: int, keep_alive_s: float
    ) -> AsyncIterator[tuple[int | None, str] | None]:
        while True:
            if not self.cursor_valid(cursor):
                yield (
                    None,
                    _dump(
                        error_event(
                            "event replay window expired; create a new session",
                            recoverable=False,
                        )
                    ),
                )
                return
            if cursor < self.last_id:
                event_id, json_event = self.replay[cursor + 1 - self.replay[0][0]]
                yield event_id, json_event
                cursor = event_id
                continue
            if self.ended is not None:
                return
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), keep_alive_s)
            except asyncio.TimeoutError:
                yield None

    async def events(self, cursor: int, keep_alive_s: float) -> AsyncIterator[bytes]:
        yield b"retry: 2000\n\n"
        async for message in self.messages(cursor, keep_alive_s):
            if message is None:
                yield b": keep-alive\n\n"
            else:
                event_id, payload = message
                yield _encode_event(payload, event_id)


class _SessionStream(StreamingResponse):
    """Hold one reader lease per session, including while ASGI send backpressures."""

    def __init__(self, slot: _Slot, cursor: int, keep_alive_s: float) -> None:
        self.slot = slot
        super().__init__(
            slot.events(cursor, keep_alive_s),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.slot.streaming = False


class HTTPSessions:
    """Replica-local sessions, with bounded replay and short-lived closed-session tails."""

    def __init__(
        self,
        backend_factories: Mapping[str, BackendFactory],
        *,
        config: dict[str, Any] | None = None,
        locked_config: frozenset[str] = frozenset(),
        max_sessions: int | None = None,
        idle_ttl_s: float | None = None,
        max_session_frames: int | None = None,
        max_body_bytes: int = BODY_LIMIT,
        model_ready: Callable[[], bool] | None = None,
        key_is_valid: Callable[[bytes], bool] | None = None,
        keep_alive_s: float = 15,
    ) -> None:
        self.backends = dict(backend_factories)
        self.config = config or {}
        self.locked_config = locked_config
        self.max_sessions = (
            max_sessions
            if max_sessions is not None
            else int(os.getenv("SKYDIVE_MAX_SESSIONS", "4"))
        )
        self.idle_ttl_s = (
            idle_ttl_s
            if idle_ttl_s is not None
            else float(os.getenv("SKYDIVE_IDLE_TTL_S", "120"))
        )
        self.max_session_frames = (
            max_session_frames
            if max_session_frames is not None
            else int(os.getenv("SKYDIVE_MAX_SESSION_FRAMES", "4096"))
        )
        if min(self.max_sessions, self.max_session_frames, max_body_bytes) < 1:
            raise ValueError("session, frame and body limits must be positive")
        if (
            not math.isfinite(self.idle_ttl_s)
            or self.idle_ttl_s <= 0
            or keep_alive_s <= 0
        ):
            raise ValueError(
                "session and keep-alive timeouts must be positive and finite"
            )
        self.max_body_bytes = max_body_bytes
        self.model_ready = model_ready
        self.key_is_valid = key_is_valid
        self.keep_alive_s = keep_alive_s
        self.echo_streams = 0
        self.active: dict[str, _Slot] = {}
        self.ended: OrderedDict[str, _Slot] = OrderedDict()

    @staticmethod
    def _owner(trial: TrialKey | None) -> bytes | None:
        return trial.digest if trial else None

    def get(
        self, sid: str, trial: TrialKey | None, *, include_ended: bool = False
    ) -> _Slot:
        slot = self.active.get(sid)
        if slot is None and include_ended:
            slot = self.ended.get(sid)
        if slot is None or slot.owner != self._owner(trial):
            raise HTTPException(404, "unknown or closed session")
        return slot

    async def create(
        self, payload: dict[str, Any], trial: TrialKey | None = None
    ) -> str:
        mode = payload.get("mode")
        custom = payload.get("config", {})
        sid = payload.get("session_id", uuid.uuid4().hex)
        start = {
            "type": "session.start",
            "mode": mode,
            "task": payload.get("task"),
            "config": custom,
        }
        invalid = validate_event(start)
        if invalid:
            raise HTTPException(400, invalid["message"])
        if mode not in self.backends:
            raise HTTPException(400, f"unsupported mode: {mode}")
        if not isinstance(sid, str) or not _ID.fullmatch(sid):
            raise HTTPException(
                400,
                "session_id must be 1–64 ASCII letters, digits, underscores or hyphens",
            )
        if sid in self.active or sid in self.ended:
            raise HTTPException(409, "session_id unavailable")
        if len(self.active) >= self.max_sessions:
            raise HTTPException(
                429, "session limit reached", headers={"Retry-After": "2"}
            )
        if (
            trial is not None
            and sum(slot.owner == trial.digest for slot in self.active.values())
            >= trial.max_sessions
        ):
            raise HTTPException(
                429, "trial key session limit reached", headers={"Retry-After": "2"}
            )
        if self.model_ready is not None and not self.model_ready():
            raise HTTPException(503, "model is not ready")
        if any(
            key in custom and custom[key] != self.config[key]
            for key in self.locked_config
        ):
            raise HTTPException(
                400, "request overrides a service-managed config setting"
            )
        if isinstance(custom, dict) and "image_max_pixels" in custom:
            try:
                budget = int(custom["image_max_pixels"])
            except (TypeError, ValueError, OverflowError):
                raise HTTPException(
                    400, "image_max_pixels must be an integer number of pixels"
                ) from None
            custom = {**custom, "image_max_pixels": min(max(budget, IMAGE_BUDGET_MIN), IMAGE_BUDGET_MAX)}
        try:
            frames = int(
                custom.get(
                    "max_frames",
                    self.config.get("max_frames", 8 if mode == "text" else 4),
                )
            )
            if not 1 <= frames <= 8:
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(400, "max_frames must be between 1 and 8") from None
        start["config"] = {
            **custom,
            "max_frames": frames,
            "max_frame_pixels": 1920 * 1080,
        }
        backend = self.backends[mode]()
        wire = custom.get("upstream_wire")
        if wire is not None:
            if not isinstance(wire, str) or not hasattr(backend, "configure_wire"):
                raise HTTPException(400, "upstream wire mode is unavailable")
            try:
                backend.configure_wire(wire)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        if mode == "text" and getattr(backend, "session_state_reuse", False) is True:
            # Frame selection remains windowed; the persistent backend owns the
            # full committed upstream prefix and handles its lifetime separately.
            start["config"]["history"] = "window"
        slot = _Slot(owner=self._owner(trial))
        host = slot.host = SessionHost(
            mode=mode,
            backend=backend,
            config=self.config,
            session_id=sid,
            emit=slot.publish,
            retain_frame_data=False,
        )
        self.active[sid] = slot
        try:
            await host.handle(start)
            if not host.started:
                raise HTTPException(400, slot.start_error)
        except BaseException:
            self.active.pop(sid, None)
            await host.close()
            raise
        return sid

    def _retire(self, sid: str, slot: _Slot) -> None:
        slot.host = None
        slot.ended = time.monotonic()
        slot.changed.set()
        self.active.pop(sid, None)
        self.ended[sid] = slot
        while len(self.ended) > max(16, self.max_sessions * 4):
            self.ended.popitem(last=False)

    async def end(self, sid: str, *, idle_before: float | None = None) -> None:
        slot = self.active.get(sid)
        if slot is None:
            if idle_before is not None or sid in self.ended:
                return
            raise HTTPException(404, "unknown session")
        async with slot.inputs:
            if slot.host is None or (
                idle_before is not None and slot.last_input > idle_before
            ):
                return
            await slot.host.handle({"type": "session.end"})
            self._retire(sid, slot)

    async def input(self, sid: str, slot: _Slot, payload: dict[str, Any]) -> int:
        async with slot.inputs:
            host = slot.host
            if host is None:
                raise HTTPException(404, "unknown or closed session")
            try:
                entries = (
                    payload["events"]
                    if "events" in payload and "type" not in payload
                    else [payload]
                )
                if not isinstance(entries, list) or not 1 <= len(entries) <= 32:
                    raise HTTPException(
                        400, "events must be an array of 1–32 client events"
                    )
                events = []
                cameras = set(slot.cameras)
                frames = 0
                for i, entry in enumerate(entries):
                    invalid = validate_event(entry)
                    if invalid:
                        raise HTTPException(400, invalid["message"][:512])
                    kind = entry["type"]
                    if kind == "session.start" or (
                        kind == "session.end" and i != len(entries) - 1
                    ):
                        raise HTTPException(
                            400,
                            "session.start is implicit; session.end must be the final event",
                        )
                    value = {key: entry[key] for key in _FIELDS[kind] if key in entry}
                    if kind == "video.frame":
                        frames += 1
                        camera = value.get("camera", "image")
                        if len(camera) > 64:
                            raise HTTPException(
                                400, "camera must be at most 64 characters"
                            )
                        cameras.add(camera)
                    elif len(json.dumps(value)) > 16384:
                        raise HTTPException(400, "event metadata is too large")
                    events.append({"type": kind, **value})
                if slot.frames + frames > self.max_session_frames or len(cameras) > 4:
                    raise HTTPException(400, "session frame or camera limit reached")
            except HTTPException as exc:
                host.report_error(exc.detail)
                raise
            slot.frames += frames
            slot.cameras = cameras
            slot.last_input = time.monotonic()
            for value in events:
                await host.handle(value)
            slot.last_input = time.monotonic()
            if host.closed:
                self._retire(sid, slot)
            return len(events)

    async def _reap(self) -> None:
        while True:
            await asyncio.sleep(min(self.idle_ttl_s / 2, 5))
            now = time.monotonic()
            for sid, slot in list(self.active.items()):
                if (
                    slot.owner is not None
                    and self.key_is_valid is not None
                    and not self.key_is_valid(slot.owner)
                ):
                    await self.end(sid)
                elif slot.last_input <= now - self.idle_ttl_s:
                    await self.end(sid, idle_before=now - self.idle_ttl_s)
            while self.ended and next(iter(self.ended.values())).ended < now - 30:
                self.ended.popitem(last=False)

    @asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        reaper = asyncio.create_task(self._reap(), name="skydive-http-reaper")
        try:
            yield
        finally:
            reaper.cancel()
            await asyncio.gather(reaper, return_exceptions=True)
            await asyncio.gather(*(self.end(sid) for sid in list(self.active)))
            self.ended.clear()


router = APIRouter()


def _sessions(connection: Request | WebSocket) -> HTTPSessions:
    return connection.app.state.skydive


def _trial(connection: Request | WebSocket) -> TrialKey | None:
    return getattr(connection.state, "trial_key", None)


@router.post(EVENT_PATH, status_code=201)
async def create_session(request: Request) -> dict[str, str]:
    sessions = _sessions(request)
    sid = await sessions.create(
        await _json_body(request, min(65536, sessions.max_body_bytes)), _trial(request)
    )
    prefix = request.scope.get("root_path", "").rstrip("/")
    return {
        "session_id": sid,
        "events_url": f"{prefix}{EVENT_PATH}/{sid}/events",
        "protocol": "sse",
    }


@router.post(EVENT_PATH + "/{sid}/input", status_code=202)
async def post_input(request: Request, sid: str) -> dict[str, int]:
    sessions = _sessions(request)
    slot = sessions.get(sid, _trial(request))
    try:
        payload = await _json_body(request, sessions.max_body_bytes)
    except HTTPException as exc:
        if slot.host is not None:
            slot.host.report_error(exc.detail)
        raise
    return {"accepted": await sessions.input(sid, slot, payload)}


@router.get(EVENT_PATH + "/{sid}/events", response_class=StreamingResponse)
async def get_events(request: Request, sid: str) -> StreamingResponse:
    sessions = _sessions(request)
    slot = sessions.get(sid, _trial(request), include_ended=True)
    raw = request.headers.get("Last-Event-ID")
    if raw is not None and not re.fullmatch(r"[0-9]{1,20}", raw):
        raise HTTPException(400, "invalid Last-Event-ID")
    cursor = (
        int(raw) if raw is not None else (slot.replay[0][0] - 1 if slot.replay else 0)
    )
    if not slot.cursor_valid(cursor):
        raise HTTPException(410, "event replay window expired; create a new session")
    if slot.streaming:
        raise HTTPException(409, "an events stream is already attached")
    slot.streaming = True
    return _SessionStream(slot, cursor, sessions.keep_alive_s)


@router.delete(EVENT_PATH + "/{sid}", status_code=204)
async def delete_session(request: Request, sid: str):
    """No return annotation: a string 'None' from __future__ annotations is read
    as a response model by some FastAPI/Python combinations and rejected on 204."""
    sessions = _sessions(request)
    sessions.get(sid, _trial(request), include_ended=True)
    await sessions.end(sid)


async def _receive(ws: WebSocket, limit: int) -> bytes | str:
    message = await ws.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    data = message.get("text")
    data = data if data is not None else message.get("bytes", b"")
    if len(data.encode() if isinstance(data, str) else data) > limit:
        raise HTTPException(413, "message is too large")
    return data


@router.websocket(EVENT_PATH)
async def websocket_session(ws: WebSocket) -> None:
    sessions = _sessions(ws)
    trial = _trial(ws)
    await ws.accept()
    sid = None
    tasks = []
    try:
        start = _decode_json(
            await asyncio.wait_for(
                _receive(ws, min(65536, sessions.max_body_bytes)), 10
            )
        )
        if start.get("type") != "session.start":
            raise HTTPException(400, "session.start must be the first event")
        sid = await sessions.create(start, trial)
        slot = sessions.get(sid, trial)
        slot.streaming = True

        async def send_events() -> None:
            async for message in slot.messages(0, sessions.keep_alive_s):
                if message is not None:
                    await ws.send_text(message[1])

        async def receive_events() -> None:
            while True:
                try:
                    value = _decode_json(await _receive(ws, sessions.max_body_bytes))
                except HTTPException as exc:
                    if slot.host is not None:
                        slot.host.report_error(exc.detail)
                    continue
                try:
                    await sessions.input(sid, slot, value)
                except HTTPException:
                    # The shared dispatcher has already reported this on the stream.
                    pass

        tasks = [
            asyncio.create_task(send_events()),
            asyncio.create_task(receive_events()),
        ]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        await ws.close()
    except (WebSocketDisconnect, OSError):
        pass
    except (HTTPException, asyncio.TimeoutError) as exc:
        code = 1013 if getattr(exc, "status_code", None) == 429 else 1008
        detail = getattr(exc, "detail", "no session.start within 10 seconds")
        await ws.send_json(error_event(detail, recoverable=False))
        await ws.close(code)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if sid is not None:
            slot.streaming = False
            await sessions.end(sid)


class _EchoStream(StreamingResponse):
    def __init__(
        self, sessions: HTTPSessions, trial: TrialKey | None, header_names: list[str]
    ) -> None:
        self.sessions = sessions
        self.header_names = header_names
        super().__init__(
            self._echo(trial), media_type="text/event-stream", headers=SSE_HEADERS
        )

    async def _echo(self, trial: TrialKey | None) -> AsyncIterator[bytes]:
        yield b"retry: 2000\n\n"
        yield _encode_event(
            _dump(
                {"type": "echo", "transport": "sse", "header_names": self.header_names}
            )
        )
        while True:
            await asyncio.sleep(self.sessions.keep_alive_s)
            if not _echo_key_valid(self.sessions, trial):
                return
            yield b": keep-alive\n\n"

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.sessions.echo_streams -= 1


def _echo_key_valid(sessions: HTTPSessions, trial: TrialKey | None) -> bool:
    return (
        trial is None
        or sessions.key_is_valid is None
        or sessions.key_is_valid(trial.digest)
    )


@router.get("/v1/skydive/echo", response_class=StreamingResponse)
async def sse_echo(request: Request) -> StreamingResponse:
    sessions = _sessions(request)
    if sessions.echo_streams >= 2:
        raise HTTPException(
            429, "echo stream limit reached", headers={"Retry-After": "2"}
        )
    sessions.echo_streams += 1
    return _EchoStream(sessions, _trial(request), sorted(request.headers.keys()))


@router.websocket("/v1/skydive/echo")
async def websocket_echo(ws: WebSocket) -> None:
    sessions = _sessions(ws)
    trial = _trial(ws)
    if sessions.echo_streams >= 2:
        await ws.close(1013)
        return
    sessions.echo_streams += 1
    try:
        await ws.accept()
        while _echo_key_valid(sessions, trial):
            try:
                value = await asyncio.wait_for(
                    _receive(ws, 65536), sessions.keep_alive_s
                )
            except asyncio.TimeoutError:
                await ws.send_json({"type": "keep-alive"})
                continue
            if isinstance(value, str):
                await ws.send_text(value)
            else:
                await ws.send_bytes(value)
        await ws.close(1008)
    except HTTPException:
        await ws.close(1009)
    except (WebSocketDisconnect, OSError):
        pass
    finally:
        sessions.echo_streams -= 1


@router.get("/healthz")
async def health(request: Request) -> Any:
    sessions = _sessions(request)
    result = {"ok": True, "sessions": len(sessions.active)}
    if sessions.model_ready is not None:
        ready = sessions.model_ready()
        result.update(ok=ready, model_ready=ready)
        return JSONResponse(result, status_code=200 if ready else 503)
    return result


def create_http_app(sessions: HTTPSessions) -> FastAPI:
    """Run the router standalone; other ingresses can install it on their own app."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with sessions.lifespan():
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.skydive = sessions
    app.include_router(router)
    return app
