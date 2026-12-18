"""Small scripted WebSocket peer; no engine or GPU required."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from time import time_ns

from websockets.asyncio.server import Server, ServerConnection, serve

from .client import Event

SESSION_PATH = "/v1/skydive/session"


class ScriptPeer:
    def __init__(self, socket: ServerConnection) -> None:
        self.socket = socket
        self.seq = 0
        self.burst = 0

    async def send(self, kind: str, **fields: object) -> None:
        await self.socket.send(json.dumps({"type": kind, **fields}))

    def action(self, frame: Event, name: str, **fields: object) -> Event:
        self.seq += 1
        return {"seq": self.seq, "burst_id": self.burst, "name": name, "args": {}, "raw": name,
                "t_emit_ms": time_ns() // 1_000_000, "frame_id": frame["frame_id"],
                "obs_t_capture_ms": frame["t_capture_ms"], **fields}

    async def plan(self, frame: Event, *script: Event) -> None:
        self.burst += 1
        await self.send("plan.start", burst_id=self.burst, frame_ids=[frame["frame_id"]],
                        t_start_ms=time_ns() // 1_000_000)
        for item in script:
            name = item["name"]
            await self.send("action.delta", burst_id=self.burst, text=item.get("raw", name) + "\n")
            await self.send("action", **self.action(frame, **item))
        await self.send("plan.end", burst_id=self.burst, finish_reason="stop", usage={})


Script = Callable[[ScriptPeer, Event], Awaitable[None]]


class FakeServer:
    def __init__(self, script: Script | None = None, *, port: int = 0) -> None:
        self.script = script
        self.port = port
        self.received: list[Event] = []
        self.server: Server
        self._message = asyncio.Event()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}{SESSION_PATH}"

    async def __aenter__(self) -> FakeServer:
        self.server = await serve(self._handle, "127.0.0.1", self.port, max_size=16 * 1024 * 1024)
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.server.close()
        await self.server.wait_closed()

    async def wait_for(self, kind: str, count: int = 1, timeout: float = 2) -> list[Event]:
        async def messages() -> list[Event]:
            while True:
                found = [event for event in self.received if event["type"] == kind]
                if len(found) >= count:
                    return found
                self._message.clear()
                await self._message.wait()
        return await asyncio.wait_for(messages(), timeout)

    async def _handle(self, socket: ServerConnection) -> None:
        if socket.request.path != SESSION_PATH:
            await socket.close(code=1008, reason="invalid session path")
            return
        peer = ScriptPeer(socket)
        async for raw in socket:
            event = json.loads(raw)
            self.received.append(event)
            self._message.set()
            kind = event["type"]
            if kind == "session.start":
                await peer.send("session.ready", session_id="fake", config=event["config"],
                                server_time_ms=time_ns() // 1_000_000)
            if kind == "video.frame":
                await peer.send("frame.stored", frame_id=event["frame_id"],
                                t_recv_ms=time_ns() // 1_000_000, change_score=1)
            if self.script is not None:
                await self.script(peer, event)
            if kind == "session.end":
                await peer.send("trace.summary", frames=sum(e["type"] == "video.frame" for e in self.received))
                return
