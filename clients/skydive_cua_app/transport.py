"""Transport adapters for the existing desktop executor's event and feedback API."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from skydive_clients.client import Event, SkyDiveClient, resolve_ws_proxy
from websockets.asyncio.client import connect

if TYPE_CHECKING:
    from skydive_clients.capture import Frame


def auth_headers(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "X-OmniDive-Key": key} if key else {}


class _DirectConnect(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        return exc  # Don't forward a trial key to a redirected host.


class WSClient(SkyDiveClient):
    def __init__(self, endpoint: str, api_key: str | None, task: str, config: Event) -> None:
        super().__init__(endpoint, task, config, mode="text")
        self._headers = auth_headers(api_key)

    async def __aenter__(self) -> WSClient:
        self._ws = await _DirectConnect(self.url, additional_headers=self._headers,
                                       compression=None, close_timeout=1, open_timeout=5,
                                       proxy=resolve_ws_proxy(self.url))
        try:
            await self._send("session.start", mode=self.mode, task=self.task, config=self.config)
        except BaseException:
            await self._ws.close()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        try:
            await asyncio.wait_for(super().__aexit__(*exc), timeout=2)
        except asyncio.TimeoutError:
            pass


class SSEClient:
    def __init__(self, endpoint: str, api_key: str | None, task: str, config: Event) -> None:
        from skydive.client import ClientSession  # Engine package: keep it off the CLI import path.

        self.session = ClientSession(endpoint, api_key=api_key)
        self.task, self.config = task, config
        self.summary: Event | None = None
        self._drained = False
        self._last_action_seq = -1  # Engine sequence numbers start at zero.

    async def __aenter__(self) -> SSEClient:
        try:
            await self.session.start(self.task, mode="text", config=self.config)
        except BaseException:
            await self.session.close()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.session.close()
        # The executor's reader is already cancelled; capture the final summary
        # produced while DELETE closed the session, without starting a new stream.
        if not self._drained and self.summary is None:
            async def drain() -> None:
                async for _ in self.events():
                    pass

            try:
                await asyncio.wait_for(drain(), timeout=0.5)
            except asyncio.TimeoutError:
                pass

    async def events(self) -> AsyncIterator[Event]:
        async for event in self.session.events():
            if event["type"] == "trace.summary":
                self.summary = event
            if event["type"] == "action":
                seq = event["seq"]
                if seq <= self._last_action_seq:
                    continue  # Never execute a replayed action twice.
                self._last_action_seq = seq
            yield event
        self._drained = True

    async def send_frame(self, frame: Frame) -> None:
        await self.session.send_frame(frame.frame_id, frame.t_capture_ms, frame.jpeg_bytes,
                                      width=frame.width, height=frame.height)

    async def executed(self, seq: int, t_exec_ms: int, ok: bool, *, queue_empty: bool) -> None:
        await self.session.feedback(seq, t_exec_ms=t_exec_ms, ok=ok, queue_empty=queue_empty)

    async def dropped(self, seq: int, reason: str, *, queue_empty: bool) -> None:
        await self.session.feedback(seq, dropped=True, reason=reason)

    async def interrupt(self, reason: str) -> None:
        await self.session.interrupt(reason)


def make_client(transport: str, endpoint: str, api_key: str | None, task: str, fps: float) -> SSEClient | WSClient:
    config = {"coord_space": "norm1000", "max_plan_ahead": 2, "max_obs_age_ms": 750, "max_condition_fps": fps}
    cls = SSEClient if transport == "sse" else WSClient
    return cls(endpoint, api_key, task, config)
