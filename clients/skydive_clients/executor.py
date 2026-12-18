"""Full-duplex capture, receive, and paced/cancellable input execution."""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from .actuator import Actuator, UnsupportedAction
from .capture import Capture
from .client import Event, SkyDiveClient, now_ms


def to_pixels(action: Event, coord_space: str, frame_size: tuple[int, int]) -> Event:
    """Convert norm1000 grid positions to frame pixels; other spaces pass through."""
    if coord_space != "norm1000":
        return action
    width, height = frame_size
    args = dict(action["args"])
    for key, size in (("x", width), ("x1", width), ("x2", width), ("y", height), ("y1", height), ("y2", height)):
        if args.get(key) is not None:
            args[key] = int(round(int(args[key]) * size / 1000))
    return {**action, "args": args, "coord_space": "pixel"}


def position_critical(action: Event) -> bool:
    return (action["name"] in {"move", "click", "drag", "confirm"} or
            (action["name"] == "scroll" and action["args"].get("x") is not None))


@dataclass(frozen=True)
class _Queued:
    action: Event
    received_ms: int


class Executor:
    def __init__(self, client: SkyDiveClient, capture: Capture, actuator: Actuator, *,
                 max_obs_age_ms: int = 750, min_action_interval_ms: int = 80,
                 baseline: bool = False, settle_ms: int = 400,
                 record: Callable[[Event], None] | None = None,
                 coord_space: str = "pixel", frame_size: tuple[int, int] = (1280, 720)) -> None:
        self.client, self.capture, self.actuator = client, capture, actuator
        self.max_age, self.interval, self.settle = max_obs_age_ms, min_action_interval_ms, settle_ms
        self.baseline, self.record = baseline, record
        self.coord_space, self.frame_size = coord_space, frame_size
        self._pending: deque[_Queued] = deque()
        self._available = asyncio.Event()
        self._step = asyncio.Event()
        self._step.set()
        self._baseline_frame: int | None = None
        self._accepted = False
        self._cancel_lock = asyncio.Lock()
        self._motion: tuple[Event, asyncio.Task[None]] | None = None
        self._last_start = -min_action_interval_ms

    def _log(self, kind: str, **fields: object) -> None:
        if self.record is not None:
            self.record({"type": kind, "t_ms": now_ms(), **fields})

    async def _send_frames(self) -> str:
        frames = aiter(self.capture)
        try:
            while True:
                if self.baseline:
                    await self._step.wait()
                    self._step.clear()
                try:
                    frame = await anext(frames)
                except StopAsyncIteration:
                    return "capture_exhausted"
                if self.baseline:
                    self._baseline_frame = frame.frame_id
                    self._accepted = False
                await self.client.send_frame(frame)
                if self.record is not None:
                    self._log("frame.sent", frame=frame)
        finally:
            if close := getattr(frames, "aclose", None):
                await close()

    async def _drop(self, action: Event, reason: str, **fields: object) -> None:
        empty = not self._pending
        self._log("action.dropped", seq=action["seq"], name=action["name"], reason=reason,
                  queue_empty=empty, **fields)
        await self.client.dropped(action["seq"], reason, queue_empty=empty)

    async def _receive(self) -> str:
        async for event in self.client.events():
            kind = event["type"]
            if self.record is not None:
                self.record({**event, "t_ms": now_ms()})
            if kind == "actions.cancel":
                await self._cancel(event.get("reason", "server"), event["from_seq"])
            elif kind == "error" and not event.get("recoverable", False):
                return "server_error"
            elif kind == "plan.end" and self.baseline and not self._accepted:
                # A burst can contain only unparseable text or no action. Without
                # another snapshot the stepwise baseline would wait forever.
                await asyncio.sleep(self.settle / 1000)
                self._step.set()
            elif kind == "action":
                if self.baseline:
                    if self._accepted or event["frame_id"] != self._baseline_frame:
                        await self._drop(event, "unsupported", detail="extra baseline action")
                        continue
                    self._accepted = True
                self._pending.append(_Queued(event, now_ms()))
                self._available.set()
        return "disconnected"

    async def _cancel(self, reason: str, from_seq: int | None = None, *, notify: bool = False) -> None:
        async with self._cancel_lock:
            cancelled = [item.action for item in self._pending if
                         from_seq is None or item.action["seq"] >= from_seq]
            self._pending = deque(item for item in self._pending if
                                  from_seq is not None and item.action["seq"] < from_seq)
            # All active motion stops, even if the fence only removes newer queued work.
            if self._motion is not None:
                action, motion = self._motion
                if not motion.done():
                    cancelled.append(action)
                    motion.cancel()
                    stopped = asyncio.gather(motion, return_exceptions=True)
                    try:
                        await asyncio.shield(stopped)
                    except asyncio.CancelledError:
                        await stopped
                        raise
                    if from_seq is not None and action["seq"] < from_seq:
                        # This seq is outside the server's invalidated range.
                        await self.client.executed(action["seq"], self._last_start, False,
                                                   queue_empty=not self._pending)
            for action in cancelled:
                # 'cancelled' isn't a wire drop reason. The cancel/interrupt accounts for
                # invalidated seqs on the server; record the result locally instead.
                self._log("action.cancelled", seq=action["seq"], name=action["name"], reason=reason)
            await self.actuator.release_all()
            if notify:
                self._log("interrupt", reason=reason)
                await self.client.interrupt(reason)
            if self.baseline and (cancelled or (notify and reason != "stale")):
                self._step.set()

    async def interrupt(self, reason: str = "user") -> None:
        """Abort the active action, release held inputs and interrupt the server."""
        await self._cancel(reason, notify=True)

    async def _execute(self) -> str:
        while True:
            if not self._pending:
                self._available.clear()
                await self._available.wait()
                continue
            delay = self._last_start + self.interval - now_ms()
            if delay > 0:
                await asyncio.sleep(delay / 1000)
            async with self._cancel_lock:
                if not self._pending:
                    continue
                entry = self._pending.popleft()
                action = entry.action
                seq, name = action["seq"], action["name"]
                start = now_ms()
                age = start - action["obs_t_capture_ms"]
                stale = position_critical(action) and age > self.max_age
                if not stale:
                    self._last_start = start
                    self._log("action.start", seq=seq, name=name, frame_id=action["frame_id"],
                              t_exec_ms=start, obs_age_ms=age, queue_ms=start - entry.received_ms)
                    motion = asyncio.create_task(self.actuator.execute(to_pixels(action, self.coord_space, self.frame_size)))
                    self._motion = action, motion
            if stale:
                await self._drop(action, "stale", obs_age_ms=age)
                await self.interrupt("stale")
            else:
                try:
                    result, = await asyncio.shield(asyncio.gather(motion, return_exceptions=True))
                finally:
                    if motion.done():
                        self._motion = None
                if isinstance(result, asyncio.CancelledError):
                    continue
                if isinstance(result, (UnsupportedAction, KeyError, TypeError, ValueError)):
                    await self.actuator.release_all()
                    await self._drop(action, "unsupported", detail=str(result))
                elif isinstance(result, Exception):
                    await self.actuator.release_all()
                    await self._drop(action, "error", detail=str(result))
                else:
                    empty = not self._pending
                    self._log("action.executed", seq=seq, name=name, frame_id=action["frame_id"],
                              t_exec_ms=start, ok=True, queue_empty=empty)
                    await self.client.executed(seq, start, True, queue_empty=empty)
                    if name == "done":
                        return "done"
            if self.baseline:
                await asyncio.sleep(self.settle / 1000)
                self._step.set()

    async def run(self, max_seconds: float | None = None) -> str:
        """Run one session. A finite capture may exhaust while feedback is still in flight."""
        recv = asyncio.create_task(self._receive())
        send = asyncio.create_task(self._send_frames())
        actions = asyncio.create_task(self._execute())
        tasks = {recv, send, actions}
        loop = asyncio.get_running_loop()
        deadline = None if max_seconds is None else loop.time() + max_seconds
        try:
            while tasks:
                remaining = None if deadline is None else max(0, deadline - loop.time())
                finished, tasks = await asyncio.wait(tasks, timeout=remaining,
                                                     return_when=asyncio.FIRST_COMPLETED)
                if not finished:
                    return "timeout"
                outcomes = [task.result() for task in finished]
                for outcome in outcomes:
                    if outcome != "capture_exhausted":
                        return outcome
        finally:
            for task in (recv, send, actions):
                task.cancel()
            await asyncio.gather(recv, send, actions, return_exceptions=True)
            if self._motion is not None:
                await self._cancel("session ended")
            else:
                await self.actuator.release_all()
