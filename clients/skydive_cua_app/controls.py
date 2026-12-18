"""Operator controls and observability shared by the HUD and session."""
from __future__ import annotations

import asyncio
import signal
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from skydive_clients.client import Event


class Controls:
    def __init__(self, max_actions: int, max_seconds: float, *,
                 clock: Callable[[], float] | None = None) -> None:
        self.stopped = asyncio.Event()
        self.pause_requested = asyncio.Event()
        self.resume_requested = asyncio.Event()
        self.paused = False
        self.reason: str | None = None
        self.max_seconds = max_seconds
        self.deadline: float | None = None
        self._clock = clock or (lambda: asyncio.get_running_loop().time())
        self.max_actions = max_actions
        self.attempts = 0

    def arm_deadline(self) -> None:
        """Start the wall-clock budget now, after slow interactive setup such as --pick-window."""
        if self.deadline is None:
            self.deadline = self._clock() + self.max_seconds

    def stop(self, reason: str) -> None:
        if not self.stopped.is_set():
            self.reason = reason
            self.stopped.set()

    def pause(self) -> None:
        if not self.paused and not self.stopped.is_set():
            self.paused = True
            self.pause_requested.set()

    def resume(self) -> None:
        # The async pause handler must release and flush before resuming.
        if self.paused and not self.stopped.is_set():
            self.resume_requested.set()

    def check(self) -> None:
        if self.deadline is not None and self._clock() >= self.deadline:
            self.stop("timeout")
        if self.paused or self.stopped.is_set():
            from skydive_clients.actuator import UnsupportedAction

            raise UnsupportedAction("input paused or stopped")

    def admit(self) -> None:
        self.check()
        if self.attempts >= self.max_actions:
            self.stop("max_actions")
            self.check()
        self.attempts += 1

    async def watch_stop_file(self, path: Path) -> None:
        while not self.stopped.is_set():
            try:
                path.lstat()
            except FileNotFoundError:
                await asyncio.sleep(0.05)
            except OSError:
                self.stop("stop_file_check_error")
            else:
                self.stop("stop_file")


def escape_callback(loop: asyncio.AbstractEventLoop, controls: Controls, escape: object) -> Callable:
    def pressed(key: object) -> bool | None:
        if key == escape:
            try:
                loop.call_soon_threadsafe(controls.stop, "escape")
            except RuntimeError:  # Loop already closed.
                pass
            return False
        return None
    return pressed


@contextmanager
def stop_hooks(controls: Controls, use_hotkey: bool, warn: Callable[[str], None]):
    loop = asyncio.get_running_loop()
    signals = []
    listener = None
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, controls.stop, sig.name)
                signals.append(sig)
            except (NotImplementedError, RuntimeError):
                pass
        if use_hotkey:
            try:
                from pynput import keyboard

                listener = keyboard.Listener(on_press=escape_callback(loop, controls, keyboard.Key.esc))
                if not getattr(listener, "IS_TRUSTED", True):
                    warn("global Esc listener does not have OS permission")
                else:
                    listener.start()
            except Exception as exc:
                warn(f"global Esc unavailable ({type(exc).__name__}); use HUD, STOP file, or Ctrl-C")
        yield
    finally:
        if listener is not None:
            listener.stop()
        for sig in signals:
            loop.remove_signal_handler(sig)


class Status:
    def __init__(self) -> None:
        self.state = "Connecting"
        self.last_obs: int | None = None
        self.last_change: int | None = None
        self.latency: int | None = None
        self.actions: deque[tuple[int, str, str]] = deque(maxlen=5)
        self.delta = ""
        self.frame_changes: dict[int, int] = {}
        self.region_changed = False

    def log(self, event: Event) -> None:
        kind = event["type"]
        if kind == "region.changed":
            self.last_obs = self.last_change = self.latency = None
            self.frame_changes.clear()
            self.region_changed = True
        elif kind == "frame.sent":
            frame = event["frame"]
            self.last_obs = frame.t_capture_ms
            if self.last_change is None or frame.change_score >= 0.002 or self.region_changed:
                self.last_change = frame.t_capture_ms
            self.region_changed = False
            self.frame_changes[frame.frame_id] = self.last_change
            if len(self.frame_changes) > 256:
                self.frame_changes.pop(next(iter(self.frame_changes)))
        elif kind == "plan.start":
            self.delta = ""
        elif kind == "action.delta":
            self.delta = (self.delta + event.get("text", ""))[-180:]
        elif kind == "action":
            self.actions.append((event["seq"], str(event["name"]), self.delta.strip()))
            self.delta = ""
        elif kind == "action.executed" and event["name"] not in {"done", "sleep", "wait"}:
            if (stamp := self.frame_changes.get(event["frame_id"])) is not None:
                self.latency = max(0, event["t_exec_ms"] - stamp)
        elif kind in {"action.dropped", "action.cancelled"}:
            for i, (seq, name, delta) in enumerate(self.actions):
                if seq == event["seq"]:
                    self.actions[i] = (seq, f"{name} [{event['reason']}]", delta)
                    break

    def text(self) -> str:
        from skydive_clients.client import now_ms

        age = "—" if self.last_obs is None else f"{max(0, now_ms() - self.last_obs)} ms"
        latency = "—" if self.latency is None else f"{self.latency} ms"
        return f"{self.state}   |   Obs age: {age}   |   Change → action: {latency}"
