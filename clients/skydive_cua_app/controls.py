"""Operator controls and observability shared by the HUD and session."""
from __future__ import annotations

import asyncio
import re
import signal
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import monotonic_ns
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


def _monotonic_ms() -> int:
    return monotonic_ns() // 1_000_000


_KEY_DISPLAY_ALIASES = {
    "command": "cmd", "meta": "cmd", "super": "cmd", "win": "cmd",
    "control": "ctrl", "option": "alt", "return": "enter", "esc": "escape",
    "spacebar": "space", "del": "delete", "pgup": "pageup", "pgdn": "pagedown",
    "arrowleft": "left", "arrowright": "right", "arrowup": "up", "arrowdown": "down",
}
_KEY_WRAPPER = re.compile(r"^(?:chord|keys?|key)\s*\(\s*(.*?)\s*\)$", re.IGNORECASE)


def format_chord(raw: str) -> str:
    text = _KEY_WRAPPER.sub(lambda m: m.group(1), raw.strip())
    parts = [part.strip().lower() for part in text.split("+") if part.strip()]
    return "+".join(_KEY_DISPLAY_ALIASES.get(part, part) for part in parts)


def _strip_verb_prefix(name: str, text: str) -> str:
    collapsed = " ".join(text.split())
    if not collapsed:
        return ""
    lower_name = name.lower()
    lower_text = collapsed.lower()
    if lower_text == lower_name:
        return ""
    if lower_text.startswith(lower_name + " "):
        return collapsed[len(name) + 1:].strip()
    return collapsed


def format_action_detail(event: Event) -> str:
    name = " ".join(str(event.get("name") or "").split())
    verb = name.lower()
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    raw = str(event.get("raw") or "")
    if verb == "key":
        chord_src = args.get("chord") or args.get("key") or _strip_verb_prefix("key", raw)
        chord = format_chord(str(chord_src)) if chord_src else ""
        if not chord:
            return ""
        ms = args.get("ms", args.get("hold_ms"))
        return f"{chord} ({ms}ms)" if ms else chord
    if verb == "type":
        text = args.get("text") if "text" in args else _strip_verb_prefix("type", raw)
        return " ".join(str(text or "").split())
    if verb in {"click", "move", "confirm"}:
        parts: list[str] = []
        if args.get("x") is not None and args.get("y") is not None:
            parts.append(f"({args['x']}, {args['y']})")
        if verb == "click":
            button = str(args.get("button") or "left").lower()
            if button != "left":
                parts.append(button)
            count = int(args.get("count", 1))
            if count > 1:
                parts.append(f"x{count}")
        elif verb == "confirm" and args.get("ms") is not None:
            parts.append(f"{args['ms']}ms")
        return " ".join(parts) if parts else _strip_verb_prefix(name, raw)
    if verb == "drag":
        if all(args.get(k) is not None for k in ("x1", "y1", "x2", "y2")):
            return f"({args['x1']}, {args['y1']}) → ({args['x2']}, {args['y2']})"
        return _strip_verb_prefix(name, raw)
    if verb == "scroll":
        parts = []
        if args.get("dy") is not None:
            parts.append(f"dy={args['dy']}")
        if args.get("dx"):
            parts.append(f"dx={args['dx']}")
        if args.get("x") is not None and args.get("y") is not None:
            parts.append(f"at ({args['x']}, {args['y']})")
        return " ".join(parts) if parts else _strip_verb_prefix(name, raw)
    if verb in {"down", "up"}:
        button = str(args.get("button") or "").strip().lower()
        return button or _strip_verb_prefix(name, raw)
    if verb in {"sleep", "wait"}:
        ms = args.get("ms", args.get("until_ms"))
        return f"{ms}ms" if ms is not None else _strip_verb_prefix(name, raw)
    if verb == "done":
        return ""
    return _strip_verb_prefix(name, raw) if raw else ""


def format_action_line(seq: int, name: str, detail: str = "", reason: str | None = None) -> str:
    clean_name = " ".join(name.split())
    if not clean_name:
        return ""
    clean_detail = _strip_verb_prefix(clean_name, detail) if detail else ""
    if clean_name.lower() in {"key", "type"} and not clean_detail:
        return ""
    body = f"{clean_name} {clean_detail}" if clean_detail else clean_name
    suffix = f" [{reason}]" if reason else ""
    return f"#{seq} {body}{suffix}"


class Status:
    def __init__(self, *, clock_ms: Callable[[], int] | None = None) -> None:
        self._clock_ms = clock_ms or _monotonic_ms
        self.state = "Connecting"
        self.frame_latency: int | None = None
        self.last_change: int | None = None
        self.latency: int | None = None
        self.actions: deque[tuple[int, str, str, str | None]] = deque(maxlen=5)
        self.delta = ""
        self.frame_sent: dict[int, int] = {}
        self.frame_changes: dict[int, int] = {}
        self.region_changed = False
        self.frozen = False

    def freeze(self) -> None:
        self.frozen = True
        self.delta = ""

    def action_lines(self) -> list[str]:
        lines = (format_action_line(seq, name, detail, reason)
                 for seq, name, detail, reason in self.actions)
        return [line for line in lines if line]

    def log(self, event: Event) -> None:
        kind = event["type"]
        if kind in {"session.closed", "session.end", "run.waiting", "run.end"}:
            self.freeze()
            return
        if kind == "region.changed":
            if not self.frozen:
                self.frame_latency = self.last_change = self.latency = None
                self.frame_sent.clear()
                self.frame_changes.clear()
                self.region_changed = True
        elif kind == "frame.sent":
            if self.frozen:
                return
            frame = event["frame"]
            now = self._clock_ms()
            self.frame_sent[frame.frame_id] = now
            if len(self.frame_sent) > 256:
                self.frame_sent.pop(next(iter(self.frame_sent)))
            if self.last_change is None or frame.change_score >= 0.002 or self.region_changed:
                self.last_change = now
            self.region_changed = False
            self.frame_changes[frame.frame_id] = self.last_change
            if len(self.frame_changes) > 256:
                self.frame_changes.pop(next(iter(self.frame_changes)))
        elif kind in {"plan.start", "plan.end"}:
            self.delta = ""
        elif kind == "action.delta":
            if not self.frozen:
                self.delta = (self.delta + event.get("text", ""))[-180:]
        elif kind == "action":
            now = self._clock_ms()
            name = " ".join(str(event.get("name") or "").split())
            detail = format_action_detail(event)
            if not self.frozen:
                frame_id = event.get("frame_id")
                if frame_id is not None and (sent := self.frame_sent.get(frame_id)) is not None:
                    self.frame_latency = max(0, now - sent)
            if format_action_line(event["seq"], name, detail):
                self.actions.append((event["seq"], name, detail, None))
            self.delta = ""
            if name.lower() == "done":
                self.freeze()
        elif kind == "action.executed":
            if str(event.get("name") or "").lower() == "done":
                self.freeze()
                return
            if not self.frozen and event.get("name") not in {"done", "sleep", "wait"}:
                if (stamp := self.frame_changes.get(event.get("frame_id"))) is not None:
                    self.latency = max(0, self._clock_ms() - stamp)
        elif kind in {"action.dropped", "action.cancelled"}:
            for i, (seq, name, detail, _reason) in enumerate(self.actions):
                if seq == event["seq"]:
                    self.actions[i] = (seq, name, detail, str(event["reason"]))
                    break

    def text(self) -> str:
        frame_ms = "—" if self.frame_latency is None else f"{self.frame_latency} ms"
        change_ms = "—" if self.latency is None else f"{self.latency} ms"
        return f"{self.state} | Frame → action: {frame_ms} | Change → action: {change_ms}"
