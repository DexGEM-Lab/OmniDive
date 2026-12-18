"""Wire-event constructors and client-event validation."""

from __future__ import annotations

import math
import time
from typing import Any

EVENT_PATH = "/v1/skydive/session"
CLIENT_EVENTS = {
    "session.start",
    "video.frame",
    "obs.state",
    "action.executed",
    "action.dropped",
    "interrupt",
    "task.set",
    "session.end",
}
SERVER_EVENTS = {
    "session.ready",
    "frame.stored",
    "plan.start",
    "action.delta",
    "action",
    "plan.end",
    "actions.cancel",
    "policy.chunk",
    "trace.summary",
    "error",
}


def monotonic_ms() -> int:
    """Return the local monotonic clock in integer milliseconds."""
    return time.monotonic_ns() // 1_000_000


def wall_time_ms() -> int:
    """Return the local wall clock in integer milliseconds."""
    return time.time_ns() // 1_000_000


def event(event_type: str, **fields: Any) -> dict[str, Any]:
    """Construct a protocol event."""
    return {"type": event_type, **fields}


def error_event(message: str, *, recoverable: bool = True) -> dict[str, Any]:
    return event("error", message=message, recoverable=recoverable)


def _is_number(value: Any) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require(event_dict: dict[str, Any], name: str, predicate: Any, description: str) -> str | None:
    if name not in event_dict:
        return f"{event_dict['type']} requires {name}"
    if not predicate(event_dict[name]):
        return f"{event_dict['type']}.{name} must be {description}"
    return None


def validate_event(value: Any) -> dict[str, Any] | None:
    """Return an ``error`` event for an invalid client event, else ``None``.

    Validation is deliberately limited to the wire contract. Backend-specific
    config keys are retained and range-checked by the session that consumes them.
    """
    if not isinstance(value, dict):
        return error_event("event must be a JSON object")
    event_type = value.get("type")
    if not isinstance(event_type, str) or event_type not in CLIENT_EVENTS:
        return error_event(f"unknown client event type: {event_type!r}")

    checks: list[str | None] = []
    if event_type == "session.start":
        checks = [
            _require(value, "mode", lambda v: v in ("text", "policy"), '"text" or "policy"'),
            _require(value, "task", lambda v: isinstance(v, str), "a string"),
            _require(value, "config", lambda v: isinstance(v, dict), "an object"),
        ]
    elif event_type == "video.frame":
        checks = [
            _require(value, "frame_id", _is_int, "an integer"),
            _require(value, "t_capture_ms", _is_int, "an integer"),
            _require(value, "data", lambda v: isinstance(v, str) and bool(v), "non-empty base64 data"),
        ]
        if "camera" in value and (not isinstance(value["camera"], str) or not value["camera"]):
            checks.append("video.frame.camera must be a non-empty string")
    elif event_type == "obs.state":
        checks = [
            _require(value, "t_capture_ms", _is_int, "an integer"),
            _require(
                value,
                "state",
                lambda v: isinstance(v, list) and all(_is_number(item) for item in v),
                "an array of finite numbers",
            ),
        ]
        if "instruction" in value and not isinstance(value["instruction"], str):
            checks.append("obs.state.instruction must be a string")
    elif event_type == "action.executed":
        checks = [
            _require(value, "seq", _is_int, "an integer"),
            _require(value, "t_exec_ms", _is_int, "an integer"),
            _require(value, "ok", lambda v: isinstance(v, bool), "a boolean"),
        ]
        if "queue_empty" in value and not isinstance(value["queue_empty"], bool):
            checks.append("action.executed.queue_empty must be a boolean")
    elif event_type == "action.dropped":
        checks = [
            _require(value, "seq", _is_int, "an integer"),
            _require(
                value,
                "reason",
                lambda v: v in ("stale", "unsupported", "error"),
                '"stale", "unsupported", or "error"',
            ),
        ]
    elif event_type == "interrupt":
        checks = [_require(value, "reason", lambda v: isinstance(v, str), "a string")]
    elif event_type == "task.set":
        checks = [_require(value, "task", lambda v: isinstance(v, str), "a string")]

    for check in checks:
        if check is not None:
            return error_event(check)
    return None
