"""Incremental parser for SkyDive's line-oriented action DSL."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)
UnknownCallback = Callable[[str], None]

# Key aliases the model may use instead of the canonical chord token. The
# actuator owns the second half of this mapping; normalising here too keeps the
# emitted action canonical for any consumer (executor, tracing, tests).
KEY_ALIASES = {
    "control": "ctrl",
    "ctrl": "ctrl",
    "alt": "alt",
    "option": "alt",
    "shift": "shift",
    "cmd": "meta",
    "command": "meta",
    "super": "meta",
    "meta": "meta",
    "win": "meta",
    "return": "enter",
    "enter": "enter",
    "esc": "escape",
    "escape": "escape",
    "spacebar": "space",
    "del": "delete",
    "pgup": "pageup",
    "pgdn": "pagedown",
    **{f"arrow{k}": k for k in ("left", "right", "up", "down")},
}
# Placeholder tokens the model copies verbatim from an earlier prompt. They are
# never real arguments and must be dropped instead of rejected.
PLACEHOLDER_TOKENS = frozenset(
    {"[hold_ms]", "[hold]", "[ms]", "[duration]", "hold_ms", "[button]", "[count]", "[speed]"}
)
_KEY_FUNCTION = re.compile(r"^(?:chord|keys?|key)\s*\(\s*(.*?)\s*\)$", re.IGNORECASE)


# Restrict wrapping to a complete click coordinate argument. Leave the rest of
# the line to the ordinary button/count validators and preserve the raw input.
_WRAPPED_CLICK = re.compile(
    r"(?:\[\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\]|\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\))(?=\s|$)"
)


def _strip_brackets(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == "[" and token[-1] == "]":
        return token[1:-1].strip()
    return token


def normalize_chord(chord: str) -> str:
    """Canonicalise a key chord: ``Chord(Enter)``/``ENTER``/``cmd+L`` -> ``enter``/``meta+l``.

    Handles the model's ``Chord(...)`` wrapper, case-insensitive ``+``-joined
    chords, bracketed tokens and the modifier aliases. Returns ``""`` for an
    empty chord so callers can reject it explicitly.
    """
    text = _KEY_FUNCTION.sub(lambda match: match.group(1), chord.strip())
    text = _strip_brackets(text)
    parts = [part.strip().lower() for part in text.split("+") if part.strip()]
    return "+".join(KEY_ALIASES.get(part, part) for part in parts)


def rejection_feedback(line: str) -> str:
    """Turn a rejected action line into model-facing repair guidance."""
    cleaned = line.strip()
    suggestion = _suggest_repair(cleaned)
    if suggestion is not None:
        return f"Action rejected: `{cleaned}` — use `{suggestion}`."
    return (
        f"Action rejected: `{cleaned}` — emit one action per line in the documented DSL, "
        "for example `click 400,500`, `key enter`, `type hello` or `done`."
    )


def _suggest_repair(line: str) -> str | None:
    parts = line.split()
    if not parts or parts[0].lower() != "key":
        return None
    tokens = [token for token in parts[1:] if token.strip().lower() not in PLACEHOLDER_TOKENS]
    if not tokens:
        return None
    chord = _key_spelling(tokens[0])
    if not chord:
        return None
    if len(tokens) > 1 and re.fullmatch(r"[+-]?\d+", tokens[1]):
        return f"key {chord} {tokens[1]}"
    return f"key {chord}"


def _key_spelling(chord: str) -> str:
    """Lowercase an unwrapped chord without rewriting modifier aliases, so the
    suggested repair uses the same vocabulary as the prompt examples (``cmd+l``)."""
    text = _KEY_FUNCTION.sub(lambda match: match.group(1), chord.strip())
    text = _strip_brackets(text)
    return "+".join(part.strip().lower() for part in text.split("+") if part.strip())


@dataclass
class Action:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    seq: int | None = None


def _int(value: str) -> int:
    if not re.fullmatch(r"[+-]?\d+", value):
        raise ValueError(f"expected integer, got {value!r}")
    return int(value)


def _xy(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise ValueError(f"expected X,Y, got {value!r}")
    return _int(parts[0]), _int(parts[1])


def _button(value: str) -> str:
    button = value.lower()
    if button not in ("left", "middle", "right"):
        raise ValueError(f"unknown button {value!r}")
    return button


def _speed(value: str) -> str:
    speed = value.lower()
    if speed not in ("slow", "normal", "fast"):
        raise ValueError(f"unknown speed {value!r}")
    return speed


def _strip_comment(line: str) -> str:
    return line.split("#", 1)[0].strip()


def _strip_bullet(line: str) -> str:
    stripped = line.strip()
    for bullet in ("- ", "* ", "• "):
        if stripped.startswith(bullet):
            return stripped[len(bullet) :].lstrip()
    return stripped


def parse_action_line(source: str) -> Action:
    """Parse one complete action line or raise ``ValueError``."""
    raw = _strip_bullet(source)
    literal = source.lstrip()
    for bullet in ("- ", "* ", "• "):
        if literal.startswith(bullet):
            literal = literal[len(bullet) :].lstrip()
            break
    verb = literal.split(None, 1)[0].lower() if literal.strip() else ""
    if verb == "type":
        rest = literal[len(literal.split(None, 1)[0]) :]
        if rest.startswith(" "):
            rest = rest[1:]
        return Action(name="type", args={"text": rest}, raw=literal)

    clean = _strip_comment(raw)
    if not clean:
        raise ValueError("blank or comment-only line")
    parts = clean.split()
    name = parts[0].lower()
    values = parts[1:]

    if name == "move":
        if len(values) not in (1, 2):
            raise ValueError("move expects X,Y [speed]")
        x, y = _xy(values[0])
        args: dict[str, Any] = {"x": x, "y": y, "speed": _speed(values[1]) if len(values) == 2 else "fast"}
    elif name in ("down", "up"):
        if len(values) != 1:
            raise ValueError(f"{name} expects BUTTON")
        args = {"button": _button(values[0])}
    elif name == "click":
        if values and values[0].startswith(("[", "(")):
            rest = clean[len(parts[0]):].lstrip()
            match = _WRAPPED_CLICK.match(rest)
            if match:
                x, y = match.group(1, 2) if match[1] is not None else match.group(3, 4)
                values = [f"{x},{y}", *rest[match.end():].split()]
        if len(values) not in (1, 2, 3):
            raise ValueError("click expects X,Y [BUTTON] [count]")
        x, y = _xy(values[0])
        args = {"x": x, "y": y, "button": "left", "count": 1}
        if len(values) == 2 and re.fullmatch(r"[+-]?\d+", values[1]):
            args["count"] = _int(values[1])
        elif len(values) >= 2:
            args["button"] = _button(values[1])
            if len(values) == 3:
                args["count"] = _int(values[2])
        if args["count"] < 1:
            raise ValueError("click count must be positive")
    elif name == "drag":
        if len(values) not in (2, 3, 4):
            raise ValueError("drag expects X1,Y1 X2,Y2 [BUTTON] [ms]")
        x1, y1 = _xy(values[0])
        x2, y2 = _xy(values[1])
        args = {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "button": "left",
        }
        if len(values) == 3 and re.fullmatch(r"[+-]?\d+", values[2]):
            args["ms"] = _int(values[2])
        elif len(values) >= 3:
            args["button"] = _button(values[2])
            if len(values) == 4:
                args["ms"] = _int(values[3])
    elif name == "scroll":
        if len(values) not in (1, 3) or (len(values) == 3 and values[1].lower() != "at"):
            raise ValueError("scroll expects DY[,DX] [at X,Y]")
        delta = values[0].split(",")
        if len(delta) not in (1, 2):
            raise ValueError("scroll delta must be DY or DY,DX")
        args = {"dy": _int(delta[0]), "dx": _int(delta[1]) if len(delta) == 2 else 0}
        if len(values) == 3:
            args["x"], args["y"] = _xy(values[2])
    elif name == "key":
        if len(values) not in (1, 2):
            raise ValueError("key expects a chord and an optional hold in milliseconds")
        # The model frequently echoes the prompt's optional-argument placeholder
        # as a literal second token; drop it instead of rejecting the line.
        if len(values) == 2 and values[1].strip().lower() in PLACEHOLDER_TOKENS:
            values = values[:1]
        chord = normalize_chord(values[0])
        if not chord:
            raise ValueError("key requires a chord")
        args = {"chord": chord}
        if len(values) == 2:
            args["ms"] = _int(values[1])
    elif name in ("sleep", "wait"):
        if len(values) != 1:
            raise ValueError(f"{name} expects one millisecond value")
        args = {"ms": _int(values[0])}
    elif name == "confirm":
        if len(values) != 2:
            raise ValueError("confirm expects MS X,Y")
        x, y = _xy(values[1])
        args = {"ms": _int(values[0]), "x": x, "y": y}
    elif name == "done":
        text = clean[len(parts[0]) :]
        if text.startswith(" "):
            text = text[1:]
        args = {"text": text} if text else {}
    else:
        raise ValueError(f"unknown action verb {parts[0]!r}")

    for key in ("ms",):
        if key in args and args[key] < 0:
            raise ValueError(f"{name} milliseconds must be non-negative")
    return Action(name=name, args=args, raw=raw)


class ActionParser:
    """Feed arbitrary text deltas and receive actions at line boundaries."""

    def __init__(self, on_unknown: UnknownCallback | None = None) -> None:
        self._buffer = ""
        self._on_unknown = on_unknown or self._log_unknown

    @staticmethod
    def _log_unknown(line: str) -> None:
        logger.warning("ignored unknown action line: %r", line)

    def _parse(self, line: str) -> Action | None:
        stripped = line.strip()
        if stripped.startswith("```"):
            return None
        if not stripped or stripped.startswith("#"):
            return None
        candidate = _strip_bullet(line)
        if not candidate or _strip_comment(candidate) == "" and not candidate.lower().startswith("type"):
            return None
        try:
            return parse_action_line(candidate)
        except ValueError as exc:
            logger.debug("rejected action line %r: %s", candidate, exc)
            self._on_unknown(candidate.strip())
            return None

    def feed(self, chunk: str) -> list[Action]:
        """Consume a text chunk; emit each action as soon as its newline arrives."""
        self._buffer += chunk
        actions: list[Action] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            action = self._parse(line.rstrip("\r"))
            if action is not None:
                actions.append(action)
        return actions

    def flush(self) -> list[Action]:
        """Finish a burst, accepting a trailing complete line without newline."""
        if not self._buffer:
            return []
        line, self._buffer = self._buffer, ""
        action = self._parse(line.rstrip("\r"))
        return [action] if action is not None else []
