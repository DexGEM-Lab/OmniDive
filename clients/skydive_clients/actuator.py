"""Translate parsed protocol actions into cancellable input steps."""
from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from math import ceil
from typing import TYPE_CHECKING, Any, Protocol

from .client import Event, now_ms

if TYPE_CHECKING:
    from playwright.async_api import CDPSession

Point = tuple[int, int]
BUTTON_NUM = {"left": 1, "middle": 2, "right": 3}
BUTTON_MASK = {"left": 1, "middle": 4, "right": 2}
MODIFIERS = {"alt": 1, "ctrl": 2, "meta": 4, "shift": 8}
XKEY = {"ctrl": "Control_L", "alt": "Alt_L", "shift": "Shift_L", "meta": "Super_L",
        "enter": "Return", "return": "Return", "escape": "Escape", "tab": "Tab",
        "backspace": "BackSpace", "delete": "Delete", "space": "space", "home": "Home",
        "end": "End", "pageup": "Prior", "pagedown": "Next", "left": "Left", "right": "Right",
        "down": "Down", "up": "Up", "insert": "Insert", "capslock": "Caps_Lock",
        "-": "minus", "=": "equal", "[": "bracketleft", "]": "bracketright", "\\": "backslash",
        ";": "semicolon", "'": "apostrophe", ",": "comma", ".": "period", "/": "slash", "`": "grave"}
CDP_SPECIAL = {
    name.lower(): (name, name, code) for name, code in (
        ("Enter", 13), ("Tab", 9), ("Escape", 27), ("Backspace", 8), ("Delete", 46),
        ("Insert", 45), ("Home", 36), ("End", 35), ("PageUp", 33), ("PageDown", 34),
        ("CapsLock", 20), ("ArrowLeft", 37), ("ArrowUp", 38), ("ArrowRight", 39), ("ArrowDown", 40),
        *((f"F{i}", 111 + i) for i in range(1, 13)),
    )
}
CDP_SPECIAL.update({"ctrl": ("Control", "ControlLeft", 17), "alt": ("Alt", "AltLeft", 18),
                    "shift": ("Shift", "ShiftLeft", 16), "meta": ("Meta", "MetaLeft", 91),
                    "space": (" ", "Space", 32)})
TYPE_SLICE_CHARS = 12
TYPE_SLICE_MS = 75
PUNCT = dict(zip("-=[]\\;',./`", zip(
    "_+{}|:\"<>?~", ("Minus", "Equal", "BracketLeft", "BracketRight", "Backslash", "Semicolon",
                    "Quote", "Comma", "Period", "Slash", "Backquote"),
    (189, 187, 219, 221, 220, 186, 222, 188, 190, 191, 192))))
ALIASES = {"control": "ctrl", "super": "meta", "win": "meta", "cmd": "meta", "command": "meta",
           "esc": "escape", "return": "enter", "spacebar": "space", "del": "delete",
           "pgup": "pageup", "pgdn": "pagedown", "option": "alt",
           **{f"arrow{k}": k for k in ("left", "right", "up", "down")}}
# The model sometimes wraps a chord in a function call copied from a prompt
# example (``Chord(Enter)``). Unwrap it before the modifier/keysym mapping.
_KEY_FUNCTION = re.compile(r"^(?:chord|keys?|key)\s*\(\s*(.*?)\s*\)$", re.IGNORECASE)


def normalize_keys(token: str) -> list[str]:
    """Split and canonicalise a chord: ``Chord(Enter)`` and ``CMD+L`` -> keysyms."""
    text = _KEY_FUNCTION.sub(lambda match: match.group(1), token.strip())
    parts = [part.strip().lower() for part in text.split("+") if part.strip()]
    return [ALIASES.get(part, part) for part in parts]


class UnsupportedAction(ValueError):
    pass


class Actuator(Protocol):
    async def execute(self, action: Event) -> None: ...
    async def release_all(self) -> None: ...


@dataclass(frozen=True)
class Step:
    op: str
    args: tuple[Any, ...] = ()


def _steps(action: Event, position: Point) -> Iterable[Step]:
    name, args = action["name"].lower(), action.get("args", {})

    def xy(suffix: str = "") -> Point:
        return int(args[f"x{suffix}"]), int(args[f"y{suffix}"])

    def move(point: Point) -> Step:
        return Step("move", point)

    def pause(ms: float) -> Step:
        return Step("pause", (max(0, ms) / 1000,))

    def glide(start: Point, end: Point, ms: int) -> Iterable[Step]:
        n = max(1, ceil(ms / 20))
        for i in range(1, n + 1):
            if ms > 0:
                yield pause(ms / n)
            yield move(tuple(round(a + (b - a) * i / n) for a, b in zip(start, end)))

    button = args.get("button", "left").lower()
    if button not in BUTTON_NUM:
        raise UnsupportedAction(f"unknown button: {button}")
    if name == "move":
        speed = args.get("speed", "fast").lower()
        if speed not in {"fast", "normal", "slow"}:
            raise UnsupportedAction(f"unknown speed: {speed}")
        yield from glide(position, xy(), {"fast": 0, "normal": 120, "slow": 300}[speed])
    elif name in {"down", "up"}:
        yield Step(name, (button, 1))
    elif name == "click":
        yield move(xy())
        for count in range(1, int(args.get("count", 1)) + 1):
            if count > 1:
                yield pause(45)
            yield Step("down", (button, count))
            yield Step("up", (button, count))
    elif name == "drag":
        yield move(xy("1"))
        yield Step("down", (button, 1))
        yield from glide(xy("1"), xy("2"), int(args.get("ms", 300)))
        yield Step("up", (button, 1))
    elif name == "scroll":
        if args.get("x") is not None:
            yield move(xy())
        yield Step("scroll", (int(args["dy"]), int(args.get("dx", 0))))
    elif name == "key":
        keys = normalize_keys(args["chord"])
        if not keys or not keys[-1] or any(key not in MODIFIERS for key in keys[:-1]):
            raise UnsupportedAction("expected [modifier+]key")
        if len(set(keys)) != len(keys):
            raise UnsupportedAction("duplicate chord keys")
        for key in keys:
            yield Step("keydown", (key,))
        yield pause(args.get("ms", args.get("hold_ms", 0)))
        for key in reversed(keys):
            yield Step("keyup", (key,))
    elif name == "type":
        # Slices give actions.cancel an await point between keystroke groups, so
        # an in-flight type stops mid-way instead of completing atomically.
        for i in range(0, len(args["text"]), TYPE_SLICE_CHARS):
            if i:
                yield pause(TYPE_SLICE_MS)
            yield Step("type", (args["text"][i : i + TYPE_SLICE_CHARS],))
    elif name == "sleep":
        yield pause(args["ms"])
    elif name == "wait":
        yield Step("wait", (args["ms"] if "ms" in args else args["until_ms"],))
    elif name == "confirm":
        yield move(xy())
        yield pause(args["ms"])
    elif name != "done":
        raise UnsupportedAction(f"unknown action: {name}")


def _x11(step: Step, transform: Callable[[Point], Point]) -> Iterable[list[str]]:
    op, args = step.op, step.args
    if op == "move":
        yield ["mousemove", *map(str, transform(args))]
    elif op in {"down", "up"}:
        yield ["mouse" + op, str(BUTTON_NUM[args[0]])]
    elif op in {"keydown", "keyup"}:
        key = args[0]
        if key not in XKEY and not re.fullmatch(r"[a-z0-9_]+", key):
            raise UnsupportedAction(f"invalid X11 keysym: {key}")
        yield [op, XKEY.get(key, key.upper() if key in {f"f{i}" for i in range(1, 36)} else key)]
    elif op == "type":
        yield ["type", "--", args[0]]
    elif op == "scroll":
        for delta, negative, positive in ((args[0], 4, 5), (args[1], 6, 7)):
            if delta:
                yield ["click", "--repeat", str(max(1, round(abs(delta) / 120))),
                       str(negative if delta < 0 else positive)]


def xdotool_commands(action: Event, position: Point = (0, 0),
                     *, transform: Callable[[Point], Point] = lambda p: p) -> list[list[str]]:
    """Pure argv mapping (timing steps are applied by the actuator)."""
    return [cmd for step in _steps(action, position) for cmd in _x11(step, transform)]


@dataclass
class _Inputs:
    position: Point = (0, 0)
    buttons: set[str] = field(default_factory=set)
    keys: dict[str, None] = field(default_factory=dict)

    def update(self, step: Step) -> None:
        op, args = step.op, step.args
        if op == "move":
            self.position = args
        elif op == "down":
            self.buttons.add(args[0])
        elif op == "up":
            self.buttons.discard(args[0])
        elif op == "keydown":
            self.keys[args[0]] = None
        elif op == "keyup":
            self.keys.pop(args[0], None)


def _cdp_key(name: str, modifiers: int) -> tuple[str, str, int]:
    shift = bool(modifiers & MODIFIERS["shift"])
    if name in ("left", "right", "up", "down"):
        name = "arrow" + name
    if name in CDP_SPECIAL:
        return CDP_SPECIAL[name]
    if len(name) == 1:
        if "a" <= name <= "z":
            return (name.upper() if shift else name), "Key" + name.upper(), ord(name.upper())
        if "0" <= name <= "9":
            return (")!@#$%^&*("[int(name)] if shift else name), "Digit" + name, ord(name)
        if name in PUNCT:
            shifted, code, vk = PUNCT[name]
            return (shifted if shift else name), code, vk
    raise UnsupportedAction(f"unknown CDP key: {name}")


def _cdp(step: Step, state: _Inputs) -> tuple[str, Event] | None:
    op, args = step.op, step.args
    modifiers = sum(MODIFIERS.get(k, 0) for k in state.keys)
    if op in {"move", "down", "up", "scroll"}:
        x, y = state.position
        data = {"type": {"move": "mouseMoved", "down": "mousePressed", "up": "mouseReleased",
                         "scroll": "mouseWheel"}[op], "x": x, "y": y, "modifiers": modifiers,
                "buttons": sum(BUTTON_MASK[b] for b in state.buttons)}
        if op in {"down", "up"}:
            data.update(button=args[0], clickCount=args[1])
        elif op == "scroll":
            data.update(deltaY=args[0], deltaX=args[1])
        elif state.buttons:
            # A move while a button is held is a drag step: Chromium reports
            # pointermove with buttons & 1 only when the held button is named.
            data["button"] = "left" if "left" in state.buttons else sorted(state.buttons)[0]
        return "Input.dispatchMouseEvent", data
    if op in {"keydown", "keyup"}:
        key, code, vk = _cdp_key(args[0], modifiers)
        # Chromium requires Enter's character event for implicit form submission.
        char = "\r" if key == "Enter" else key if len(key) == 1 else ""
        text = "" if modifiers & 7 else char
        kind = "keyUp" if op == "keyup" else ("keyDown" if text else "rawKeyDown")
        data = {"type": kind, "key": key, "code": code, "windowsVirtualKeyCode": vk,
                "modifiers": modifiers}
        if kind == "keyDown":
            data.update(text=text, unmodifiedText="\r" if key == "Enter" else _cdp_key(args[0], 0)[0])
        return "Input.dispatchKeyEvent", data
    if op == "type":
        return "Input.insertText", {"text": args[0]}
    return None


def cdp_events(action: Event, position: Point = (0, 0), *,
               buttons: Iterable[str] = ()) -> list[tuple[str, Event]]:
    """Pure CDP event mapping in dispatch order (without timing steps)."""
    state = _Inputs(position, set(buttons))
    result = []
    for step in _steps(action, position):
        state.update(step)
        if event := _cdp(step, state):
            result.append(event)
    return result


class _Actuator:
    def __init__(self) -> None:
        self.state = _Inputs()

    async def execute(self, action: Event) -> None:
        for step in _steps(action, self.state.position):
            if step.op == "pause":
                await asyncio.sleep(step.args[0])
            elif step.op == "wait":
                await asyncio.sleep(max(0, step.args[0] - now_ms()) / 1000)
            else:
                await self._apply(step)

    async def _apply(self, step: Step) -> None:
        raise NotImplementedError

    async def release_all(self) -> None:
        releases = [Step("up", (b, 1)) for b in sorted(self.state.buttons)]
        releases.extend(Step("keyup", (k,)) for k in reversed(self.state.keys))
        error = None
        for step in releases:
            try:
                await self._apply(step)
            except Exception as exc:
                error = error or exc
        if error is not None:
            raise error


class X11Actuator(_Actuator):
    def __init__(self, display: str | None = None, *,
                 region: tuple[int, int, int, int] | None = None,
                 frame_size: Point | None = None) -> None:
        super().__init__()
        if (region is None) != (frame_size is None):
            raise ValueError("region and frame_size must be specified together")
        self.display, self.region, self.frame_size = display, region, frame_size

    def _pixel(self, point: Point) -> Point:
        if self.region is None or self.frame_size is None:
            return point
        x, y = point
        left, top, w, h = self.region
        fw, fh = self.frame_size
        return left + round(x * w / fw), top + round(y * h / fh)

    async def _command(self, argv: list[str], *, output: bool = False) -> bytes:
        env = dict(os.environ, DISPLAY=self.display) if self.display is not None else None
        start = asyncio.create_task(asyncio.create_subprocess_exec(
            "xdotool", *argv, env=env, stdout=asyncio.subprocess.PIPE if output else None))
        proc = None
        try:
            proc = await asyncio.shield(start)
            stdout, _ = await proc.communicate()
        except asyncio.CancelledError:
            # Release input only after the subprocess can no longer inject more events.
            if proc is None:
                proc = await start
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(f"xdotool {argv[0]} exited {proc.returncode}")
        return stdout or b""

    async def execute(self, action: Event) -> None:
        if action["name"].lower() == "move" and action.get("args", {}).get("speed", "fast").lower() != "fast":
            output = await self._command(["getmouselocation", "--shell"], output=True)
            coords = dict(line.split("=", 1) for line in output.decode().splitlines() if "=" in line)
            x, y = int(coords["X"]), int(coords["Y"])
            if self.region is not None and self.frame_size is not None:
                left, top, w, h = self.region
                fw, fh = self.frame_size
                x, y = round((x - left) * fw / w), round((y - top) * fh / h)
            self.state.position = x, y
        await super().execute(action)

    async def _apply(self, step: Step) -> None:
        commands = list(_x11(step, self._pixel))
        if step.op in {"down", "keydown"}:
            self.state.update(step)
        for command in commands:
            await self._command(command)
        self.state.update(step)


class CDPActuator(_Actuator):
    def __init__(self, cdp_session: CDPSession) -> None:
        super().__init__()
        self.cdp = cdp_session

    async def _apply(self, step: Step) -> None:
        # CDP expects post-event buttons/modifiers; retain holds until release ack.
        after = _Inputs(self.state.position, self.state.buttons.copy(), self.state.keys.copy())
        after.update(step)
        event = _cdp(step, after)
        if step.op in {"down", "keydown"}:
            self.state = after
        if event is not None:
            await self.cdp.send(*event)
        self.state = after


class FakeActuator:
    def __init__(self, log: list[Event]) -> None:
        self.log = log
        self.releases = 0

    async def execute(self, action: Event) -> None:
        self.log.append(action)

    async def release_all(self) -> None:
        self.releases += 1
