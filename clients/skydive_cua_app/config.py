"""CLI and per-user TOML defaults."""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from .region import parse_rect


DEFAULT_ENDPOINT = os.environ.get("OMNIDIVE_BASE_URL", "http://127.0.0.1:8100")


def config_dir() -> Path:
    return Path.home() / ".config" / "omnidive-cua"


_TYPES = {"endpoint": str, "api_key": str, "window_title": str, "region": str, "fullscreen": bool,
          "pick_window": bool, "pick_window_tty": bool, "backend": str, "display": str, "fps": (int, float),
          "max_seconds": (int, float), "max_actions": int, "hud": bool, "hotkey": bool,
          "on_done": str, "transport": str}


def load_config(path: Path, *, optional: bool = True) -> dict:
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError:
        if optional:
            return {}
        raise
    for key, value in data.items():
        expected = _TYPES.get(key)
        if expected is None:
            raise ValueError(f"unknown config key: {key}")
        if type(value) not in (expected if isinstance(expected, tuple) else (expected,)):
            raise ValueError(f"invalid type for config key: {key}")
    if sum(bool(data.get(key)) for key in ("window_title", "region", "fullscreen", "pick_window",
                                           "pick_window_tty")) > 1:
        raise ValueError("choose only one config region policy")
    return data


_SCHEME_TRANSPORT = {"http": "sse", "https": "sse", "ws": "ws", "wss": "ws"}


def coerce_transport(value: str, requested: str) -> tuple[str, str]:
    """Resolve the endpoint scheme against the requested transport. The docs'
    canonical form (--endpoint https://… --transport ws) works by rewriting the
    scheme: ws accepts http(s):// as ws(s)://, sse accepts ws(s):// back."""
    scheme = urlsplit(value).scheme
    default = _SCHEME_TRANSPORT.get(scheme)
    if default is None:
        raise ValueError("unsupported endpoint scheme; use https:// or http:// for SSE, wss:// or ws:// for WebSocket")
    if requested in ("auto", default):
        return value, default
    rewritten = {"ws": {"http": "ws", "https": "wss"}, "sse": {"ws": "http", "wss": "https"}}.get(requested, {}).get(scheme)
    if rewritten is None:
        raise ValueError(f"--transport {requested} does not support {scheme}://")
    return urlunsplit(urlsplit(value)._replace(scheme=rewritten)), requested


def endpoint_transport(value: str, requested: str = "auto") -> str:
    """Transport for the endpoint, coercing scheme mismatches (see coerce_transport)."""
    return coerce_transport(value, requested)[1]


def endpoint_url(value: str, *, health: bool = False) -> str:
    if urlsplit(value).scheme not in _SCHEME_TRANSPORT:
        raise ValueError("unsupported endpoint scheme; use https:// or http:// for SSE, wss:// or ws:// for WebSocket")
    url = urlsplit(value)
    if not url.hostname or url.username is not None or url.fragment or url.query:
        raise ValueError("endpoint requires a host and cannot contain credentials, query, or fragment")
    _ = url.port  # Validate invalid/out-of-range ports.
    if health:
        scheme = "http" if url.scheme in {"http", "ws"} else "https"
        return urlunsplit((scheme, url.netloc, "/healthz", "", ""))
    return urlunsplit(url._replace(path=url.path.rstrip("/") or "/v1/skydive/session"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    doctor = bool(argv and argv[0] == "doctor")
    if doctor:
        argv.pop(0)
    parser = argparse.ArgumentParser(prog="omnidive-cua" + (" doctor" if doctor else ""),
                                     description="Check desktop and endpoint readiness." if doctor else
                                     "Run OmniDive CUA on a selected screen region. Use 'doctor' to check readiness.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--api-key")
    parser.add_argument("--transport", choices=("auto", "sse", "ws"), help="auto: HTTP(S) uses SSE; WS(S) uses WebSocket")
    parser.add_argument("--backend", choices=("x11", "macos"))
    parser.add_argument("--display")
    parser.add_argument("--hud", action=argparse.BooleanOptionalAction)
    parser.add_argument("--hotkey", action=argparse.BooleanOptionalAction)
    if not doctor:
        parser.add_argument("--task")
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true", help="offline capture and example actions; no input or network")
        mode.add_argument("--self-test", action="store_true", help="offline native capture and no-injection input diagnostics")
        area = parser.add_mutually_exclusive_group()
        area.add_argument("--pick-window", action="store_true", default=None,
                          help="interactively pick a visible window")
        area.add_argument("--pick-window-tty", action="store_true", default=None,
                          help="pick from a numbered window list in the terminal (no Tk)")
        area.add_argument("--window-title", help="exact window title")
        area.add_argument("--region", help="WxH+X+Y")
        area.add_argument("--fullscreen", action="store_true", default=None)
        parser.add_argument("--fps", type=float)
        parser.add_argument("--max-seconds", type=float)
        parser.add_argument("--max-actions", type=int)
        parser.add_argument("--max-frames", type=int, help="stop offline preview after this many would-send frames")
        parser.add_argument("--allow-type", action="store_true")
        parser.add_argument("--allow-keys", action="store_true")
        parser.add_argument("--record", type=Path)
        parser.add_argument("--on-done", choices=("stop", "wait"))
    args = parser.parse_args(argv)
    defaults = {"backend": "macos" if sys.platform == "darwin" else "x11", "hud": True, "hotkey": True,
                "fps": 10, "max_seconds": 10 if getattr(args, "dry_run", False) else 600,
                "max_actions": 200, "on_done": "stop", "transport": "auto"}
    area_keys = ("window_title", "region", "fullscreen", "pick_window", "pick_window_tty")
    try:
        config = load_config(args.config or config_dir() / "config.toml", optional=args.config is None)
        if not doctor and any(getattr(args, k) is not None for k in area_keys):
            for key in area_keys:
                config.pop(key, None)
        env = {k: os.environ[name] for k in ("endpoint", "api_key")
               for name in ("SKYDIVE_" + k.upper(), "OMNIDIVE_" + k.upper()) if name in os.environ}
        for key, value in (defaults | config | env).items():
            if hasattr(args, key) and getattr(args, key) is None:
                setattr(args, key, value)
        if args.backend not in {"x11", "macos"} or (not doctor and args.on_done not in {"stop", "wait"}):
            raise ValueError("invalid backend or on_done setting")
        if args.transport not in {"auto", "sse", "ws"}:
            raise ValueError("transport must be auto, sse, or ws")
        if args.display and args.backend != "x11":
            raise ValueError("--display is X11-only")
        if not doctor:
            offline = args.dry_run or args.self_test
            if offline:
                args.task = args.task or "Offline capture preview"
            else:
                if not args.task or not args.task.strip():
                    raise ValueError("--task is required and must be nonempty for a live session")
                if not args.endpoint:
                    args.endpoint = DEFAULT_ENDPOINT
                args.endpoint, args.transport = coerce_transport(args.endpoint, args.transport)
                args.endpoint = endpoint_url(args.endpoint)
                if not any(getattr(args, k) for k in area_keys):
                    raise ValueError("select --pick-window, --window-title, --region or --fullscreen explicitly or via config")
            if args.max_frames is not None and (not args.dry_run or args.max_frames <= 0):
                raise ValueError("--max-frames must be positive and is only for --dry-run")
            if args.region:
                args.region = parse_rect(args.region)
            if not (math.isfinite(args.fps) and 0 < args.fps <= 60 and math.isfinite(args.max_seconds)
                    and args.max_seconds > 0 and args.max_actions > 0):
                raise ValueError("fps must be in (0, 60]; action/time limits must be positive and finite")
        elif args.endpoint:
            args.endpoint, args.transport = coerce_transport(args.endpoint, args.transport)
            endpoint_url(args.endpoint, health=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.doctor = doctor
    return args
