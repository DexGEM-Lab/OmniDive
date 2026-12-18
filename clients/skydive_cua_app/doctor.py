"""Non-actuating dependency, display, OS permission, and endpoint checks."""
from __future__ import annotations

import argparse
import os
import shutil
from collections.abc import Callable
from typing import Any

from .config import config_dir, endpoint_url
from .transport import auth_headers


def doctor(args: argparse.Namespace) -> int:
    failed = False

    def check(label: str, probe: Callable[[], Any], *, optional: bool = False) -> None:
        nonlocal failed
        try:
            value = probe()
        except Exception as exc:
            print(f"{'WARN' if optional else 'FAIL'} {label}: {exc}")
            failed |= not optional
        else:
            print(f"OK   {label}" + (f": {value}" if value else ""))

    def tool(name: str) -> str:
        path = shutil.which(name)
        if path is None:
            raise RuntimeError(f"{name} not found in PATH")
        return path

    def tk_probe() -> str:
        import tkinter as tk

        root = tk.Tk(screenName=args.display)
        try:
            root.withdraw()
            return str(root.tk.call("info", "patchlevel"))
        finally:
            root.destroy()

    if args.backend == "x11":
        from .backend_x11 import X11Desktop

        def x11_probe() -> str:
            import mss

            desktop = X11Desktop.open(args.display)
            with mss.MSS(display=desktop.display) as screen:
                screen.grab(desktop.monitors[0].mss() | {"width": 1, "height": 1})
            if shutil.which("xdotool"):
                desktop._query("xdotool", "getmouselocation", "--shell")
            return f"{desktop.display}, {desktop.desktop}"

        check("X11 display / screen capture", x11_probe)
        for name in ("xdotool", "xwininfo"):
            check(name, lambda name=name: tool(name))
    else:
        from .capture_macos import MacOSDesktop, check_accessibility, check_screen_recording

        check("Quartz display", lambda: str(MacOSDesktop.open(check_permissions=False).desktop))
        check("Screen Recording permission", check_screen_recording)
        check("Accessibility permission", check_accessibility)
        check("screencapture fallback", lambda: tool("screencapture"))
    if args.hud:
        check("Tk HUD", tk_probe)
    if args.hotkey:
        if args.display:
            os.environ["DISPLAY"] = args.display

        def hotkey_probe() -> str:
            from pynput import keyboard

            if not getattr(keyboard.Listener, "IS_TRUSTED", True):
                raise RuntimeError("global listener is not trusted; check Input Monitoring")
            return "available (HUD and STOP file are the primary stops)"

        check("pynput global Esc", hotkey_probe, optional=True)
    check("ffmpeg overlay", lambda: tool("ffmpeg"), optional=True)

    if args.endpoint:
        import httpx

        def health() -> str:
            url = endpoint_url(args.endpoint, health=True)
            response = httpx.get(url, headers=auth_headers(args.api_key), follow_redirects=False, timeout=5)
            response.raise_for_status()
            if response.json().get("ok") is not True:
                raise RuntimeError("expected {\"ok\":true}")
            return f"{url} (HTTP {response.status_code})"

        check("endpoint health", health)
        print(f"Selected session transport: {args.transport} (/healthz does not open a session)")
    else:
        print("SKIP endpoint health: add --endpoint or set it in config")
    print(f"STOP file: {config_dir() / 'STOP'}")
    return int(failed)
