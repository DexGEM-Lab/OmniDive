"""X11 terminal/editor task; use an isolated Xvfb display."""
from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import signal
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

TEXT = "SkyDive desktop flow completed."


def instruction(path: Path) -> str:
    return ("The visible terminal is already open. Use nano to create and save the line "
            f"{TEXT!r} in {str(path)!r}. In the terminal, run nano with that path; "
            "in nano type the line, save with Ctrl+O then Enter, and exit with Ctrl+X. "
            "Use the action DSL: type sends text without Enter; key enter presses Enter; "
            "key ctrl+o and key ctrl+x press the nano shortcuts. Do not use shell echo.")


def succeeded(path: Path) -> bool:
    try:
        return path.read_text(encoding="utf-8").rstrip("\r\n") == TEXT
    except (FileNotFoundError, UnicodeDecodeError):
        return False


@asynccontextmanager
async def terminal(display: str, command: str | None = None) -> AsyncIterator[None]:
    if os.environ.get("SKYDIVE_IT") != "1":
        raise RuntimeError("desktop_flow requires SKYDIVE_IT=1 and an isolated X11 display")
    if command:
        argv = shlex.split(command)
    elif shutil.which("xterm"):
        argv = ["xterm", "-title", "SkyDive Desktop Flow", "-geometry", "90x26+0+0", "-e", "sh"]
    elif shutil.which("alacritty"):
        argv = ["alacritty", "--title", "SkyDive Desktop Flow", "-e", "sh"]
    else:
        raise RuntimeError("install xterm or alacritty, or set --terminal-command")
    env = dict(os.environ, DISPLAY=display, LIBGL_ALWAYS_SOFTWARE="1")
    proc = await asyncio.create_subprocess_exec(*argv, env=env, start_new_session=True)
    try:
        # Xvfb may have no window manager. Explicitly focus the terminal window.
        focus = await asyncio.create_subprocess_exec(
            "xdotool", "search", "--sync", "--onlyvisible", "--pid", str(proc.pid),
            "--limit", "1", "--all", "--name", ".*", "windowfocus", "--sync", "%1",
            env=env, stdout=asyncio.subprocess.DEVNULL)
        try:
            if await asyncio.wait_for(focus.wait(), 5):
                raise RuntimeError("xdotool could not focus the desktop terminal")
        except BaseException:
            if focus.returncode is None:
                try:
                    focus.kill()
                except ProcessLookupError:
                    pass
                await focus.wait()
            raise
        yield
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), 2)
        except asyncio.TimeoutError:
            os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
