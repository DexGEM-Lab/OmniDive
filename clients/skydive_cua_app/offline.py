"""Local-only preview and diagnostics. This module does not open a transport or actuator."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import subprocess
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

from PIL import Image, ImageDraw
from skydive_clients.capture import _Frames
from skydive_clients.client import now_ms

from .config import config_dir
from .controls import Controls, Status, stop_hooks
from .hud import open_hud
from .region import Rect, absolute_action


_SYNTHETIC = Rect(0, 0, 640, 360)


def _synthetic(tick: int) -> Image.Image:
    image = Image.new("RGB", (640, 360), "#142133")
    draw = ImageDraw.Draw(image)
    x = 24 + (tick * 38) % 474
    draw.rectangle((x, 105, x + 102, 218), fill="#67dfb2")
    draw.text((24, 42), f"OmniDive CUA | synthetic frame {tick + 1:04} | no desktop capture", fill="white")
    return image


async def _open_desktop(args: argparse.Namespace):
    if args.backend == "macos":
        from .capture_macos import MacOSDesktop, require_capture_session

        require_capture_session()
        return MacOSDesktop.open()
    from .backend_x11 import X11Desktop

    return X11Desktop.open(args.display)


async def _target_rect(args: argparse.Namespace, desktop) -> Rect:
    if getattr(args, "pick_window", False):
        from .picker import pick_window

        choice = pick_window(desktop, display=desktop.display)
        return choice.rect
    if args.window_title:
        target = await desktop.window(args.window_title)
        if target is None:
            raise ValueError("selected window not found, ambiguous, or not visible")
        return target.rect
    rect = args.region or desktop.desktop
    if not desktop.desktop.encloses(rect):
        raise ValueError(f"region {rect} is outside desktop bounds {desktop.desktop}")
    return rect


def _fallback(warn: Callable[[str], None], exc: Exception) -> None:
    warn(f"no capture display; using synthetic frames ({exc})")


async def preview(args: argparse.Namespace, warn: Callable[[str], None]) -> str:
    """Capture real or synthetic frames, then log an explicitly scripted example plan."""
    controls = Controls(args.max_actions, args.max_seconds)
    controls.arm_deadline()  # Offline preview starts its budget immediately; no picker runs here.
    status = Status()
    status.state = "Offline preview"
    stop_path = config_dir() / "STOP"
    if os.path.lexists(stop_path):
        warn(f"remove {stop_path} before starting another preview")
        return "stop_file"
    timeline = args.record / "timeline.jsonl" if args.record else None
    if timeline:
        timeline.parent.mkdir(parents=True, exist_ok=True)
    desktop = hud = None
    rect = _SYNTHETIC
    sent = tick = 0
    frames = _Frames(threshold=0.002, heartbeat_fps=1, quality=75)
    examples = [("move", {"x": 500, "y": 500}), ("click", {"x": 500, "y": 500})][:args.max_actions]

    with timeline.open("x", encoding="utf-8", buffering=1) if timeline else nullcontext() as output:
        def log(kind: str, **fields) -> None:
            if output is not None:
                output.write(json.dumps({"type": kind, "t_ms": now_ms(), **fields}) + "\n")

        def source_changed() -> None:
            nonlocal frames
            frames = _Frames(threshold=0.002, heartbeat_fps=1, quality=75)
            log("region.changed", region=str(rect), source="desktop" if desktop else "synthetic")
            if hud is not None:
                hud.place(rect if desktop else None)

        async def capture() -> str:
            nonlocal desktop, rect, hud, tick, sent
            try:
                desktop = await _open_desktop(args)
                rect = await _target_rect(args, desktop)
            except Exception as exc:
                _fallback(warn, exc)
                desktop, rect = None, _SYNTHETIC
            if desktop is not None and args.hud:
                hud = open_hud(controls, status, args.task, desktop.monitors, desktop.display, warn)
            source_changed()
            hud_job = asyncio.create_task(hud.update()) if hud else None
            try:
                loop = asyncio.get_running_loop()
                while True:
                    if hud_job and hud_job.done():
                        hud_job.result()
                    if controls.paused:
                        status.state = "Offline preview (paused)"
                        await controls.resume_requested.wait()
                        controls.resume_requested.clear()
                        controls.pause_requested.clear()
                        controls.paused = False
                        status.state = "Offline preview"
                    due = loop.time() + 1 / args.fps
                    stamp = now_ms()
                    if desktop is not None:
                        try:
                            if args.window_title and (current := await _target_rect(args, desktop)) != rect:
                                rect = current
                                source_changed()
                            image = await asyncio.to_thread(desktop.snapshot, rect)
                        except Exception as exc:
                            _fallback(warn, exc)
                            desktop, rect = None, _SYNTHETIC
                            source_changed()
                    if desktop is None:
                        image = _synthetic(tick)
                    tick += 1
                    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                    frame = frames.make(image, stamp)
                    if frame is not None:
                        sent += 1
                        source = "desktop" if desktop else "synthetic"
                        log("frame.would_send", frame_id=sent, t_capture_ms=frame.t_capture_ms,
                            width=frame.width, height=frame.height, change_score=frame.change_score, source=source,
                            **({"data": base64.b64encode(frame.jpeg_bytes).decode("ascii")} if output else {}))
                        status.log({"type": "frame.sent", "frame": frame})  # Display-only metrics.
                        if sent == 1:
                            print(f"Offline: would send frame #{sent} ({frame.width}x{frame.height}, {source})")
                        if sent <= len(examples):
                            name, normalized = examples[sent - 1]
                            action = absolute_action({"name": name, "args": normalized}, rect)
                            status.log({"type": "action", "name": f"Would {name} (example)", "seq": sent})
                            log("action.would_execute", seq=sent, frame_id=sent, name=name,
                                args=action["args"], normalized=normalized, source="local example")
                            print(f"Offline example: would {name} at {action['args']}")
                        if args.max_frames is not None and sent >= args.max_frames:
                            return "max_frames"
                    await asyncio.sleep(max(0, due - loop.time()))
            finally:
                if hud_job:
                    hud_job.cancel()
                    await asyncio.gather(hud_job, return_exceptions=True)

        log("run.start", backend=args.backend, dry_run=True, task=args.task, transport="offline")
        with stop_hooks(controls, False, warn):  # Never install native input hooks in offline mode.
            jobs = [asyncio.create_task(capture()), asyncio.create_task(controls.watch_stop_file(stop_path)),
                    asyncio.create_task(controls.stopped.wait())]
            try:
                remaining = max(0, controls.deadline - asyncio.get_running_loop().time())
                done, _ = await asyncio.wait(jobs, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                reason = controls.reason or (jobs[0].result() if jobs[0] in done else "timeout")
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                if hud:
                    hud.close()
        log("run.end", stop_reason=reason, frames=sent)
    print(f"Offline: {sent} would-send frame(s); no data sent and no input injected")
    return reason


async def self_test(args: argparse.Namespace, warn: Callable[[str], None]) -> int:
    def check(label: str, probe: Callable, *, state: bool = False) -> None:
        try:
            result = probe()
        except Exception as exc:
            warn(f"{label}: unavailable ({exc})")
        else:
            print(f"{label}: " + (("granted" if result else "denied") if state else str(result or "OK")))

    if args.backend == "macos":
        from .actuator_macos import probe_event_construction
        from .capture_macos import accessibility_allowed, screen_recording_allowed

        check("Accessibility (AXIsProcessTrusted)", accessibility_allowed, state=True)
        check("Screen Recording (CGPreflightScreenCaptureAccess)", screen_recording_allowed, state=True)
        check("Quartz event construction (no injection)", probe_event_construction)
    else:
        def xdotool_version() -> str:
            env = dict(os.environ, DISPLAY=args.display) if args.display else None
            return subprocess.check_output(["xdotool", "--version"], env=env, text=True, timeout=2).strip()

        check("xdotool version (no injection)", xdotool_version)

    try:
        desktop = await _open_desktop(args)
        rect = await _target_rect(args, desktop)
        image = await asyncio.to_thread(desktop.snapshot, rect)
    except Exception as exc:
        _fallback(warn, exc)
        image = _synthetic(0)
        print(f"Image: {image.width}x{image.height} px (synthetic); logical desktop/Retina scale unavailable")
    else:
        units = "points" if args.backend == "macos" else "px"
        print(f"Image: {image.width}x{image.height} px; logical region: {rect.width}x{rect.height} {units}; "
              f"scale: {image.width / rect.width:.2f}x × {image.height / rect.height:.2f}x")
    record = args.record or Path("omnidive-selftest")
    record.mkdir(parents=True, exist_ok=True)
    path = record / "selftest.png"
    # Atomic replacement does not write through a pre-existing symlink.
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=record, suffix=".png", delete=False) as file:
        pending = Path(file.name)
        try:
            image.save(file, format="PNG")
            file.flush()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    print(f"Saved {path} (offline; no input injected)")
    return 0
