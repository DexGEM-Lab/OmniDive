"""Continuous OmniDive CUA loop for a user-selected desktop region."""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from .config import config_dir, parse_args
from .controls import Controls, Status, stop_hooks
from .region import GuardedActuator, Rect, Region, Target

if TYPE_CHECKING:
    from skydive_clients.actuator import Actuator
    from skydive_clients.capture import Capture
    from skydive_clients.client import Event
    from .hud import HUD


def warn(message: str) -> None:
    print(f"omnidive-cua: {message}", file=sys.stderr, flush=True)


async def _cancel_tasks(*tasks: asyncio.Task) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def run_session(args: argparse.Namespace, region: Region, factory: Callable[[Rect], Capture],
                      actuator: Actuator, controls: Controls, status: Status,
                      log: Callable[[Event], None], *, stop_path: Path,
                      hud: HUD | None = None) -> str:
    """Own the connection, capture, cancellation, and the single action budget."""
    if args.dry_run or args.self_test:
        raise ValueError("offline modes cannot start an engine session")
    from skydive_clients.executor import Executor
    from .capture_loop import LatestCapture
    from .transport import make_client

    controls.arm_deadline()  # Fallback for direct callers; run() arms after picking, HUD, and activation.
    capture = LatestCapture(factory, region)

    def release_log(event: Event) -> None:
        if not event["ok"]:
            warn(f"could not release held input: {event['detail']}")
        log(event)

    guard = GuardedActuator(actuator, region, allow_type=args.allow_type,
                            allow_keys=args.allow_keys, admit=controls.admit, before=controls.check,
                            release_log=release_log)
    client = make_client(args.transport, args.endpoint, args.api_key, args.task, args.fps)

    def record(event: Event) -> None:
        log(event)
        if event["type"] == "session.ready":
            status.state = "Paused" if controls.paused else "Live"
        if (event["type"] in {"action.executed", "action.dropped", "action.cancelled"} and
                controls.attempts >= controls.max_actions and event["name"] != "done"):
            controls.stop("max_actions")

    async def pauses(executor: Executor) -> None:
        while True:
            await controls.pause_requested.wait()
            controls.pause_requested.clear()
            capture.pause()
            region.forget_observations()
            status.state = "Paused"
            await executor.interrupt("user")
            log({"type": "run.paused"})
            await controls.resume_requested.wait()
            controls.resume_requested.clear()
            controls.paused = False
            capture.resume()
            status.state = "Live"
            log({"type": "run.resumed"})

    async def watch_region(executor: Executor) -> None:
        revision = region.revision
        while True:
            await asyncio.sleep(0.20)
            await region.refresh()
            if region.revision != revision:
                revision = region.revision
                await executor.interrupt("region_changed")

    async def work() -> str:
        async with client:
            # The region actuator validates the original grid (`pixel` here is
            # Executor's pass-through), then maps to the *current observed* rect.
            executor = Executor(client, capture, guard, coord_space="pixel", record=record)
            execution = asyncio.create_task(executor.run())
            producer = asyncio.create_task(capture.produce())
            pause = asyncio.create_task(pauses(executor))
            monitor = asyncio.create_task(watch_region(executor))
            try:
                done, _ = await asyncio.wait({execution, producer, pause, monitor},
                                             return_when=asyncio.FIRST_COMPLETED)
                for task in done - {execution}:
                    task.result()  # Promote a capture/control failure to fail closed.
                return execution.result() if execution in done else "capture_exhausted"
            finally:
                # Finish the interrupt handlers before Executor tears down motion.
                await _cancel_tasks(pause, monitor)
                await _cancel_tasks(execution, producer)
                if executor._pending:  # Executor.run releases idle holds but leaves idle queue entries.
                    await executor._cancel("session ended")

    stop_file = asyncio.create_task(controls.watch_stop_file(stop_path))
    stop = asyncio.create_task(controls.stopped.wait())
    watched: set[asyncio.Task] = {stop}
    if hud is not None:
        hud_job = asyncio.create_task(hud.update())
        watched.add(hud_job)
    await asyncio.sleep(0)  # Honor an existing stop file before even connecting.
    if controls.stopped.is_set():
        await _cancel_tasks(stop_file, *watched)
        return controls.reason or "stopped"
    session = asyncio.create_task(work())
    try:
        remaining = max(0, controls.deadline - asyncio.get_running_loop().time())
        finished, _ = await asyncio.wait(watched | {session}, timeout=remaining,
                                         return_when=asyncio.FIRST_COMPLETED)
        for job in finished - {stop, session}:
            job.result()
        if stop in finished:
            return controls.reason or "stopped"
        if session not in finished:
            controls.stop("timeout")
            return "timeout"
        result = session.result()
        if result == "done" and args.on_done == "wait":
            status.state = "Done (session closed)"
            log({"type": "run.waiting"})
            remaining = max(0, controls.deadline - asyncio.get_running_loop().time())
            finished, _ = await asyncio.wait(watched, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            for job in finished - {stop}:
                job.result()
        return result
    finally:
        # Stop new input first; do not leave an async cleanup alive past the session.
        controls.stop("finished")
        await _cancel_tasks(session, stop_file, *watched)
        if client.summary is not None:
            log(client.summary)
        log({"type": "run.capture_stats", "unsent_replaced": capture.replaced,
             "action_attempts": controls.attempts})


def _desktop(args: argparse.Namespace):
    if args.backend == "x11":
        from .backend_x11 import ScopedX11Actuator, X11Desktop

        for tool in ("xdotool", "xwininfo"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"missing X11 dependency: {tool}")
        desktop = X11Desktop.open(args.display)
        if args.display:
            os.environ["DISPLAY"] = args.display  # Optional pynput uses process environment.
        return desktop, lambda: desktop.window(args.window_title), lambda region, controls: ScopedX11Actuator(
            desktop.display, region, controls.check)
    from .actuator_macos import MacOSActuator
    from .capture_macos import MacOSDesktop

    desktop = MacOSDesktop.open(require_input=True)
    return desktop, lambda: desktop.window(args.window_title), lambda region, controls: MacOSActuator(
        scope=region, monitors=desktop.monitors, before=controls.check)


async def run(args: argparse.Namespace) -> str:
    if args.dry_run:
        from .offline import preview

        return await preview(args, warn)
    from skydive_clients.recorder import Recorder, render_overlay

    controls = Controls(args.max_actions, args.max_seconds)
    stop_path = config_dir() / "STOP"
    if stop_path.exists() or stop_path.is_symlink():
        warn(f"remove {stop_path} before starting another session")
        return "stop_file"
    status = Status()
    desktop, resolve_window, make_actuator = _desktop(args)
    choice = None
    resolve: Callable[[], Awaitable[Target | None]]
    if getattr(args, "pick_window", False) or getattr(args, "pick_window_tty", False):
        warn("loading window picker…")
        from .picker import pick_window

        choice = pick_window(desktop, display=desktop.display, prefer_gui=not args.pick_window_tty)
        warn(f"picked window: {choice.label()} (id={choice.window})")
        resolve = lambda wid=choice.window: desktop.window_by_id(wid)
    elif args.window_title:
        resolve = resolve_window
    else:
        rect = args.region or desktop.desktop
        if not desktop.desktop.encloses(rect):
            raise ValueError(f"region {rect} is outside desktop bounds {desktop.desktop}")

        async def resolve() -> Target:
            return Target(rect)

    region = Region(resolve)
    if (start := await region.refresh()) is None:
        raise ValueError("selected window not found, ambiguous, hidden, or outside desktop bounds")
    # Avoid upscaling; preserve the initial aspect ratio and keep later frames
    # on the same canvas for overlay rendering when a window resizes.
    w, h = start.rect.width, start.rect.height
    scale = min(1, 1280 / max(w, h))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    from .hud import open_hud

    hud = open_hud(controls, status, args.task, desktop.monitors, desktop.display, warn) if args.hud else None
    if args.endpoint.startswith(("http://", "ws://")) and args.api_key:
        warn("plaintext endpoint sends credentials and screenshots without TLS; use loopback, HTTPS, or WSS")
    timeline = args.record / "timeline.jsonl" if args.record else None
    if timeline and timeline.exists():
        if hud:
            hud.close()
        raise ValueError("recording directory already contains timeline.jsonl; choose a fresh path")
    try:
        with Recorder(timeline) if timeline else nullcontext() as recorder:
            def log(event: Event) -> None:
                status.log(event)
                if event["type"] == "action.dropped":
                    warn(f"action #{event['seq']} {event['name']} rejected: "
                         f"{event['reason']} ({event.get('detail', 'see timeline')})")
                if recorder:
                    recorder.log(event)

            def changed() -> None:
                target = region.target
                if hud:
                    hud.place(target.rect if target else None)
                log({"type": "region.changed", "revision": region.revision,
                     "region": str(target.rect) if target else None, "window": target.window if target else None,
                     "hud": str(hud.rect) if hud and hud.rect else None})
                warn(f"capture region: {target.rect if target else 'unavailable'} | "
                     f"HUD: {hud.rect if hud and hud.rect else 'hidden/off'}")

            region.changed = changed
            log({"type": "run.start", "backend": args.backend, "dry_run": args.dry_run, "task": args.task})
            changed()
            # Order matters: pick → HUD → activate → deadline. The Tk HUD would
            # otherwise pull focus back to Python after the target was raised.
            target = region.target
            if args.backend == "macos":
                from .capture_macos import activate_pid

                activate_pid((choice.pid if choice else None) or (target.pid if target else None), warn)
            elif (window := choice.window if choice else (target.window if target else None)) is not None:
                desktop.activate_window(window, warn)
            controls.arm_deadline()
            with stop_hooks(controls, args.hotkey, warn):
                reason = await run_session(args, region, lambda rect: desktop.capture(rect, args.fps, size),
                                           make_actuator(region, controls), controls, status, log,
                                           stop_path=stop_path, hud=hud)
            log({"type": "run.end", "stop_reason": reason})
            frames = recorder.counts["frame.sent"] if recorder else 0
    finally:
        if hud:
            hud.close()
    if timeline and frames:
        if shutil.which("ffmpeg"):
            try:
                await asyncio.to_thread(render_overlay, timeline, timeline.with_name("overlay.mp4"), args.fps)
            except (OSError, ValueError, RuntimeError) as exc:
                warn(f"overlay failed; timeline saved: {exc}")
            except Exception as exc:
                warn(f"overlay failed; timeline saved: {type(exc).__name__}")
        else:
            warn("ffmpeg unavailable; timeline saved without an overlay MP4")
    return reason


def main() -> int:
    import httpx
    from websockets.exceptions import WebSocketException

    args = parse_args()
    os.umask(0o077)
    try:
        if args.doctor:
            from .doctor import doctor

            return doctor(args)
        if args.self_test:
            from .offline import self_test

            return asyncio.run(self_test(args, warn))
        reason = asyncio.run(run(args))
        print(f"Stopped: {reason}" + (f" | recording: {args.record}" if args.record else ""))
        return int(reason in {"disconnected", "server_error", "capture_exhausted", "stop_file_check_error"})
    except (OSError, ValueError, RuntimeError, WebSocketException, httpx.HTTPError, ImportError) as exc:
        warn(str(exc))
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
