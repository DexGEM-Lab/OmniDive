"""Run and score a SkyDive computer-use evaluation session."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from collections.abc import Awaitable, Callable
from itertools import repeat
from pathlib import Path
from time import monotonic_ns
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

from .actuator import Actuator, CDPActuator, FakeActuator, X11Actuator
from .capture import Capture, CDPCapture, FakeCapture, X11Capture
from .client import Event, SkyDiveClient, now_ms
from .executor import Executor
from .recorder import Recorder, render_overlay
from .tasks import (data_url, desktop_flow, miniwob, popup_barge_in, reaction_target, scroll_find, slider_track,
                    type_interrupt)

if TYPE_CHECKING:
    from playwright.async_api import Page

URL = "ws://127.0.0.1:8100/v1/skydive/session"
SHOWCASES = {"slider_track": slider_track, "popup_barge_in": popup_barge_in, "scroll_find": scroll_find,
             "type_interrupt": type_interrupt}
INTERRUPTED = {"popup_barge_in": popup_barge_in.SCENE_CHANGE_THRESHOLD,
               "type_interrupt": type_interrupt.SCENE_CHANGE_THRESHOLD}


async def _session(args: argparse.Namespace, capture: Capture, actuator: Actuator, task: str,
                   recorder: Recorder, *, start: Callable[[], Awaitable[object]] | None = None,
                   complete: Callable[[], Awaitable[object]] | None = None) -> Event:
    config = {"max_plan_ahead": 1 if args.baseline else args.max_plan_ahead,
              "max_obs_age_ms": args.max_obs_age_ms, "coord_space": args.coord_space}
    if args.task in INTERRUPTED:
        config["scene_change_threshold"] = INTERRUPTED[args.task]
    if args.baseline:
        config["frames_per_burst"] = 1
        # Window history otherwise overrides frames_per_burst during selection.
        config["window_frames"] = 1
    client = SkyDiveClient(args.url, task, config)
    async with client:
        if start is not None:
            await start()
        stamp = now_ms()
        executor = Executor(client, capture, actuator, baseline=args.baseline, settle_ms=args.settle_ms,
                            max_obs_age_ms=args.max_obs_age_ms, min_action_interval_ms=args.min_action_interval_ms,
                            record=recorder.log, coord_space=args.coord_space,
                            frame_size=(args.width, args.height))
        control = asyncio.create_task(executor.run(args.max_seconds))
        objective = asyncio.create_task(complete()) if complete is not None else None
        try:
            if objective is None:
                reason = await control
            else:
                await asyncio.wait({control, objective}, return_when=asyncio.FIRST_COMPLETED)
                if control.done():
                    reason = control.result()
                else:
                    objective.result()
                    reason = "objective_complete"
        finally:
            tasks = [control] if objective is None else [control, objective]
            for future in tasks:
                if not future.done():
                    future.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        duration = now_ms() - stamp
    if client.summary is not None:
        recorder.log(client.summary)
    return {"stop_reason": reason, "duration_ms": duration}


async def _clock_offset(page: Page) -> tuple[float, float]:
    samples = []
    for _ in range(5):
        start = monotonic_ns() / 1e6
        browser = await page.evaluate("performance.now()")
        end = monotonic_ns() / 1e6
        samples.append(((end - start) / 2, (start + end) / 2 - browser))
    half_rtt, offset = min(samples)
    return offset, half_rtt + 2  # Round-trip bracket, plus integer timestamp/event delivery slack.


async def _browser(args: argparse.Namespace, recorder: Recorder) -> Event:
    from playwright.async_api import async_playwright

    reaction = args.task == "reaction_target"
    showcase = SHOWCASES.get(args.task)
    timed = reaction or showcase is slider_track
    if reaction:
        html = reaction_target.page_html(args.interval, args.targets, args.seed)
        task = reaction_target.TASK
    elif showcase is slider_track:
        html = slider_track.page_html(args.seed, interval_ms=round(args.interval * 1000))
        task = slider_track.task(args.interval)
    elif showcase:
        html, task = showcase.page_html(args.seed), showcase.TASK
    else:
        html = miniwob.page_html(args.micro_task)
        task = miniwob.TASKS[args.micro_task][0]
    async with async_playwright() as driver:
        browser = await driver.chromium.launch()
        try:
            context = await browser.new_context(viewport={"width": args.width, "height": args.height},
                                                device_scale_factor=1)
            page = await context.new_page()
            await page.goto(data_url(html))
            cdp = await context.new_cdp_session(page)
            capture = CDPCapture(cdp, args.fps, snapshots=args.baseline)
            actuator = CDPActuator(cdp)
            offset, uncertainty = await _clock_offset(page)
            recorder.log({"type": "page.clock", "offset_ms": offset, "uncertainty_ms": uncertainty})

            async def start() -> object:
                return await page.evaluate("window.__start()")

            async def complete() -> object:
                field = "finished" if timed else "success"
                return await page.wait_for_function(f"window.__results.{field}", timeout=0)

            timing = await _session(args, capture, actuator, task, recorder, start=start, complete=complete)
            stats = await page.evaluate("window.__snapshot()" if showcase is slider_track or showcase is type_interrupt
                                        else "window.__results")
        finally:
            await browser.close()
    if reaction:
        results = reaction_target.score(stats, recorder.action_starts, recorder.action_finishes,
                                        offset, uncertainty)
        for hit in results["hits"]:
            recorder.log({"type": "reaction.hit", **hit})
        return {**timing, **results, "targets_requested": args.targets,
                "success": results["correct_clicks"] == args.targets, "page_results": stats,
                "success_rate": results["correct_clicks"] / args.targets}
    if showcase is slider_track:
        held = _held_tracking(recorder, stats)
        return {**timing, "seed": args.seed, "page_results": stats, "interval_s": args.interval,
                "success": None, "tracking_fraction": stats["tracking_fraction"],
                "trial_finished": stats["finished"], "registered_drags": stats["drags"], **held}
    time_ms = (stats["finished_ms"] - stats["started_ms"] if stats["success"] else timing["duration_ms"])
    outcome = {**timing, "time_ms": time_ms, "success": stats["success"], "success_rate": float(stats["success"])}
    if showcase:
        outcome.update(seed=args.seed, page_results=stats)
        if args.task in INTERRUPTED:
            outcome["popup_response_ms"] = (stats["responded_ms"] - stats["appeared_ms"]
                                           if stats["responded_ms"] is not None else None)
            outcome.update(_cancels(recorder, offset, stats))
        if showcase is scroll_find:
            started = {e["seq"]: e["name"] for e in recorder.action_starts}
            controls = [started[e["seq"]] for e in recorder.action_finishes
                        if e["type"] == "action.executed" and e["ok"] and e["seq"] in started]
            outcome.update(scroll_actions=controls.count("scroll"),
                           executed_controls=sum(name not in {"sleep", "wait", "done"} for name in controls))
        return outcome
    return {**outcome, "micro_task": args.micro_task, "reward": stats["reward"]}


def _cancels(recorder: Recorder, offset: float, stats: Event) -> Event:
    """Count engine cancellations and the cancel → input-release latency on the client clock."""
    server = [e for e in recorder.cancel_events if e["type"] == "actions.cancel"]
    stops = [e for e in recorder.cancel_events if e["type"] == "action.cancelled"]
    latency = [c["t_ms"] - max(s["t_ms"] for s in server if s["t_ms"] <= c["t_ms"])
               for c in stops if any(s["t_ms"] <= c["t_ms"] for s in server)]
    appeared, responded = stats.get("appeared_ms"), stats.get("responded_ms")
    during = lambda e: appeared is not None and appeared + offset <= e["t_ms"] and (
        responded is None or e["t_ms"] <= responded + offset)
    return {"scene_cancels": sum(e.get("reason") == "scene_change" for e in server),
            "scene_cancels_during_dialog": sum(e.get("reason") == "scene_change" and during(e) for e in server),
            "cancelled_actions": [c["name"] for c in stops],
            "cancel_release_ms": [round(v, 1) for v in latency]}


def _held_tracking(recorder: Recorder, stats: Event) -> Event:
    """Actions per second while the pointer was down: moves dispatched between down and up."""
    starts = sorted((e["t_exec_ms"], e["name"]) for e in recorder.action_starts)
    down = next((t for t, name in starts if name == "down"), None)
    up = next((t for t, name in starts if name == "up" and down is not None and t > down), None)
    if down is None:
        return {"held_moves": 0, "held_move_rate": 0.0}
    span = ((up if up is not None else stats.get("finished_ms") or down + 1000) - down) / 1000
    moves = sum(name == "move" and down < t <= (up or float("inf")) for t, name in starts)
    return {"held_moves": moves, "held_move_rate": round(moves / span, 2) if span > 0 else None}


async def _desktop(args: argparse.Namespace, recorder: Recorder) -> Event:
    import mss  # Loaded only for the opt-in desktop/X11 run.

    display = args.display or os.getenv("DISPLAY")
    if os.getenv("SKYDIVE_IT") != "1" or not display:
        raise ValueError("desktop_flow requires SKYDIVE_IT=1 and DISPLAY (use xvfb-run)")
    with mss.MSS(display=display) as screen:
        region = dict(screen.monitors[0])
    size = (args.width, args.height)
    capture = X11Capture(display, region, args.fps, size, change_threshold=0 if args.baseline else 0.002)
    actuator = X11Actuator(display, region=tuple(region[k] for k in ("left", "top", "width", "height")),
                           frame_size=size)
    with tempfile.TemporaryDirectory(prefix="skydive-desktop-") as temp:
        path = Path(temp) / "answer.txt"
        async with desktop_flow.terminal(display, args.terminal_command):
            async def complete() -> None:
                while not desktop_flow.succeeded(path):
                    await asyncio.sleep(0.05)

            result = await _session(args, capture, actuator, desktop_flow.instruction(path), recorder,
                                    complete=complete)
            success = desktop_flow.succeeded(path)
            if success:
                (args.out / "desktop.txt").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return {**result, "success": success, "success_rate": float(success)}


async def _fake(args: argparse.Namespace, recorder: Recorder) -> Event:
    log: list[Event] = []
    image = Image.new("RGB", (args.width, args.height), "#172338")
    ImageDraw.Draw(image).rectangle((20, 30, 120, 100), fill="#42ea8c")
    capture = FakeCapture(args.frame or repeat(image), fps=args.fps)
    actuator = FakeActuator(log)
    task = reaction_target.TASK if args.task == "reaction_target" else miniwob.TASKS[args.micro_task][0]
    if args.demo_server:
        from .testing import FakeServer, ScriptPeer

        async def script(peer: ScriptPeer, event: Event) -> None:
            if event["type"] == "video.frame" and peer.seq == 0:
                await peer.plan(event, {"name": "click", "args": {"x": 50, "y": 50}, "raw": "click 50,50"})
            elif event["type"] == "video.frame" and peer.seq == 1 and executed:
                await peer.plan(event, {"name": "done"})
            elif event["type"] == "action.executed" and event["seq"] == 1:
                executed.append(True)

        executed: list[bool] = []
        async with FakeServer(script) as server:
            args = argparse.Namespace(**{**vars(args), "url": server.url})
            result = await _session(args, capture, actuator, task, recorder)
    else:
        result = await _session(args, capture, actuator, task, recorder)
    return {**result, "success": None, "action_names": [action["name"] for action in log]}


async def run(args: argparse.Namespace) -> Event:
    args.out.mkdir(parents=True, exist_ok=True)
    timeline = args.out / "timeline.jsonl"
    runner = {"cdp": _browser, "x11": _desktop, "fake": _fake}[args.backend]
    with Recorder(timeline) as recorder:
        recorder.log({"type": "run.start", "task": args.task, "backend": args.backend, "baseline": args.baseline})
        outcome = await runner(args, recorder)
        result = {"task": args.task, "backend": args.backend, "baseline": args.baseline,
                  **recorder.metrics(), **outcome}
        recorder.log({"type": "run.end", **result})
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if result["frames"]:
        await asyncio.to_thread(render_overlay, timeline, args.out / "overlay.mp4", args.fps)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=URL)
    p.add_argument("--task", choices=("reaction_target", "miniwob", "desktop_flow", *SHOWCASES),
                   default="reaction_target")
    p.add_argument("--backend", choices=("cdp", "fake", "x11"), default="cdp")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--max-seconds", type=float, default=30)
    p.add_argument("--max-plan-ahead", type=int, default=2)
    p.add_argument("--max-obs-age-ms", type=int, default=750)
    p.add_argument("--coord-space", choices=("norm1000", "pixel"), default="norm1000",
                   help="coordinate space the model is asked to emit; norm1000 is scaled to pixels by the executor")
    p.add_argument("--min-action-interval-ms", type=int, default=80)
    p.add_argument("--settle-ms", type=int, default=400)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--interval", type=float, help="seconds per reaction target (1.5–4) or slider setpoint (1.2–4)")
    p.add_argument("--targets", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro-task", choices=tuple(miniwob.TASKS), default="click-button")
    p.add_argument("--display", help="X11 display override")
    p.add_argument("--terminal-command", help="X11 terminal argv (shell-style quoting, no shell evaluation)")
    p.add_argument("--frame", type=Path, action="append", help="fake frame file (repeat to replay several)")
    p.add_argument("--demo-server", action="store_true", help="use a local scripted WS peer (fake only)")
    args = p.parse_args(argv)
    if (args.task == "desktop_flow") != (args.backend == "x11"):
        p.error("desktop_flow requires --backend x11, and x11 supports desktop_flow only")
    if args.task in SHOWCASES and args.backend != "cdp":
        p.error("showcase tasks require --backend cdp")
    if (args.demo_server or args.frame) and args.backend != "fake":
        p.error("--demo-server and --frame require --backend fake")
    if args.task == "desktop_flow" and os.getenv("SKYDIVE_IT") != "1":
        p.error("desktop_flow requires SKYDIVE_IT=1; use an isolated xvfb-run display")
    if args.interval is None:
        args.interval = 2.0 if args.task == "slider_track" else 2.5
    low = 1.2 if args.task == "slider_track" else 1.5
    if not (0 < args.fps < float("inf") and 0 < args.max_seconds < float("inf") and
            min(args.width, args.height, args.max_plan_ahead, args.targets) > 0 and
            min(args.max_obs_age_ms, args.min_action_interval_ms, args.settle_ms) >= 0 and low <= args.interval <= 4):
        p.error("invalid rate, timing, dimensions, or task counts")
    return args


def main() -> None:
    args = parse_args()
    result = asyncio.run(run(args))
    print(f"{result['stop_reason']}: success={result['success']} | {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
