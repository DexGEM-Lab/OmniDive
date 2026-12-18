"""Full-duplex text and policy session state machines."""

from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import logging
import math
import time
import uuid
from collections.abc import Callable
from typing import Any, AsyncIterator

from .backends.base import Burst, TextActionBackend
from .backends.policy import PolicyBackend, PolicyObservation
from .context import DEFAULT_SYSTEM_PROMPT, PromptContext
from .framestore import FrameStore, StoredFrame
from .fovea import FALLBACK_CSS_SIZE, FOVEA_COORDINATES, FOVEA_PROMPT, PRIMARY_CSS_SIZE, make_fovea_crop
from .parsers.actions import Action, ActionParser, rejection_feedback
from .preemption import admit_preemption, remaining_decode_ms
from .protocol import error_event, event, monotonic_ms, validate_event, wall_time_ms
from .tracing import Tracer

logger = logging.getLogger(__name__)
Emit = Callable[[dict[str, Any]], None]
TraceNote = Callable[..., None]

DEFAULT_TEXT_CONFIG: dict[str, Any] = {
    "max_frames": 32,
    "max_condition_fps": None,
    "frames_per_burst": 1,
    "max_plan_ahead": 2,
    "max_tokens_per_burst": 96,
    "max_obs_age_ms": 750,
    "history": "append",
    "window_frames": 4,
    "window_actions": 20,
    "image_max_pixels": None,
    "image_detail": None,
    "coord_space": "pixel",
    "scene_change_threshold": None,
    "repeat_break_change_threshold": 0.0,
    "repeat_break_min_repeats": 2,
    "repeat_break_tolerance": 2,
    "visual_preemption": "admission",
    "preempt_remaining_ms": None,
    "decode_ms_per_token": 3.0,
    "assume_feedback": False,
    "feedback_timeout_ms": 1000,
    "fovea": False,
    "fovea_crop_width": PRIMARY_CSS_SIZE[0],
    "fovea_crop_height": PRIMARY_CSS_SIZE[1],
    "fovea_retina_scale": None,
    "fovea_max_pixels": 230400,
    "fovea_radius_px": 64,
}
DEFAULT_POLICY_CONFIG: dict[str, Any] = {"exec_horizon": None, "max_inflight": 1, "max_frames": 4}


class EventStream:
    def __init__(self, emit: Emit | None = None) -> None:
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._external_emit = emit

    def _emit(self, value: dict[str, Any]) -> None:
        if self._external_emit is None:
            self._events.put_nowait(value)
        else:
            self._external_emit(value)

    def _end_events(self) -> None:
        if self._external_emit is None:
            self._events.put_nowait(None)

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        if self._external_emit is not None:
            raise RuntimeError("events are owned by the session dispatcher")
        while True:
            value = await self._events.get()
            if value is None:
                return
            yield value


class TextSession(EventStream):
    """Overlap frame ingestion and short action-generation bursts."""

    def __init__(
        self,
        backend: TextActionBackend,
        task: str,
        config: dict[str, Any] | None = None,
        *,
        emit: Emit | None = None,
        trace_note: TraceNote | None = None,
    ) -> None:
        super().__init__(emit)
        self.backend = backend
        self.config = copy.deepcopy(DEFAULT_TEXT_CONFIG)
        self.config.update(config or {})
        if self.config["history"] not in ("append", "window"):
            raise ValueError("history must be append or window")
        if self.config["frames_per_burst"] not in (1, 2):
            raise ValueError("frames_per_burst must be 1 or 2")
        if self.config["max_plan_ahead"] < 1:
            raise ValueError("max_plan_ahead must be positive")
        if int(self.config["max_tokens_per_burst"]) < 1:
            raise ValueError("max_tokens_per_burst must be positive")
        if int(self.config["window_frames"]) < 1:
            raise ValueError("window_frames must be positive")
        if self.config["coord_space"] not in ("pixel", "norm1000"):
            raise ValueError("coord_space must be 'pixel' or 'norm1000'")
        if type(self.config["fovea"]) is not bool:
            raise ValueError("fovea must be a boolean")
        for key in ("fovea_crop_width", "fovea_crop_height"):
            if type(self.config[key]) is not int or not 1 <= self.config[key] <= 1920:
                raise ValueError(f"{key} must be an integer between 1 and 1920")
        if (type(self.config["fovea_max_pixels"]) is not int
                or not 1 <= self.config["fovea_max_pixels"] <= 230400):
            raise ValueError("fovea_max_pixels must be an integer between 1 and 230400")
        if (type(self.config["fovea_radius_px"]) not in (int, float)
                or not math.isfinite(self.config["fovea_radius_px"])
                or not 0 < self.config["fovea_radius_px"] <= 240):
            raise ValueError("fovea_radius_px must be in (0, 240]")
        retina_scale = self.config["fovea_retina_scale"]
        if retina_scale is not None and (
            type(retina_scale) not in (int, float) or not math.isfinite(retina_scale) or retina_scale <= 0
        ):
            raise ValueError("fovea_retina_scale must be null or a finite positive number")
        self._repeat_threshold = float(self.config["repeat_break_change_threshold"])
        if not math.isfinite(self._repeat_threshold) or self._repeat_threshold < 0:
            raise ValueError("repeat_break_change_threshold must be a finite nonnegative number")
        if int(self.config["repeat_break_min_repeats"]) < 1:
            raise ValueError("repeat_break_min_repeats must be positive")
        if int(self.config["repeat_break_tolerance"]) < 1:
            raise ValueError("repeat_break_tolerance must be positive")
        self.frame_store = FrameStore(int(self.config["max_frames"]), max_pixels=self.config.get("max_frame_pixels"))
        self.context = PromptContext(
            task=task,
            system_prompt=self.config.get("system_prompt") or DEFAULT_SYSTEM_PROMPT,
            history=self.config["history"],
            window_actions=int(self.config["window_actions"]),
            image_detail=self.config.get("image_detail"),
            coord_space=self.config["coord_space"],
        )
        self.context.max_tokens_per_burst = int(self.config["max_tokens_per_burst"])
        if self.config.get("image_max_pixels") is not None:
            self.context.image_max_pixels = int(self.config["image_max_pixels"])
        self.pending_actions = 0
        self.last_conditioned_frame_id: int | None = None
        self._trace_note = trace_note
        self._scene_threshold = self.config["scene_change_threshold"]
        if self._scene_threshold is not None:
            self._scene_threshold = float(self._scene_threshold)
            if not math.isfinite(self._scene_threshold) or self._scene_threshold < 0:
                raise ValueError("scene_change_threshold must be finite and nonnegative")
        if self.config["visual_preemption"] not in ("admission", "always"):
            raise ValueError("visual_preemption must be admission or always")
        cutoff = self.config["preempt_remaining_ms"]
        if cutoff is not None and (type(cutoff) not in (float, int) or not math.isfinite(cutoff) or cutoff < 0):
            raise ValueError("preempt_remaining_ms must be null or a finite nonnegative number")
        self._preempt_remaining_ms = cutoff
        self._ms_per_token = float(self.config["decode_ms_per_token"])
        if not math.isfinite(self._ms_per_token) or self._ms_per_token <= 0:
            raise ValueError("decode_ms_per_token must be positive and finite")
        self._last_changed_id: int | None = None
        self._first_delta_at: float | None = None
        self._suppress_output = False
        self._wake = asyncio.Event()
        self._closed = False
        self._active_burst: Burst | None = None
        self._pending: set[int] = set()
        self._next_seq = 0
        self._last_executed = -1
        self._starved = False
        self._force_replan = False
        self._done = False
        self._repeat_sig: tuple[Any, ...] | None = None
        self._repeat_streak = 0
        self._repeat_effect: bool | None = None
        self._repeat_await_frame: int | None = None
        self._forced_frame: int | None = None
        self._last_plan_start: float | None = None
        self._feedback_tasks: dict[int, asyncio.Task[None]] = {}
        self._planner_task = asyncio.create_task(self._planner_loop(), name="skydive-text-planner")

    async def handle(self, value: dict[str, Any]) -> None:
        event_type = value["type"]
        if event_type == "video.frame":
            try:
                data = base64.b64decode(value["data"], validate=True)
                previous = self.frame_store.latest()
                frame = await self.frame_store.add(
                    value["frame_id"],
                    value["t_capture_ms"],
                    data,
                    t_recv_ms=wall_time_ms(),
                    camera=value.get("camera", "image"),
                    css_width=value.get("css_width"),
                    css_height=value.get("css_height"),
                )
            except (ValueError, binascii.Error) as exc:
                self._emit(error_event(f"invalid video.frame: {exc}"))
                return
            self._emit(
                event(
                    "frame.stored",
                    frame_id=frame.frame_id,
                    t_recv_ms=frame.t_recv_ms,
                    change_score=frame.change_score,
                )
            )
            if self._scene_threshold is not None:
                if await frame.has_new_pixels(previous):
                    self._last_changed_id = frame.frame_id
                await self._on_visual_frame(frame)
            await self._track_repeat_effect(frame, previous)
            self._wake.set()
        elif event_type == "action.executed":
            self._resolve_action(value["seq"], executed=True)
            if value.get("queue_empty", False):
                self._starved = True
            self._wake.set()
        elif event_type == "action.dropped":
            self._resolve_action(value["seq"], executed=False)
            self._wake.set()
        elif event_type == "interrupt":
            await self._interrupt(value["reason"])
        elif event_type == "task.set":
            self.context.set_task(value["task"])
            self._done = False
            self._wake.set()
        else:
            self._emit(error_event(f"{event_type} is not valid in text mode"))

    def _unknown_action(self, line: str) -> None:
        logger.info("unknown model action line: %s", line)
        if self._trace_note is not None:
            self._trace_note("action.unknown", text=line)
        # Feed the model a concrete repair so it self-corrects next turn instead
        # of silently emitting zero actions for the whole task.
        self.context.note_feedback(rejection_feedback(line))
        self._force_replan_once()

    def _force_replan_once(self) -> None:
        """Re-plan on the current frame at most once, so model feedback is seen.

        Without the frame guard a model that keeps emitting the same rejected or
        ineffective line would force a new burst on every turn with no new frame,
        spinning without progress.
        """
        key = self.last_conditioned_frame_id
        if key is None or key == self._forced_frame:
            return
        self._forced_frame = key
        self._force_replan = True
        self._wake.set()

    async def _negligible_change(self, frame: StoredFrame, previous: StoredFrame | None) -> bool:
        """True when the newest frame is visually identical to the one before it."""
        if previous is None or frame.frame_id <= previous.frame_id:
            return False
        if frame.change_score > self._repeat_threshold:
            return False
        return not await frame.has_new_pixels(previous)

    async def _track_repeat_effect(self, frame: StoredFrame, previous: StoredFrame | None) -> None:
        awaiting = self._repeat_await_frame
        if awaiting is None or frame.frame_id <= awaiting:
            return
        self._repeat_await_frame = None
        if await self._negligible_change(frame, previous):
            self._repeat_effect = False
        else:
            self._reset_repeat()

    def _reset_repeat(self) -> None:
        self._repeat_sig = None
        self._repeat_streak = 0
        self._repeat_effect = None

    def _action_signature(self, action: Action) -> tuple[Any, ...]:
        tolerance = int(self.config["repeat_break_tolerance"])
        coords = []
        for key in ("x", "y", "x1", "y1", "x2", "y2"):
            value = action.args.get(key)
            if value is not None:
                coords.append(int(int(value) // tolerance))
        return (action.name.lower(), tuple(coords))

    def _repeat_feedback(self, action: Action, *, refused: bool) -> str:
        args = action.args
        if args.get("x") is not None and args.get("y") is not None:
            subject = f"{action.name} at ({args['x']}, {args['y']})"
        else:
            subject = f"{action.name} `{action.raw or action.name}`"
        message = (
            f"Previous identical {subject} produced no visible screen change. Check the icon's "
            "exact boundaries in the newest frame, then try a nearby offset or an alternative "
            "(keyboard shortcut / search)."
        )
        if refused:
            return (
                "Refused to re-issue a repeated ineffective action. " + message
                + " Emit a different action in this turn; the identical action will keep being refused."
            )
        return message

    def _resolve_action(self, seq: int, *, executed: bool) -> None:
        self._pending.discard(seq)
        self.pending_actions = len(self._pending)
        timer = self._feedback_tasks.pop(seq, None)
        if timer is not None:
            timer.cancel()
        if executed:
            self._last_executed = max(self._last_executed, seq)

    async def _assume_feedback(self, seq: int) -> None:
        try:
            await asyncio.sleep(float(self.config["feedback_timeout_ms"]) / 1000)
            self._resolve_action(seq, executed=False)
            self._wake.set()
            logger.debug("assumed feedback for action %s", seq)
        except asyncio.CancelledError:
            return

    async def _on_visual_frame(self, frame: StoredFrame) -> None:
        material = frame.change_score > 0 and frame.change_score >= self._scene_threshold
        burst = self._active_burst
        if burst is None:
            if material and self.pending_actions:
                await self._interrupt("scene_change")
            return
        if self._suppress_output:
            return  # Already invalidated; the next plan selects the newest frame.
        ids = getattr(burst, "token_ids", None)
        elapsed_ms = (None if self._first_delta_at is None else
                      (time.perf_counter() - self._first_delta_at) * 1000)
        remaining = remaining_decode_ms(
            self.context.max_tokens_per_burst, len(ids) if ids else None, elapsed_ms,
            self._ms_per_token, finished=getattr(burst, "decode_finished", False),
        )
        always = self.config["visual_preemption"] == "always"
        preempt = always or admit_preemption(material, remaining, self._preempt_remaining_ms)
        if self._trace_note is not None:
            self._trace_note("visual.admission", frame_id=frame.frame_id, material=material,
                             accepted_tokens=len(ids) if ids else None, remaining_ms=remaining,
                             decision="preempt" if preempt else "boundary" if material else "ignore")
        if preempt or material:
            await self._interrupt("scene_change" if material else "frame_arrival", abort=preempt)

    async def _interrupt(self, reason: str, *, abort: bool = True) -> None:
        from_seq = self._last_executed + 1
        self._emit(event("actions.cancel", from_seq=from_seq, reason=reason))
        for seq in list(self._pending):
            if seq >= from_seq:
                self._resolve_action(seq, executed=False)
        self._force_replan = True
        burst = self._active_burst
        if burst is not None:
            self._suppress_output = True  # Fence actions independently of freeing compute.
            if abort:
                await burst.abort()
        self._wake.set()

    def _eligible(self) -> bool:
        if self._closed or self._done or self._active_burst is not None:
            return False
        latest = self.frame_store.latest()
        if latest is None:
            return False
        new_observation = self.last_conditioned_frame_id is None or latest.frame_id > self.last_conditioned_frame_id
        if self._scene_threshold is not None and self.last_conditioned_frame_id is not None:
            new_observation = self._last_changed_id is not None and self._last_changed_id > self.last_conditioned_frame_id
        if not (new_observation or self._force_replan):
            return False
        return self.pending_actions < int(self.config["max_plan_ahead"]) or self._starved

    def _select_frames(self) -> list[StoredFrame]:
        if self.config["history"] == "window":
            return self.frame_store.newest(int(self.config["window_frames"]))
        return self.frame_store.newest(int(self.config["frames_per_burst"]))

    async def _throttle(self) -> bool:
        """Return true when planning can start now."""
        if self._force_replan or self._starved:
            return True
        fps = self.config.get("max_condition_fps")
        if not fps or self._last_plan_start is None:
            return True
        remaining = 1.0 / float(fps) - (time.perf_counter() - self._last_plan_start)
        if remaining <= 0:
            return True
        try:
            await asyncio.wait_for(self._wake.wait(), timeout=remaining)
        except asyncio.TimeoutError:
            pass
        self._wake.clear()
        return False

    async def _planner_loop(self) -> None:
        try:
            while not self._closed:
                if not self._eligible():
                    await self._wake.wait()
                    self._wake.clear()
                    continue
                if not await self._throttle():
                    continue
                await self._run_burst()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("text planner crashed")
            self._emit(error_event("internal planner failure", recoverable=False))

    _REPEAT_BREAK_VERBS = frozenset(
        {"click", "move", "down", "up", "drag", "scroll", "confirm", "key", "type"}
    )

    def _emit_action(self, action: Action, burst_id: str, frame: StoredFrame) -> None:
        if action.name.lower() in self._REPEAT_BREAK_VERBS:
            if self._guard_repeated_action(action, frame):
                return  # Refused: an identical ineffective action is not re-issued.
        action.seq = self._next_seq
        self._next_seq += 1
        self._pending.add(action.seq)
        self.pending_actions = len(self._pending)
        emitted = monotonic_ms()
        self._emit(
            event(
                "action",
                seq=action.seq,
                burst_id=burst_id,
                name=action.name,
                args=action.args,
                raw=action.raw,
                t_emit_ms=emitted,
                frame_id=frame.frame_id,
                obs_t_capture_ms=frame.t_capture_ms,
            )
        )
        if self.config.get("assume_feedback"):
            self._feedback_tasks[action.seq] = asyncio.create_task(self._assume_feedback(action.seq))
        if action.name == "done":
            self._done = True

    def _guard_repeated_action(self, action: Action, frame: StoredFrame) -> bool:
        """Track an identical-action no-change loop; warn then refuse.

        Return ``True`` when this action was refused and must not be emitted.
        """
        signature = self._action_signature(action)
        limit = int(self.config["repeat_break_min_repeats"])
        # A confirmed visible change is the only thing that clears the streak.
        # An unknown effect still means no change has been observed yet, so a
        # re-issue on the same frame continues the loop it is meant to break.
        repeated = signature == self._repeat_sig and self._repeat_effect is not True
        occurrence = self._repeat_streak + 1 if repeated else 1
        if repeated and occurrence > limit:
            self._repeat_streak = occurrence
            self._repeat_await_frame = frame.frame_id
            self._repeat_effect = False
            self.context.note_feedback(self._repeat_feedback(action, refused=True))
            self._force_replan_once()
            return True
        self._repeat_sig = signature
        self._repeat_streak = occurrence
        self._repeat_effect = None
        self._repeat_await_frame = frame.frame_id
        if repeated and occurrence == limit:
            self.context.note_feedback(self._repeat_feedback(action, refused=False))
            self._force_replan_once()
        return False

    async def _refine_click(self, coarse: Action, source: StoredFrame, burst_id: str) -> Action:
        """Refine the held click, widening once only on an explicit no-match.

        The coarse click is held by ``_run_burst`` and is the fallback when the
        crop does not yield a valid refined point. Only the returned click is
        emitted, so repeat and once-task rules see one physical action.
        """
        started = time.perf_counter()
        refined_burst: Burst | None = None
        rejected: list[str] = []
        outcome = "fallback"
        result = coarse
        attempts: list[dict[str, Any]] = []
        total_usage: dict[str, int] = {}
        fallback_count = 0
        if self._trace_note is not None:
            self._trace_note("fovea.start", burst_id=burst_id,
                             coarse={"x": coarse.args.get("x"), "y": coarse.args.get("y")})
        try:
            primary = (self.config["fovea_crop_width"], self.config["fovea_crop_height"])
            for width, height in (primary, FALLBACK_CSS_SIZE):
                crop = await asyncio.to_thread(
                    make_fovea_crop, source, coarse,
                    coord_space=self.config["coord_space"],
                    css_width=width,
                    css_height=height,
                    retina_scale=self.config["fovea_retina_scale"],
                    max_pixels=self.config["fovea_max_pixels"],
                )
                prompt = FOVEA_PROMPT.format(
                    task=self.context.task, coordinates=FOVEA_COORDINATES[self.config["coord_space"]],
                    radius=self.config["fovea_radius_px"],
                    confirm=("confirm 0 500,500" if self.config["coord_space"] == "norm1000"
                             else f"confirm 0 {crop.send_size[0] // 2},{crop.send_size[1] // 2}"),
                )
                ctx = PromptContext(
                    task=prompt, system_prompt=self.context.system_prompt,
                    history="window", coord_space=self.config["coord_space"],
                )
                ctx.max_tokens_per_burst = min(24, int(self.context.max_tokens_per_burst or 24))
                ctx.image_max_pixels = int(self.config["fovea_max_pixels"])
                ctx.prepare([crop.frame])
                if self._suppress_output:
                    outcome = "suppressed"
                    break
                fallback_count = int(bool(attempts))
                refined_burst = self.backend.start_burst(ctx)
                self._active_burst = refined_burst
                parser = ActionParser(rejected.append)
                actions: list[Action] = []
                async for delta in refined_burst:
                    if not self._suppress_output and refined_burst.finish_reason != "abort":
                        actions.extend(parser.feed(delta))
                if (not self._suppress_output
                        and refined_burst.finish_reason not in ("abort", "error")):
                    actions.extend(parser.flush())
                if refined_burst.finish_reason == "error":
                    raise RuntimeError(refined_burst.error_message or "fovea generation failed")
                usage = refined_burst.usage.as_dict()
                for key, value in usage.items():
                    total_usage[key] = total_usage.get(key, 0) + value
                if self._suppress_output or refined_burst.finish_reason == "abort":
                    outcome = "suppressed"
                elif len(actions) == 1 and actions[0].name == "done" and not actions[0].args and not rejected:
                    outcome = "no_match"
                else:
                    refined = next((a for a in actions if a.name in ("click", "confirm")), None)
                    if refined is None:
                        outcome = "no_click"
                    else:
                        mapped = crop.to_source_action(
                            refined, coarse, self.config["coord_space"], self.config["fovea_radius_px"]
                        )
                        if mapped is None:
                            outcome = "rejected"
                        else:
                            result, outcome = mapped, "refined"
                attempts.append({"css_size": [width, height], "sent_size": crop.send_size,
                                 "outcome": outcome, "actions": [a.raw for a in actions]})
                if outcome != "no_match":
                    break
        except asyncio.CancelledError:
            if refined_burst is not None:
                await refined_burst.abort()
            raise
        except Exception as exc:
            outcome = "error"
            logger.warning("fovea refinement failed; using held coarse click: %s", exc)
            self._emit(error_event(f"fovea refinement failed; using coarse click: {exc}"))
        finally:
            if self._trace_note is not None:
                self._trace_note(
                    "fovea.end", burst_id=burst_id, outcome=outcome,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    parser_rejections=len(rejected),
                    fallback_count=fallback_count, attempts=attempts, usage=total_usage,
                )
        return result

    async def _run_burst(self) -> None:
        frames = self._select_frames()
        if not frames:
            return
        newest = frames[-1]
        self.last_conditioned_frame_id = newest.frame_id
        self._force_replan = False
        self._starved = False
        self._last_plan_start = time.perf_counter()
        self.context.prepare(frames)
        burst_id = uuid.uuid4().hex[:12]
        started_ms = monotonic_ms()
        self._emit(
            event(
                "plan.start",
                burst_id=burst_id,
                frame_ids=[frame.frame_id for frame in frames],
                t_start_ms=started_ms,
            )
        )
        burst = self.backend.start_burst(self.context)
        self._active_burst = burst
        self._suppress_output = False
        self._first_delta_at = None
        parser = ActionParser(self._unknown_action)
        generated: list[str] = []
        action_lines: list[str] = []
        terminal = False
        coarse: Action | None = None
        deferred: list[Action] = []

        def accept(action: Action) -> None:
            """Hold the first click and its tail until its second look resolves."""
            nonlocal coarse, terminal
            if coarse is not None:
                deferred.append(action)
            elif self.config["fovea"] and action.name == "click":
                coarse = action
            else:
                action_lines.append(action.raw)
                self._emit_action(action, burst_id, newest)
            if action.name == "done":
                terminal = True

        try:
            async for delta in burst:
                if terminal or burst.finish_reason == "abort":
                    continue  # Keep draining so the provider can report usage.
                generated.append(delta)
                if self._first_delta_at is None:
                    self._first_delta_at = time.perf_counter()
                if self._suppress_output:
                    continue  # Drain and commit wire history, never stale actions.
                self._emit(event("action.delta", burst_id=burst_id, text=delta))
                for action in parser.feed(delta):
                    accept(action)
                    if terminal:
                        break
            # Neither done nor actions.cancel may gain a trailing action.
            # Otherwise normal burst ends accept a newline-free line.
            if not (terminal or self._suppress_output) and burst.finish_reason not in ("abort", "error"):
                for action in parser.flush():
                    accept(action)
            if (coarse is not None and not self._suppress_output
                    and burst.finish_reason not in ("abort", "error")):
                refined = await self._refine_click(coarse, newest, burst_id)
                if not self._suppress_output:
                    action_lines.append(refined.raw)
                    self._emit_action(refined, burst_id, newest)
                    for action in deferred:
                        action_lines.append(action.raw)
                        self._emit_action(action, burst_id, newest)
        except asyncio.CancelledError:
            await burst.abort()
            self.context.commit("".join(generated), "abort", action_lines)
            raise
        except Exception as exc:
            burst.finish_reason = "error"
            burst.error_message = str(exc)
            logger.exception("text burst failed")
        finally:
            self._active_burst = None
        self.context.commit("".join(generated), burst.finish_reason, action_lines)
        self._emit(
            event(
                "plan.end",
                burst_id=burst_id,
                finish_reason=burst.finish_reason,
                usage=burst.usage.as_dict(),
                latency=burst.latency.as_dict(),
            )
        )
        if burst.finish_reason == "error":
            self._emit(error_event(burst.error_message or "generation failed"))
        self._wake.set()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._active_burst is not None:
            await self._active_burst.abort()
        self._planner_task.cancel()
        await asyncio.gather(self._planner_task, return_exceptions=True)
        for task in self._feedback_tasks.values():
            task.cancel()
        await asyncio.gather(*self._feedback_tasks.values(), return_exceptions=True)
        self._feedback_tasks.clear()
        await self.backend.aclose()
        self._end_events()


class PolicySession(EventStream):
    """Keep only the latest complete observation and bound policy inference."""

    def __init__(
        self,
        backend: PolicyBackend,
        task: str,
        config: dict[str, Any] | None = None,
        *,
        emit: Emit | None = None,
    ) -> None:
        super().__init__(emit)
        self.backend = backend
        self.task = task
        self.config = copy.deepcopy(DEFAULT_POLICY_CONFIG)
        self.config.update(config or {})
        if not getattr(backend, "streaming", False) and int(self.config["max_inflight"]) < 1:
            raise ValueError("max_inflight must be positive")
        cameras = self.config.get("synchronized_cameras")
        if cameras is not None and (not isinstance(cameras, list) or not cameras
                                    or any(not isinstance(c, str) or not c for c in cameras)
                                    or len(set(cameras)) != len(cameras)):
            raise ValueError("synchronized_cameras must be a non-empty list of unique camera names")
        if not isinstance(self.config.get("require_state", True), bool):
            raise ValueError("require_state must be a boolean")
        self._stores: dict[str, FrameStore] = {}
        self._frames: dict[str, StoredFrame] = {}
        self._state: list[float] | None = None
        self._state_capture_ms = 0
        self._instruction = task
        self._latest: PolicyObservation | None = None
        self._version = 0
        self._dirty = False
        self._wake = asyncio.Event()
        self._closed = False
        self._seq = 0
        self._inflight: set[asyncio.Task[Any]] = set()
        self._streaming = getattr(backend, "streaming", False)
        self._stream_failed = False
        if self._streaming and float(self.config.get("policy_tick_ms", 50.0)) <= 0:
            raise ValueError("policy_tick_ms must be positive")
        self._stream_reader = (asyncio.create_task(self._stream_events(), name="skydive-policy-receiver")
                               if self._streaming else None)
        self._worker = asyncio.create_task(self._policy_loop(), name="skydive-policy-worker")

    async def handle(self, value: dict[str, Any]) -> None:
        event_type = value["type"]
        if event_type == "video.frame":
            camera = value.get("camera", "image")
            try:
                data = base64.b64decode(value["data"], validate=True)
                store = self._stores.setdefault(camera, FrameStore(
                    int(self.config["max_frames"]), max_pixels=self.config.get("max_frame_pixels")
                ))
                frame = await store.add(
                    value["frame_id"], value["t_capture_ms"], data, t_recv_ms=wall_time_ms(), camera=camera
                )
            except (ValueError, binascii.Error) as exc:
                self._emit(error_event(f"invalid video.frame: {exc}"))
                return
            self._frames[camera] = frame
            self._emit(
                event(
                    "frame.stored",
                    frame_id=frame.frame_id,
                    t_recv_ms=frame.t_recv_ms,
                    change_score=frame.change_score,
                )
            )
            self._update_observation()
        elif event_type == "obs.state":
            self._state = [float(item) for item in value["state"]]
            self._state_capture_ms = value["t_capture_ms"]
            self._instruction = value.get("instruction", self.task)
            self._update_observation()
        else:
            self._emit(error_event(f"{event_type} is not valid in policy mode"))

    def _update_observation(self) -> None:
        # A producer can require a synchronized camera set and omit state for
        # vision-only policies. Matching frame IDs prevents mixing two captures.
        cameras = self.config.get("synchronized_cameras")
        if cameras is not None:
            if any(camera not in self._frames for camera in cameras):
                return
            images = {camera: self._frames[camera] for camera in cameras}
            if len({frame.frame_id for frame in images.values()}) != 1:
                return
        else:
            images = dict(self._frames)
        if not images or (self._state is None and self.config.get("require_state", True)):
            return
        self._version += 1
        captures = [frame.t_capture_ms for frame in images.values()]
        if self._state is not None:
            captures.append(self._state_capture_ms)
        self._latest = PolicyObservation(
            images=images,
            state=list(self._state or []),
            prompt=self._instruction,
            t_capture_ms=min(captures) if cameras is not None else max(captures),
            version=self._version,
        )
        self._dirty = True
        self._wake.set()

    async def _run_policy(self, observation: PolicyObservation) -> None:
        try:
            chunk = await self.backend.act(observation)
            actions = chunk.actions
            horizon = self.config.get("exec_horizon")
            if horizon is not None:
                actions = actions[: int(horizon)]
            self._emit(
                event(
                    "policy.chunk",
                    seq=self._seq,
                    actions=actions,
                    t_emit_ms=monotonic_ms(),
                    obs_t_capture_ms=observation.t_capture_ms,
                    inference_ms=chunk.inference_ms,
                )
            )
            self._seq += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("policy inference failed")
            self._emit(error_event(f"policy inference failed: {exc}"))
        finally:
            task = asyncio.current_task()
            if task is not None:
                self._inflight.discard(task)
            self._wake.set()

    async def _stream_events(self) -> None:
        try:
            async for message in self.backend.events():
                kind = message["type"]
                if kind == "actions":
                    # Do not truncate before the executor applies elapsed-time
                    # alignment. Capture step and full horizon remain intact.
                    self._emit(event("policy.chunk", seq=self._seq,
                                     **{key: value for key, value in message.items() if key != "type"},
                                     t_emit_ms=monotonic_ms(),
                                     inference_ms=message.get("timing", {}).get("inference_ms", 0)))
                    self._seq += 1
                elif kind == "done":
                    self._emit(event("policy.done", **{key: value for key, value in message.items() if key != "type"}))
                elif kind == "reset":
                    self._emit(event("policy.reset", epoch=message["epoch"]))
            raise RuntimeError("policy stream disconnected")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._emit(error_event(f"policy stream failed: {exc}", recoverable=False))
            self._stream_failed = True
            self._wake.set()

    async def _policy_loop(self) -> None:
        try:
            while not self._closed and not self._stream_failed:
                if self._streaming and self._dirty and self._latest is not None:
                    observation = self._latest
                    self._dirty = False
                    tick_ms = float(self.config.get("policy_tick_ms", 50.0))
                    await self.backend.observe(
                        observation,
                        capture_step=max(frame.frame_id for frame in observation.images.values()),
                        capture_age_ticks=max(0, wall_time_ms() - observation.t_capture_ms) / tick_ms,
                    )
                    continue
                if self._dirty and self._latest is not None and len(self._inflight) < int(self.config["max_inflight"]):
                    observation = self._latest
                    self._dirty = False
                    # Completion and fresh observations both wake the
                    # scheduler, which can immediately fill free slots.
                    task = asyncio.create_task(self._run_policy(observation))
                    self._inflight.add(task)
                    continue
                await self._wake.wait()
                self._wake.clear()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._emit(error_event(f"policy stream failed: {exc}", recoverable=False))
        finally:
            for task in self._inflight:
                task.cancel()
            await asyncio.gather(*self._inflight, return_exceptions=True)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._worker.cancel()
        await asyncio.gather(self._worker, return_exceptions=True)
        if self._stream_reader is not None:
            self._stream_reader.cancel()
            await asyncio.gather(self._stream_reader, return_exceptions=True)
        await self.backend.aclose()
        self._end_events()


class SessionHost(EventStream):
    """Transport-independent dispatcher owning one engine session."""

    def __init__(
        self,
        *,
        mode: str = "text",
        backend: TextActionBackend | PolicyBackend,
        config: dict[str, Any] | None = None,
        trace_dir: str | None = None,
        session_id: str | None = None,
        emit: Emit | None = None,
        retain_frame_data: bool = True,
    ) -> None:
        super().__init__(emit)
        self.mode = mode
        self.backend = backend
        self.base_config = config or {}
        self.session_id = session_id or uuid.uuid4().hex
        self.tracer = Tracer(trace_dir, self.session_id)
        self._impl: TextSession | PolicySession | None = None
        self._closed = False
        self._retain_frame_data = retain_frame_data

    @property
    def started(self) -> bool:
        return self._impl is not None

    @property
    def closed(self) -> bool:
        return self._closed

    def _emit(self, value: dict[str, Any]) -> None:
        self.tracer.record(value, "out")
        super()._emit(value)

    def report_error(self, message: str) -> None:
        self._emit(error_event(message))

    async def handle(self, value: Any) -> None:
        if self._closed:
            return
        invalid = validate_event(value)
        if invalid is not None:
            self._emit(invalid)
            return
        event_type = value["type"]
        record = value
        if not self._retain_frame_data and event_type == "video.frame":
            record = {key: value[key] for key in ("type", "frame_id", "t_capture_ms")}
        self.tracer.record(record, "in")
        if self._impl is None:
            if event_type != "session.start":
                self._emit(error_event("session.start must be the first event"))
                return
            if value["mode"] != self.mode:
                self._emit(error_event(f"server runs {self.mode} mode, got {value['mode']}", recoverable=False))
                return
            config = {**self.base_config, **value["config"]}
            try:
                if self.mode == "text":
                    self._impl = TextSession(
                        self.backend,  # type: ignore[arg-type]
                        value["task"],
                        config,
                        emit=self._emit,
                        trace_note=lambda kind, **fields: self.tracer.note(kind, **fields),
                    )
                else:
                    self._impl = PolicySession(self.backend, value["task"], config, emit=self._emit)  # type: ignore[arg-type]
            except (TypeError, ValueError, OverflowError) as exc:
                self._emit(error_event(f"invalid session config: {exc}", recoverable=False))
                return
            self._emit(
                event(
                    "session.ready",
                    session_id=self.session_id,
                    config=self._impl.config,
                    server_time_ms=wall_time_ms(),
                )
            )
            return
        if event_type == "session.start":
            self._emit(error_event("session is already started"))
        elif event_type == "session.end":
            await self._impl.close()
            summary = self.tracer.summary()
            self._emit(event("trace.summary", stats=summary))
            self._end_events()
            self._closed = True
            self.tracer.close()
        else:
            try:
                await self._impl.handle(value)
            except Exception as exc:
                logger.exception("session event failed")
                self._emit(error_event(f"failed to handle {event_type}: {exc}"))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._impl is not None:
            await self._impl.close()
        else:
            await self.backend.aclose()  # type: ignore[attr-defined]
        self._end_events()
        self.tracer.close()


# Retain the original import for library users.
Session = SessionHost
