"""JSONL event timelines and latency summaries."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

from .protocol import monotonic_ms

logger = logging.getLogger(__name__)


def percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _p50_p95(values: Iterable[float]) -> dict[str, float | None]:
    materialized = list(values)
    return {"p50": percentile(materialized, 0.50), "p95": percentile(materialized, 0.95)}


class Tracer:
    """Record input/output events with a common monotonic timestamp."""

    def __init__(self, trace_dir: str | Path | None, session_id: str) -> None:
        self.session_id = session_id
        self.records: list[dict[str, Any]] = []
        self._file: Any = None
        self.path: Path | None = None
        if trace_dir is not None:
            directory = Path(trace_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"{session_id}.jsonl"
            self._file = self.path.open("a", encoding="utf-8")

    def record(self, event: dict[str, Any], direction: str) -> None:
        record = {
            "t_mono_ms": monotonic_ms(),
            "direction": direction,
            **event,
        }
        self.records.append(record)
        if self._file is not None:
            self._file.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")
            self._file.flush()

    def note(self, event_type: str, **fields: Any) -> None:
        self.record({"type": event_type, **fields}, "internal")

    def summary(self) -> dict[str, Any]:
        starts = {r["burst_id"]: r for r in self.records if r.get("type") == "plan.start"}
        ends = {r["burst_id"]: r for r in self.records if r.get("type") == "plan.end"}
        actions = [r for r in self.records if r.get("type") == "action"]
        policy_chunks = [r for r in self.records if r.get("type") == "policy.chunk"]
        first_actions: dict[str, dict[str, Any]] = {}
        for action in actions:
            first_actions.setdefault(action["burst_id"], action)

        decision_ms = [
            ends[burst_id]["t_mono_ms"] - start["t_mono_ms"]
            for burst_id, start in starts.items()
            if burst_id in ends
        ]
        first_action_ms = [
            action["t_mono_ms"] - starts[burst_id]["t_mono_ms"]
            for burst_id, action in first_actions.items()
            if burst_id in starts
        ]
        obs_age = [
            action["t_emit_ms"] - action["obs_t_capture_ms"]
            for action in actions
            if "t_emit_ms" in action and "obs_t_capture_ms" in action
        ]
        token_usage = [
            {
                "burst_id": burst_id,
                **(end.get("usage") or {}),
            }
            for burst_id, end in ends.items()
        ]
        start_times = [r["t_mono_ms"] for r in self.records if r.get("type") == "session.start"]
        end_times = [r["t_mono_ms"] for r in self.records if r.get("type") == "session.end"]
        started = min(start_times) if start_times else (self.records[0]["t_mono_ms"] if self.records else monotonic_ms())
        ended = max(end_times) if end_times else monotonic_ms()
        duration_s = max(ended - started, 1) / 1000
        return {
            "duration_ms": ended - started,
            "bursts": len(starts),
            "actions": len(actions),
            "decision_ms": _p50_p95(decision_ms),
            "first_action_ms": _p50_p95(first_action_ms),
            "obs_age_at_emit_ms": _p50_p95(obs_age),
            "actions_per_second": len(actions) / duration_s,
            "aborted_bursts": sum(1 for end in ends.values() if end.get("finish_reason") == "abort"),
            "token_usage": token_usage,
            "stale_drops": sum(
                1 for record in self.records if record.get("type") == "action.dropped" and record.get("reason") == "stale"
            ),
            "policy_chunks": len(policy_chunks),
            "policy_inference_ms": _p50_p95(chunk["inference_ms"] for chunk in policy_chunks),
            "policy_inference_hz": len(policy_chunks) / duration_s,
        }

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
