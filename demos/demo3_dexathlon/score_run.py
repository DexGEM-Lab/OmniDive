"""Physical run scorer & telemetry parser for Demo 3 (Dexathlon Gen-2).

Evaluates task success strictly from physical object positions/containment
returned by `GET {gateway}/api/bimanual/objects?session=...` (and optional
Gen-2 `oracle_spec` from `gen2_sota_passed_scenes.json`) — never from the
planner's self-reported `status == "done"`.

Also parses harness SSE `state` events, telemetry JSONL, Stage logs, and
SkyDive facade JSONL traces for:
  - `planner_latency_ms`, `first_action_ms`, `vla_latency_ms`, `roundtrip_ms`
  - `steps`, `sim_time_s`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from skydive.tracing import percentile

from demos.demo3_dexathlon.physical_check import score_objects as _score_objects


def load_episode_spec(
    passed_catalog_path: str | Path | None,
    scene: str | None,
) -> dict[str, Any] | None:
    if not passed_catalog_path or not scene:
        return None
    path = Path(passed_catalog_path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    episodes = data.get("episodes") if isinstance(data, dict) else data
    if not isinstance(episodes, list):
        return None
    for ep in episodes:
        if not isinstance(ep, dict):
            continue
        if ep.get("eval_episode_id") == scene or ep.get("episode_id") == scene:
            return ep
    return None


def score_objects(objects_payload: Any, *, scene: str | None = None,
                  goal: str | None = None, oracle_spec: dict[str, Any] | None = None,
                  target_slots: list[str] | None = None,
                  passed_catalog_path: str | Path | None = None,
                  start_objects_payload: Any | None = None) -> dict[str, Any]:
    """Load optional catalog metadata, then use the shared pure physical checker."""
    ep_row = load_episode_spec(passed_catalog_path, scene)
    if ep_row is not None:
        if oracle_spec is None:
            raw = ep_row.get("oracle_spec_json")
            oracle_spec = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
        if target_slots is None and isinstance(ep_row.get("target_slots"), list):
            target_slots = [str(x) for x in ep_row["target_slots"]]
        if not goal:
            goal = str(ep_row.get("initial_prompt") or "")
    return _score_objects(objects_payload, scene=scene, goal=goal, oracle_spec=oracle_spec,
                          target_slots=target_slots, start_objects_payload=start_objects_payload)


def time_to_success(
    samples: list[dict[str, Any]], *, start: dict[str, Any], scene: str | None,
    goal: str | None, passed_catalog_path: str | Path | None,
) -> float | None:
    """First passing sample in the final uninterrupted passing streak, in Stage sim seconds."""
    start_sim = start.get("sim_time_s")
    if not isinstance(start_sim, (int, float)):
        return None
    passed_from = None
    for sample in reversed(samples):
        sim = sample.get("sim_time_s")
        if not isinstance(sim, (int, float)) or sim < start_sim:
            break
        if not score_objects(sample, scene=scene, goal=goal, passed_catalog_path=passed_catalog_path,
                             start_objects_payload=start)["success"]:
            break
        passed_from = sim
    return round(passed_from - start_sim, 3) if passed_from is not None else None


def _metric_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "last": None, "values": []}
    return {
        "count": len(values),
        "p50": round(percentile(values, 0.50), 2),
        "p95": round(percentile(values, 0.95), 2),
        "last": round(values[-1], 2),
        "values": [round(v, 2) for v in values],
    }


def parse_sse_events(sse_text: str) -> dict[str, Any]:
    """Parse harness `/api/bimanual/events` SSE stream (`event: state` + `data: {...}`)."""
    planner_latencies: list[float] = []
    first_actions: list[float] = []
    vla_latencies: list[float] = []
    roundtrips: list[float] = []
    planner_samples: dict[int, dict[str, Any]] = {}
    seen_planner: set[tuple[int, float]] = set()
    seen_first: set[tuple[int, float]] = set()

    last_state: dict[str, Any] = {}
    last_task: dict[str, Any] = {}
    event_count = 0
    max_sim_time_s: float | None = None

    current_event = "message"
    data_lines: list[str] = []

    def _flush() -> None:
        nonlocal event_count, last_state, last_task, max_sim_time_s
        if not data_lines:
            return
        raw = "\n".join(data_lines).strip()
        if not raw or raw == "[DONE]":
            return
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        event_count += 1
        last_state = payload
        if isinstance(payload.get("sim_time_s"), (int, float)):
            st = float(payload["sim_time_s"])
            max_sim_time_s = st if max_sim_time_s is None else max(max_sim_time_s, st)
        task = payload.get("task")
        if isinstance(task, dict):
            last_task = task
            sample = task.get("planner_sample")
            if isinstance(sample, dict) and isinstance(sample.get("index"), int):
                planner_samples[sample["index"]] = sample
            step_idx = int(task.get("step_index") or 0)
            pl = task.get("planner_latency_ms")
            if isinstance(pl, (int, float)) and (step_idx, float(pl)) not in seen_planner:
                seen_planner.add((step_idx, float(pl)))
                planner_latencies.append(float(pl))
            fa = task.get("first_action_ms")
            if isinstance(fa, (int, float)) and (step_idx, float(fa)) not in seen_first:
                seen_first.add((step_idx, float(fa)))
                first_actions.append(float(fa))
            vl = task.get("vla_latency_ms")
            if isinstance(vl, (int, float)):
                vla_latencies.append(float(vl))
            rt = task.get("roundtrip_ms")
            if isinstance(rt, (int, float)):
                roundtrips.append(float(rt))
            for k in ("sim_time_s", "sim_time"):
                sv = task.get(k)
                if isinstance(sv, (int, float)):
                    max_sim_time_s = float(sv) if max_sim_time_s is None else max(max_sim_time_s, float(sv))

    for line in sse_text.splitlines():
        if line == "":
            _flush()
            data_lines = []
            current_event = "message"
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            current_event = line[6:].strip()
        elif line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)
    _flush()

    actions = last_task.get("actions") if isinstance(last_task.get("actions"), list) else []
    if planner_samples:
        def sampled_values(key: str) -> list[float]:
            return [float(sample[key]) for sample in planner_samples.values() if isinstance(sample.get(key), (int, float))]
        planner_latencies = sampled_values("planner_latency_ms")
        first_actions = sampled_values("first_action_ms")
    return {
        "event_count": event_count,
        "scene": last_state.get("scene"),
        "world_id": last_state.get("world_id"),
        "goal": last_task.get("goal") or last_state.get("default_prompt"),
        "planner_status": last_task.get("status"),
        "planner_reason": last_task.get("reason"),
        "planner_streamed": last_task.get("planner_streamed"),
        "steps": int(last_task.get("step_index") or len(actions)),
        "actions_count": len(actions),
        "planner_samples": list(planner_samples.values()),
        # Harness index 1 is the initial plan, then checks_done increments after each answer.
        "supervision_checks_used": max(planner_samples, default=1) - 1 if planner_samples else None,
        "sim_time_s": round(max_sim_time_s, 3) if max_sim_time_s is not None else None,
        "planner_latency_ms": _metric_summary(planner_latencies),
        "first_action_ms": _metric_summary(first_actions),
        "vla_latency_ms": _metric_summary(vla_latencies),
        "roundtrip_ms": _metric_summary(roundtrips),
    }


def parse_logs_and_traces(
    *,
    telemetry_text: str | None = None,
    stage_log_text: str | None = None,
    facade_trace_text: str | None = None,
) -> dict[str, Any]:
    """Extract supplementary timing metrics from telemetry JSONL, Stage logs, and facade traces."""
    vla_latencies: list[float] = []
    roundtrips: list[float] = []
    planner_latencies: list[float] = []
    first_actions: list[float] = []
    facade_ttft: list[float] = []
    facade_total: list[float] = []
    facade_cached_hits = 0
    facade_calls = 0
    facade_joined_hits = 0
    facade_preanswer_runs = 0
    facade_preanswer_aborts = 0
    facade_model_calls = 0
    holds: list[dict[str, Any]] = []
    gate_events: list[dict[str, Any]] = []
    planner_last_json = None
    planner_last_text = None
    facade_act_latencies: list[float] = []
    max_sim_time_s: float | None = None
    max_control_step: int | None = None

    if telemetry_text:
        for line in telemetry_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec.get("vla_latency_ms"), (int, float)):
                vla_latencies.append(float(rec["vla_latency_ms"]))
            if isinstance(rec.get("roundtrip_ms"), (int, float)):
                roundtrips.append(float(rec["roundtrip_ms"]))
            if isinstance(rec.get("planner_latency_ms"), (int, float)):
                planner_latencies.append(float(rec["planner_latency_ms"]))
            if isinstance(rec.get("first_action_ms"), (int, float)):
                first_actions.append(float(rec["first_action_ms"]))
            if isinstance(rec.get("sim_time_s"), (int, float)):
                val = float(rec["sim_time_s"])
                max_sim_time_s = val if max_sim_time_s is None else max(max_sim_time_s, val)

    if stage_log_text:
        for m in re.finditer(r"roundtrip_ms[=:]\s*([0-9]+(?:\.[0-9]+)?)", stage_log_text):
            roundtrips.append(float(m.group(1)))
        for m in re.finditer(r"vla_latency_ms[=:]\s*([0-9]+(?:\.[0-9]+)?)", stage_log_text):
            vla_latencies.append(float(m.group(1)))
        for m in re.finditer(r"sim_time(?:_s)?[=:]\s*([0-9]+(?:\.[0-9]+)?)", stage_log_text):
            val = float(m.group(1))
            max_sim_time_s = val if max_sim_time_s is None else max(max_sim_time_s, val)
        for m in re.finditer(r"(?:control_step|steps)[=:]\s*([0-9]+)", stage_log_text):
            step = int(m.group(1))
            max_control_step = step if max_control_step is None else max(max_control_step, step)

    if facade_trace_text:
        for line in facade_trace_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rtype = rec.get("type")
            if rtype == "planner.call":
                facade_calls += 1
                facade_model_calls += int(not rec.get("cached"))
                if rec.get("output_text"):
                    planner_last_text = rec["output_text"]
                    try:
                        planner_last_json = json.loads(planner_last_text)
                    except json.JSONDecodeError:
                        planner_last_json = None
                if isinstance(rec.get("ttft_ms"), (int, float)):
                    facade_ttft.append(float(rec["ttft_ms"]))
                if isinstance(rec.get("total_ms"), (int, float)):
                    facade_total.append(float(rec["total_ms"]))
                if rec.get("cached"):
                    facade_cached_hits += 1
                    facade_joined_hits += int(bool(rec.get("preanswer_wait_ms")))
            elif rtype in ("done_overridden", "done_passed", "done_override_cap", "gate_unavailable"):
                gate_events.append(rec)
            elif rtype == "planner.hold":
                holds.append({k: rec.get(k) for k in ("signature", "held_ms", "release_reason", "duplicate")})
            elif rtype == "planner.preanswer":
                facade_preanswer_runs += 1
                facade_preanswer_aborts += int(bool(rec.get("aborted")))
            elif rtype == "act.call":
                if isinstance(rec.get("latency_ms"), (int, float)):
                    facade_act_latencies.append(float(rec["latency_ms"]))
                    roundtrips.append(float(rec["latency_ms"]))

    if max_sim_time_s is None and max_control_step is not None:
        max_sim_time_s = round(max_control_step / 60.0, 3)

    return {
        "vla_latency_ms": _metric_summary(vla_latencies),
        "roundtrip_ms": _metric_summary(roundtrips),
        "planner_latency_ms": _metric_summary(planner_latencies),
        "first_action_ms": _metric_summary(first_actions),
        "facade_planner_ttft_ms": _metric_summary(facade_ttft),
        "facade_planner_total_ms": _metric_summary(facade_total),
        "facade_cached_hits": facade_cached_hits,
        "facade_planner_calls": facade_calls,
        "facade_model_calls": facade_model_calls + facade_preanswer_runs,
        "onchange_holds": holds,
        "gate_events": gate_events,
        "done_overrides": sum(r["type"] == "done_overridden" for r in gate_events),
        "gate_checks": sum(r["type"] != "gate_unavailable" for r in gate_events),
        "facade_joined_hits": facade_joined_hits,
        "facade_preanswer_runs": facade_preanswer_runs,
        "facade_preanswer_aborts": facade_preanswer_aborts,
        "planner_last_json": planner_last_json,
        "planner_last_text": planner_last_text,
        "facade_act_latency_ms": _metric_summary(facade_act_latencies),
        "sim_time_s": round(max_sim_time_s, 3) if max_sim_time_s is not None else None,
        "control_steps": max_control_step,
    }


def _http_get_json(url: str, *, session: str | None = None, timeout_s: float = 10.0) -> Any:
    headers = {"Accept": "application/json"}
    if session:
        headers["X-Dexathlon-Session"] = session
    req = Request(url, headers=headers, method="GET")
    with urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score a Dexathlon Gen-2 run from physical /objects state")
    parser.add_argument("--gateway", default=None, help="Gateway base URL, e.g. http://127.0.0.1:8890")
    parser.add_argument("--session", default="default", help="Dexathlon session ID")
    parser.add_argument("--objects-file", default=None, help="Path to saved /api/bimanual/objects JSON")
    parser.add_argument("--start-objects-file", default=None, help="Optional initial /objects JSON for displacement")
    parser.add_argument("--state-file", default=None, help="Optional saved /api/bimanual/state JSON")
    parser.add_argument("--events-file", default=None, help="Optional saved /api/bimanual/events SSE file")
    parser.add_argument("--telemetry-file", default=None, help="Optional task-telemetry.jsonl file")
    parser.add_argument("--log-file", default=None, help="Optional Stage log file")
    parser.add_argument("--trace-file", default=None, help="Optional SkyDive facade JSONL trace file")
    parser.add_argument("--passed-catalog", default=None, help="Path to gen2_sota_passed_scenes.json")
    parser.add_argument("--scene", default=None, help="Scene / episode ID override")
    parser.add_argument("--goal", default=None, help="Task goal override")
    parser.add_argument("--out", default=None, help="Write JSON scorecard to this path")
    parser.add_argument("--strict-exit", action="store_true", help="Exit 1 when physical success is False")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    objects_payload: Any = None
    state_payload: dict[str, Any] = {}
    if args.objects_file:
        objects_payload = json.loads(Path(args.objects_file).read_text(encoding="utf-8"))
    elif args.gateway:
        base = args.gateway.rstrip("/")
        qs = urlencode({"session": args.session})
        objects_payload = _http_get_json(f"{base}/api/bimanual/objects?{qs}", session=args.session)
        try:
            state_payload = _http_get_json(f"{base}/api/bimanual/state?{qs}", session=args.session)
        except Exception:
            state_payload = {}
    else:
        raise SystemExit("Provide either --gateway or --objects-file")

    if args.state_file:
        state_payload = json.loads(Path(args.state_file).read_text(encoding="utf-8"))

    start_objects = (
        json.loads(Path(args.start_objects_file).read_text(encoding="utf-8"))
        if args.start_objects_file
        else None
    )

    sse_metrics = (
        parse_sse_events(Path(args.events_file).read_text(encoding="utf-8", errors="replace"))
        if args.events_file
        else {}
    )
    log_metrics = parse_logs_and_traces(
        telemetry_text=Path(args.telemetry_file).read_text(encoding="utf-8", errors="replace")
        if args.telemetry_file
        else None,
        stage_log_text=Path(args.log_file).read_text(encoding="utf-8", errors="replace")
        if args.log_file
        else None,
        facade_trace_text=Path(args.trace_file).read_text(encoding="utf-8", errors="replace")
        if args.trace_file
        else None,
    )

    scene = args.scene or state_payload.get("scene") or sse_metrics.get("scene")
    task = state_payload.get("task") if isinstance(state_payload.get("task"), dict) else {}
    goal = args.goal or task.get("goal") or state_payload.get("default_prompt") or sse_metrics.get("goal")

    physical = score_objects(
        objects_payload,
        scene=scene,
        goal=goal,
        passed_catalog_path=args.passed_catalog,
        start_objects_payload=start_objects,
    )

    scorecard: dict[str, Any] = {
        "session": args.session,
        "scene": scene,
        "goal": goal,
        "physical_success": physical["success"],
        "planner_reported_status": task.get("status") or sse_metrics.get("planner_status"),
        "physical": physical,
        "sse": sse_metrics,
        "logs": log_metrics,
    }
    text = json.dumps(scorecard, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.strict_exit and not physical["success"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
