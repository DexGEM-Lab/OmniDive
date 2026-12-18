"""Summarize the fixed Demo 1 matrix; refuse incomplete or mismatched pairs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from skydive_clients.recorder import percentiles, read_timeline

MODES = ("streaming", "baseline")
INTERVALS = ("2.5", "1.5")
MICROS = ("click-button", "click-link", "enter-text", "click-tab", "drag-box")
SHOWCASES = ("slider_track", "popup_barge_in", "scroll_find", "type_interrupt")


def spread(samples):
    return {**percentiles(samples), "mean": round(mean(samples), 2) if samples else None,
            "range": [round(min(samples), 2), round(max(samples), 2)] if samples else None}


def breakdown(hits, timeline, trace):
    starts, deltas, actions = {}, {}, {}
    for event in trace:
        kind = event["type"]
        if kind == "plan.start":
            starts[event["burst_id"]] = event["t_start_ms"]
        elif kind == "action.delta" and event["text"]:
            deltas.setdefault(event["burst_id"], event["t_mono_ms"])
        elif kind == "action":
            actions[event["seq"]] = event
    begins = {e["seq"]: e["t_exec_ms"] for e in timeline if e["type"] == "action.start"}
    ends = {e["seq"]: e["t_ms"] for e in timeline if e["type"] == "action.executed" and e["ok"]}
    samples = defaultdict(list)
    for hit in hits:
        seq = hit.get("action_seq")
        if seq not in actions or seq not in begins or seq not in ends:
            continue
        act = actions[seq]
        burst = act["burst_id"]
        capture, start, emit = act["obs_t_capture_ms"], starts[burst], act["t_emit_ms"]
        samples["appearance_to_capture"].append(capture - hit["appeared_client_ms"])
        samples["capture_to_burst"].append(start - capture)
        if burst in deltas:
            samples["ttft"].append(deltas[burst] - start)
            samples["first_delta_to_emit"].append(emit - deltas[burst])
        samples["emit_to_execution_start"].append(begins[seq] - emit)
        samples["execution_start_to_cdp_end"].append(ends[seq] - begins[seq])
    return samples


def show_position(result):
    return [(e["id"], e["x"], e["y"]) for e in result["page_results"]["targets"]]


def summarize(root: Path, traces: Path):
    def load(name, mode):
        run = root / f"{name}-{mode}"
        result = json.loads((run / "result.json").read_text())
        if result["baseline"] != (mode == "baseline"):
            raise ValueError(f"Wrong mode in {run}")
        return result

    def evidence(run):
        timeline = list(read_timeline(run / "timeline.jsonl"))
        config = next(e for e in timeline if e["type"] == "session.ready")
        return timeline, config

    table = {"reaction": {}, "micro": {}, "desktop": {}, "showcases": {}}
    smoke = load("smoke-reaction", "streaming")
    table["smoke"] = {"run": "smoke-reaction-streaming", "correct": smoke["correct_clicks"],
                      "total": smoke["targets_requested"], "change_to_click_ms": smoke["change_to_click_ms"]}
    for interval in INTERVALS:
        cells = table["reaction"][interval] = {}
        paired = {seed: [load(f"reaction-{interval}-seed{seed}", mode) for mode in MODES] for seed in range(42, 47)}
        for seed, (stream, base) in paired.items():
            a, b = show_position(stream), show_position(base)
            if any(x != y for x, y in zip(a, b)) or max(len(a), len(b)) != 12:
                raise ValueError(f"Bad target match: {interval}s / seed {seed}")
        for i, mode in enumerate(MODES):
            stats, per_run, all_clicks = defaultdict(list), [], []
            settings = None
            for seed, results in paired.items():
                r = results[i]
                name = f"reaction-{interval}-seed{seed}-{mode}"
                run = root / name
                timeline, ready = evidence(run)
                if settings is not None and settings != ready["config"]:
                    raise ValueError(f"Settings varied within {interval}/{mode}: {name}")
                settings = ready["config"]
                if settings["image_max_pixels"] != 230400 or settings["window_frames"] != (2 - i):
                    raise ValueError(f"Incorrect reduced-res/window config: {name}")
                trace = traces / f"{ready['session_id']}.jsonl" if traces else run / "trace.jsonl"
                for metric, samples in breakdown(r["hits"], timeline, read_timeline(trace)).items():
                    stats[metric].extend(samples)
                clicks = [h["change_to_click_ms"] for h in r["hits"]]
                all_clicks.extend(clicks)
                per_run.append({"run": name, "seed": seed, "correct": r["correct_clicks"],
                                "total": r["targets_requested"], "shown": r["targets_shown"],
                                "wrong_clicks": r["incorrect_clicks"], "stale_drops": r["stale_drops"],
                                "change_to_click_ms": spread(clicks), "stop_reason": r["stop_reason"]})
            cells[mode] = {"episodes": per_run, "config": settings,
                           **{key: sum(r[key] for r in per_run)
                              for key in ("correct", "total", "shown", "wrong_clicks", "stale_drops")},
                           "episode_means_ms": spread([r["change_to_click_ms"]["mean"] for r in per_run
                                                       if r["change_to_click_ms"]["count"]]),
                           "pooled_ms": spread(all_clicks),
                           "breakdown_ms": {k: spread(samples) for k, samples in stats.items()}}
        # Verify the intended comparator differences and no hidden model-prompt setting changes.
        conf = [dict(cells[m]["config"]) for m in MODES]
        for c in conf:
            for key in ("max_plan_ahead", "frames_per_burst", "window_frames"):
                c.pop(key)
        if conf[0] != conf[1]:
            raise ValueError("Reaction configs differ beyond baseline protocol controls")
    for task in (*MICROS, "desktop"):
        cells = table["desktop"] if task == "desktop" else table["micro"].setdefault(task, {})
        n = 3 if task == "desktop" else 5
        for mode in MODES:
            runs = [(f"{task}-r{i}-{mode}", load(f"{task}-r{i}", mode)) for i in range(1, n + 1)]
            field = "duration_ms" if task == "desktop" else "time_ms"
            cells[mode] = {"successes": sum(r["success"] for _, r in runs), "total": n,
                           "success_time_ms": spread([r[field] for _, r in runs if r["success"]]),
                           "episodes": [dict(run=name, time_ms=r[field], **{k: r[k] for k in
                                             ("success", "stop_reason", "actions", "stale_drops")}) for name, r in runs]}
    for task in SHOWCASES:
        cells = table["showcases"][task] = {}
        match_keys = {"slider_track": ("targets",), "popup_barge_in": ("answer", "button_order", "delay_ms"),
                      "scroll_find": ("target_index",),
                      "type_interrupt": ("answer", "button_order", "delay_ms", "paragraph")}[task]
        for seed in range(42, 45):
            results = [load(f"{task}-seed{seed}", m)["page_results"] for m in MODES]
            for key in match_keys:
                left, right = (r[key] for r in results)
                if key == "targets":
                    left, right = [p["value"] for p in left], [p["value"] for p in right]
                    if all(x == y for x, y in zip(left, right)):
                        continue  # Early agent exit may truncate, but not reorder, the seeded sequence.
                if left != right:
                    raise ValueError(f"Showcase inputs not matched: {task}/seed{seed}/{key}")
        for mode in MODES:
            episodes = []
            for seed in range(42, 45):
                name = f"{task}-seed{seed}"
                r = load(name, mode)
                episode = {"run": f"{name}-{mode}", **r}
                if task == "popup_barge_in":
                    timeline, _ = evidence(root / episode["run"])
                    p = r["page_results"]
                    offset = next(e["offset_ms"] for e in timeline if e["type"] == "page.clock")
                    onset = p["appeared_ms"] + offset if p["appeared_ms"] is not None else float("inf")
                    end = p["responded_ms"] + offset if p["responded_ms"] is not None else float("inf")
                    episode["scene_cancels_before_response"] = sum(
                        e["type"] == "actions.cancel" and e["reason"] == "scene_change" and onset <= e["t_ms"] <= end
                        for e in timeline)
                episodes.append(episode)
            success = [r for r in episodes if r["success"]]
            cell = cells[mode] = {"episodes": episodes, "total": len(episodes)}
            if task == "slider_track":
                cell.update(tracking_percent=spread([r["tracking_fraction"] * 100 for r in episodes]),
                            trials_finished=sum(r["trial_finished"] for r in episodes),
                            registered_drags=sum(r.get("registered_drags", 0) for r in episodes),
                            held_move_rate=spread([r["held_move_rate"] for r in episodes
                                                   if r.get("held_move_rate")]))
            elif task == "type_interrupt":
                cell.update(paused=sum(r["page_results"]["paused"] for r in episodes),
                            completed=sum(r["page_results"]["completed"] for r in episodes),
                            scene_cancels=sum(r.get("scene_cancels", 0) for r in episodes),
                            stop_latency_ms=spread([r["page_results"]["stop_latency_ms"] for r in episodes
                                                    if r["page_results"]["stop_latency_ms"] is not None]),
                            cancel_release_ms=spread([v for r in episodes for v in r.get("cancel_release_ms", [])]))
            else:
                cell.update(successes=len(success), success_time_ms=spread([r["time_ms"] for r in success]))
                if task == "popup_barge_in":
                    cell["response_ms"] = spread([r["popup_response_ms"] for r in episodes
                                                  if r["popup_response_ms"] is not None])
                else:
                    cell["controls_on_success"] = spread([r["executed_controls"] for r in success])
                    cell["scrolls_on_success"] = spread([r["scroll_actions"] for r in success])
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--traces", type=Path, help="trace dir, if per-run trace.jsonl files are not yet copied")
    args = parser.parse_args()
    table = summarize(args.runs, args.traces)
    args.out.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
