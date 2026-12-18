"""CPU unit tests for demos/demo3_dexathlon/score_run.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Allow direct import of demos/demo3_dexathlon/score_run.py
DEMO_DIR = Path(__file__).resolve().parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import score_run  # noqa: E402


def test_banana_in_basket_explicit_container_success_and_failure() -> None:
    container = {
        "id": "basket",
        "name": "bamboo basket",
        "category": "container",
        "pos": [-0.20, 0.15, 0.05],
        "half_extents_xy": [0.12, 0.12],
        "center_offset_xy": [0.0, 0.0],
        "z_min": 0.0,
        "z_top": 0.14,
    }
    banana_inside = {
        "id": "banana",
        "name": "yellow banana",
        "category": "object",
        "pos": [-0.21, 0.14, 0.045],
        "half_extents": [0.09, 0.03, 0.02],
        "z_min": 0.025,
        "z_rest": 0.021,
    }
    hands_retracted = [
        {"id": "right_hand", "pos": [0.25, -0.15, 0.12]},
        {"id": "left_hand", "pos": [-0.30, -0.20, 0.12]},
    ]
    res_ok = score_run.score_objects(
        {"objects": [banana_inside, container], "hands": hands_retracted},
        goal="Pick up the yellow banana and place it into the bamboo basket.",
    )
    assert res_ok["success"] is True
    assert res_ok["rule"] == "container_containment"
    assert res_ok["still_held"] is False

    # Banana still outside basket -> failure (even if planner claimed done)
    banana_outside = dict(banana_inside, pos=[0.10, -0.16, 0.021])
    res_out = score_run.score_objects(
        {"objects": [banana_outside, container], "hands": hands_retracted},
        goal="Pick up the yellow banana and place it into the bamboo basket.",
    )
    assert res_out["success"] is False
    assert res_out["in_xy"] is False

    # Banana over basket XY but still held mid-air above rim by right hand -> failure
    banana_held = dict(banana_inside, pos=[-0.20, 0.15, 0.22], z_min=0.19)
    hands_holding = [{"id": "right_hand", "pos": [-0.20, 0.15, 0.24]}]
    res_held = score_run.score_objects(
        {"objects": [banana_held, container], "hands": hands_holding},
        goal="Pick up the yellow banana and place it into the bamboo basket.",
    )
    assert res_held["success"] is False
    assert res_held["still_held"] is True


def test_oracle_place_destination_e2_0003() -> None:
    oracle = {
        "suite_id": "Suite-E",
        "subtask": "E2_container_store_retrieve",
        "eval_mode": "place_destination",
        "active_role": "right_only",
        "destination": {
            "slot": "basket",
            "en": "bamboo basket",
            "relation": "in",
            "xy": [-0.212, 0.144],
            "z_floor": 0.016,
            "z_rim": 0.15122,
            "xy_radius": 0.12065,
        },
    }
    start_payload = {
        "objects": [{"id": "banana", "category": "object", "pos": [0.104, -0.169, 0.021]}],
    }
    end_ok = {
        "objects": [{"id": "banana", "category": "object", "pos": [-0.210, 0.140, 0.055], "z_min": 0.03}],
        "hands": [{"id": "right_hand", "pos": [0.25, -0.10, 0.12]}],
    }
    res = score_run.score_objects(
        end_ok,
        scene="gen2_eval_E2_0003",
        oracle_spec=oracle,
        target_slots=["banana"],
        start_objects_payload=start_payload,
    )
    assert res["success"] is True
    assert res["rule"] == "oracle_place_destination"
    assert res["displacements_m"]["banana"] > 0.35

    end_miss = {
        "objects": [{"id": "banana", "category": "object", "pos": [0.05, -0.10, 0.021]}],
    }
    res_fail = score_run.score_objects(
        end_miss,
        scene="gen2_eval_E2_0003",
        oracle_spec=oracle,
        target_slots=["banana"],
    )
    assert res_fail["success"] is False


def test_bottle_cap_oracle_and_relative_alignment() -> None:
    # 1) Relative alignment without oracle_spec
    good = {
        "objects": [
            {"id": "bottle", "category": "object", "pos": [-0.10, 0.0, 0.09], "radius_xy": 0.05, "z_top": 0.18},
            {"id": "cap", "category": "object", "pos": [-0.095, 0.005, 0.195], "z_min": 0.182},
        ]
    }
    res_rel = score_run.score_objects(good, goal="Put the bottle cap on the beverage bottle.")
    assert res_rel["success"] is True
    assert res_rel["rule"] == "bottle_cap_alignment"

    bad = {
        "objects": [
            {"id": "bottle", "category": "object", "pos": [-0.10, 0.0, 0.09], "radius_xy": 0.05, "z_top": 0.18},
            {"id": "cap", "category": "object", "pos": [0.18, -0.12, 0.02], "z_min": 0.0},
        ]
    }
    res_bad = score_run.score_objects(bad, goal="Put the bottle cap on the beverage bottle.")
    assert res_bad["success"] is False

    # 2) Strict SO(3) oracle (E4_0000 style)
    oracle = {
        "eval_mode": "strict_so3_goal",
        "goal_obj_pos": [[0.10, 0.00, 0.08], [0.10, 0.00, 0.18]],
        "goal_obj_quat": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    }
    aligned = {
        "objects": [
            {"id": "bottle", "category": "object", "pos": [0.105, 0.002, 0.081], "quat_wxyz": [0.999, 0.01, 0.0, 0.0]},
            {"id": "cap", "category": "object", "pos": [0.098, -0.003, 0.182], "quat_wxyz": [0.998, 0.0, 0.02, 0.0]},
        ]
    }
    res_so3 = score_run.score_objects(aligned, oracle_spec=oracle, target_slots=["bottle", "cap"])
    assert res_so3["success"] is True
    assert res_so3["rule"] == "oracle_strict_so3_goal"


def test_parse_sse_and_logs() -> None:
    sse = "\n".join(
        [
            "event: state",
            'data: {"scene":"gen2_eval_E2_0003","world_id":"w1","task":{"step_index":1,"status":"running","planner_latency_ms":210.5,"first_action_ms":85.0,"vla_latency_ms":124.0,"roundtrip_ms":139.2,"sim_time_s":1.2,"actions":[{"step":1}]}}',
            "",
            ": ping",
            "",
            "event: state",
            'data: {"scene":"gen2_eval_E2_0003","world_id":"w1","task":{"step_index":2,"status":"done","planner_latency_ms":195.0,"first_action_ms":72.0,"vla_latency_ms":126.5,"roundtrip_ms":141.0,"sim_time_s":4.5,"planner_streamed":true,"actions":[{"step":1},{"step":2}]}}',
            "",
        ]
    )
    parsed = score_run.parse_sse_events(sse)
    assert parsed["scene"] == "gen2_eval_E2_0003"
    assert parsed["steps"] == 2
    assert parsed["sim_time_s"] == 4.5
    assert parsed["planner_latency_ms"]["count"] == 2
    assert parsed["first_action_ms"]["values"] == [85.0, 72.0]
    assert parsed["vla_latency_ms"]["count"] == 2
    assert parsed["roundtrip_ms"]["count"] == 2

    trace = "\n".join(
        [
            json.dumps({"type": "planner.call", "ttft_ms": 95.0, "total_ms": 210.0, "cached": False}),
            json.dumps({"type": "planner.call", "ttft_ms": 2.1, "total_ms": 3.0, "cached": True}),
            json.dumps({"type": "act.call", "latency_ms": 138.4}),
        ]
    )
    stage_log = "step control_step=270 sim_time_s=4.50 roundtrip_ms=140.2 vla_latency_ms=125.1\n"
    logs = score_run.parse_logs_and_traces(stage_log_text=stage_log, facade_trace_text=trace)
    assert logs["facade_cached_hits"] == 1
    assert logs["facade_planner_ttft_ms"]["count"] == 2
    assert logs["control_steps"] == 270
    assert logs["sim_time_s"] == 4.5


def test_indexed_planner_samples_prevent_repeated_sse_values_from_skewing_medians() -> None:
    samples = [
        {"index": 1, "planner_latency_ms": 300, "first_action_ms": 100},
        {"index": 2, "planner_latency_ms": 100, "first_action_ms": None},
    ]
    events = [
        'event: state\ndata: ' + json.dumps({"task": {
            "step_index": step, "planner_latency_ms": s["planner_latency_ms"],
            "first_action_ms": 100, "planner_sample": s,
        }}) + '\n\n'
        for step, s in [(1, samples[0]), (2, samples[0]), (2, samples[1])]
    ]
    d = score_run.parse_sse_events(''.join(events))
    assert d["planner_latency_ms"]["p50"] == 200
    assert d["first_action_ms"]["values"] == [100]


def test_time_to_success_ignores_transient_pass() -> None:
    def snap(t: float, x: float) -> dict:
        return {"sim_time_s": t, "objects": [
            {"id": "banana", "pos": [x, 0, 0.03]},
            {"id": "basket", "category": "container", "pos": [0, 0, 0], "z_top": 0.1},
        ]}

    kwargs = dict(start=snap(10, 0.30), scene=None, goal="Place banana inside basket", passed_catalog_path=None)
    samples = [snap(11, 0), snap(12, 0.3), snap(13, 0.01), snap(14, 0.02)]
    assert score_run.time_to_success(samples, **kwargs) == 3
    assert score_run.time_to_success(samples[:2], **kwargs) is None
