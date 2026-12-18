"""Pure physical goal checks shared by the facade and independent run scorer.

No HTTP, file access, or planner status is consulted. Thresholds deliberately
match the existing Demo 3 scorer, including its calibrated containment bounds.
"""
from __future__ import annotations
import math
import re
from typing import Any

STRICT_SO3_MAX_DP_M = 0.030
STRICT_SO3_MAX_DTHETA_RAD = 0.500
HELD_PALM_PROXIMITY_M = 0.14
HELD_LIFT_THRESHOLD_M = 0.04


def _vec_dist(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(n)))


def _quat_geodesic_rad(q1: list[float], q2: list[float]) -> float:
    n1 = math.sqrt(sum(float(x) ** 2 for x in q1[:4])) or 1.0
    n2 = math.sqrt(sum(float(x) ** 2 for x in q2[:4])) or 1.0
    dot = abs(sum((float(q1[i]) / n1) * (float(q2[i]) / n2) for i in range(4)))
    dot = min(1.0, max(0.0, dot))
    return 2.0 * math.acos(dot)


def _extract_objects_and_hands(
    payload: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if isinstance(payload, list):
        return [o for o in payload if isinstance(o, dict)], []
    if isinstance(payload, dict):
        objs = [o for o in (payload.get("objects") or []) if isinstance(o, dict)]
        hands = [h for h in (payload.get("hands") or []) if isinstance(h, dict)]
        return objs, hands
    return [], []


def _extract_hand_pos(hand: dict[str, Any]) -> list[float] | None:
    pos = hand.get("pos")
    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
        return [float(pos[0]), float(pos[1]), float(pos[2])]
    cxy = hand.get("center_xy")
    if isinstance(cxy, (list, tuple)) and len(cxy) >= 2:
        return [float(cxy[0]), float(cxy[1]), float(hand.get("z_min", hand.get("z", 0.0)))]
    return None


def _is_object_held(
    obj: dict[str, Any],
    hands: list[dict[str, Any]],
    *,
    z_floor: float = 0.0,
    z_clear_above: float | None = None,
) -> tuple[bool, float | None]:
    """Return (still_held, min_palm_dist_m)."""
    pos = obj.get("pos")
    if not hands or not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return False, None
    pos3 = [float(pos[0]), float(pos[1]), float(pos[2])]
    min_dist: float | None = None
    for h in hands:
        hp = _extract_hand_pos(h)
        if hp is None:
            continue
        d = _vec_dist(pos3, hp)
        if min_dist is None or d < min_dist:
            min_dist = d
    if min_dist is None or min_dist > HELD_PALM_PROXIMITY_M:
        return False, min_dist
    z_min = obj.get("z_min")
    z_rest = obj.get("z_rest")
    lifted = False
    if z_clear_above is not None and pos3[2] > z_clear_above:
        lifted = True
    elif isinstance(z_min, (int, float)) and float(z_min) > z_floor + HELD_LIFT_THRESHOLD_M:
        lifted = True
    elif isinstance(z_rest, (int, float)) and (pos3[2] - float(z_rest)) > HELD_LIFT_THRESHOLD_M:
        lifted = True
    return lifted, min_dist


def container_contains_xy(obj_pos: list[float], cont: dict[str, Any]) -> tuple[bool, float]:
    """Mirror harness `_container_contains_xy` and also return center XY distance."""
    cpos = cont.get("pos")
    if not isinstance(cpos, (list, tuple)) or len(cpos) < 2:
        return False, float("inf")
    coff = cont.get("center_offset_xy")
    ox = float(coff[0]) if isinstance(coff, (list, tuple)) and len(coff) >= 2 else 0.0
    oy = float(coff[1]) if isinstance(coff, (list, tuple)) and len(coff) >= 2 else 0.0
    cx = float(cpos[0]) + ox
    cy = float(cpos[1]) + oy
    he = cont.get("half_extents_xy") or cont.get("half_extents")
    hx = float(he[0]) if isinstance(he, (list, tuple)) and len(he) >= 2 else 0.12
    hy = float(he[1]) if isinstance(he, (list, tuple)) and len(he) >= 2 else 0.12
    dx = abs(float(obj_pos[0]) - cx)
    dy = abs(float(obj_pos[1]) - cy)
    xy_err = math.hypot(dx, dy)
    return (dx <= hx and dy <= hy), xy_err


def check_point_in_destination_spec(
    pos_xyz: list[float],
    dest_spec: dict[str, Any],
) -> tuple[bool, bool, bool, float]:
    """Match Gen-2 `suite_verifiers.check_point_in_destination_spec`.

    Returns `(relation_ok, in_xy, in_z, xy_err_m)`.
    """
    tx, ty = float(dest_spec["xy"][0]), float(dest_spec["xy"][1])
    r_xy = max(0.035, float(dest_spec.get("xy_radius", 0.080)))
    z_floor = float(dest_spec.get("z_floor", 0.0))
    z_rim = float(dest_spec.get("z_rim", z_floor + 0.050))
    rel = str(dest_spec.get("relation", "in")).strip().lower()
    obj_half_h = max(0.010, float(dest_spec.get("obj_half_height_m", 0.030)))

    xy_err = math.hypot(float(pos_xyz[0]) - tx, float(pos_xyz[1]) - ty)
    z = float(pos_xyz[2])

    if rel == "in":
        in_xy = xy_err <= max(r_xy * 1.05, 0.060)
        in_z = (z_floor - 0.025) <= z <= (z_rim + obj_half_h + 0.045)
        return (in_xy and in_z), in_xy, in_z, xy_err
    if rel == "on":
        in_xy = xy_err <= max(r_xy * 1.12, 0.070)
        in_z = (z_floor - 0.025) <= z <= (z_rim + obj_half_h + 0.060)
        return (in_xy and in_z), in_xy, in_z, xy_err
    if rel == "near":
        in_cavity = (xy_err < r_xy * 0.72) and (z <= z_rim + obj_half_h + 0.035)
        in_xy = (not in_cavity) and (r_xy * 0.72 <= xy_err <= r_xy + 0.120)
        in_z = -0.020 <= z <= obj_half_h + 0.085
        return (in_xy and in_z), in_xy, in_z, xy_err
    in_xy = xy_err <= max(r_xy, 0.070)
    in_z = -0.020 <= z <= obj_half_h + 0.085
    return (in_xy and in_z), in_xy, in_z, xy_err


def _find_object(
    objects: list[dict[str, Any]],
    keywords: list[str],
    *,
    category: str | None = None,
) -> dict[str, Any] | None:
    pool = [
        o
        for o in objects
        if category is None
        or (category == "container" and o.get("category") == "container")
        or (category == "object" and o.get("category") != "container")
    ]
    for kw in keywords:
        kl = kw.lower()
        for o in pool:
            hay = " ".join(
                str(o.get(k) or "") for k in ("id", "asset_id", "name", "display_name")
            ).lower()
            if kl and kl in hay:
                return o
    return None


def _match_from_goal(
    objects: list[dict[str, Any]],
    goal: str,
    *,
    category: str,
) -> dict[str, Any] | None:
    gl = (goal or "").lower()
    pool = [
        o
        for o in objects
        if (category == "container" and o.get("category") == "container")
        or (category == "object" and o.get("category") != "container")
    ]
    best: dict[str, Any] | None = None
    best_len = 0
    for o in pool:
        tokens = [
            str(o.get(k) or "").lower()
            for k in ("id", "asset_id", "name", "display_name")
            if o.get(k)
        ]
        for tok in tokens:
            for part in re.findall(r"[a-z0-9]+", tok):
                if len(part) >= 3 and part in gl and len(part) > best_len:
                    best = o
                    best_len = len(part)
    if best is not None:
        return best
    return pool[0] if len(pool) == 1 else None


def score_objects(
    objects_payload: Any,
    *,
    scene: str | None = None,
    goal: str | None = None,
    oracle_spec: dict[str, Any] | None = None,
    target_slots: list[str] | None = None,
    start_objects_payload: Any | None = None,
) -> dict[str, Any]:
    """Decide physical task success strictly from object positions/containment."""
    objects, hands = _extract_objects_and_hands(objects_payload)
    start_objs, _ = _extract_objects_and_hands(start_objects_payload) if start_objects_payload is not None else ([], [])
    start_pos_by_id = {
        str(o.get("id") or o.get("asset_id") or ""): [float(v) for v in o["pos"][:3]]
        for o in start_objs
        if isinstance(o.get("pos"), (list, tuple)) and len(o["pos"]) >= 3
    }

    displacements_m: dict[str, float] = {}
    for o in objects:
        oid = str(o.get("id") or o.get("asset_id") or "")
        pos = o.get("pos")
        if oid and oid in start_pos_by_id and isinstance(pos, (list, tuple)) and len(pos) >= 3:
            displacements_m[oid] = round(_vec_dist([float(v) for v in pos[:3]], start_pos_by_id[oid]), 4)

    # 1) Gen-2 oracle place_destination (e.g. gen2_eval_E2_0003 banana -> basket)
    if isinstance(oracle_spec, dict) and oracle_spec.get("eval_mode") == "place_destination":
        dest = oracle_spec.get("destination") or {}
        target = None
        if target_slots:
            target = _find_object(objects, target_slots, category="object")
        if target is None and goal:
            target = _match_from_goal(objects, goal, category="object")
        if target is None:
            non_cont = [o for o in objects if o.get("category") != "container"]
            target = non_cont[0] if non_cont else None
        if target is None or not isinstance(target.get("pos"), (list, tuple)):
            return {
                "success": False,
                "rule": "oracle_place_destination",
                "reason": "target object missing from /objects payload",
                "displacements_m": displacements_m,
            }
        tpos = [float(v) for v in target["pos"][:3]]
        rel_ok, in_xy, in_z, xy_err = check_point_in_destination_spec(tpos, dest)
        z_floor = float(dest.get("z_floor", 0.0))
        z_rim = float(dest.get("z_rim", z_floor + 0.05))
        still_held, palm_dist = _is_object_held(
            target, hands, z_floor=z_floor, z_clear_above=z_rim + 0.02
        )
        ok = bool(rel_ok and not still_held)
        if ok:
            reason = "target resting inside destination bounds"
        elif still_held:
            reason = "target still held above destination rim (not released)"
        elif not in_xy:
            reason = f"target outside destination XY radius (err={xy_err:.3f}m)"
        else:
            reason = f"target outside destination Z bounds (z={tpos[2]:.3f}m)"
        return {
            "success": ok,
            "rule": "oracle_place_destination",
            "scene": scene,
            "target_object": target.get("id") or target.get("name"),
            "target_pos": [round(v, 4) for v in tpos],
            "destination": dest,
            "in_xy": in_xy,
            "in_z": in_z,
            "xy_err_m": round(xy_err, 4),
            "z_m": round(tpos[2], 4),
            "still_held": still_held,
            "min_palm_dist_m": round(palm_dist, 4) if palm_dist is not None else None,
            "displacements_m": displacements_m,
            "reason": reason,
        }

    # 2) Gen-2 oracle strict_so3_goal (e.g. gen2_eval_E4_0000 bottle + cap)
    if isinstance(oracle_spec, dict) and oracle_spec.get("eval_mode") == "strict_so3_goal":
        goal_positions = oracle_spec.get("goal_obj_pos") or []
        goal_quats = oracle_spec.get("goal_obj_quat") or []
        slots = target_slots or [
            str(o.get("id") or "") for o in objects if o.get("category") != "container"
        ]
        per_obj: list[dict[str, Any]] = []
        all_ok = bool(goal_positions)
        for idx, gpos in enumerate(goal_positions):
            slot_hint = slots[idx] if idx < len(slots) else ""
            obj = _find_object(objects, [slot_hint], category="object") if slot_hint else None
            if obj is None and idx < len(objects):
                obj = objects[idx]
            if obj is None or not isinstance(obj.get("pos"), (list, tuple)):
                all_ok = False
                per_obj.append({"slot": slot_hint, "found": False, "ok": False})
                continue
            pos = [float(v) for v in obj["pos"][:3]]
            dp = _vec_dist(pos, [float(v) for v in gpos[:3]])
            dtheta: float | None = None
            quat_ok = True
            if idx < len(goal_quats):
                q_actual = obj.get("quat_wxyz") or obj.get("quat")
                if isinstance(q_actual, (list, tuple)) and len(q_actual) >= 4:
                    dtheta = _quat_geodesic_rad(
                        [float(v) for v in q_actual[:4]],
                        [float(v) for v in goal_quats[idx][:4]],
                    )
                    quat_ok = dtheta <= STRICT_SO3_MAX_DTHETA_RAD
            obj_ok = (dp <= STRICT_SO3_MAX_DP_M) and quat_ok
            if not obj_ok:
                all_ok = False
            per_obj.append(
                {
                    "slot": obj.get("id") or slot_hint,
                    "found": True,
                    "pos": [round(v, 4) for v in pos],
                    "goal_pos": [round(float(v), 4) for v in gpos[:3]],
                    "dp_m": round(dp, 4),
                    "dtheta_rad": round(dtheta, 4) if dtheta is not None else None,
                    "ok": obj_ok,
                }
            )
        return {
            "success": all_ok,
            "rule": "oracle_strict_so3_goal",
            "scene": scene,
            "objects_eval": per_obj,
            "displacements_m": displacements_m,
            "reason": "all targets within strict SO(3) goal" if all_ok else "target pose(s) outside strict SO(3) goal",
        }

    # 3) Explicit container object in /objects payload (static presets or synthetic banana->basket)
    containers = [o for o in objects if o.get("category") == "container"]
    non_containers = [o for o in objects if o.get("category") != "container"]
    if containers and non_containers:
        target = _match_from_goal(objects, goal or "", category="object") or non_containers[0]
        cont = _match_from_goal(objects, goal or "", category="container") or containers[0]
        tpos = [float(v) for v in target["pos"][:3]]
        in_xy, xy_err = container_contains_xy(tpos, cont)
        c_z_min = float(cont.get("z_min", 0.0))
        c_z_top = float(cont.get("z_top", c_z_min + 0.12))
        he = target.get("half_extents") or [0.03, 0.03, 0.03]
        obj_half_z = float(he[2]) if len(he) >= 3 else 0.03
        in_z = (c_z_min - 0.03) <= tpos[2] <= (c_z_top + max(0.06, obj_half_z + 0.04))
        still_held, palm_dist = _is_object_held(
            target, hands, z_floor=c_z_min, z_clear_above=c_z_top + 0.02
        )
        ok = bool(in_xy and in_z and not still_held)
        if ok:
            reason = f"{target.get('id')} contained inside {cont.get('id')}"
        elif still_held:
            reason = f"{target.get('id')} still held above {cont.get('id')}"
        elif not in_xy:
            reason = f"{target.get('id')} outside {cont.get('id')} XY footprint (err={xy_err:.3f}m)"
        else:
            reason = f"{target.get('id')} outside {cont.get('id')} Z bounds (z={tpos[2]:.3f}m)"
        return {
            "success": ok,
            "rule": "container_containment",
            "scene": scene,
            "target_object": target.get("id") or target.get("name"),
            "target_pos": [round(v, 4) for v in tpos],
            "container": cont.get("id") or cont.get("name"),
            "container_pos": [round(float(v), 4) for v in (cont.get("pos") or [0, 0, 0])[:3]],
            "in_xy": in_xy,
            "in_z": in_z,
            "xy_err_m": round(xy_err, 4),
            "z_m": round(tpos[2], 4),
            "still_held": still_held,
            "min_palm_dist_m": round(palm_dist, 4) if palm_dist is not None else None,
            "displacements_m": displacements_m,
            "reason": reason,
        }

    # 4) Two-handed bottle + cap relative placement (when no oracle_spec is attached)
    bottle = _find_object(objects, ["bottle"], category="object")
    cap = _find_object(objects, ["cap"], category="object")
    if bottle is not None and cap is not None:
        bpos = [float(v) for v in bottle["pos"][:3]]
        cpos = [float(v) for v in cap["pos"][:3]]
        xy_dist = math.hypot(cpos[0] - bpos[0], cpos[1] - bpos[1])
        b_rad = float(bottle.get("radius_xy") or 0.045)
        b_z_top = float(bottle.get("z_top") or (bpos[2] + 0.09))
        cap_z_min = float(cap.get("z_min") if cap.get("z_min") is not None else (cpos[2] - 0.015))
        aligned_xy = xy_dist <= max(b_rad, 0.045)
        seated_z = (b_z_top - 0.035) <= cap_z_min <= (b_z_top + 0.040)
        moved = True
        if start_pos_by_id:
            moved = any(d >= 0.02 for d in displacements_m.values())
        ok = bool(aligned_xy and seated_z and moved)
        return {
            "success": ok,
            "rule": "bottle_cap_alignment",
            "scene": scene,
            "bottle_pos": [round(v, 4) for v in bpos],
            "cap_pos": [round(v, 4) for v in cpos],
            "xy_dist_m": round(xy_dist, 4),
            "cap_z_min_m": round(cap_z_min, 4),
            "bottle_z_top_m": round(b_z_top, 4),
            "aligned_xy": aligned_xy,
            "seated_z": seated_z,
            "moved": moved,
            "displacements_m": displacements_m,
            "reason": (
                "cap aligned on bottle top"
                if ok
                else f"cap/bottle misaligned (xy={xy_dist:.3f}m, cap_z_min={cap_z_min:.3f}m, bottle_z_top={b_z_top:.3f}m)"
            ),
        }

    return {
        "success": False,
        "rule": "unmatched",
        "scene": scene,
        "object_ids": [o.get("id") for o in objects],
        "displacements_m": displacements_m,
        "reason": "no container, oracle_spec, or bottle+cap rule matched /objects payload",
    }


def check_goal(session_objects: Any, oracle_spec: dict[str, Any] | None,
               goal_kind: str) -> tuple[bool, list[str], dict[str, Any]]:
    """Check a snapshot; optional goal/target_slots metadata lives in oracle_spec.

    goal_kind is the oracle eval_mode (or a natural-language goal for legacy
    container/relative checks). Inputs are never mutated.
    """
    spec = dict(oracle_spec or {})
    if goal_kind in ("place_destination", "strict_so3_goal"):
        spec.setdefault("eval_mode", goal_kind)
    metrics = score_objects(session_objects, oracle_spec=spec,
                            target_slots=spec.get("target_slots"),
                            goal=spec.get("goal") or goal_kind)
    ok = bool(metrics["success"])
    return ok, [] if ok else [metrics["reason"]], metrics
