"""Derive a containment goal for the physical gate when no oracle was registered.

The public edge never calls ``POST /session/{id}/goal``, so the facade reconstructs
the benchmark's object->container ``place_destination`` spec from the request
instruction plus the gateway's live fixtures (containers) and, as a fallback, the
scene preset's default goal/slots. Verb-agnostic: "put/place/move/drop X in/into/
onto/inside Y". When nothing can be derived the gate keeps its generic containment
rule (no spec), i.e. previous behaviour.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

CONTAINMENT_VERBS = frozenset({
    "put", "place", "move", "drop", "insert", "throw", "set", "lay", "bring", "transfer", "deposit",
})
CONTAINMENT_PREPOSITIONS = ("into", "inside", "within", "onto", "unto", "in", "on", "to")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NAME_KEYS = ("id", "asset_id", "slot", "name", "display_name", "en", "label")


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def match_named(items: Sequence[dict[str, Any]], parts: Sequence[str]) -> dict[str, Any] | None:
    """Longest single-token match of an item's names against ``parts`` (like the scorer)."""
    wanted = set(parts)
    best: dict[str, Any] | None = None
    best_len = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in _NAME_KEYS:
            value = item.get(key)
            if not value:
                continue
            for part in _TOKEN_RE.findall(str(value).lower()):
                if len(part) >= 3 and part in wanted and len(part) > best_len:
                    best, best_len = item, len(part)
    return best


def parse_containment(
    instruction: str,
    objects: Sequence[dict[str, Any]],
    containers: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return ``(target_object, destination_container)`` for an object->container goal."""
    parts = tokens(instruction)
    if not parts or not containers:
        return None, None
    verb_seen = any(p in CONTAINMENT_VERBS for p in parts)
    prep_index = next((i for i, p in enumerate(parts) if p in CONTAINMENT_PREPOSITIONS), None)
    if prep_index is None or not verb_seen:
        return None, None
    container = match_named(containers, parts[prep_index:]) or (list(containers)[0] if len(containers) == 1 else None)
    if container is None:
        return None, None
    target = match_named(objects, parts[:prep_index]) or match_named(objects, parts)
    if target is None and len(objects) == 1:
        target = objects[0]
    if target is None:
        return None, None
    return target, container


def destination_from_container(container: dict[str, Any]) -> dict[str, Any]:
    """Mirror the benchmark's ``place_destination`` destination from a live fixture."""
    pos = container.get("pos") or [0.0, 0.0, 0.0]
    offset = container.get("center_offset_xy") or [0.0, 0.0]
    half = container.get("half_extents_xy") or container.get("half_extents") or [0.12, 0.12]
    radius = container.get("radius_xy")
    if radius is None:
        radius = max(float(half[0]) if len(half) > 0 else 0.12, float(half[1]) if len(half) > 1 else 0.12)
    z_top = container.get("z_top")
    if z_top is None:
        z_top = container.get("height_z")
    z_floor = float(container.get("z_min") or 0.0)
    z_rim = float(z_top) if z_top is not None else z_floor + 0.09
    label = str(container.get("display_name") or container.get("name") or container.get("id") or "destination")
    return {
        "slot": container.get("id"),
        "en": label,
        "relation": "in",
        "xy": [round(float(pos[0]) + float(offset[0]), 4), round(float(pos[1]) + float(offset[1]), 4)],
        "xy_radius": round(float(radius), 4),
        "z_floor": round(z_floor, 4),
        "z_rim": round(z_rim, 4),
    }


def goal_spec_from_parts(
    target: dict[str, Any],
    container: dict[str, Any],
    instruction: str,
    *,
    source: str,
) -> dict[str, Any] | None:
    target_id = str(target.get("id") or target.get("asset_id") or target.get("name") or "")
    if not target_id or container is None:
        return None
    return {
        "oracle_spec": {"eval_mode": "place_destination", "destination": destination_from_container(container)},
        "goal": instruction,
        "target_slots": [target_id],
        "target_colors": [],
        "derived": True,
        "derived_source": source,
    }


def derive_goal_spec(
    instruction: str,
    objects: Sequence[dict[str, Any]],
    containers: Sequence[dict[str, Any]],
    *,
    source: str = "instruction",
) -> dict[str, Any] | None:
    target, container = parse_containment(instruction, objects, containers)
    if target is None or container is None:
        return None
    return goal_spec_from_parts(target, container, instruction, source=source)


def _slot_match(pool: Sequence[dict[str, Any]], names: Sequence[Any]) -> dict[str, Any] | None:
    wanted = {str(n).lower() for n in (names or []) if n}
    if not wanted:
        return None
    for item in pool:
        if not isinstance(item, dict):
            continue
        for key in _NAME_KEYS:
            if str(item.get(key) or "").lower() in wanted:
                return item
    return None


def spec_from_slots(
    target_slots: Sequence[Any],
    container_slots: Sequence[Any],
    objects: Sequence[dict[str, Any]],
    containers: Sequence[dict[str, Any]],
    instruction: str,
    *,
    source: str = "preset_slots",
) -> dict[str, Any] | None:
    """Last resort: the scene preset's declared target/container slots."""
    target = _slot_match(objects, target_slots)
    container = _slot_match(containers, container_slots)
    if target is None or container is None:
        return None
    return goal_spec_from_parts(target, container, instruction, source=source)
