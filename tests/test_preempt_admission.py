import base64
import io

import pytest
from PIL import Image, PngImagePlugin

from skydive.backends.mock import MockBackend
from skydive.preemption import admit_preemption, remaining_decode_ms
from skydive.session import TextSession
from .conftest import frame_event, until


@pytest.mark.parametrize(
    "left,material,admit",
    [(18, True, False), (19, True, True), (30, False, False), (0, True, False)],
)
def test_admission_threshold(left, material, admit):
    # MTP may deliver four accepted IDs in a single SSE event; count IDs not events.
    ms = remaining_decode_ms(40, 40 - left, 10000, 3)
    assert ms == left * 3
    assert admit_preemption(material, ms) is material
    assert admit_preemption(material, ms, 55) is admit
    assert not admit_preemption(True, 25, 25)
    assert admit_preemption(True, 27, 25)


def test_missing_count_and_finished_stream():
    assert remaining_decode_ms(24, None, 21, 3) == 48
    assert (
        remaining_decode_ms(24, None, None, 3) == 72
    )  # prefill doesn't spend decode time
    assert remaining_decode_ms(24, None, 1000, 3) == 0
    assert (
        remaining_decode_ms(24, 1, 0, 3, finished=True) == 0
    )  # terminal usage can trail EOS


async def test_duplicate_scene_finishes_without_cancel_or_another_turn():
    b = MockBackend([["click ", "1,2\n"]], delay=0.015)
    s = TextSession(b, "react", {"scene_change_threshold": 0})
    try:
        await s.handle(frame_event(1))
        await until(s, "action.delta")
        await s.handle(frame_event(2))
        events = await until(s, "plan.end")
        assert not any(e["type"] == "actions.cancel" for e in events)
        assert [e["frame_id"] for e in events if e["type"] == "action"] == [1]
        await s.handle(
            {
                "type": "action.executed",
                "seq": 0,
                "t_exec_ms": 125,
                "ok": True,
                "queue_empty": True,
            }
        )
        assert not s._eligible() and len(b.bursts) == 1
    finally:
        await s.close()


async def test_optional_work_cutoff_fences_partial_and_trailing_done():
    b = MockBackend([["click ", "1,2\ndone"], ["click 3,4"]], delay=0.025)
    s = TextSession(
        b,
        "react",
        {
            "scene_change_threshold": 1,
            "max_tokens_per_burst": 12,
            "preempt_remaining_ms": 55,
        },
    )
    try:
        await s.handle(frame_event(1))
        await until(s, "action.delta")
        new = frame_event(2, color=(255, 255, 255))
        await s.handle(new)
        await s.handle(
            {**new, "frame_id": 3}
        )  # should not clear the pending material replan
        stale = await until(s, "plan.end")
        assert [e["type"] for e in stale] == [
            "frame.stored",
            "actions.cancel",
            "frame.stored",
            "plan.end",
        ]
        assert stale[-1]["finish_reason"] == "stop"
        fresh = await until(s, "plan.end")
        assert [(e["name"], e["frame_id"]) for e in fresh if e["type"] == "action"] == [
            ("click", 3)
        ]
        assert len(b.bursts) == 2 and not s._done
    finally:
        await s.close()


async def test_explicit_interrupt_bypasses_short_tail_admission():
    b = MockBackend([["part", "done"], ["done"]], delay=0.025)
    s = TextSession(
        b,
        "react",
        {
            "scene_change_threshold": 1,
            "max_tokens_per_burst": 6,
            "preempt_remaining_ms": 55,
        },
    )
    try:
        await s.handle(frame_event(1))
        await until(s, "action.delta")
        await s.handle({"type": "interrupt", "reason": "user"})
        ev = await until(s, "plan.end")
        assert ev[-1]["finish_reason"] == "abort"
        assert not any(e["type"] == "action" for e in ev)
    finally:
        await s.close()


async def test_material_preempts_even_one_token_budget_by_default():
    backend = MockBackend([["click ", "1,2\n"], ["click 3,4"]], delay=0.025)
    session = TextSession(
        backend, "react", {"scene_change_threshold": 1, "max_tokens_per_burst": 1}
    )
    try:
        await session.handle(frame_event(1))
        await until(session, "action.delta")
        await session.handle(frame_event(2, color=(255, 255, 255)))
        stale = await until(session, "plan.end")
        assert any(e["type"] == "actions.cancel" for e in stale)
        assert not any(e["type"] == "action" for e in stale)
        assert stale[-1]["finish_reason"] == "abort"
        fresh = await until(session, "plan.end")
        assert [e["frame_id"] for e in fresh if e["type"] == "action"] == [2]
    finally:
        await session.close()


@pytest.mark.parametrize("cutoff", [-1, float("nan"), float("inf"), True, "25"])
async def test_invalid_opt_in_cutoff_rejected(cutoff):
    with pytest.raises(ValueError, match="preempt_remaining_ms"):
        TextSession(MockBackend(), "react", {"preempt_remaining_ms": cutoff})


def png_frame(i, color, note):
    buf = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("note", note)
    Image.new("RGB", (64, 36), color).save(buf, format="PNG", pnginfo=meta)
    return {**frame_event(i), "data": base64.b64encode(buf.getvalue()).decode()}


@pytest.mark.parametrize(
    "new_color, changed", [((0, 130, 0), True), ((255, 0, 0), False)]
)
async def test_signature_collision_and_reencoded_duplicate_at_boundary(
    new_color, changed
):
    # These red and green inputs are distinct in RGB but both have luminance 76.
    session = TextSession(
        MockBackend([["wait ", "100"], ["done"]], delay=0.025),
        "react",
        {"scene_change_threshold": 1},
    )
    try:
        await session.handle(png_frame(1, (255, 0, 0), "first"))
        await until(session, "action.delta")
        await session.handle(png_frame(2, new_color, "second"))
        events = await until(session, "plan.end")
        assert (
            next(e for e in events if e["type"] == "frame.stored")["change_score"] == 0
        )
        assert not any(e["type"] == "actions.cancel" for e in events)
        assert events[-1]["finish_reason"] == "stop"
        if changed:
            fresh = await until(session, "plan.end")
            assert [e["frame_ids"] for e in fresh if e["type"] == "plan.start"] == [[2]]
        else:
            assert not session._eligible() and len(session.backend.bursts) == 1
    finally:
        await session.close()
