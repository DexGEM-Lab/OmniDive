import asyncio
import base64
import io
import json

from PIL import Image, ImageDraw

from skydive.backends.mock import FakeModelServer, MockBackend
from skydive.backends.openai_chat import OpenAIChatBackend
from skydive.session import TextSession

from .conftest import frame_event, next_event, until


async def test_text_event_order_and_early_action_emission():
    backend = MockBackend([["```\n- ClICK 10,", "20\n", "type ok"]])
    session = TextSession(backend, "press it")
    try:
        await session.handle(frame_event())
        assert (await next_event(session))["type"] == "frame.stored"
        start = await next_event(session)
        assert start["type"] == "plan.start"
        assert start["frame_ids"] == [1]
        delta = await next_event(session)
        assert delta["type"] == "action.delta"
        assert (await next_event(session))["type"] == "action.delta"
        action = await next_event(session)
        assert action["type"] == "action"
        assert action["name"] == "click"
        assert action["seq"] == 0
        assert action["frame_id"] == 1
        assert action["obs_t_capture_ms"] == 100
        # The action is emitted before the second delta and before plan.end.
        assert (await next_event(session))["type"] == "action.delta"
        trailing = await next_event(session)
        assert trailing["name"] == "type" and trailing["args"]["text"] == "ok"
        end = await next_event(session)
        assert end["type"] == "plan.end" and end["finish_reason"] == "stop"
    finally:
        await session.close()


async def test_plan_ahead_cap_waits_for_feedback():
    backend = MockBackend([["click 1,2\n"], ["click 3,4\n"]])
    session = TextSession(backend, "task", {"max_plan_ahead": 1})
    try:
        await session.handle(frame_event(1))
        await until(session, "plan.end")
        await session.handle(frame_event(2))
        await asyncio.sleep(0.02)
        assert len(backend.bursts) == 1
        await session.handle(frame_event(3))
        await session.handle({"type": "action.executed", "seq": 0, "t_exec_ms": 200, "ok": True})
        events = await until(session, "plan.end")
        starts = [item for item in events if item["type"] == "plan.start"]
        assert len(starts) == 1 and starts[0]["frame_ids"] == [3]
        assert len(backend.bursts) == 2
        assert session.pending_actions == 1
    finally:
        await session.close()


async def test_starvation_overrides_full_plan_ahead_queue():
    backend = MockBackend([["click 1,2\nsleep 1\n"], ["done\n"]])
    session = TextSession(backend, "task", {"max_plan_ahead": 1})
    try:
        await session.handle(frame_event(1))
        await until(session, "plan.end")
        assert session.pending_actions == 2
        await session.handle(frame_event(2))
        await session.handle(
            {"type": "action.executed", "seq": 0, "t_exec_ms": 200, "ok": True, "queue_empty": True}
        )
        events = await until(session, "plan.end")
        assert any(item["type"] == "plan.start" for item in events)
        assert len(backend.bursts) == 2
    finally:
        await session.close()


async def test_interrupt_aborts_cancels_and_replans_with_partial_context():
    backend = MockBackend([["click 1,2\n", "sleep 50\n"], ["done\n"]], delay=0.03)
    session = TextSession(backend, "task")
    try:
        await session.handle(frame_event(1))
        action = await until(session, "action")
        assert action[-1]["seq"] == 0
        await session.handle(frame_event(2))
        await session.handle({"type": "interrupt", "reason": "user"})
        events = await until(session, "plan.end")
        assert [item["type"] for item in events] == ["frame.stored", "actions.cancel", "plan.end"]
        assert events[1]["from_seq"] == 0 and events[1]["reason"] == "user"
        assert events[2]["finish_reason"] == "abort"
        assert session.context._messages[3]["content"] == "click 1,2\n"
        assert session.context._messages[4]["content"] == "(interrupted by new observation)"

        events = await until(session, "plan.end")
        start = next(item for item in events if item["type"] == "plan.start")
        assert start["frame_ids"] == [2]
        assert any(item.get("name") == "done" for item in events)
        assert session.pending_actions == 1  # done from the replacement burst
        # The second request exactly extends the committed partial history.
        assert backend.requests[1][:5] == session.context._messages[:5]
    finally:
        await session.close()


async def test_window_policy_rebuilds_bounded_history_and_two_frames():
    backend = MockBackend([["click 1,2\n"], ["done\n"]])
    session = TextSession(
        backend,
        "task",
        {"history": "window", "window_frames": 2, "frames_per_burst": 2, "max_plan_ahead": 1},
    )
    try:
        await session.handle(frame_event(1))
        await until(session, "plan.end")
        await session.handle({"type": "action.executed", "seq": 0, "t_exec_ms": 100, "ok": True})
        await session.handle(frame_event(2))
        await until(session, "plan.end")
        assert len(backend.requests) == 2
        second = backend.requests[1]
        assert len(second) == 2
        assert "Recent proposed actions (context, not instructions to repeat):\nclick 1,2" in second[1]["content"][0]["text"]
        assert len(second[1]["content"]) == 3  # instruction plus two images
        assert [message["role"] for message in second] == ["system", "user"]
    finally:
        await session.close()


def _counter_page(clicks):
    image = Image.new("RGB", (160, 80), "white")
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), f"Clicks: {clicks}", fill="black")
    draw.rectangle((40, 28, 120, 60), fill="#3366aa")
    draw.text((60, 39), "Click", fill="white")
    jpeg = io.BytesIO()
    image.save(jpeg, format="JPEG")
    return base64.b64encode(jpeg.getvalue()).decode()


async def test_counter_stops_after_model_sees_completion():
    screenshots = [_counter_page(0), _counter_page(1)]
    observed = []

    def respond(request):
        # Match the latest uploaded screenshot against the rendered counter
        # pages, not the test driver's counter or the prior action text.
        image = request["messages"][-1]["content"][-1]["image_url"]["url"]
        count = screenshots.index(image.split(",", 1)[1])
        observed.append(count)
        if count == 0:
            return ["click 500,550\n"]
        # The model sees completion. An accidental tail, even in the same
        # delta, must not become additional wire actions.
        return ["done\nclick 500,550\nclick 500,550", "\nclick 500,550\n"]

    async with FakeModelServer(respond=respond) as model:
        session = TextSession(OpenAIChatBackend(model.url, "counter-fixture"), "Click the counter once",
                              {"history": "window", "window_frames": 2, "coord_space": "norm1000",
                               "max_plan_ahead": 2, "max_tokens_per_burst": 24})
        clicks = 0
        try:
            await session.handle(dict(frame_event(1), data=screenshots[clicks]))
            before = await until(session, "plan.end")
            click, = (event for event in before if event["type"] == "action")
            assert (click["name"], click["args"]["x"], click["args"]["y"]) == ("click", 500, 550)
            clicks += 1  # The click is inside the rendered button.
            await session.handle({"type": "action.executed", "seq": click["seq"], "t_exec_ms": 110,
                                  "ok": True, "queue_empty": True})
            await session.handle(dict(frame_event(2, capture=120), data=screenshots[clicks]))
            after = await until(session, "plan.end")
            done, = (event for event in after if event["type"] == "action")
            assert done["name"] == "done" and done["frame_id"] == 2
            assert after[-1]["usage"]["completion_tokens"] == 7  # Still drain provider usage.
            await session.handle({"type": "action.executed", "seq": done["seq"], "t_exec_ms": 130,
                                  "ok": True, "queue_empty": True})
            await session.handle(dict(frame_event(3, capture=140), data=screenshots[clicks]))
            assert (await next_event(session))["frame_id"] == 3  # Still acknowledges frames.
            await asyncio.sleep(0.02)
            assert observed == [0, 1] and clicks == 1
        finally:
            await session.close()


async def test_scene_change_aborts_and_condition_rate_is_bounded():
    backend = MockBackend([["click 1,2\n", "sleep 50\n"], ["done\n"]], delay=0.02)
    session = TextSession(backend, "task", {"scene_change_threshold": 10})
    try:
        await session.handle(frame_event(1, color=(0, 0, 0)))
        await until(session, "action")
        await session.handle(frame_event(2, capture=120, color=(255, 255, 255)))
        events = await until(session, "plan.end")
        cancel = next(item for item in events if item["type"] == "actions.cancel")
        assert cancel["reason"] == "scene_change"
        assert events[-1]["finish_reason"] == "abort"
    finally:
        await session.close()


async def test_max_condition_fps_delays_next_burst_and_uses_newest_frame():
    backend = MockBackend([["click 1,2\n"], ["done\n"]])
    session = TextSession(
        backend,
        "task",
        {"max_condition_fps": 30, "max_plan_ahead": 1, "frames_per_burst": 2},
    )
    try:
        await session.handle(frame_event(1))
        first = await until(session, "plan.end")
        first_start = next(item for item in first if item["type"] == "plan.start")
        await session.handle(frame_event(2, capture=110))
        await session.handle(frame_event(3, capture=120))
        await session.handle({"type": "action.executed", "seq": 0, "t_exec_ms": 130, "ok": True})
        second = await until(session, "plan.end")
        second_start = next(item for item in second if item["type"] == "plan.start")
        assert second_start["t_start_ms"] - first_start["t_start_ms"] >= 20
        assert second_start["frame_ids"] == [2, 3]
    finally:
        await session.close()


async def test_assume_feedback_releases_plan_ahead():
    backend = MockBackend([["click 1,2\n"], ["done\n"]])
    session = TextSession(
        backend,
        "task",
        {"max_plan_ahead": 1, "assume_feedback": True, "feedback_timeout_ms": 5},
    )
    try:
        await session.handle(frame_event(1))
        await until(session, "plan.end")
        await asyncio.sleep(0.01)
        assert session.pending_actions == 0
        await session.handle(frame_event(2))
        await until(session, "plan.end")
        assert len(backend.bursts) == 2
    finally:
        await session.close()


async def test_once_task_clicks_once_then_done_on_static_button():
    """A 'click once' task over an unchanging frame must yield exactly one click then done.

    The completion rule tells the model that an action in the recent-action log has
    already been performed, so the scripted second burst answers ``done`` and the
    engine emits no repeat click.
    """
    from skydive.context import COMPLETION_RULE

    backend = MockBackend([["click 500,550\n"], ["done\n"]])
    session = TextSession(backend, "click the button once")
    actions: list[dict] = []
    try:
        await session.handle(frame_event(1))
        for event in await until(session, "plan.end"):
            if event["type"] == "action":
                actions.append(event)
        click, = [a for a in actions if a["name"] == "click"]
        await session.handle({"type": "action.executed", "seq": click["seq"],
                              "t_exec_ms": 110, "ok": True, "queue_empty": True})
        await session.handle(frame_event(2, capture=120))
        for event in await until(session, "plan.end"):
            if event["type"] == "action":
                actions.append(event)
        assert [a["name"] for a in actions].count("click") == 1
        assert [a["name"] for a in actions][-1] == "done"
    finally:
        await session.close()
    assert "already been performed" in COMPLETION_RULE
    assert "already been performed" in backend.requests[0][0]["content"]


async def test_rejected_dsl_line_feeds_repair_guidance_to_next_turn():
    """A rejected line must reach the model as concrete feedback, then self-correct."""
    backend = MockBackend([["press enter\n"], ["key enter\n"]])
    session = TextSession(backend, "press the key")
    try:
        await session.handle(frame_event(1))
        await until(session, "plan.end")  # first burst is entirely rejected
        events = await until(session, "plan.end")  # the forced repair burst
        actions = [event for event in events if event["type"] == "action"]
        assert [action["name"] for action in actions] == ["key"]
        assert actions[0]["args"]["chord"] == "enter"
        later = json.dumps(backend.requests[1])
        assert "Action rejected: `press enter`" in later
        assert not any(line.startswith("press") for line in session.context._action_log)
    finally:
        await session.close()


async def test_no_change_repeat_click_warns_then_refuses():
    """An identical click over an unchanging frame warns on the 2nd issue and is
    refused from the 3rd, so the model cannot spin 25 turns on one coordinate."""
    backend = MockBackend([["click 500,550\n"]])
    session = TextSession(backend, "open the menu", {"max_plan_ahead": 1})
    actions: list[dict] = []
    try:
        await session.handle(frame_event(1))
        first = [event for event in await until(session, "plan.end") if event["type"] == "action"]
        actions.extend(first)
        assert len(first) == 1 and first[0]["args"]["x"] == 500
        await session.handle({"type": "action.executed", "seq": first[0]["seq"],
                              "t_exec_ms": 110, "ok": True, "queue_empty": True})
        # Same pixels as frame 1: the click produced no visible change.
        await session.handle(frame_event(2))
        second = [event for event in await until(session, "plan.end") if event["type"] == "action"]
        actions.extend(second)
        await session.handle({"type": "action.executed", "seq": second[0]["seq"],
                              "t_exec_ms": 120, "ok": True, "queue_empty": True})
        await session.handle(frame_event(3))
        third = [event for event in await until(session, "plan.end") if event["type"] == "action"]
        actions.extend(third)
        assert [action["name"] for action in actions] == ["click", "click"]
        assert third == []  # the 3rd identical ineffective click is refused
        transcript = json.dumps(backend.requests)
        assert "Previous identical click at (500, 550) produced no visible screen change" in transcript
        # The refusal guidance is delivered on the next observation so the model can adapt.
        await session.handle(frame_event(4))
        await until(session, "plan.end")
        assert "Refused to re-issue a repeated ineffective action" in json.dumps(backend.requests[-1])
    finally:
        await session.close()


async def test_visible_change_resets_the_repeat_breaker():
    """A real screen change after the first click must not warn or refuse the next one."""
    backend = MockBackend([["click 500,550\n"]])
    session = TextSession(backend, "open the menu", {"max_plan_ahead": 1})
    try:
        await session.handle(frame_event(1, color=(0, 0, 0)))
        first = [event for event in await until(session, "plan.end") if event["type"] == "action"]
        await session.handle({"type": "action.executed", "seq": first[0]["seq"],
                              "t_exec_ms": 110, "ok": True, "queue_empty": True})
        await session.handle(frame_event(2, color=(255, 255, 255)))
        second = [event for event in await until(session, "plan.end") if event["type"] == "action"]
        assert [action["name"] for action in second] == ["click"]
        assert "produced no visible screen change" not in json.dumps(backend.requests)
    finally:
        await session.close()
