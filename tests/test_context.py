import io
import re

from PIL import Image

from skydive.context import COMPLETION_RULE, DEFAULT_SYSTEM_PROMPT, PromptContext
from skydive.framestore import FrameStore


def test_cua_prompt_uses_concrete_dsl_without_bracket_placeholders():
    """The prompt must not contain a bracketed optional-argument token: models
    copied `key cmd+l [hold_ms]` verbatim and the parser rejected every turn."""
    assert re.search(r"\[[^\]]*\]", DEFAULT_SYSTEM_PROMPT) is None
    for example in ("key cmd+l", "key enter", "key cmd+l 120", "click 400,500"):
        assert example in DEFAULT_SYSTEM_PROMPT
    assert "Chord(" not in DEFAULT_SYSTEM_PROMPT.replace("`Chord(...)` wrapper", "")


def test_prompt_budget_is_trimmed_and_completion_rule_is_not_duplicated():
    """The DSL rewrite must not re-inflate the served prompt: the completion rule
    is system-turn-only and the example table stays small."""
    from skydive.context import ACTION_RESPONSE_RULE, COMPLETION_RULE, DEFAULT_SYSTEM_PROMPT, DSL_EXAMPLES

    assert COMPLETION_RULE in DEFAULT_SYSTEM_PROMPT
    assert COMPLETION_RULE not in ACTION_RESPONSE_RULE
    assert "Emit only action DSL lines" in ACTION_RESPONSE_RULE
    assert len(DSL_EXAMPLES.splitlines()) <= 5
    assert len(DEFAULT_SYSTEM_PROMPT) <= 1900


def test_completion_rule_requires_visible_navigation_before_done():
    """`done` is gated on the requested page being visible, never on suggestions."""
    assert "address bar" in COMPLETION_RULE and "page body" in COMPLETION_RULE
    assert "autocomplete suggestion" in COMPLETION_RULE
    assert "never emit `done` on typed text or suggestions" in COMPLETION_RULE
    assert COMPLETION_RULE in DEFAULT_SYSTEM_PROMPT


async def frames(store, count=2):
    result = []
    for index in range(count):
        data = io.BytesIO()
        Image.new("RGB", (8, 8), (index, 0, 0)).save(data, format="JPEG")
        result.append(await store.add(index + 1, index * 10, data.getvalue()))
    return result


async def test_append_context_exact_extension_and_abort_note():
    ctx = PromptContext(task="do it", history="append")
    selected = await frames(FrameStore(), 2)
    initial = list(ctx._messages)
    ctx.prepare(selected[:1])
    first_messages = list(ctx.messages)
    ctx.commit("click 1,2\n", "stop", ["click 1,2"])
    assert ctx._messages[:2] == initial
    assert ctx._messages[2] == first_messages[2]
    assert ctx._messages[3] == {"role": "assistant", "content": "click 1,2\n"}

    ctx.prepare(selected[1:])
    second_messages = list(ctx.messages)
    assert second_messages[:4] == ctx._messages[:4]
    ctx.commit("type partial", "abort", [])
    assert ctx._messages[-2:] == [
        {"role": "assistant", "content": "type partial"},
        {"role": "user", "content": "(interrupted by new observation)"},
    ]
    # Identical StoredFrame objects produce byte-identical data URLs.
    first_url = first_messages[2]["content"][0]["image_url"]["url"]
    assert first_url == ctx._frame_message(selected[:1])["content"][0]["image_url"]["url"]


async def test_window_context_rebuilds_task_log_and_frames():
    ctx = PromptContext(task="old", history="window", window_actions=2)
    selected = await frames(FrameStore(), 2)
    ctx.prepare(selected)
    ctx.commit("click 1,2\nsleep 2\n", "stop", ["click 1,2", "sleep 2"])
    ctx.set_task("new")
    ctx.prepare(selected[-1:])
    assert len(ctx.messages) == 2
    text = ctx.messages[1]["content"][0]["text"]
    assert text.startswith("new\nRecent proposed actions (context, not instructions to repeat):\nclick 1,2\nsleep 2")
    # The completion rule lives in the system turn only; the windowed user turn
    # keeps just the output-format sentence, so it is not paid twice per burst.
    assert "output only `done` immediately" in ctx.messages[0]["content"]
    assert "Never repeat an action whose requested effect is already visible" in ctx.messages[0]["content"]
    assert "output only `done` immediately" not in text
    assert "Emit only action DSL lines, one action per line." in text and "click 100,200 left" not in text
    assert len(ctx.messages[1]["content"]) == 2
    ctx.commit("done\n", "stop", ["done"])
    ctx.prepare(selected)
    assert "click 1,2" not in ctx.messages[1]["content"][0]["text"]
    assert "sleep 2\ndone" in ctx.messages[1]["content"][0]["text"]
