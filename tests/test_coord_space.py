from skydive.context import DEFAULT_SYSTEM_PROMPT, COORD_SPACE_RULES, PromptContext, system_prompt_for


def test_system_prompt_pixel_keeps_grounding_sentence():
    assert system_prompt_for(DEFAULT_SYSTEM_PROMPT, "pixel") == DEFAULT_SYSTEM_PROMPT


def test_system_prompt_norm1000_replaces_grounding_sentence():
    prompt = system_prompt_for(DEFAULT_SYSTEM_PROMPT, "norm1000")
    assert "0-1000 grid" in prompt and "pixel space" not in prompt
    assert prompt.index("click 400,500") < prompt.index("0-1000 grid")  # DSL block untouched


def test_system_prompt_custom_base_gets_rule_appended():
    prompt = system_prompt_for("You are an agent.", "norm1000")
    assert prompt.endswith(COORD_SPACE_RULES["norm1000"])


def test_prompt_context_rejects_unknown_space():
    import pytest
    with pytest.raises(ValueError):
        PromptContext(task="t", coord_space="meters")
    ctx = PromptContext(task="t", coord_space="norm1000")
    assert ctx.coord_space == "norm1000" and "0-1000" in ctx.system_prompt
