from skydive_clients.executor import to_pixels


def test_norm1000_is_scaled_to_frame_pixels():
    action = {"seq": 1, "name": "drag", "args": {"x1": 100, "y1": 200, "x2": 500, "y2": 1000, "ms": 300}}
    out = to_pixels(action, "norm1000", (1280, 720))
    assert out["args"] == {"x1": 128, "y1": 144, "x2": 640, "y2": 720, "ms": 300}
    assert out["coord_space"] == "pixel" and action["args"]["x1"] == 100  # input untouched


def test_pixel_space_passes_through():
    action = {"seq": 2, "name": "click", "args": {"x": 640, "y": 360, "button": "left", "count": 1}}
    assert to_pixels(action, "pixel", (1280, 720)) is action


def test_scroll_amounts_are_not_scaled():
    action = {"seq": 3, "name": "scroll", "args": {"dy": 3, "dx": 0, "x": 500, "y": 500}}
    out = to_pixels(action, "norm1000", (1000, 500))
    assert out["args"] == {"dy": 3, "dx": 0, "x": 500, "y": 250}


def test_append_history_uses_normalized_system_prompt():
    from skydive.context import PromptContext

    ctx = PromptContext(task="test", history="append", coord_space="norm1000")
    assert ctx._messages[0]["content"] == ctx.system_prompt
    assert "0-1000 grid" in ctx._messages[0]["content"]
