import pytest

from skydive.parsers.actions import parse_action_line


def test_optional_drag_button_can_be_omitted_before_duration():
    assert parse_action_line("drag 88,242 437,307 500").args == {
        "x1": 88, "y1": 242, "x2": 437, "y2": 307, "button": "left", "ms": 500}
    assert parse_action_line("drag 1,2 3,4 right 100").args["button"] == "right"
    with pytest.raises(ValueError):
        parse_action_line("drag 1,2 3,4 -1")


def test_optional_click_button_can_be_omitted_before_count():
    assert parse_action_line("click 1,2 2").args == {"x": 1, "y": 2, "button": "left", "count": 2}
    assert parse_action_line("click 1,2 right 2").args["button"] == "right"
    with pytest.raises(ValueError):
        parse_action_line("click 1,2 0")
