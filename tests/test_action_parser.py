import pytest

from skydive.parsers.actions import (
    ActionParser,
    normalize_chord,
    parse_action_line,
    rejection_feedback,
)


@pytest.mark.parametrize(
    "line,name,args",
    [
        ("MOVE 10,20", "move", {"x": 10, "y": 20, "speed": "fast"}),
        ("move -1,+2 slow # pointer", "move", {"x": -1, "y": 2, "speed": "slow"}),
        ("down RIGHT", "down", {"button": "right"}),
        ("up middle", "up", {"button": "middle"}),
        ("click 4,5", "click", {"x": 4, "y": 5, "button": "left", "count": 1}),
        ("click 4,5 right 2", "click", {"x": 4, "y": 5, "button": "right", "count": 2}),
        ("drag 1,2 3,4 right 50", "drag", {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "button": "right", "ms": 50}),
        ("scroll 3,-2", "scroll", {"dy": 3, "dx": -2}),
        ("scroll 3 at 9,10", "scroll", {"dy": 3, "dx": 0, "x": 9, "y": 10}),
        ("key ctrl+s 20", "key", {"chord": "ctrl+s", "ms": 20}),
        ("type  hello # world ", "type", {"text": " hello # world "}),
        ("wait 1234", "wait", {"ms": 1234}),
        ("sleep 20", "sleep", {"ms": 20}),
        ("confirm 100 8,9", "confirm", {"ms": 100, "x": 8, "y": 9}),
        ("done verified", "done", {"text": "verified"}),
    ],
)
def test_action_table(line, name, args):
    action = parse_action_line(line)
    assert action.name == name
    assert action.args == args


@pytest.mark.parametrize("line", ["", "click nope", "scroll 1 sideways", "key", "sleep -1", "dance 1,2"])
def test_bad_action_lines(line):
    with pytest.raises(ValueError):
        parse_action_line(line)


@pytest.mark.parametrize(
    "line,chord,ms",
    [
        ("key cmd+l", "meta+l", None),
        ("key cmd+l [hold_ms]", "meta+l", None),
        ("key cmd+l [hold]", "meta+l", None),
        ("key Chord(Enter)", "enter", None),
        ("key Return", "enter", None),
        ("key ENTER", "enter", None),
        ("key enter", "enter", None),
        ("key CMD+Shift+L", "meta+shift+l", None),
        ("key Super+L 120", "meta+l", 120),
        ("key Control+Alt+Delete", "ctrl+alt+delete", None),
        ("key esc", "escape", None),
        ("key cmd+l 120", "meta+l", 120),
    ],
)
def test_key_chord_normalization_table(line, chord, ms):
    action = parse_action_line(line)
    assert action.name == "key" and action.args["chord"] == chord
    assert action.args.get("ms") == ms


def test_normalize_chord_handles_wrappers_and_case():
    assert normalize_chord("Chord(ENTER)") == "enter"
    assert normalize_chord("  cmd+L ") == "meta+l"
    assert normalize_chord("[Return]") == "enter"
    assert normalize_chord("super+shift+t") == "meta+shift+t"
    assert normalize_chord("") == ""


def test_rejection_feedback_suggests_the_key_repair():
    assert rejection_feedback("key Chord(Enter)") == "Action rejected: `key Chord(Enter)` — use `key enter`."
    assert rejection_feedback("key cmd+l [hold_ms]") == "Action rejected: `key cmd+l [hold_ms]` — use `key cmd+l`."
    # A genuinely unknown verb gets the generic DSL reminder, not a fake repair.
    generic = rejection_feedback("dance 1,2")
    assert generic.startswith("Action rejected: `dance 1,2`") and "documented DSL" in generic


def test_incremental_fences_bullets_comments_and_unknown_callback():
    unknown = []
    parser = ActionParser(unknown.append)
    assert parser.feed("```text\n- ClICK 1,") == []
    actions = parser.feed("2\n\n# note\ntype a#b")
    assert len(actions) == 1
    assert actions[0].args == {"x": 1, "y": 2, "button": "left", "count": 1}
    assert parser.feed("\nunknown thing\n```\ndone")[-1].name == "type"
    assert [a.name for a in parser.flush()] == ["done"]
    assert len(unknown) == 1


def test_type_strips_exactly_one_leading_space_and_flush_empty_tail():
    parser = ActionParser()
    assert parser.flush() == []
    assert parse_action_line("type  two spaces").args["text"] == " two spaces"


@pytest.mark.parametrize("wrapped", ["[48, 196]", "(48,196)", "( 48 , +196 )"])
def test_wrapped_click_across_deltas(wrapped):
    rejected = []
    parser = ActionParser(rejected.append)
    assert parser.feed("click " + wrapped[:3]) == []
    action, = parser.feed(wrapped[3:] + " right 2\n")
    assert action.args == parse_action_line("click 48,196 right 2").args
    assert not rejected


@pytest.mark.parametrize("line", ["click [1,2)", "click (1,2]", "click [1,2,3]",
                                  "click [1,2]right", "click (1,2) 0", "move [1,2]"])
def test_invalid_wrappers_still_report_original_line(line):
    rejected = []
    assert ActionParser(rejected.append).feed(line + "\n") == []
    assert rejected == [line]
    assert rejection_feedback(line).startswith(f"Action rejected: `{line}`")
