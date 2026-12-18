import asyncio

import pytest

from skydive_clients.actuator import CDPActuator, cdp_events, xdotool_commands


def action(name, **args):
    return {"name": name, "args": args}


def test_xdotool_argv():
    assert xdotool_commands(action("type", text="--clear ; $(literal) # too")) == [
        ["type", "--", "--clear ; $("], ["type", "--", "literal) # t"], ["type", "--", "oo"]]
    assert xdotool_commands(action("key", chord="ctrl+alt+Tab", hold_ms=17)) == [
        ["keydown", "Control_L"], ["keydown", "Alt_L"], ["keydown", "Tab"],
        ["keyup", "Tab"], ["keyup", "Alt_L"], ["keyup", "Control_L"]]
    assert xdotool_commands(action("scroll", dy=240, dx=-5, x=30, y=40)) == [
        ["mousemove", "30", "40"], ["click", "--repeat", "2", "5"],
        ["click", "--repeat", "1", "6"]]
    assert xdotool_commands(action("click", x=3, y=7, button="right", count=2),
                            transform=lambda xy: (2 * xy[0], 2 * xy[1])) == [
        ["mousemove", "6", "14"], ["mousedown", "3"], ["mouseup", "3"],
        ["mousedown", "3"], ["mouseup", "3"]]
    assert xdotool_commands(action("drag", x1=0, y1=0, x2=6, y2=8, ms=40)) == [
        ["mousemove", "0", "0"], ["mousedown", "1"], ["mousemove", "3", "4"],
        ["mousemove", "6", "8"], ["mouseup", "1"]]
    assert len(xdotool_commands(action("move", x=6, y=8, speed="slow"))) == 15
    assert xdotool_commands(action("confirm", x=2, y=3, ms=100)) == [["mousemove", "2", "3"]]
    assert xdotool_commands(action("done")) == []


def test_key_chord_variants_are_normalized():
    from skydive_clients.actuator import normalize_keys

    assert normalize_keys("Chord(Enter)") == ["enter"]
    assert normalize_keys("CMD+Shift+L") == ["meta", "shift", "l"]
    assert normalize_keys("Return") == ["enter"]
    assert [e["key"] for _, e in cdp_events(action("key", chord="Chord(Enter)"))] == ["Enter", "Enter"]
    assert xdotool_commands(action("key", chord="cmd+l")) == [
        ["keydown", "Super_L"], ["keydown", "l"], ["keyup", "l"], ["keyup", "Super_L"]]
    # A genuinely unknown verb still fails closed.
    with pytest.raises(Exception):
        cdp_events(action("dance", x=1, y=2))


def test_cdp_events():
    events = [e for _, e in cdp_events(action("click", x=2, y=3, count=2))]
    assert [e["type"] for e in events] == ["mouseMoved", "mousePressed", "mouseReleased",
                                            "mousePressed", "mouseReleased"]
    assert [e["clickCount"] for e in events[1:]] == [1, 1, 2, 2]
    assert [e["buttons"] for e in events] == [0, 1, 0, 1, 0]
    assert events[-1]["x"] == 2
    keys = [e for _, e in cdp_events(action("key", chord="Control+Shift+a"))]
    assert [e["key"] for e in keys] == ["Control", "Shift", "A", "A", "Shift", "Control"]
    assert keys[2]["windowsVirtualKeyCode"] == 65
    assert keys[2]["code"] == "KeyA" and keys[2]["modifiers"] == 10
    assert "text" not in keys[2]
    assert cdp_events(action("key", chord="Return"))[0][1]["key"] == "Enter"
    assert cdp_events(action("key", chord="shift+1"))[1][1]["text"] == "!"
    assert cdp_events(action("type", text="literal")) == [("Input.insertText", {"text": "literal"})]
    # A move while the left button is held is a drag step and must name the button.
    assert cdp_events(action("move", x=5, y=6), (1, 2), buttons=["left"]) == [
        ("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 5, "y": 6, "modifiers": 0,
                                      "buttons": 1, "button": "left"})]
    assert "button" not in cdp_events(action("move", x=5, y=6))[0][1]
    assert [e[1]["text"] for e in cdp_events(action("type", text="abcdefghijklmnop"))] == [
        "abcdefghijkl", "mnop"]
    assert cdp_events(action("scroll", dy=-4, dx=8), (9, 10))[-1][1] == {
        "x": 9, "y": 10, "type": "mouseWheel", "modifiers": 0, "buttons": 0,
        "deltaY": -4, "deltaX": 8}


@pytest.mark.asyncio
async def test_interrupt_releases_held_chord_and_button():
    class CDP:
        async def send(self, method, params):
            events.append(params)
            if params.get("key") == "s":
                held.set()

    held, events = asyncio.Event(), []
    actuator = CDPActuator(CDP())
    await actuator.execute(action("down", button="middle"))
    motion = asyncio.create_task(actuator.execute(action("key", chord="ctrl+s", hold_ms=2000)))
    await asyncio.wait_for(held.wait(), 1)
    motion.cancel()
    with pytest.raises(asyncio.CancelledError):
        await motion
    await actuator.release_all()
    assert [e["type"] for e in events[-3:]] == ["mouseReleased", "keyUp", "keyUp"]
    assert events[-1]["key"] == "Control" and events[-1]["modifiers"] == 0


@pytest.mark.asyncio
async def test_invalid_x11_keysym_does_not_poison_release_state():
    from skydive_clients.actuator import UnsupportedAction, X11Actuator

    actuator = X11Actuator()
    with pytest.raises(UnsupportedAction, match="invalid X11 keysym"):
        await actuator.execute(action("key", chord="[ENTER]"))
    assert not actuator.state.keys
    await actuator.release_all()
