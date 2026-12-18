"""Closed-loop reproductions of three real-user CUA bugs.

Each case composes the real engine parser/session with the real client executor
key mapper against a local fake model and frame stream --- no GPU or desktop.
"""

import asyncio
import io
from typing import Any

import pytest
from PIL import Image

from skydive.backends.mock import MockBackend
from skydive.client import ClientSession
from skydive.server import EngineServer

from skydive_clients.actuator import CDPActuator, xdotool_commands


def jpeg(color: tuple[int, int, int] = (20, 30, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (96, 96), color).save(buffer, format="JPEG")
    return buffer.getvalue()


async def until(client, event_type: str, timeout: float = 4.0):
    if not hasattr(client, "_test_events"):
        client._test_events = client.events()
    events = []
    while True:
        event = await asyncio.wait_for(client._test_events.__anext__(), timeout)
        events.append(event)
        if event["type"] == event_type:
            return events


async def start_engine(script):
    """Start an engine backed by one shared MockBackend; return server and backend."""
    backend = MockBackend(script)
    server = EngineServer(host="127.0.0.1", port=0, backend_factory=lambda: backend, trace_dir=None)
    await server.start()
    return server, backend


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_line,chord,keys", [
    ("key cmd+l [hold_ms]\n", "meta+l", ["Meta", "l"]),  # bug 4A: copied placeholder
    ("key Chord(Enter)\n", "enter", ["Enter", "Enter"]),    # bug 4B: function wrapper
])
async def test_hallucinated_key_lines_reach_a_real_actuator(raw_line, chord, keys):
    server, _ = await start_engine([[raw_line], ["done\n"]])
    client = ClientSession(server.url)
    sent: list[dict[str, Any]] = []

    class RecordingCDP:
        async def send(self, method, params):
            sent.append((method, params))

    try:
        await client.start("press the shortcut")
        await client.send_frame(1, 100, jpeg())
        events = await until(client, "plan.end")
        actions = [event for event in events if event["type"] == "action"]
        assert len(actions) == 1
        assert actions[0]["name"] == "key" and actions[0]["args"]["chord"] == chord
        # The executor's key mapper must accept and dispatch it, never "unsupported".
        await CDPActuator(RecordingCDP()).execute(actions[0])
        assert [params["key"] for _, params in sent][: len(keys)] == keys
        assert xdotool_commands(actions[0])  # raises UnsupportedAction if unmappable
    finally:
        await client.close()
        await server.stop()


@pytest.mark.asyncio
async def test_repeated_click_on_an_unchanged_screen_is_broken():
    """Bug 5: the same click over an unchanging frame warns, then is refused."""
    server, backend = await start_engine([["click 941,111\n"]])
    client = ClientSession(server.url)
    actions: list[dict[str, Any]] = []
    try:
        await client.start("open the menu", config={"max_plan_ahead": 1})
        for frame_id in range(1, 5):
            await client.send_frame(frame_id, frame_id * 10, jpeg())
            events = await until(client, "plan.end")
            for event in events:
                if event["type"] == "action":
                    actions.append(event)
                    await client.feedback(event["seq"], queue_empty=True)
        transcript = "".join(
            str(message.get("content"))
            for context in backend.contexts for message in context.messages
        )
    finally:
        await client.close()
        await server.stop()
    assert [action["name"] for action in actions] == ["click", "click"]
    assert "Previous identical click at (941, 111) produced no visible screen change" in transcript
    assert "Refused to re-issue a repeated ineffective action" in transcript
