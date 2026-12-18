import asyncio
import base64
from io import BytesIO

import pytest
from PIL import Image

from skydive_clients.capture import CDPCapture


@pytest.mark.asyncio
async def test_cdp_acks_every_frame_but_yields_only_newest():
    class CDP:
        receiver = None

        def on(self, event, listener):
            assert event == "Page.screencastFrame"
            self.receiver = listener

        def remove_listener(self, event, listener):
            assert self.receiver is listener
            self.receiver = None

        async def send(self, command, params=None):
            commands.append((command, params))
            if command == "Page.startScreencast":
                for i, color in enumerate(("red", "blue", "green")):
                    buf = BytesIO()
                    Image.new("RGB", (18 + i, 16), color).save(buf, "PNG")
                    self.receiver({"data": base64.b64encode(buf.getvalue()).decode(), "sessionId": i})

    commands = []
    cdp = CDP()
    iterator = aiter(CDPCapture(cdp))
    try:
        frame = await asyncio.wait_for(anext(iterator), 1)
        assert frame.width == 20 and frame.height == 16
        assert frame.jpeg_bytes.startswith(b"\xff\xd8")
    finally:
        await iterator.aclose()
    assert [p["sessionId"] for cmd, p in commands if cmd == "Page.screencastFrameAck"] == [0, 1, 2]
    assert commands[-1][0] == "Page.stopScreencast" and cdp.receiver is None
