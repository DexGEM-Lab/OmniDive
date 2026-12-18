import asyncio
import base64
import io

from PIL import Image


def jpeg_bytes(color=(0, 0, 0), size=(64, 36)):
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, format="JPEG")
    return output.getvalue()


def frame_event(frame_id=1, capture=100, color=(0, 0, 0), camera=None):
    event = {
        "type": "video.frame",
        "frame_id": frame_id,
        "t_capture_ms": capture,
        "data": base64.b64encode(jpeg_bytes(color)).decode(),
    }
    if camera is not None:
        event["camera"] = camera
    return event


async def next_event(session, timeout=1.0):
    if hasattr(session, "_test_iterator") is False:
        session._test_iterator = session.events()
    return await asyncio.wait_for(session._test_iterator.__anext__(), timeout)


async def until(session, event_type, timeout=1.0):
    events = []
    async def read():
        while True:
            value = await next_event(session)
            events.append(value)
            if value["type"] == event_type:
                return events
    return await asyncio.wait_for(read(), timeout)
