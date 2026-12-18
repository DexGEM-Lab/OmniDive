import asyncio
import io
import threading

import pytest
from PIL import Image

from skydive.framestore import FrameDecodeError, FrameStore
from skydive.protocol import validate_event


def image_bytes(color=(0, 0, 0), fmt="JPEG"):
    output = io.BytesIO()
    Image.new("RGB", (64, 36), color).save(output, format=fmt)
    return output.getvalue()


@pytest.mark.parametrize(
    "event,fragment",
    [
        (None, "JSON object"),
        ({}, "unknown"),
        ({"type": "bogus"}, "unknown"),
        ({"type": "session.start", "mode": "bad", "task": "x", "config": {}}, "mode"),
        ({"type": "video.frame", "frame_id": 1, "t_capture_ms": 2}, "data"),
        ({"type": "obs.state", "t_capture_ms": 1, "state": [True]}, "state"),
        ({"type": "action.dropped", "seq": 1, "reason": "bad"}, "reason"),
    ],
)
def test_validation_returns_error_event(event, fragment):
    error = validate_event(event)
    assert error["type"] == "error"
    assert fragment in error["message"]
    assert error["recoverable"] is True


def test_validation_accepts_camera_and_starvation_flag():
    assert validate_event({"type": "video.frame", "frame_id": 1, "t_capture_ms": 0, "data": "x", "camera": "wrist"}) is None
    assert validate_event({"type": "action.executed", "seq": 0, "t_exec_ms": 1, "ok": True, "queue_empty": True}) is None


@pytest.mark.asyncio
async def test_framestore_decodes_off_loop_scores_and_bounds():
    store = FrameStore(max_frames=2)
    event_thread = threading.get_ident()
    original = store._decode

    def checked_decode(data):
        assert threading.get_ident() != event_thread
        return original(data)

    store._decode = checked_decode
    first = await store.add(1, 100, image_bytes((0, 0, 0)))
    second = await store.add(2, 110, image_bytes((255, 255, 255)), camera="wrist")
    third = await store.add(3, 120, image_bytes((255, 255, 255)))
    assert first.change_score == 0
    assert second.change_score == 255
    assert third.change_score == 0
    assert len(store) == 2
    assert [f.frame_id for f in store.newest(5)] == [2, 3]
    assert store.latest().frame_id == 3
    assert store.latest("wrist").frame_id == 2
    assert [f.frame_id for f in store.since(1)] == [2, 3]
    assert store.since(3) == []
    assert second.jpeg_bytes == image_bytes((255, 255, 255))
    assert second.image.size == (64, 36)


@pytest.mark.asyncio
async def test_framestore_rejects_bad_image():
    with pytest.raises(FrameDecodeError):
        await FrameStore().add(1, 0, b"not an image")
