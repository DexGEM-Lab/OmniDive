"""Vision-only synchronized camera observations through the policy session."""
import asyncio
import base64
import io

import numpy as np
from PIL import Image
import pytest

from skydive.backends.policy import MockPolicyBackend
from skydive.session import PolicySession


def frame(camera, frame_id, capture):
    output = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), frame_id, dtype=np.uint8)).save(output, format="PNG")
    return {"type": "video.frame", "camera": camera, "frame_id": frame_id,
            "t_capture_ms": capture, "data": base64.b64encode(output.getvalue()).decode()}


@pytest.mark.asyncio
async def test_two_cameras_are_paired_without_proprioception():
    backend = MockPolicyBackend(delay=0.01)
    session = PolicySession(backend, "pick", {"synchronized_cameras": ["agentview", "wrist"],
                                               "require_state": False})
    try:
        await session.handle(frame("agentview", 1, 100))
        await asyncio.sleep(0.02)
        assert not backend.observations
        await session.handle(frame("wrist", 1, 101))
        await asyncio.sleep(0.02)
        assert len(backend.observations) == 1
        assert backend.observations[0].state == []
        assert backend.observations[0].t_capture_ms == 100
        await session.handle(frame("agentview", 2, 200))
        await asyncio.sleep(0.02)
        assert len(backend.observations) == 1
        await session.handle(frame("wrist", 2, 201))
        await asyncio.sleep(0.02)
        assert len(backend.observations) == 2
        assert {f.frame_id for f in backend.observations[1].images.values()} == {2}
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_invalid_camera_configuration_is_rejected():
    with pytest.raises(ValueError, match="synchronized_cameras"):
        PolicySession(MockPolicyBackend(), "pick", {"synchronized_cameras": ["wrist", "wrist"]})
