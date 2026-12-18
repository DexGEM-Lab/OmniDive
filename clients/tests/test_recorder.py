import json
import shutil
import subprocess
from io import BytesIO

import pytest
from PIL import Image

from skydive_clients.capture import Frame
from skydive_clients.recorder import Recorder, render_overlay
from skydive_clients.tasks.reaction_target import score


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg/ffprobe")
def test_render_from_timeline_only(tmp_path):
    timeline = tmp_path / "trace.jsonl"
    with Recorder(timeline) as recorder:
        for i in (1, 2):
            buf = BytesIO()
            Image.new("RGB", (95, 63), "blue" if i == 1 else "yellow").save(buf, "JPEG")
            recorder.log({"type": "frame.sent", "t_ms": i * 200,
                          "frame": Frame(i, i * 200 - 10, buf.getvalue(), 95, 63, 1.0)})
            if i == 1:
                recorder.log({"type": "plan.start", "t_ms": 210, "t_start_ms": 50, "burst_id": 1})
                recorder.log({"type": "action.delta", "t_ms": 220, "burst_id": 1, "text": "click 🪂"})
                recorder.log({"type": "action", "t_ms": 240, "t_emit_ms": 80, "burst_id": 1,
                              "seq": 1, "name": "click", "raw": "click 1,1"})
                recorder.log({"type": "action.start", "t_ms": 290, "t_exec_ms": 290, "seq": 1,
                              "name": "click", "frame_id": 1, "obs_age_ms": 100, "queue_ms": 50})
                recorder.log({"type": "action.executed", "t_ms": 300, "seq": 1, "ok": True})
        assert recorder.metrics()["latencies"]["change_to_action_ms"]["p95"] == 100
        assert recorder.metrics()["latencies"]["decision_ms"]["p50"] == 30
    assert len(list(tmp_path.iterdir())) == 1
    output = tmp_path / "overlay.mp4"
    render_overlay(timeline, output, fps=20)
    stream, = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_streams", str(output)
    ]))["streams"]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    assert int(stream["nb_frames"]) == 14 and stream["width"] == 416


def test_reaction_scores_browser_delta_with_client_seq():
    page = {"targets": [{"id": 1, "appeared_ms": 20}, {"id": 2, "appeared_ms": 1500}],
            "clicks": [{"target_id": 1, "clicked_ms": 55, "correct": True},
                       {"target_id": 2, "clicked_ms": 1550, "correct": False}]}
    result = score(page, [{"seq": 7, "t_exec_ms": 1050, "name": "click", "frame_id": 2}],
                   [{"seq": 7, "t_ms": 1060}], offset_ms=1000)
    assert result["success_rate"] == 0.5 and result["incorrect_clicks"] == 1
    assert result["hits"][0]["action_seq"] == 7
    assert result["change_to_click_ms"]["p95"] == 35
