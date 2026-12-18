"""Self-contained timeline JSONL and offline video rendering."""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .capture import Frame
from .client import Event, now_ms


def percentiles(values: Sequence[int | float]) -> Event:
    xs = sorted(values)

    def percentile(q: float) -> float | None:
        if not xs:
            return None
        i = q * (len(xs) - 1)
        lo = int(i)
        return round(xs[lo] + (i - lo) * (xs[min(lo + 1, len(xs) - 1)] - xs[lo]), 2)

    return {"count": len(xs), "p50": percentile(0.5), "p95": percentile(0.95)}


class Recorder:
    def __init__(self, path: Path | str, *, change_threshold: float = 0.002) -> None:
        self.path = Path(path)
        self.threshold = change_threshold
        self._change: Frame | None = None
        self._observed: dict[int, tuple[int, int]] = {}
        self._acted: set[int] = set()
        self._bursts: dict[int, int] = {}
        self._started: dict[int, Event] = {}
        self.action_starts: list[Event] = []
        self.action_finishes: list[Event] = []
        self.cancel_events: list[Event] = []
        self.counts: Counter[str] = Counter()
        self.latencies: dict[str, list[int | float]] = {
            name: [] for name in ("change_to_action_ms", "obs_age_ms", "decision_ms", "queue_ms")
        }

    def __enter__(self) -> Recorder:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8", buffering=1)
        return self

    def __exit__(self, *exc: object) -> None:
        self._file.close()

    def log(self, event: Event) -> None:
        event = dict(event)
        event.setdefault("t_ms", now_ms())
        kind = event["type"]
        self.counts[kind] += 1
        if kind == "frame.sent":
            frame = event.pop("frame")
            if self._change is None or frame.change_score >= self.threshold:
                self._change = frame
            self._observed[frame.frame_id] = self._change.frame_id, self._change.t_capture_ms
            event.update(frame_id=frame.frame_id, t_capture_ms=frame.t_capture_ms,
                         width=frame.width, height=frame.height, change_score=frame.change_score,
                         data=base64.b64encode(frame.jpeg_bytes).decode("ascii"))
        elif kind in {"actions.cancel", "action.cancelled"}:
            self.cancel_events.append(event)
        elif kind == "plan.start":
            self._bursts[event["burst_id"]] = event["t_start_ms"]
        elif kind == "action" and event["burst_id"] in self._bursts:
            event["decision_ms"] = event["t_emit_ms"] - self._bursts[event["burst_id"]]
            self.latencies["decision_ms"].append(event["decision_ms"])
        elif kind == "action.start":
            self._started[event["seq"]] = event
            self.action_starts.append(event)
            for metric in ("obs_age_ms", "queue_ms"):
                self.latencies[metric].append(event[metric])
        elif kind in {"action.executed", "action.dropped", "action.cancelled"}:
            self.action_finishes.append(event)
            start = self._started.pop(event["seq"], None)
            if kind == "action.dropped":
                self.counts[f"dropped.{event['reason']}"] += 1
            if kind == "action.executed" and event["ok"] and start and start["name"] != "done":
                if change := self._observed.get(start["frame_id"]):
                    if change[0] not in self._acted:
                        self._acted.add(change[0])
                        event["change_to_action_ms"] = start["t_exec_ms"] - change[1]
                        self.latencies["change_to_action_ms"].append(event["change_to_action_ms"])
        self._file.write(json.dumps(event, ensure_ascii=True) + "\n")

    def metrics(self) -> Event:
        return {"frames": self.counts["frame.sent"], "actions": self.counts["action"],
                "executed": self.counts["action.executed"], "dropped": self.counts["action.dropped"],
                "stale_drops": self.counts["dropped.stale"], "cancelled": self.counts["action.cancelled"],
                "latencies": {key: percentiles(samples) for key, samples in self.latencies.items()}}


def read_timeline(path: Path | str) -> Iterator[Event]:
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


class _Panel:
    def __init__(self) -> None:
        self.frame: Image.Image | None = None
        self.actions: deque[str] = deque(maxlen=7)
        self.delta = ""
        self.age: int | None = None
        self.latency: int | None = None
        self.font = ImageFont.load_default()

    def update(self, event: Event) -> None:
        kind = event["type"]
        if kind == "frame.sent":
            with Image.open(BytesIO(base64.b64decode(event["data"]))) as image:
                self.frame = image.convert("RGB")
        elif kind == "plan.start":
            self.delta = ""
        elif kind == "action.delta":
            self.delta = (self.delta + event["text"])[-240:]
        elif kind == "action":
            self.actions.append(f"#{event['seq']} {event.get('raw') or event['name']}")
        elif kind == "action.start":
            self.age = event.get("obs_age_ms")
        elif kind == "action.dropped":
            self.actions.append(f"#{event['seq']} dropped: {event['reason']}")
            self.age = event.get("obs_age_ms", self.age)
        elif kind == "action.cancelled":
            self.actions.append(f"#{event['seq']} cancelled: {event['reason']}")
        elif kind == "action.executed":
            self.latency = event.get("change_to_action_ms", self.latency)

    def draw(self, size: tuple[int, int]) -> bytes:
        canvas = Image.new("RGB", size, "#181d28")
        assert self.frame is not None
        w, h = size[0] - 320, size[1]
        frame = self.frame.copy()
        frame.thumbnail((w, h))
        canvas.paste(frame, ((w - frame.width) // 2, (h - frame.height) // 2))
        draw = ImageDraw.Draw(canvas)
        age = "--" if self.age is None else f"{self.age} ms"
        latency = "--" if self.latency is None else f"{self.latency} ms"
        draw.multiline_text((w + 12, 12), f"SKYDIVE  /  LIVE TRACE\n\nObservation age: {age}\n"
                            f"Change -> action: {latency}\n\nLatest actions", fill="#9fd5ea", font=self.font)
        for i, action in enumerate(self.actions):
            draw.text((w + 12, 120 + i * 18), action.replace("\n", " ")[:47],
                      fill="white", font=self.font)
        draw.text((w + 12, 254), "Token deltas (tail)", fill="#9fd5ea", font=self.font)
        for i, line in enumerate(self.delta[-180:].replace("\n", " ").splitlines()):
            for j in range(0, len(line), 45):
                draw.text((w + 12, 274 + i * 18 + j // 45 * 16), line[j:j + 45],
                          fill="white", font=self.font)
        return canvas.tobytes()


def render_overlay(timeline: Path | str, output: Path | str, fps: float = 10) -> None:
    """Sample the timeline at fixed FPS and stream PIL composites directly to ffmpeg."""
    if not 0 < fps < float("inf"):
        raise ValueError("fps must be finite and positive")
    panel = _Panel()
    events = read_timeline(timeline)
    for first in events:
        panel.update(first)
        if panel.frame is not None:
            break
    else:
        raise ValueError("Timeline has no video frames")
    w, h = panel.frame.size
    size = (w + w % 2 + 320, max(352, h + h % 2))
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(output)]
    start = end = first["t_ms"]
    tick = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None

        def write_until(stamp: int | float) -> None:
            nonlocal tick
            if start + tick * 1000 / fps < stamp:
                pixels = panel.draw(size)
                while start + tick * 1000 / fps < stamp:
                    process.stdin.write(pixels)
                    tick += 1

        for event in events:
            end = max(end, event["t_ms"])
            write_until(end)
            panel.update(event)
        write_until(end + 500)
        process.stdin.close()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=10)
    args = parser.parse_args()
    render_overlay(args.timeline, args.output, args.fps)


if __name__ == "__main__":
    main()
