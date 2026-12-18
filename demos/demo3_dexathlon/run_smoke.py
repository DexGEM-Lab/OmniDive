"""Run one Dexathlon smoke episode against the live gateway and score it physically.

Records:
  - `start.json`, `result.json`, `request.json`, `accepted.json`
  - `objects-start.json`, `objects-end.json`
  - `events.sse`, `task-telemetry.jsonl`, `objects-telemetry.jsonl`, per-episode facade trace
  - `facade-metrics-pre.json`, `facade-metrics-post.json`
  - 5 sampled JPEGs (`frame-0.jpg`..`frame-4.jpg`) + `capture.mp4` (when ffmpeg available)
  - `score.json` (from `score_run.py`)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, ImageStat

DEMO_DIR = Path(__file__).resolve().parent
REPO_DIR = DEMO_DIR.parent.parent
for path in (REPO_DIR, DEMO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import score_run  # noqa: E402


def _http(url: str, *, headers: dict[str, str] | None = None, body: dict | None = None, timeout_s: float = 10.0) -> bytes:
    h = dict(headers or {})
    data = None
    if body is not None:
        h["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    with urlopen(Request(url, headers=h, data=data), timeout=timeout_s) as resp:
        return resp.read()


def _http_json(url: str, *, headers: dict[str, str] | None = None, body: dict | None = None, timeout_s: float = 10.0):
    return json.loads(_http(url, headers=headers, body=body, timeout_s=timeout_s).decode("utf-8"))


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and score one Demo 3 Dexathlon smoke episode")
    parser.add_argument("--gateway", default="http://127.0.0.1:8890", help="Gateway base URL")
    parser.add_argument("--facade", default="http://127.0.0.1:9000", help="SkyDive facade base URL")
    parser.add_argument("--gateway-key-file", help="Path to the gateway platform Bearer key")
    parser.add_argument("--facade-key-file", help="Path to the facade platform Bearer key")
    parser.add_argument("--origin", help="Allowed browser origin for gateway mutation requests")
    parser.add_argument("--session", required=True, help="Unique X-Dexathlon-Session ID")
    parser.add_argument("--preset", default="gen2_eval_E2_0003", help="Scene preset ID")
    parser.add_argument("--goal", default=None, help="Override prompt (defaults to scene default_prompt)")
    parser.add_argument("--out-dir", required=True, help="Output directory for evidence")
    parser.add_argument("--passed-catalog", default=None, help="Path to gen2_sota_passed_scenes.json")
    parser.add_argument("--trace-file", default=None, help="Path to facade JSONL trace file")
    parser.add_argument("--timeout-s", type=float, default=95.0, help="Max wall time for episode")
    args = parser.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "video-frames"
    cache.mkdir(exist_ok=True)

    trace = Path(args.trace_file) if args.trace_file else None
    trace_offset = trace.stat().st_size if trace and trace.exists() else 0

    root = args.gateway.rstrip("/")
    api = f"{root}/api/bimanual"
    facade = args.facade.rstrip("/")
    session = args.session
    gateway_key = Path(args.gateway_key_file).read_text().strip() if args.gateway_key_file else None
    facade_key = Path(args.facade_key_file).read_text().strip() if args.facade_key_file else None
    if (args.gateway_key_file and not gateway_key) or (args.facade_key_file and not facade_key):
        raise ValueError("key file must not be empty")
    gateway_auth = {"Authorization": f"Bearer {gateway_key}"} if gateway_key else {}
    facade_auth = {"Authorization": f"Bearer {facade_key}"} if facade_key else {}
    base_headers = {**gateway_auth, "X-Dexathlon-Session": session}
    post_headers = {**base_headers, "Origin": args.origin or root}

    _write_json(out / "gateway-health.json", _http_json(f"{root}/health", headers=gateway_auth))
    _write_json(out / "facade-health.json", _http_json(f"{facade}/health", headers=facade_auth))
    _write_json(out / "facade-metrics-pre.json", _http_json(f"{facade}/metrics", headers=facade_auth))

    state = _http_json(f"{api}/state", headers=base_headers)
    if args.preset and state.get("scene") != args.preset:
        _http_json(
            f"{api}/scene",
            headers=post_headers,
            body={
                "preset": args.preset,
                "request_id": f"scene-{time.time_ns()}",
                "world_id": state.get("world_id"),
            },
        )
        scene_deadline = time.monotonic() + 35.0
        while time.monotonic() < scene_deadline:
            state = _http_json(f"{api}/state", headers=base_headers)
            if state.get("scene") == args.preset and not state.get("building"):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(f"Failed to switch scene to {args.preset}: {state}")

    _write_json(out / "start.json", state)
    objects_url = f"{api}/objects?{urlencode({'session': session})}"
    objs_start = _http_json(objects_url, headers=base_headers)
    _write_json(out / "objects-start.json", objs_start)

    records: list[dict] = []
    start_t = time.monotonic()

    def _capture_frame() -> None:
        raw = _http(f"{api}/frame?{urlencode({'session': session})}", headers=base_headers)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        luma = ImageStat.Stat(im.convert("L"))
        idx = len(records)
        (cache / f"{idx:04d}.jpg").write_bytes(raw)
        records.append(
            {
                "index": idx,
                "wall_s": round(time.monotonic() - start_t, 3),
                "size": list(im.size),
                "mean_luma": round(luma.mean[0], 2),
                "sd_luma": round(luma.stddev[0], 2),
                "sha256": hashlib.sha256(raw).hexdigest()[:16],
            }
        )

    _capture_frame()

    ep_spec = score_run.load_episode_spec(args.passed_catalog, args.preset)
    if ep_spec:
        raw_oracle = ep_spec.get("oracle_spec_json")
        oracle = json.loads(raw_oracle) if isinstance(raw_oracle, str) else raw_oracle
        if oracle:
            registration = {"oracle_spec": oracle, "target_slots": ep_spec.get("target_slots"),
                            "target_colors": ep_spec.get("target_colors"),
                            "goal": args.goal or state.get("default_prompt") or "",
                            "world_id": state.get("world_id")}
            _write_json(out / "goal-registration.json", registration)
            _http_json(f"{facade}/session/{session}/goal", body=registration,
                       headers={**facade_auth, "X-Dexathlon-Gateway": root})

    with (out / "events.sse").open("wb") as evt_f, (out / "sse.stderr").open("wb") as err_f:
        sse_proc = subprocess.Popen(
            [
                "curl",
                "-fsSN",
                "--max-time",
                str(int(args.timeout_s) + 20),
                "-H",
                f"X-Dexathlon-Session: {session}",
                *(["-H", "@-"] if gateway_key else []),
                f"{api}/events",
            ],
            stdin=subprocess.PIPE if gateway_key else subprocess.DEVNULL,
            stdout=evt_f,
            stderr=err_f,
        )
        if gateway_key:
            assert sse_proc.stdin is not None
            sse_proc.stdin.write(f"Authorization: Bearer {gateway_key}\n".encode())
            sse_proc.stdin.close()
        try:
            time.sleep(0.3)
            task_id = f"{session}-{time.time_ns()}"
            goal = args.goal or state.get("default_prompt") or ""
            req_body = {
                "intent": "task",
                "request_id": task_id,
                "world_id": state.get("world_id"),
                "text": goal,
            }
            _write_json(out / "request.json", req_body)
            accepted = _http_json(f"{api}/requests", headers=post_headers, body=req_body)
            _write_json(out / "accepted.json", accepted)

            deadline = time.monotonic() + args.timeout_s
            with (
                (out / "task-telemetry.jsonl").open("w", encoding="utf-8", buffering=1) as tf,
                (out / "objects-telemetry.jsonl").open("w", encoding="utf-8", buffering=1) as of,
            ):
                while time.monotonic() < deadline:
                    loop_t0 = time.monotonic()
                    try:
                        _capture_frame()
                    except Exception:
                        pass
                    state = _http_json(f"{api}/state", headers=base_headers)
                    task = state.get("task") or {}
                    tf.write(
                        json.dumps({"wall_s": round(time.monotonic() - start_t, 3), **task}, ensure_ascii=False)
                        + "\n"
                    )
                    if task.get("id") == task_id and not task.get("active"):
                        break
                    try:
                        obj_sample = _http_json(objects_url, headers=base_headers, timeout_s=1.0)
                        obj_sample.pop("catalog", None)
                        of.write(json.dumps(obj_sample, ensure_ascii=False) + "\n")
                    except (OSError, ValueError):
                        pass  # Report missing samples by leaving them out, not inventing a sim time.
                    time.sleep(max(0.0, 0.30 - (time.monotonic() - loop_t0)))
                else:
                    # Stop gracefully if timeout reached
                    try:
                        _http_json(f"{api}/stop", headers=post_headers, body={"world_id": state.get("world_id")})
                    except Exception:
                        pass
                    state = _http_json(f"{api}/state", headers=base_headers)

            for _ in range(max(1, 5 - len(records))):
                time.sleep(0.2)
                _capture_frame()
            _write_json(out / "result.json", state)
            objs_end = _http_json(objects_url, headers=base_headers)
            _write_json(out / "objects-end.json", objs_end)
            time.sleep(0.3)
        finally:
            sse_proc.terminate()
            try:
                sse_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                sse_proc.kill()

    _write_json(out / "facade-metrics-post.json", _http_json(f"{facade}/metrics", headers=facade_auth))
    trace_text = None
    if trace and trace.exists():
        with trace.open("rb") as handle:
            handle.seek(trace_offset)
            trace_text = handle.read().decode("utf-8", errors="replace")
        # Planner records carry a session ID; policy records do not. This runner assumes
        # exclusive use of /act during the episode, as enforced by the sequential matrix.
        lines = []
        for line in trace_text.splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # The writer may be appending the last line during the read.
            if rec.get("session") in (None, session):
                lines.append(line)
        trace_text = "\n".join(lines)
        (out / "facade-trace.jsonl").write_text(trace_text + "\n", encoding="utf-8")

    selected = [round((len(records) - 1) * i / 4) for i in range(5)] if len(records) >= 5 else list(range(len(records)))
    for i, n in enumerate(selected):
        shutil.copyfile(cache / f"{n:04d}.jpg", out / f"frame-{i}.jpg")
    _write_json(out / "frames.json", {"frames": records, "selected": selected})

    try:
        import imageio_ffmpeg  # type: ignore

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                "4",
                "-i",
                str(cache / "%04d.jpg"),
                "-vf",
                "scale=960:-2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "capture.mp4"),
            ],
            check=True,
        )
    except Exception:
        pass
    shutil.rmtree(cache, ignore_errors=True)

    # Close session cleanly to free Stage slot
    try:
        _http_json(f"{api}/session/close", headers=post_headers, body={})
    except Exception:
        pass

    # Run physical scorer
    sse_metrics = score_run.parse_sse_events((out / "events.sse").read_text(encoding="utf-8", errors="replace"))
    log_metrics = score_run.parse_logs_and_traces(
        telemetry_text=(out / "task-telemetry.jsonl").read_text(encoding="utf-8", errors="replace"),
        facade_trace_text=trace_text,
    )
    physical = score_run.score_objects(
        objs_end,
        scene=state.get("scene"),
        goal=goal,
        passed_catalog_path=args.passed_catalog,
        start_objects_payload=objs_start,
    )
    object_samples = [json.loads(line) for line in (out / "objects-telemetry.jsonl").read_text().splitlines()]
    sim_success_s = score_run.time_to_success(
        object_samples + [objs_end], start=objs_start, scene=state.get("scene"), goal=goal,
        passed_catalog_path=args.passed_catalog,
    ) if physical["success"] else None
    task = state.get("task") or {}
    scorecard = {
        "session": session,
        "scene": state.get("scene"),
        "goal": goal,
        "physical_success": physical["success"],
        "planner_reported_status": task.get("status"),
        "planner_last_json": log_metrics["planner_last_json"] or (task.get("planner_sample") or {}).get("decision"),
        "instructions": task.get("actions") or [],
        "time_to_success_sim_s": sim_success_s,
        "physical": physical,
        "sse": sse_metrics,
        "logs": log_metrics,
    }
    _write_json(out / "score.json", scorecard)
    print(json.dumps(scorecard, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
