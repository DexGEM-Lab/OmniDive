"""Sequential Demo 3 matrix on an already running patched Gen-2 gateway.

The harness should point at this script's facade:9000 for Qwen cells. For `astra`,
launch the harness with the native Responses endpoint; /act still uses the facade.
Stop the previous facade by PID before starting, and run no other tasks during the matrix.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError

from run_smoke import _http_json, _write_json

CELLS = {
    "live-1280": ("live", 1280, True),
    "preanswer-1280": ("preanswer", 1280, True),
    "live-640": ("live", 640, True),
    "onchange": ("onchange", 640, True),
    "passthrough": ("passthrough", 640, True),
    "passthrough-no-schema": ("passthrough", 640, False),
    "astra": ("passthrough", 640, True),
}
SCENES = {"e2": "gen2_eval_E2_0003", "e4": "gen2_eval_E4_0001"}


@contextmanager
def facade_process(args, cell: str, cell_dir: Path):
    mode, width, schema = CELLS[cell]
    trace_dir = cell_dir / "trace"
    argv = [sys.executable, "-u", "-m", "skydive.dexathlon.facade",
            "--listen", "127.0.0.1:9000", "--vlm-base-url", args.qwen_url or "http://127.0.0.1:1",
            "--model", args.model, "--vla-url", args.vla_url, "--mode", mode,
            "--planner-addendum", "default", "--live-frame-width", str(width),
            "--preanswer-min-interval-ms", "0", "--hash-normalize", "receipt-floats",
            "--trace-dir", str(trace_dir), "--trace-planner-output",
            "--max-hold-ms", str(args.max_hold_ms), "--gate-done", args.gate_done]
    if not schema:
        argv.append("--no-structured-output")
    with (cell_dir / "facade.log").open("ab") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError(f"facade exited {proc.returncode}; see {log.name}")
                try:
                    _http_json(f"{args.facade}/health", timeout_s=2.0)
                    break
                except (URLError, OSError):
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"facade health unavailable; see {log.name}")
            yield trace_dir / "dexathlon-facade.jsonl"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-url", help="Dedicated vLLM base URL; required for every Qwen cell")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--vla-url", default="http://127.0.0.1:8001")
    parser.add_argument("--gateway", default="http://127.0.0.1:8890")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--cells", nargs="+", choices=CELLS, default=list(CELLS)[:-1])
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--timeout-s", type=float, default=95.0)
    parser.add_argument("--gate-done", choices=("none", "physical"), default="none")
    parser.add_argument("--max-hold-ms", type=float, default=6000.0)
    parser.add_argument("--session-prefix", default="d3b")
    args = parser.parse_args()
    args.facade = "http://127.0.0.1:9000"
    if not args.qwen_url and args.cells != ["astra"]:
        parser.error("--qwen-url is required for Qwen cells")
    if "astra" in args.cells and args.cells != ["astra"]:
        parser.error("run Astra separately, after switching the harness planner to Responses")
    args.catalog = args.catalog.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    run_smoke = Path(__file__).with_name("run_smoke.py")
    origin = args.gateway.rstrip("/")
    for cell in args.cells:
        cell_dir = args.out / cell
        cell_dir.mkdir(exist_ok=True)
        # Closed-session frame pollers otherwise keep re-entering the gateway's
        # 15-new-session/IP/minute limiter throughout a 20-episode cell.
        for scene_idx, scene_key in enumerate(args.scenes):
            if scene_idx:
                # No old pollers remain; let their 60-second limiter entries expire.
                time.sleep(61.0)
            with facade_process(args, cell, cell_dir) as trace_file:
                for i in range(1, args.episodes + 1):
                    episode = f"{scene_key}-{i:02d}"
                    ep_dir = cell_dir / episode
                    if (ep_dir / "score.json").is_file():
                        summary.setdefault(cell, {})[episode] = json.loads((ep_dir / "score.json").read_text())
                        continue
                    ep_dir.mkdir(exist_ok=True)
                    session = f"{args.session_prefix}-{cell}-{episode}"
                    print(f"START {cell}/{episode}", flush=True)
                    with (ep_dir / "smoke.log").open("wb") as log:
                        cp = subprocess.run([
                            sys.executable, "-u", str(run_smoke), "--gateway", origin,
                            "--facade", args.facade, "--session", session, "--preset", SCENES[scene_key],
                            "--out-dir", str(ep_dir), "--passed-catalog", str(args.catalog),
                            "--trace-file", str(trace_file), "--timeout-s", str(args.timeout_s),
                        ], stdout=log, stderr=subprocess.STDOUT)
                    if cp.returncode:
                        try:
                            _http_json(f"{origin}/api/bimanual/session/close", body={}, timeout_s=5.0,
                                       headers={"X-Dexathlon-Session": session, "Origin": origin})
                        except (URLError, OSError):
                            pass
                        score = {"run_error": f"run_smoke exited {cp.returncode}; see smoke.log"}
                    else:
                        score = json.loads((ep_dir / "score.json").read_text())
                    summary.setdefault(cell, {})[episode] = score
                    tmp = summary_path.with_suffix(".tmp")
                    _write_json(tmp, summary)
                    os.replace(tmp, summary_path)
                    print(f"END {cell}/{episode}: {score.get('physical_success')} "
                          f"{score.get('planner_reported_status', score.get('run_error'))}", flush=True)
    print("BENCHMARK COMPLETE", flush=True)


if __name__ == "__main__":
    main()
