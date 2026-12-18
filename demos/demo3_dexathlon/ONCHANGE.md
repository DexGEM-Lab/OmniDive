# Answer on change

`--mode onchange --live-frame-width 640 --max-hold-ms 6000` uses live-mode images and the same structured planner prompt. It does not speculate.

The per-session signature contains goal, catalog IDs, history length, and categorical receipt facts (held objects/hand, containment, watchdog/stall/disturbance). Numeric receipt measurements and images do not change it. Only a completed JSON answer establishes the last answered signature. A world change clears it.

If a request repeats the last answered signature and that answer was `act`, the facade opens SSE but sends no model request until a categorical physical change or the hold deadline. The controller continues the unchanged instruction during this interval. Disconnects end the hold without inference. Each request emits `planner.hold` with `signature`, `held_ms`, `release_reason` (`change`, `timeout`, `abort`) and `duplicate`.

The harness does **not** abort an in-flight call when an object naturally releases or settles: its watchdog runs between calls. It aborts for explicit disturbance/stop/reset. Consequently the facade polls `/api/bimanual/objects` during the hold, at the frame polling cadence. Held detection mirrors the harness's 4 cm lift / 14 cm palm-proximity heuristic; containment is XY overlap, not a physical-success oracle. Live held IDs/hand and containment are compared against the request checkpoint, ignoring labels and measurements. This also releases immediately when the physical event happened between checkpoint capture and arrival; comparing only to a fresh hold-entry snapshot would miss that event and wait unnecessarily for the timeout. On release or timeout the facade refreshes those receipt facts and removes stale harness images, then polls a current frame before one streaming model call. Watchdog flags still belong to the harness checkpoint. The original request signature, not the rewritten inference payload's signature, is remembered.

Default holds last at most 6 wall seconds; wall time is not simulation time. Streaming calls have a 58-second overall facade bound, leaving margin below the harness's 60-second deadline. Max hold configuration is restricted to 0–45 seconds. A timeout is a periodic observation opportunity, not a claim of progress. This facade cannot fix the controller skill choice or guarantee placement.

Run the sequential benchmark (one shared policy stream):

```sh
PYTHONPATH=. python demos/demo3_dexathlon/run_benchmark.py \
  --qwen-url http://DEDICATED_VLLM:8000 --catalog PATH_TO_CATALOG \
  --cells onchange --episodes 10 --session-prefix d3c --out PATH_TO_EVIDENCE
```

The benchmark restarts the facade between scenes and waits 61 seconds for the gateway's 60-second session window to expire. Existing live pollers outlive gateway session close; without that restart, their requests keep refreshing closed IDs in the gateway's 15-new-session/IP/minute window, and episode 16 can fail before planning with HTTP 429. Keep each scene block at ten episodes or fewer. Preserve pre-start failures separately from physical task failures when resuming.

The harness must already point its planner and policy at facade port 9000. Stop the previously serving facade by its verified PID before launching the matrix. `summary.json` is atomically checkpointed after each episode. `score.json` reports completed supervision checks from unique harness planner-sample indices (initial plan excluded), physical success from the unchanged independent scorer, and model calls/hold reasons from facade traces. Planner latency includes intentional hold time; do not call this inference latency.
