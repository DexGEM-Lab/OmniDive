# Demo 2: Cosmos3-Edge × LIBERO through OmniDive

The community route uses the checkpoint's native LeRobot model and processors,
not the vLLM-Omni conversion. See [`vllm_omni/`](vllm_omni/) for that separate route.

## Native HTTP policy

Use the pinned Python 3.12 LIBERO environment from
[`experiments/libero/README.md`](../../experiments/libero/README.md), with `aiohttp`
and `websockets` installed. The checkpoint is
`lerobot/Cosmos3-Edge-Policy-LIBERO@9d4de4350e416c12babc9a42db01ab0c5df9f82f`.

```bash
export CHECKPOINT=/path/to/the/pinned/HF/snapshot
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python demos/demo2_cosmos_libero/edge_policy_server.py \
  --checkpoint "$CHECKPOINT" --smoke-output outputs/edge/smoke.json
python demos/demo2_cosmos_libero/edge_policy_server.py \
  --checkpoint "$CHECKPOINT" --port 8201 --steps 30
```

`GET /health`, `GET /metrics`, and `POST /act?steps=30` expose the native policy.
The act body is `{images: {agentview: base64_jpeg, wrist: base64_jpeg}, prompt,
state}`. Send raw LIBERO camera orientation: the native environment processor
rotates it. The checkpoint's processor JSON supplies camera composition and task
prompt, its safetensors supply QUANTILES unnormalization, and its native decoder
converts rot6d to axis-angle and gripper to LIBERO's convention. Returned chunks
are 16×7 environment actions, from native 16×10 predictions. State is unused by
this vision-only checkpoint. One inference worker serializes GPU calls even if
HTTP clients disconnect. `POST /reset {seed: 0}` drains earlier work, resets
processors, and seeds the next episode.

The smoke compares the actual HTTP response to 16 native `select_action` calls,
using the same decoded real-observation JPEG and seed on the same worker. It also
reports JPEG-versus-raw and worker-versus-main-thread numerical differences; those
are not incorrectly counted as adapter error.

## Full-duplex engine and evaluator

**Engine prerequisite:** revision `3287ac8` (or a descendant with
`synchronized_cameras` and `require_state`). Earlier engines can mix camera
captures. A separate system-Python venv keeps engine and LeRobot dependencies
isolated:

```bash
python3 -m venv .venv
.venv/bin/pip install -e "$ENGINE_REPO" websockets httpx pillow numpy
.venv/bin/python -m skydive.server --mode policy --backend http-json \
  --host 127.0.0.1 --port 8202 --base-url 'http://127.0.0.1:8201/act?steps=30'
export PYTHONPATH="$ENGINE_REPO"
python demos/demo2_cosmos_libero/streamed_eval_edge.py \
  --mode streamed --inference-steps 30 --exec-horizon 16 --tasks 0 1 --episodes 5 \
  --engine-revision 3287ac8 --video --output outputs/edge/stream30-h16
python demos/demo2_cosmos_libero/streamed_eval_edge.py \
  --mode sync --inference-steps 30 --tasks 0 1 --episodes 5 \
  --video --output outputs/edge/sync30
```

Restart the engine with `?steps=15` or `?steps=10` for the corresponding runs;
`--inference-steps` must match that backend URL. Matrix: sync30, stream30 with
horizons16/8/4, stream15/h8, stream10/h5. The model server need not restart.

The producer sends only the latest snapshot, at most10Hz; both cameras share the
env step as `frame_id` and the same monotonic capture timestamp. Session config
requires synchronized cameras, no state, and `max_inflight=1`. The receiver maps
each chunk timestamp back to the published control-step index. The engine does
not return camera IDs: synchronization is enforced inside the engine, while the
client checks the negotiated configuration and timestamp provenance.

On arrival, retain the first `--keep` pending actions (default0), replace the
rest with the new chunk, and execute at most `--exec-horizon` actions per chunk.
`--align zero` (default) starts at action0. **Use `--align elapsed` for time-aligned
streaming**: compute `d = completed_env_steps - capture_step`, skip indices0…d−1,
and retain the native chunk's remaining16−d actions. If d≥16, drop it and count
`fully_stale`; do not clamp it to action15. The engine returns all16 actions in
this mode; `exec-horizon` caps the selected suffix. The trace records original
action indices, raw observation age and residual trajectory age
(`obs_age_steps - action_index`). Alignment is at arrival: if physics was already
executing a command, its completion can add one step before the first suffix
action executes. Remaining-suffix histograms and first-action residual age are
included in summaries.
Drop chunks older than `--max-chunk-age-ms` (default2000) on arrival. At an empty
50ms tick, pause physics and log a stall; do not silently substitute a no-op or
reuse a previous command. Physics/rendering runs on its own single EGL thread,
so publishing and receiving continue during simulation steps. No catch-up bursts.

Both modes use identical JPEG95 inputs and server postprocessing. Sync queries a
fresh observation only after its full16-action chunk finishes. Seeds and native
init-state order are matched. The actual native init-state index, init-state hash,
post-settle MuJoCo state hash, and initial image hash are recorded. Image hashes
alone are too strict: rendering can differ by one intensity level despite
bit-identical physical state.
Wall time excludes reset/model warmup/video encoding, but includes startup
inference. Videos are20fps **sim-time** views, not wall-time recordings.

`summary.json`, incremental `episodes.json`, and `trace.jsonl` record success,
wall throughput, startup/steady queue stalls, inference rate, chunk drops,
physics latency, and observation age in both wall milliseconds and control
steps. Control-step age is measured just before action execution: sync has age0
at each chunk's first action and0–15 thereafter, regardless of time spent paused
in inference. Streamed age includes simulation steps advanced during inference.
For a diagnostic fresh-state/short-prefix control, add `--sync-prefix-control`
and set `--exec-horizon`; ordinary sync remains the full16-action baseline.

## Measured result: execute the time-aligned suffix

On one RTX PRO 5000 72GB, Spatial tasks0/1 × five paired episodes, the HTTP/native
`select_action` smoke has **0.0 maximum action error** with identical JPEG input,
seed and inference worker. The native checkpoint, environment pins and reset
states are held fixed across the following rows.

Initial `--align zero` results (age is raw observation age in control steps):

| Solver steps / horizon | Success | Wall steps/s | Age median/p95 | Steady empty ticks |
|---|---:|---:|---:|---:|
| Sync30 / 16 | 9/10 | 9.49 | 7/15 | 975 |
| Stream30 / 16 | 0/10 | 18.10 | 22/29 | 3 |
| Stream30 / 8 | 1/10 | 10.01 | 11/15 | 1815 |
| Stream30 / 4 | 2/10 | 5.09 | 5/7 | 5496 |
| Stream15 / 8 | 0/10 | 18.29 | 12/16 | 44 |
| Stream10 / 5 | 1/10 | 18.12 | 8/11 | 89 |

Transport removes stalls, but starting every delayed chunk at action0 applies a
command for the old pose. **Skipping to the elapsed control-step index recovers
success:**

| Aligned solver steps / h16 | Success | Wall / steady steps/s | First residual age median/p95 | Steady suffix range | Fully stale |
|---|---:|---:|---:|---:|---:|
| 30 | 7/10 | 9.56 / 10.19 | 0/0 | 1–15 | 0 |
| 15 | 7/10 | 18.02 / 19.11 | 0/1 | 6–9 | 0 |
| 10 | 8/10 | 18.52 / 19.41 | 0/1 | 8–11 | 0 |

Use `--align elapsed --inference-steps 10 --exec-horizon 16` for the measured
near-real-time demo, with the engine backend URL set to `?steps=10`. It has zero
steady empty ticks. Raw observation age is still8/11 steps, the same as the
unaligned10/h5 row; residual trajectory-index age is a different quantity.

The prediction that30-step chunks would often be fully expired was wrong:
traces show suffixes16,1,14,2,14,2,13,3… . Tiny suffixes empty the queue and pause
physics, making the next chunk young in control steps. This prevents full expiry
but limits throughput. At15/10 steps the useful suffix sustains nearly20Hz.

Fresh synchronous prefix controls (15/h8=10/10;30/h4=9/10) rule out discarded tails
as a sufficient explanation. Fresh full-chunk solver controls (15=8/10;10=6/10)
rule out reduced denoising as sufficient. Alignment, not magically fresh images,
is the decisive intervention. Remaining failures are not explained by this
small two-task experiment;8/10 versus9/10 is not a suite-wide comparison.

Episode traces, summaries, and 20 fps agentview videos are written under the `--output` directory. Startup stalls are included in wall
throughput; “steady” excludes initial fill. Videos advance in simulation time,
not wall time.
