# Skydive-Omni engine — design

A full-duplex inference engine on vLLM-Omni: a live frame stream goes in, a live
action stream comes out, and the two overlap in time. Modeled on OpenAI Skydive
(launched 2026-12-14: whole-desktop live video at 30 fps, model fed the newest
changed frame at 3–5 Hz, newline action DSL, ~0.5 s change→click, actions start
before the previous step ends). We reproduce that behaviour with open models
served by vLLM-Omni on RTX PRO 5000.

## 1. What full duplex means operationally

| Requirement | Mechanism |
|---|---|
| R1 input never blocks | ingest task decodes/stores frames while the planner decodes |
| R2 actions leave early | line-oriented action DSL; parser emits each action on `\n`, before the burst ends |
| R3 freshness | every action carries the `frame_id`/`obs_ts` it was conditioned on; executor drops stale ones |
| R4 barge-in | `interrupt` (client) or scene-change trigger aborts the in-flight burst and queued actions; re-plan on the newest frame |
| R5 overlap | executor runs action N while burst N+1 decodes; plan-ahead depth is capped so nothing gets stale |
| R6 evidence | per-event timestamps → change→action latency, decision latency, obs age, stale-drop counts |

## 2. Mechanism on a request/response engine: the burst loop

vLLM (and vLLM-Omni's AR stage) serves whole requests. Full duplex is realised as
a tight loop of short requests whose prompts are exact extensions of each other:

```
prompt_n = [system][task] ... [user: frames][assistant: a_0..a_j][user: new frames] [assistant>
burst_n  = generate(prompt_n, max_tokens=K, stop at action boundary)
```

* **Prefix reuse.** With prefix caching every burst pays only for the new frame
  tokens (+ generated tokens). Without it (hybrid linear-attention models may not
  support prefix caching) the `window` policy rebuilds a short prompt from the
  last K frames plus a text action log, which bounds prefill to ~K×300 tokens.
* **Frames arriving mid-burst** are buffered and conditioned in the next burst
  (the model cannot take input mid-generation). Bursts are short (1–2 actions),
  so staleness is bounded by one burst (~100–300 ms).
* **Abort** = cancel the in-flight request (HTTP disconnect / engine abort). The
  partial text is still committed to the context, followed by an
  "(interrupted by new observation)" user turn, so the model knows what it did.
* **Expected latency per action** = prefill(new frames) + decode(K tokens) +
  request overhead. Hypothesis to test: 150–300 ms for Qwen4-35B-A3B on one
  PRO 5000 at ~300 vision tokens/frame.

Context policy (`append` vs `window`) is a backend/config choice; the session
code is identical.

## 3. Architecture

```
 client (capture/exec)                 engine (skydive.server)                 model serving (vLLM-Omni)
 ─────────────────────                 ───────────────────────────             ────────────────────────
 screen capture 30Hz ──video.frame──►  Ingestor ──► FrameStore ──┐
 xdotool / CDP input ◄──action────────  Planner loop (bursts) ◄───┤ TextActionBackend (OpenAI-compatible stream / omni)
 action.executed ───────────────────►  ActionParser ◄─ tokens ───┘
                                        Tracer ──► timeline jsonl
 robot obs (policy mode) ──obs──────►  PolicySession: latest-obs queue → PolicyBackend (OpenPI/pi0.5, Cosmos3 VLA)
 action queue ◄──policy.chunk────────  receding-horizon execution on the client
```

The engine is a separate asyncio process speaking to model servers over
loopback HTTP/WS. It works with vLLM-Omni's OpenAI-compatible server (AR stage,
text output) for the VLM, and with vLLM-Omni's robot-policy server for pi0.5 /
Cosmos3 policies. A mock backend makes the whole engine testable without GPUs.

### Components (package `skydive/`)
* `protocol.py` — event schemas (see PROTOCOL.md).
* `framestore.py` — bounded frame buffer: dedup (downsampled diff), arrival/capture timestamps, newest-first selection, `max_frames`.
* `session.py` — `TextSession` (planner state machine, plan-ahead cap, barge-in) and `PolicySession` (latest-obs, one request in flight or N, chunk emission).
* `backends/` — `TextActionBackend` (`start_burst`, `abort`, token async-iterator; `OpenAIChatBackend`, `MockBackend`), `PolicyBackend` (`act(obs)->chunk`).
* `parsers/actions.py` — incremental line DSL parser → `Action(seq,name,args,...)`.
* `tracing.py` — jsonl timeline + summary stats (p50/p95 change→action, decision ms, obs age).
* `server.py` — WebSocket endpoint `/v1/skydive/session`, `/healthz`.
* `clients/` — computer-use X11 client (mss + xdotool), browser CDP client (screencast + input dispatch), policy client, overlay recorder.

### Planner state machine (TextSession)
```
IDLE ──(new frame && queue not full)──► PREFILL/DECODE (burst) ──(finish)──► IDLE
  ▲                                             │
  └────────────(interrupt / scene change / stale)┘ abort → drop queued → IDLE (immediately eligible)
```
Plan-ahead: start a burst only if `pending_actions < max_plan_ahead` (default 2)
or the executor reports starvation. Frame selection per burst: newest unconditioned
frame (optionally the previous one for motion), at most `max_condition_fps`.

## 4. Demos
1. **Computer use (Qwen4-35B-A3B).** Headless Xvfb desktop / headless Chromium.
   Tasks: reaction target (random relocating button; change→click latency),
   MiniWoB++ subset (success rate, time), desktop flows (open editor, type, save,
   drag). Baseline = same model, screenshot-after-action loop. Show streaming
   token/action overlay + latency panel.
2. **Cosmos3-based VLA in LIBERO.** `PolicySession` streams chunks from the
   policy server while the sim runs; receding-horizon execution; compare with
   synchronous (blocking) inference.
3. **Bimanual tabletop manipulation web demo.** Qwen4-35B-A3B planner watches the web UI /
   camera stream and streams subgoal commands; the DexGEM manipulation model
   (our in-house 60 Hz bimanual dexterous-hand policy, scheduled for full
   release in late January) executes
   them with streaming chunk inference; planner can revise mid-execution.

### Project Page & Benchmarks

- **Project Page & Live Demo:** [dex-gem.ai/omnidive](https://dex-gem.ai/omnidive/) (mirror: [dex-gem.com/omnidive](https://dex-gem.com/omnidive/)) · **Technical Blog:** [dex-gem.ai/blog/omnidive-full-duplex-inference](https://dex-gem.ai/blog/omnidive-full-duplex-inference/)
- **Benchmarks:** See [docs/BENCHMARKS.md](BENCHMARKS.md) for measured end-to-end and companion-fork benchmarks.

## 5. Measurements that decide if the mechanism works
* change→first-action p50/p95 (target ≤500 ms / ≤1 s), decision (burst) time,
  prefill vs decode split, obs age at emission and at execution, stale-drop rate.
* streaming vs baseline on identical tasks: latency, actions per task, success.
* policy mode: inference Hz vs control Hz, chunk age, steps executed per chunk.
