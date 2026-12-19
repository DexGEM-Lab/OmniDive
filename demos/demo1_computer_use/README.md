# Demo 1: computer-use evaluation

Install from the repository root in an environment with Python 3.10+ and FFmpeg
with `libx264`. Start a text-mode Skydive engine separately; the harness only
uses its WebSocket endpoint.

```sh
python -m pip install -e 'clients[cdp,x11,test]'
python -m playwright install chromium
URL=ws://127.0.0.1:8100/v1/skydive/session

# No engine, browser, or display needed for this smoke test.
python -m skydive_clients.run --backend fake --demo-server --out /tmp/cu-fake

# Same engine, seeded target sequence and viewport for both modes.
python -m skydive_clients.run --url "$URL" --backend cdp --task reaction_target \
  --seed 42 --interval 2.5 --targets 5 --fps 10 --max-plan-ahead 2 --out /tmp/cu-live
python -m skydive_clients.run --url "$URL" --backend cdp --task reaction_target \
  --seed 42 --interval 2.5 --targets 5 --fps 10 --baseline --out /tmp/cu-base

# Local MiniWoB++-style tasks, not official BrowserGym/MiniWoB++ scores.
for task in click-button click-link enter-text click-tab drag-box; do
  python -m skydive_clients.run --url "$URL" --backend cdp --task miniwob \
    --micro-task "$task" --out "/tmp/cu-$task"
done

# Seeded closed-loop browser tasks (add --baseline for one screenshot per step).
for task in slider_track popup_barge_in scroll_find type_interrupt; do
  python -m skydive_clients.run --url "$URL" --backend cdp --task "$task" \
    --seed 42 --out "/tmp/cu-$task"
done
# Slider setpoint cadence: --interval 2.0 (default for slider_track) or 1.2 for the fast variant.
# type_interrupt needs max_tokens_per_burst>=96 on the engine (the paragraph is ~60 tokens).

# Requires Xvfb, xdotool, nano, and xterm or alacritty. Use a dedicated display.
SKYDIVE_IT=1 xvfb-run -a -s '-screen 0 1280x720x24' python -m skydive_clients.run \
  --url "$URL" --backend x11 --task desktop_flow --out /tmp/cu-desktop
```

`timeline.jsonl` embeds sampled JPEGs and stores token/action events and timing.
`result.json` reports success, action counts, stale drops, and p50/p95 latency;
MiniWoB runs also report reward (1/0) and task time. Average `success_rate`
across MiniWoB runs for the suite score. `overlay.mp4` can be regenerated with
only the timeline file:

```sh
python -m skydive_clients.recorder /tmp/cu-live/timeline.jsonl /tmp/cu-rerender.mp4
python -m pytest clients/tests -q
SKYDIVE_IT=1 xvfb-run -a -s '-screen 0 800x600x24' python -m pytest clients/tests -q
```

For reaction latency, the DOM records when each target appears and whether each
click hits; `change_to_click_ms` is their difference on Chromium's
`performance.now()` clock. Each hit is matched to a client execution interval
and thus an action sequence and observation frame when the clocks' uncertainty
allows it. Aggregate `change_to_action_ms` is a separate visual approximation:
first successful action start associated with a detected image change. Server
burst-to-emission decision time uses server timestamps only. CDP screencast
capture time is approximated by the client arrival time of the CDP event.

To adapt reaction targets to X11, write `reaction_target.page_html(autostart=True)`
to a local HTML file, open it in a fullscreen browser on a dedicated Xvfb display,
and provide `X11Capture` / `X11Actuator` to `Executor`. Use identical capture and
root dimensions or specify the actuator's root `region` and `frame_size`.
Use browser CDP for reading `window.__results` and calibrating the page clock;
the CLI's automatic reaction setup/scoring currently uses the CDP backend.

`slider_track` uses a 12-second schedule with ten seeded setpoints at 1.2 s
intervals. JavaScript integrates time within ±7 points (0–100 scale) across
actual pointer and setpoint changes. An early exit scores against the full
planned duration. `popup_barge_in` interrupts alias entry with a seeded modal;
`popup_response_ms` uses the page clock, from appearance to the first correct
click (null if none). Both modes set the same screen-change cancellation
threshold, and the page never tells the engine that the dialog opened.
`scroll_find` places one dossier link below the fold and reports elapsed task
time, dispatched scroll actions and executed controls (excluding wait/sleep/done).

### Matched final matrix and video

On a dedicated runner with a `WORK/venv`, an openbox Xvfb desktop on `:99`,
Chromium, FFmpeg, and Qwen4 serving locally on port 8000:

```sh
# Run one group at a time. Each group starts/stops its own Skydive process.
for group in smoke core showcase; do
  bash demos/demo1_computer_use/final_matrix.sh "$WORK" "$WORK/out" "$group"
done
python demos/demo1_computer_use/final_table.py "$WORK/out" "$WORK/table.json" --traces "$WORK/traces"
python demos/demo1_computer_use/final_video.py "$WORK/out" "$WORK/table.json" "$WORK/demo1.mp4"
```

The reaction matrix alternates which mode goes first within paired seeds
42–46 at 2.5 s and 1.5 s. It uses 12 targets per episode and the same
230400-pixel per-frame cap for both modes. Native resolution is used for the
other pages and desktop. The video synchronizes the seed-42 replays at the
first target onset; both use their own observed screenshots. The end card uses
all five pairs per interval, not just the footage episodes.

Baseline sends one fresh screenshot after each action and settle (400 ms by
default), requesting one action of plan-ahead; actions from the same snapshot
beyond the first are dropped. Position-critical actions still share the 750 ms
freshness check with streaming mode. The v0 protocol doesn't enumerate `args`
keys; the client follows the engine parser, including `ms` for both key hold and
absolute wait. `queue_empty` is a feedback extension. Server cancellation
uses the `from_seq` fence; canceled seqs inside the fence are logged locally
rather than reported with an out-of-spec drop reason.
