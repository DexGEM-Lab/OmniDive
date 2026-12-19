# Skydive-Omni wire protocol (v0)

One WebSocket connection = one session: `ws://<host>:<port>/v1/skydive/session`.
All messages are JSON objects with a `type` field. Timestamps are integer
milliseconds on the **client's monotonic clock** (`t_capture_ms`), plus the
server's wall-clock reception time where noted. `GET /healthz` → `{"ok":true}`.

## Client → server
| type | fields | meaning |
|---|---|---|
| `session.start` | `mode`: `"text"` or `"policy"`, `task`: string, `config`: object | first message. `config` (text mode): `system_prompt`, `max_frames`, `max_condition_fps`, `frames_per_burst`, `max_plan_ahead`, `max_tokens_per_burst`, `max_obs_age_ms`, `history`: `"append"` or `"window"`, `window_frames`, `image_max_pixels`, `coord_space` (`"pixel"` default, or `"norm1000"`: the model emits positions on a 0–1000 grid of both axes and the executor scales them to frame pixels; scroll amounts stay in pixels), `scene_change_threshold`. (policy mode): `exec_horizon`, `max_inflight`. |
| `video.frame` | `frame_id`, `t_capture_ms`, `data` (base64 JPEG/PNG), `width`, `height`; optional logical `css_width`, `css_height` | a captured frame. Physical `width/height` describe the encoded capture; supply the CSS pair only when its logical size differs (the engine uses their ratio as retina scale). Send newest-first semantics: never queue a backlog; drop old unsent frames. |
| `obs.state` | `t_capture_ms`, `state`: [float], optional `instruction` | policy mode proprioception (paired with the latest frames). |
| `action.executed` | `seq`, `t_exec_ms`, `ok` | executor feedback; decrements plan-ahead count |
| `action.dropped` | `seq`, `reason` (`stale`, `unsupported`, `error`) | executor feedback |
| `interrupt` | `reason` | client barge-in: abort in-flight burst and queued actions |
| `task.set` | `task` | replace the task instruction (next burst) |
| `session.end` | — | close |

## Server → client
| type | fields | meaning |
|---|---|---|
| `session.ready` | `session_id`, `config` (effective), `server_time_ms` | ack |
| `frame.stored` | `frame_id`, `t_recv_ms`, `change_score` | frame accepted into the buffer |
| `plan.start` | `burst_id`, `frame_ids` (conditioned frames, oldest→newest), `t_start_ms` | burst issued |
| `action.delta` | `burst_id`, `text` | raw text delta (for overlays) |
| `action` | `seq`, `burst_id`, `name`, `args` (object), `raw`, `t_emit_ms`, `frame_id` (newest conditioned frame), `obs_t_capture_ms` | one complete action line |
| `plan.end` | `burst_id`, `finish_reason`: `stop` / `abort` / `length` / `error`, `usage` | burst finished |
| `actions.cancel` | `from_seq`, `reason` | queued actions ≥ from_seq must be dropped (barge-in) |
| `policy.chunk` | `seq`, `actions`: [[float,…],…], `t_emit_ms`, `obs_t_capture_ms`, `inference_ms` | policy mode action chunk |
| `trace.summary` | stats object | sent on `session.end` |
| `error` | `message`, `recoverable` | protocol/generation error |

## Action DSL (text mode)
One atomic action per line, whitespace separated, case-insensitive verb. Anything
after `#` is a comment. Coordinates are pixels in the captured frame's space.

```
move X,Y [speed]                 speed: slow|normal|fast (default fast = jump)
down BUTTON                      BUTTON: left|middle|right  (press and hold)
up BUTTON
click X,Y [BUTTON] [count]
drag X1,Y1 X2,Y2 [BUTTON] [ms]
scroll DY[,DX] [at X,Y]          positive DY = scroll down
key CHORD [hold_ms]              e.g. key ctrl+s / key Return / key alt+Tab
type TEXT                        TEXT = rest of line, literal
wait UNTIL_MS                    wait until the client clock reaches this value
sleep MS
confirm MS X,Y                   hover X,Y for MS (look, verify; no click)
done [TEXT]                      task finished
```

Emission rule: a line is emitted as soon as its `\n` arrives. A line without a
newline at burst end is emitted if it is a complete action. Unknown lines are
reported through `trace` (not emitted as actions). When the newest screenshot
already shows the task is complete, emit `done` alone rather than repeating the
completed action. `done` ends planning: any later actions in the burst are
ignored, and further frames do not resume planning unless `task.set` starts
another task.

Staleness rule (executor side): for position-critical actions (`move`, `click`,
`drag`, `scroll at`, `confirm`), if `now - obs_t_capture_ms > max_obs_age_ms`
(default 750) drop the action, send `action.dropped{reason:"stale"}` and
`interrupt{reason:"stale"}`. On any interruption, release held buttons/keys and
stop pointer motion.

### Automatic visual barge-in (text sessions)

Set `scene_change_threshold` to enable automatic visual interrupts in text sessions.
By default (`preempt_remaining_ms: null`), a nonzero score at or above the threshold
immediately cancels stale actions and aborts the in-flight burst. A heartbeat or
subthreshold change does not interrupt it. New pixels remain eligible at the next
boundary, even if the detector's thumbnail missed them; identical pixels alone do
not schedule another turn. The detector-disabled path is unchanged.

To opt into a remaining-work cutoff, set `preempt_remaining_ms` to a finite
nonnegative number. A material change then aborts compute only if its estimated
remaining decode time is **strictly greater** than that value. Otherwise the
engine still fences stale actions immediately, drains the burst and replans from
the latest frame. The estimate uses accepted token IDs and `decode_ms_per_token`
(default 3.0); without IDs, it uses elapsed time since first content. A token
budget need not equal the eventual output length. `visual_preemption: "always"`
is the diagnostic all-frames control. Explicit `interrupt` events bypass both
gates.
