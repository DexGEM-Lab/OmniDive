# OmniDive streaming API

OmniDive serves a live computer-use action stream from Qwen4-35B-A3B-FP8 (or any OpenAI-compatible vision model). Send observations and feedback over HTTP/HTTPS while reading results over SSE, or use the same session protocol over WebSocket. Source: [OmniDive](https://github.com/DexGEM-Lab/OmniDive).

## Authentication

When API-key authentication is enabled (`skydive.trial_keys`), send `Authorization: Bearer <api-key>` to your OmniDive endpoint.

The server accepts a key in `X-Client-Authorization` (Bearer), `X-OmniDive-Key` (raw key), legacy `X-SkyDive-Key` (raw key), or `Authorization: Bearer`. For WebSocket only, browser clients can use `?key=<api-key>` when custom headers are unavailable. Prefer headers whenever possible; scrub query strings from access logs and avoid placing keys in telemetry. Business routes require a valid key when authentication is configured; health probes and CORS preflights do not. Stream reads, input submissions, and deletes must use the key that created the session.

When fronted by an authenticating reverse proxy, configure the proxy to copy the client's `Authorization` header into `X-Client-Authorization` (or pass the OmniDive key in `X-OmniDive-Key`).

Browser CORS allows origins configured via `OMNIDIVE_CORS_ORIGINS` (comma-separated; defaults to `http://localhost:3000,http://127.0.0.1:3000`). Responses include `Vary: Origin`; preflight permits the auth headers, `Content-Type`, and `Last-Event-ID`. Use `fetch()` and parse the response stream in a browser because native `EventSource` cannot set Bearer headers.

## Routes

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/healthz` | Unauthenticated readiness: `ok`, `engine_ready`, `model_ready`, and active `sessions`; `503` if unhealthy. |
| `POST` | `/v1/skydive/session` | Create a session. JSON: `{ "mode": "text", "task": "…", "config": {}, "session_id": "optional" }`. Returns `201` and `{ "session_id": "…", "events_url": "/v1/skydive/session/…/events", "protocol": "sse" }`. |
| `POST` | `/v1/skydive/session/{sid}/input` | Submit one client event or `{ "events": [ … ] }`. Accepted envelopes return `202 { "accepted": n }`; per-event engine failures appear as `error` events. |
| `GET` | `/v1/skydive/session/{sid}/events` | Read `text/event-stream`. One attached reader per session. |
| `DELETE` | `/v1/skydive/session/{sid}` | End session, emit `trace.summary`, and close the stream; returns `204`. A final `session.end` event in `/input` also ends it. |
| `WS` | `/v1/skydive/session` | Send `session.start` first, then client events, and receive server JSON messages. No replay on WebSocket disconnect. |
| `GET`, `WS` | `/v1/skydive/echo` | Authenticated smoke route, no model. SSE emits an opening echo event (including received header **names only**, never values) and idle comments; WS echoes messages and emits JSON `{"type":"keep-alive"}` when idle. |
| `POST` | `/v1/chat/completions` | OpenAI-compatible streaming (`stream: true`) or nonstreaming chat. Use inline `data:` URLs for images, not remote or local file URLs. |
| `GET` | `/v1/models` | OpenAI-compatible model listing. The default model is `qwen4-35b-a3b`. |

See [PROTOCOL.md](PROTOCOL.md) for event fields, actions, and staleness rules. Session creation is the HTTP equivalent of `session.start`; the stream then begins with `session.ready`. For WS, send the `session.start` message directly. `video.frame` carries a base64 JPEG in the event's `data` field. Frame IDs increase within the session; take timestamps from the client monotonic clock, not wall time. By default the text engine uses windowed history (two frames), 24 generation tokens per burst, two actions of plan-ahead, `norm1000` coordinates, and `230,400` model-input pixels; effective settings are returned in `session.ready`.

HTTP/SSE and WebSocket share the same `SessionHost` and produce byte-identical model requests for identical observations and configuration.

### SSE delivery and reconnects

Every event is an `id: N` line followed by `data: <JSON>` and a blank line. The stream starts with `retry: 2000`; during idle periods it emits `: keep-alive` every 15 seconds. It is sent uncompressed with `Content-Encoding: none`, `Cache-Control: no-cache, no-transform`, and `X-Accel-Buffering: no`. Any fronting reverse proxy must flush each chunk rather than buffer the response.

On disconnect, reconnect to the same URL and send `Last-Event-ID` for the last complete event received. The server retains the last **256** events, with a bounded closed-session tail for up to about 30 seconds. A cursor outside the retained range returns `410`; an expired or unknown session returns `404`. In either case create a new session. Replay is not shared across replicas or restarts. Resume the stream, not failed input POSTs: resending a POST can duplicate actions or feedback. Track action `seq` locally and do not execute replayed or stale actions twice.

### Limits and failures

* Echo smoke connections have a separate **two-stream per-replica cap**, shared by SSE and WS. Session event streams allow one attached reader per session.
* Default **4** active engine sessions per replica. Each API key can also enforce a `max_sessions` limit across SSE and WS.
* Default idle TTL **120 seconds**, measured from successful submission of a client input (GET streams and server heartbeats do not extend it). TTL closes the session and emits a summary.
* POST `/input` and generic chat: **8 MiB** per body. Session creation: **64 KiB**. Input batches: **32** events. Frame quota: **4096 submitted frames** per session; retained frame window is limited to **8** frames. An image may have at most `2,073,600` decoded pixels.
* Tune limits via `SKYDIVE_MAX_SESSIONS`, `SKYDIVE_IDLE_TTL_S`, and `SKYDIVE_MAX_SESSION_FRAMES`.

| Code | Meaning |
|---|---|
| `400` | Malformed JSON/event/config, unsupported mode, or app input/frame limit (details on SSE when a session exists). |
| `401` / `403` | Missing or invalid key; failed WS pre-upgrade authorization is `403`. |
| `404` | Session missing, stopped accepting input, owned by a different key, or route is not enabled. |
| `409` | Session ID unavailable or another events stream is attached. |
| `410` | Replay cursor no longer usable. |
| `413` | Body too large. |
| `429` | Session cap or echo cap; honor `Retry-After`. WS session start emits an `error` and closes with code `1013`. |
| `503` | Model or configured upstream not ready/available. |

**What full duplex means for the client:** Keep capturing frames even as the model generates and your executor runs. Upload the newest frame on one task while reading and handling action events on another; if uploads lag, discard old unsent frames rather than replaying a backlog. For position-critical actions, drop any whose `obs_t_capture_ms` is older than the effective `max_obs_age_ms` (1000 ms by default); send `action.dropped` with reason `stale` and `interrupt`. On interrupt or `actions.cancel`, drop affected queued actions, stop motion, and release held buttons/keys. Send action execution or drop feedback so the planner knows what happened.

## Python quickstart

Install the package (`pip install "git+https://github.com/DexGEM-Lab/OmniDive"`, or `python -m pip install -e .` from a checkout). Point `OMNIDIVE_BASE_URL` at your running OmniDive server (default `http://127.0.0.1:8100`) and optionally set `OMNIDIVE_API_KEY`. The example submits one frame without executing any model action. For continuous capture, run `send_frame` in a separate task while iterating. (`skydive.client.ClientSession` remains available as the internal package alias.)

```python
import asyncio
import os
from pathlib import Path

from omnidive import ClientSession, monotonic_ms

async def main():
    url = os.environ.get("OMNIDIVE_BASE_URL", "http://127.0.0.1:8100")
    async with ClientSession(url, api_key=os.environ.get("OMNIDIVE_API_KEY")) as client:
        await client.start("Find the Save button and point to it")
        await client.send_frame(1, monotonic_ms(), Path("screen.jpg").read_bytes())
        async for event in client:
            if event["type"] in {"action", "error"}:
                print(event)
            if event["type"] == "plan.end" or (event["type"] == "error" and not event["recoverable"]):
                break

asyncio.run(main())
```

`ClientSession` uses SSE for `http://`/`https://` and WebSocket for `ws://`/`wss://`, with the same methods and event iterator. The SSE client automatically resumes dropped streams with the last complete event ID and up to three consecutive retries by default. A transient `409` can occur while the previous reader lease is released and is retried automatically.

For direct OpenAI-compatible chat:

```python
import os
from openai import OpenAI

base = os.environ.get("OMNIDIVE_BASE_URL", "http://127.0.0.1:8100").rstrip("/") + "/v1"
client = OpenAI(base_url=base, api_key=os.environ.get("OMNIDIVE_API_KEY", "local"))
for chunk in client.chat.completions.create(
    model="qwen4-35b-a3b", messages=[{"role": "user", "content": "Hello"}], stream=True,
):
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## curl SSE example

```bash
BASE="${OMNIDIVE_BASE_URL:-http://127.0.0.1:8100}"
BASE="${BASE%/}"
AUTH="Authorization: Bearer ${OMNIDIVE_API_KEY:-local}"
CREATED=$(curl -fsS -X POST "$BASE/v1/skydive/session" -H "$AUTH" \
  -H 'Content-Type: application/json' -d '{"mode":"text","task":"Find Save"}')
SID=$(jq -r .session_id <<<"$CREATED")
SESSION="$BASE/v1/skydive/session/$SID"
curl -NfsS -H "$AUTH" -H 'Accept: text/event-stream' "$SESSION/events" &
SSE_PID=$!
python -c 'import base64,json,time; print(json.dumps(dict(type="video.frame",frame_id=1,t_capture_ms=time.monotonic_ns()//1000000,data=base64.b64encode(open("screen.jpg","rb").read()).decode())))' \
  | curl -fsS "$SESSION/input" -H "$AUTH" -H 'Content-Type: application/json' --data-binary @-
# After observing a plan.end in the SSE output:
curl -fsS -X DELETE "$SESSION" -H "$AUTH"
wait "$SSE_PID"
```

## Self-hosting behind a reverse proxy

* Expose `/healthz`, `/v1/skydive/*`, `/v1/chat/completions`, and `/v1/models`.
* Recommended Nginx limits: `client_max_body_size 16m;` and `proxy_read_timeout 3600s;`.
* On SSE paths disable buffering (`proxy_buffering off; proxy_cache off; gzip off;`) and forward `Last-Event-ID` so clients resume cleanly after disconnects.
* For WebSocket routes forward HTTP/1.1 `Upgrade` and `Connection` headers; clients can fall back to SSE over `http://` / `https://` if an intermediary blocks upgrades.
* Configure allowed browser origins via `OMNIDIVE_CORS_ORIGINS`.
* To enable API-key authentication backed by an S3-compatible keyset registry, set `SKYDIVE_TRIAL_KEYS_URI` (`s3://<your-bucket>/<path>/keys.json`) and manage entries with `python -m skydive.trial_keys add <name> --days 7 --max-sessions 2 --save-key "$HOME/.omnidive.key"` / `revoke <name>`.
