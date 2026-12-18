# OmniDive CUA

OmniDive CUA streams a selected desktop rectangle to an engine and executes its
text-mode actions. Start with a disposable test window and `--dry-run`: it
never connects or injects input. Only a live session shares screenshots and the task.

## Install

**Linux (X11):** Python 3.10+ with Tk, `xdotool`, and `xwininfo`. For Debian or
Ubuntu these are in `python3-tk`, `xdotool`, and `x11-utils`; install your distro's
venv support too. `ffmpeg` is optional for recording overlays.

```sh
# From the checkout root
python3 -m venv ~/.local/share/omnidive-cua/venv
. ~/.local/share/omnidive-cua/venv/bin/activate
python -m pip install . ./clients './clients/skydive_cua_app[hotkey]'
omnidive-cua doctor --backend x11 --endpoint ws://127.0.0.1:8100
```

`python -m skydive_cua_app` is an alias for `omnidive-cua`.

**macOS:** the quick way is a normal pip install — macOS Quartz (PyObjC) and
SOCKS-proxy dependencies are selected automatically on darwin, so this works
out of the box:

```sh
# From the checkout root; add [hotkey] for the global Esc listener.
python -m pip install . ./clients './clients/skydive_cua_app[hotkey]'
omnidive-cua doctor --backend macos
```

Or run `./demos/cua_app/install_macos.sh` (venv + uv/homebrew Python setup) and
follow the [macOS permission and test checklist](README_macOS.md). The installer
and app use native Aqua Tk and Quartz; they do not require XQuartz.

## Try offline, then start a bounded live session

```sh
omnidive-cua --dry-run --pick-window \
  --max-seconds 8 --max-frames 5 --record "$(mktemp -d)"
omnidive-cua --self-test --record ./omnidive-selftest
```

Offline preview logs change-gated would-send frames and explicitly scripted
example actions. Self-test writes `selftest.png` and reports native capture size,
logical region, and a no-injection input check. If capture is unavailable, both
commands use a clearly labeled synthetic frame source. Neither needs a server.

```sh
# Export OMNIDIVE_API_KEY with your trial key first, or use the private config.
# Live sessions default to http://127.0.0.1:8100 unless --endpoint is set.
omnidive-cua --pick-window --task 'Click the counter once in this test window'
```

`--pick-window` opens an interactive window selector (Tk dialog with click-to-select
on X11, falling back to a numbered terminal list) and tracks the selected window ID.
The launcher prints `loading window picker…` while the picker initializes and raises
the picked window after the HUD opens so the terminal cannot occlude it; the
`--max-seconds` budget starts only after that, so time spent choosing is not
charged. `--pick-window-tty` skips Tk entirely and shows the numbered list in the
terminal; the Tk dialog also falls back to that list automatically when Tk is
unavailable or left unused for 90 seconds.
Alternatively pass `--window-title 'OmniDive Test'`, `--region 640x480+80+80` for
desktop coordinates, or `--fullscreen` only if you intend to share the entire
desktop. An exact window title must match one visible window. X11 `--display :0`
overrides `$DISPLAY`.

The HUD shows the task, observation age, change-to-action latency, and recent
actions with streamed text. **Pause** cancels queued/running actions, releases
held inputs, and suspends frame sharing; **Resume** starts with new observations.
`--on-done stop` closes the session and HUD. `--on-done wait` closes the session
but leaves the result in the HUD until Stop or the original deadline.

### Endpoint and key

Point `--endpoint` at your running OmniDive HTTP/SSE or WebSocket server (default `http://127.0.0.1:8100`). The default
`--transport auto` selects SSE for HTTPS/HTTP and WebSocket for WSS/WS. Any
transport works with any scheme: `--transport ws` rewrites an https endpoint to
wss:// (and http to ws://), `--transport sse` rewrites ws(s):// back to http(s),
so `--endpoint http://127.0.0.1:8100 --transport ws` is valid as
shown throughout these docs. Both `--transport ws` and `--transport sse` honour
`HTTPS_PROXY` (`wss://`), `HTTP_PROXY` (`ws://`), `ALL_PROXY`, and `NO_PROXY`,
including SOCKS5 proxies (`python-socks[asyncio]` and `httpx[socks]` install by
default); keep `--transport sse` as a fallback if an intermediary blocks
WebSocket upgrades. Use `ws://127.0.0.1:8100` for a local WS engine.
`doctor --endpoint …` checks
`/healthz`, not the session itself.
`--api-key K`, `OMNIDIVE_API_KEY`, or `api_key` in config supplies the trial key
as both `X-OmniDive-Key` and `Authorization: Bearer`. Prefer a private config or
environment variable over shell history. Use plaintext HTTP/WS only on loopback.

## Defaults and stop controls

Put defaults in `~/.config/omnidive-cua/config.toml`, for example:

```toml
endpoint = "http://127.0.0.1:8100"
transport = "auto"
# api_key = "…"                 # If needed; chmod 600 config.toml
window_title = "OmniDive Test"  # Or region = "640x480+80+80" or fullscreen = true
fps = 10
max_actions = 200
max_seconds = 600
hud = true
hotkey = true
```

CLI flags override environment (`OMNIDIVE_ENDPOINT`, `OMNIDIVE_API_KEY`) and
config. For keyboard input use explicit per-run `--allow-type` and/or
`--allow-keys`; these are not config defaults. Capture samples at up to 10 fps
by default, sends changes plus a 1 Hz idle heartbeat, and overwrites unsent
frames instead of buffering them.

- Pointer requests outside the rectangle are rejected and logged. Implicit
  down/up/scroll check the actual cursor, and old observations cannot target a
  moved or replaced window. Window mode checks pointer/keyboard targeting again
  before native input. Keep the target visible and focused; a rectangle is not
  an OS sandbox, and its screenshots can contain overlapping windows. An
  overlay or focus change by another process can race desktop input.
- The time/action budgets are always active. A Stop cancels motion and queued
  actions, releases tracked buttons and keys, and sends `session.end` if the
  connection is available. Cleanup releases a held input even if the real mouse
  has since been moved by the operator.
- Use HUD **Stop**, `Ctrl-C` in the launcher, or create the latched STOP file:
  `mkdir -p ~/.config/omnidive-cua; touch ~/.config/omnidive-cua/STOP`. Delete
  it deliberately before another run. Global Esc is optional (`--no-hotkey`)
  and depends on `pynput`, platform permissions, and the desktop session.
- The HUD is placed entirely outside the selected rectangle. If no placement
  is verified, the app prints the region and hides the HUD; use STOP or Ctrl-C.
- `--record DIR` writes `timeline.jsonl` and, for live runs with `ffmpeg`,
  `overlay.mp4`. Recordings can contain sensitive screenshots/tasks/typed
  strings; use a private directory.

## Troubleshooting

- **Display:** Run `omnidive-cua doctor --display :0`. If X11 denies access, run
  as the logged-in desktop user with that user's correct `XAUTHORITY`. Do not
  disable X access control. Under Wayland, choose a real X11 session for X11
  desktop capture; root capture of native Wayland windows is not supported.
- **Target or geometry:** Close duplicate windows with the same title and keep
  the selected window onscreen. An animated move starts from the live pointer;
  if it starts outside the region use a fast move to a safe point first.
- **Endpoint:** If `/healthz` passes but a session fails, verify the trial key,
  TLS trust, and that the gateway streams SSE without buffering. For WebSocket,
  also verify the gateway supports upgrades.
- **macOS:** See [permissions and `tccutil` instructions](README_macOS.md).
  Start with a single-display region; title discovery and the capture fallback
  can depend on the macOS version and privacy settings.

CPU-only tests: `PYTHONPATH=clients python -m pytest clients/skydive_cua_app/tests`
(with the package's `[test]` extra installed).
