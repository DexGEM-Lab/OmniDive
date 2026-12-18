# OmniDive CUA on macOS

## Install and grant permissions

OmniDive CUA requires **Python 3.10+ with Tk**. Do not use macOS system
`/usr/bin/python3` (3.9 on affected versions). The installer reuses an existing
compatible OmniDive venv; otherwise it uses `uv python install 3.12` (and
installs `uv` via Astral's standalone installer if missing). If that Python is
unavailable or lacks Tk, it tries Homebrew Python 3.12+ with its matching Tk
formula, e.g. `brew install python@3.12 python-tk@3.12`.

```sh
# From the updated checkout root; installs packages, then runs doctor.
./demos/cua_app/install_macos.sh
app="$HOME/.local/share/omnidive-cua/venv/bin/omnidive-cua"
```

Grant permissions from the launcher you plan to use for **live** sessions:

1. **System Settings → Privacy & Security → Screen Recording** (or **Screen &
   System Audio Recording**): allow Terminal or your GUI launcher. Required to
   capture real desktop frames, including in offline mode.
2. **Privacy & Security → Accessibility**: allow the same launcher for input.
   Grant it to the Python executable if macOS identifies it as the requester.
3. **Input Monitoring** is optional for global Esc on live runs. Use the HUD
   Stop button or STOP file as the primary stops.
4. Quit and relaunch the launcher and run `"$app" doctor --backend macos` from
   it. If Terminal's old Screen Recording decision is stuck, run
   `tccutil reset ScreenCapture com.apple.Terminal`, quit Terminal, then enable
   the permission again in System Settings. Resetting does not grant access.

## Locked or headless Mac: offline checks

```sh
"$app" --backend macos --dry-run --max-seconds 8 --max-frames 5 --record "$(mktemp -d)"
"$app" --backend macos --self-test --record "$HOME/omnidive-selftest"
```

Neither command needs a key, endpoint, or network. `--dry-run` logs captured
frames and two local example actions it *would* send or execute; it does not
ask a model for a plan or inject input. It shows the HUD when a desktop is
available. If the Mac is locked or capture is unavailable, it prints
`no capture display; using synthetic frames` and continues without a HUD.
`--self-test` writes `selftest.png`, reports native image pixels vs logical
points and the scale when applicable, prints Accessibility/Screen Recording
states, and constructs Quartz events without posting them. A synthetic PNG
confirms the fallback, not native capture or Retina scale. Repeat self-test
from the unlocked desktop to check those.

## Live session after the gateway is up

Unlock the Mac and open a disposable test window. If your server requires authentication, set `OMNIDIVE_API_KEY` or configure `api_key` in the [private config file](README.md).

```sh
"$app" --backend macos --endpoint http://127.0.0.1:8100 --transport sse \
  --window-title 'OmniDive Test' --task 'Click the counter once' --max-seconds 20 --max-actions 10
```

`--transport auto` selects SSE for `http(s)://` and WebSocket for `ws(s)://`. `--transport ws` rewrites `http(s)://` to `ws(s)://`, and `--transport sse` rewrites `ws(s)://` to `http(s)://`. If Quartz does not
expose the exact window title, substitute a contained region, e.g.
`--region 640x480+80+80` (logical points from the main screen's top-left).
Only enable `--allow-type`/`--allow-keys` if needed. Stop with the HUD or
`touch ~/.config/omnidive-cua/STOP` (create the directory first if needed).
