#!/bin/bash
# Usage: ./demos/cua_app/install_macos.sh [doctor options]
set -euo pipefail

if [[ $(uname -s) != Darwin ]]; then
  printf '%s\n' 'This installer must be run on macOS.' >&2
  exit 1
fi

root=$(cd "$(dirname "$0")/../.." && pwd)
venv=${OMNIDIVE_CUA_VENV:-$HOME/.local/share/omnidive-cua/venv}

# Import Tk without opening a window. The installer can run over SSH.
usable_python() {
  [[ -x $1 ]] && "$1" -c "import sys, tkinter; sys.exit(sys.version_info < (3, $2))" >/dev/null 2>&1
}

find_uv() {
  local bin directory
  if bin=$(command -v uv); then
    printf '%s\n' "$bin"
    return
  fi
  for directory in "$HOME/.local/bin" "$HOME/.local/share/omnidive-cua/uv"; do
    if [[ -x $directory/uv ]]; then
      printf '%s\n' "$directory/uv"
      return
    fi
  done
  directory=$HOME/.local/share/omnidive-cua/uv
  printf '%s\n' 'Installing uv with the Astral standalone installer…' >&2
  mkdir -p "$directory" || return 1
  if curl -fsSL --connect-timeout 10 --max-time 60 https://astral.sh/uv/install.sh |
      UV_UNMANAGED_INSTALL="$directory" /bin/sh >&2 && [[ -x $directory/uv ]]; then
    printf '%s\n' "$directory/uv"
    return
  fi
  return 1
}

find_brew_python() {
  local brew prefix candidate version
  brew=$(command -v brew || true)
  if [[ -z $brew ]]; then
    for candidate in /opt/homebrew/bin/brew /usr/local/bin/brew; do
      if [[ -x $candidate ]]; then brew=$candidate; break; fi
    done
  fi
  [[ -n $brew ]] || return 1
  if prefix=$("$brew" --prefix) && usable_python "$prefix/bin/python3" 12; then
    printf '%s\n' "$prefix/bin/python3"
    return
  fi
  for version in 3.12 3.13 3.14 3.15; do
    prefix=$("$brew" --prefix "python@$version" 2>/dev/null) || continue
    candidate=$prefix/bin/python$version
    if usable_python "$candidate" 12; then
      printf '%s\n' "$candidate"
      return
    fi
  done
  return 1
}

if [[ -f $venv/pyvenv.cfg ]] && usable_python "$venv/bin/python" 10; then
  printf 'Reusing the existing OmniDive environment: %s\n' "$venv"
else
  python=''
  if uv=$(find_uv) && "$uv" python install 3.12 && candidate=$("$uv" python find --managed-python 3.12) &&
      usable_python "$candidate" 10; then
    python=$candidate
  else
    printf '%s\n' 'uv-managed Python 3.12 with Tk unavailable; trying Homebrew.' >&2
    python=$(find_brew_python || true)
  fi
  if [[ -z $python ]]; then
    cat >&2 <<'ERROR'
OmniDive CUA requires Python 3.10+ with Tk. macOS system /usr/bin/python3 is 3.9 on affected versions and is not used.
Install uv so it can download Python 3.12, or run: brew install python@3.12 python-tk@3.12
ERROR
    exit 1
  fi
  printf 'Creating the OmniDive environment with %s\n' "$python"
  "$python" -m venv "$venv"
  if ! usable_python "$venv/bin/python" 10; then
    printf 'The existing environment at %s could not be upgraded; set OMNIDIVE_CUA_VENV to a fresh path.\n' "$venv" >&2
    exit 1
  fi
fi

"$venv/bin/python" -m pip install 'mss>=10.2' "$root" "$root/clients" "$root/clients/skydive_cua_app[macos,hotkey]"
printf 'Installed. Launcher: %s\n' "$venv/bin/omnidive-cua"
# Install is complete at this point. The doctor check is advisory: on a lock-screened Mac or before
# Screen Recording is granted it reports pending items and exits non-zero, which is NOT an install failure.
echo
echo "Install succeeded: $venv/bin/omnidive-cua"
echo "Advisory environment check (GUI session and permissions may still be pending):"
"$venv/bin/omnidive-cua" doctor --backend macos "$@" && echo "Environment ready for live use." || echo "NOTE: environment not ready for live use yet (see items above) — installation itself succeeded."
exit 0
