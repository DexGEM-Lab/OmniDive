#!/usr/bin/env bash
# Run one group on a provisioned runner. Keep groups serialized on a single model server.
# Usage: final_matrix.sh WORK OUTPUT/{...} {smoke|core|showcase|duplex}. WORK holds venv/ and traces/.
set -euo pipefail
work=$(realpath "$1")
out=$(realpath -m "$2")
group=$3
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
export PYTHONPATH="$repo:$repo/clients${PYTHONPATH:+:$PYTHONPATH}"
export SKYDIVE_IT=1
py="$work/venv/bin/python"
mkdir -p "$out" "$work/traces" "$work/logs"
exec 8>"$work/demo-model.lock"
flock 8
port=${ENGINE_PORT:-8100}
engine_pid=
stop_engine() {
  if [[ -n $engine_pid ]]; then kill "$engine_pid" 2>/dev/null || true; wait "$engine_pid" || true; engine_pid=; fi
}
trap stop_engine EXIT
engine() {
  local preset=$1; shift
  stop_engine
  "$py" -m skydive.server --host 127.0.0.1 --port "$port" --trace-dir "$work/traces" \
    --backend openai --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b \
    --config history=window max_plan_ahead=2 max_obs_age_ms=1000 \
    'extra_body={"chat_template_kwargs":{"enable_thinking":false}}' "$@" >"$work/logs/$group-$preset-engine.log" 2>&1 &
  engine_pid=$!
  for _ in {1..50}; do
    kill -0 "$engine_pid" || return 1
    if curl -fsS "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; then return; fi
    sleep 0.2
  done
  return 1
}
episode() {
  local name=$1 mode=$2; shift 2
  local dir="$out/$name" mode_arg=()
  [[ $mode != baseline ]] || mode_arg=(--baseline)
  mkdir -p "$dir"
  if [[ -e $dir/result.json ]]; then echo "Already recorded $name"; return; fi
  local cmd=("$py" -m skydive_clients.run --url "ws://127.0.0.1:$port/v1/skydive/session"
    --fps 10 --width 1280 --height 720 --max-obs-age-ms 1000 --coord-space norm1000
    --settle-ms 400 --min-action-interval-ms 80 --max-plan-ahead 2 --out "$dir" "${mode_arg[@]}" "$@")
  printf '%q ' "${cmd[@]}" >"$dir/command.txt"; printf '\n' >>"$dir/command.txt"
  printf '%s %s\n' "$(date -u -Is)" "$name"
  if ! timeout --kill-after=5s 160s "${cmd[@]}" >"$dir/run.log" 2>&1; then
    tail -40 "$dir/run.log" >&2
    echo "ERROR $name (not silently retried)" >&2
  fi
}
order() {
  if (( $1 % 2 == 0 )); then echo baseline streaming; else echo streaming baseline; fi
}
case "$group" in
  smoke)
    engine reduced image_max_pixels=230400 window_frames=2 max_tokens_per_burst=24
    episode smoke-reaction-streaming streaming --backend cdp --task reaction_target --targets 3 \
      --seed 42 --interval 2.5 --max-seconds 12
    ;;
  core)
    engine reduced image_max_pixels=230400 window_frames=2 max_tokens_per_burst=24
    for interval in 2.5 1.5; do
      for seed in {42..46}; do
        for mode in $(order "$((seed + (${interval%.*} == 2)))"); do
          episode "reaction-$interval-seed$seed-$mode" "$mode" --backend cdp --task reaction_target \
            --seed "$seed" --interval "$interval" --targets 12 --max-seconds 40
        done
      done
    done
    engine native window_frames=2 max_tokens_per_burst=24
    for task in enter-text click-button click-link click-tab drag-box; do
      for repeat in {1..5}; do
        for mode in $(order "$repeat"); do
          episode "$task-r$repeat-$mode" "$mode" --backend cdp --task miniwob --micro-task "$task" --max-seconds 20
        done
      done
    done
    engine desktop window_frames=1 max_tokens_per_burst=96
    for repeat in {1..3}; do
      for mode in $(order "$repeat"); do
        episode "desktop-r$repeat-$mode" "$mode" --backend x11 --task desktop_flow --display :99 --max-seconds 45
      done
    done
    ;;
  showcase)
    engine native window_frames=2 max_tokens_per_burst=32
    for task in slider_track popup_barge_in scroll_find; do
      for seed in {42..44}; do
        for mode in $(order "$seed"); do
          episode "$task-seed$seed-$mode" "$mode" --backend cdp --task "$task" --seed "$seed" --max-seconds 26
        done
      done
    done
    ;;
  duplex)
    engine native window_frames=2 max_tokens_per_burst=32
    for seed in {42..44}; do
      for mode in $(order "$seed"); do
        episode "slider_track-seed$seed-$mode" "$mode" --backend cdp --task slider_track --seed "$seed" \
          --interval "${SLIDER_INTERVAL:-2.0}" --max-seconds 26
      done
    done
    engine typing window_frames=2 max_tokens_per_burst="${TYPE_TOKENS:-96}"
    for seed in {42..44}; do
      for mode in $(order "$((seed + 1))"); do
        episode "type_interrupt-seed$seed-$mode" "$mode" --backend cdp --task type_interrupt --seed "$seed" --max-seconds 40
      done
    done
    ;;
  *) echo "Unknown matrix: $group" >&2; exit 2 ;;
esac
