"""Seeded reaction target and browser-clock latency scoring."""
from __future__ import annotations

import json
from collections.abc import Sequence

from ..client import Event
from ..recorder import percentiles

TASK = ("Click the green TARGET button each time it appears. It disappears after a correct click. "
        "Do not use confirm. "
        "When no target is visible, output sleep 250 and keep watching for the next target. "
        "There are multiple targets: never output done until the page explicitly says Complete.")


def page_html(interval: float = 2.5, targets: int = 5, seed: int = 42, *, autostart: bool = False) -> str:
    if not 1.5 <= interval <= 4 or targets < 1:
        raise ValueError("expected reaction interval in [1.5, 4] and at least one target")
    settings = json.dumps({"interval": interval * 1000, "targets": targets, "seed": seed,
                           "autostart": autostart})
    return """<!doctype html><meta charset=utf-8><title>Reaction target</title>
<style>
  body {margin: 0; background: #172338; color: white; font: 22px system-ui; overflow: hidden}
  header {padding: 14px 24px; background: #293b55}
  #target {position: fixed; width: 124px; height: 70px; background: #42ea8c; color: #0d2520;
    border: 3px solid white; border-radius: 10px; font: bold 20px system-ui; cursor: pointer}
</style>
<header id=status>Waiting for target...</header><button hidden id=target>TARGET</button>
<script>
const cfg = """ + settings + """;
const button = document.getElementById('target'), status = document.getElementById('status');
const out = window.__results = {targets: [], clicks: [], started_ms: null, finished: false};
let rng = cfg.seed >>> 0, current = null, hit = false, timer;
function random() {
  rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
  return rng / 4294967296;
}
function advance() {
  if (out.targets.length === cfg.targets) {
    out.finished = true; out.finished_ms = performance.now(); current = null;
    button.hidden = true; status.textContent = 'Complete'; clearInterval(timer); return;
  }
  const x = 12 + Math.floor(random() * Math.max(0, innerWidth - 148));
  const y = 64 + Math.floor(random() * Math.max(0, innerHeight - 146));
  button.style.left = x + 'px'; button.style.top = y + 'px'; button.hidden = false;
  current = {id: out.targets.length + 1, appeared_ms: performance.now(), x, y};
  hit = false;
  out.targets.push(current);
  status.textContent = `Click TARGET • ${current.id} / ${cfg.targets}`;
}
window.__start = () => {
  if (out.started_ms !== null) return;
  out.started_ms = performance.now();
  advance();
  timer = setInterval(advance, cfg.interval);
};
document.addEventListener('click', e => {
  if (!current) return;
  const correct = e.target === button && !hit;
  const t = performance.now();
  out.clicks.push({target_id: current.id, clicked_ms: t, correct, x: e.clientX, y: e.clientY});
  if (correct) {
    hit = true; button.hidden = true;
    status.textContent = `Hit! Watch for the next target • ${current.id} / ${cfg.targets}`;
  }
});
if (cfg.autostart) window.__start();
</script>"""


def score(page: Event, starts: Sequence[Event], finishes: Sequence[Event],
          offset_ms: float | None = None, uncertainty_ms: float = 0) -> Event:
    shown = {target["id"]: target for target in page["targets"]}
    finish_by_seq = {e["seq"]: e["t_ms"] for e in finishes}
    # Clicks can come from the release half of a split down/up action as well.
    candidates = [e for e in starts if e["name"] in {"click", "up", "drag", "key"}]
    hits, latencies = [], []
    for click in page["clicks"]:
        if not click["correct"]:
            continue
        appear = shown[click["target_id"]]["appeared_ms"]
        latency = click["clicked_ms"] - appear
        latencies.append(latency)
        hit = {**click, "appeared_ms": appear, "change_to_click_ms": round(latency, 2), "action_seq": None}
        if offset_ms is not None:
            stamp = click["clicked_ms"] + offset_ms
            matched = [e for e in candidates if e["seq"] in finish_by_seq and
                       e["t_exec_ms"] - uncertainty_ms <= stamp <= finish_by_seq[e["seq"]] + uncertainty_ms]
            hit.update(clicked_client_ms=round(stamp, 2), appeared_client_ms=round(appear + offset_ms, 2))
            if matched:
                hit.update(action_seq=matched[-1]["seq"], frame_id=matched[-1]["frame_id"])
        hits.append(hit)
    misses = len(page["clicks"]) - len(hits)
    return {"success": bool(shown) and len(hits) == len(shown), "success_rate": len(hits) / max(1, len(shown)),
            "targets_shown": len(shown), "correct_clicks": len(hits), "incorrect_clicks": misses,
            "change_to_click_ms": percentiles(latencies), "hits": hits}
