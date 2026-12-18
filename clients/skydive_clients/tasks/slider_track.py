"""Track seeded setpoints with a real pointer drag; score time, not clicks."""
import json
from random import Random

TASK = ("Keep the blue slider thumb on the amber TARGET marker. Phase 1: move the pointer onto the blue thumb "
        "and press down left. Phase 2: keep the left button held and, on every new frame, emit one move X,Y to the "
        "amber marker's position on the rail; the thumb follows the pointer while the button is held. Phase 3: only "
        "after the page says Complete, release with up left and emit done. Never use drag or click. The marker "
        "moves to a new position every {interval} seconds. The trial has 10 rounds (about {total} seconds): while the "
        "status line shows a round counter such as 3 / 10, keep holding and keep moving; being IN RANGE is not "
        "completion, and emitting done early ends the trial.")


def task(interval_s: float = 2.0) -> str:
    return TASK.format(interval=f"{interval_s:g}", total=f"{10 * interval_s:g}")


def page_html(seed: int, *, steps: int = 10, interval_ms: int = 2000) -> str:
    if steps < 1 or interval_ms < 1:
        raise ValueError("expected positive slider steps and interval")
    rng = Random(seed)
    values = [50]
    for _ in range(steps):
        values.append(rng.choice([v for v in (10, 30, 50, 70, 90) if v != values[-1]]))
    config = json.dumps({"targets": values[1:], "interval_ms": interval_ms, "tolerance": 7})
    return """<!doctype html><meta charset=utf-8><title>SkyDive · Slider track</title>
<style>
* {box-sizing:border-box} body {margin:0;background:#0e1929;color:#e7f1ff;font:24px system-ui;user-select:none}
header {padding:28px 6vw;border-bottom:1px solid #34506a;font-size:20px;letter-spacing:.12em;color:#95b1cb}
main {width:84vw;margin:52px auto 0} h1 {font-size:43px;margin:0 0 8px} p {margin:0;color:#a9c0d8}
#stats {display:flex;gap:34px;margin:28px 0 106px;font-weight:bold} #value {color:#60bcff} #targetValue {color:#ffcb62}
#rail {height:12px;margin:0 30px;position:relative;background:#395874;border-radius:6px;touch-action:none}
#thumb {width:66px;height:66px;border:5px solid #bce9ff;border-radius:50%;background:#1589ef;
        position:absolute;top:50%;transform:translate(-50%,-50%);cursor:grab;touch-action:none;box-shadow:0 0 0 5px #102c49}
#marker {position:absolute;top:-72px;transform:translateX(-50%);width:0;height:0;border:22px solid transparent;
         border-top:32px solid #ffcb62;pointer-events:none}
#marker:before {content:'TARGET';position:absolute;transform:translate(-50%,-100%);top:-36px;font-weight:800;color:#ffcb62}
#status {margin:64px 30px 0;font-weight:700;color:#89e7bb}
</style>
<header>SKYDIVE / CONTROL LOOP</header><main>
<h1>Track the moving target</h1><p>Drag the blue thumb to the amber marker. The target keeps moving.</p>
<div id=stats><span id=value></span><span id=targetValue></span></div>
<div id=rail><div id=marker hidden></div><div id=thumb></div></div><div id=status>Waiting to start</div>
</main><script>
const cfg = """ + config + """;
const get = id => document.getElementById(id);
const rail = get('rail'), thumb = get('thumb'), marker = get('marker'), status = get('status');
const out = window.__results = {started_ms:null, finished:false, finished_ms:null, planned_ms:cfg.targets.length*cfg.interval_ms,
    in_tolerance_ms:0, tracking_fraction:0, tolerance:cfg.tolerance, targets:[], drags:0};
let value = 50, target = null, last = null, pointer = null, index = 0;
function aligned() { return target !== null && Math.abs(value - target) <= cfg.tolerance; }
function sample(now) {
  if (last !== null && !out.finished && aligned()) out.in_tolerance_ms += now - last;
  last = now;
  // The end handler finalizes the denominator at the actual browser trial length.
  out.tracking_fraction = out.in_tolerance_ms / out.planned_ms;
}
function draw() {
  thumb.style.left = value + '%'; get('value').textContent = `THUMB ${value}`;
  if (target === null) return;
  marker.hidden = false; marker.style.left = target + '%'; get('targetValue').textContent = `TARGET ${target}`;
  status.textContent = `${aligned() ? 'IN RANGE' : 'ADJUST'}   •   ${index} / ${cfg.targets.length}`;
}
function advance() {
  const now = performance.now(); sample(now);
  if (index === cfg.targets.length) {
    out.finished = true; out.finished_ms = now;
    out.tracking_fraction = out.in_tolerance_ms / (now - out.started_ms);
    status.textContent = `Complete • ${Math.round(100*out.tracking_fraction)}% of time in range`; return;
  }
  target = cfg.targets[index++]; out.targets.push({value:target, appeared_ms:now}); draw();
  setTimeout(advance, Math.max(0, out.started_ms + index*cfg.interval_ms - performance.now()));
}
window.__start = () => { if (out.started_ms === null) { out.started_ms = performance.now(); advance(); } };
thumb.addEventListener('pointerdown', e => {
  if (out.started_ms === null || out.finished || e.button !== 0 || pointer !== null) return;
  pointer = e.pointerId; thumb.setPointerCapture(pointer);
});
thumb.addEventListener('pointermove', e => {
  if (out.finished || pointer !== e.pointerId || !(e.buttons & 1)) return;
  const rect = rail.getBoundingClientRect();
  const next = Math.min(100, Math.max(0, Math.round(100*(e.clientX - rect.left)/rect.width)));
  if (next !== value) { sample(performance.now()); value = next; draw(); }
});
thumb.addEventListener('pointerup', e => { if (e.pointerId === pointer) { out.drags++; pointer = null; } });
thumb.addEventListener('lostpointercapture', () => { pointer = null; });
// At an early agent exit, score only earned time against the full planned trial.
window.__snapshot = () => { if (!out.finished) sample(Math.min(performance.now(), out.started_ms + out.planned_ms)); return out; };
draw();
</script>"""
