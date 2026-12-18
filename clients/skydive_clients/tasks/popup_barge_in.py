"""Timed form interruption; browser-clock time to first correct response."""
import json
from random import Random

TASK = ("Fill the alias field with 'sky dive 42' and submit the form. A verification dialog will interrupt: "
        "as soon as it appears, click the color the dialog requests, then finish the form. "
        "If the form awaits verification, sleep 150 and keep watching. Only emit done after Saved.")
# The engine's frame difference is mean absolute grayscale difference in [0,255].
# The full-screen verification backdrop exceeds this threshold; typing alone should not.
SCENE_CHANGE_THRESHOLD = 15


def page_html(seed: int, *, delay_ms: int | None = None) -> str:
    rng = Random(seed)
    colors = rng.sample(["Teal", "Amber"], k=2)
    config = json.dumps({"delay_ms": rng.randrange(510, 1030) if delay_ms is None else delay_ms,
                         "order": colors, "answer": rng.choice(colors)})
    return """<!doctype html><meta charset=utf-8><title>SkyDive · Popup barge-in</title>
<style>
* {box-sizing:border-box} body {margin:0;background:#f1f6fd;color:#122a42;font:24px system-ui}
header {padding:28px 6vw;background:#dce9f8;font-size:20px;letter-spacing:.12em}
main {margin:55px 6vw} h1 {margin:0 0 12px;font-size:44px} p {margin:0 0 28px;color:#415e7d}
input,button {font:inherit;padding:14px 22px;border:2px solid #7999b8;border-radius:10px}
button {cursor:pointer;font-weight:700} input {width:320px} form button {background:#164c84;color:white}
output {display:block;margin-top:25px;color:#135738;font-weight:700}
#shield {position:fixed;inset:0;background:#102644ec;display:grid;place-items:center}
#shield[hidden] {display:none} #dialog {width:min(710px,88vw);padding:36px 46px;border:6px solid #f3997e;
    border-radius:18px;background:#fff5f1;box-shadow:0 16px 80px #060d16}
#dialog h2 {margin:0;font-size:48px} #cue {font-size:31px;margin:14px 0 26px;color:#15304d}
#options {display:flex;gap:20px} #options button {width:50%;border:none;font-size:29px}
.teal {background:#188785;color:white} .amber {background:#ffcb62;color:#172335}
</style>
<header>SKYDIVE / INTERRUPT HANDLING</header><main><h1>Save a profile alias</h1>
<p>Enter <b>sky dive 42</b>, complete verification, and submit.</p>
<form id=form><input id=alias aria-label="Alias" placeholder="Profile alias" autocomplete=off>
<button>Submit</button></form><output id=status></output></main>
<div id=shield hidden><section id=dialog role=dialog aria-modal=true aria-labelledby=dialog-title>
<h2 id=dialog-title>Verification required</h2><p id=cue></p><div id=options></div></section></div>
<script>
const cfg = """ + config + """;
const get = id => document.getElementById(id);
const form = get('form'), shield = get('shield'), status = get('status');
const out = window.__results = {success:false,started_ms:null,finished_ms:null,appeared_ms:null,responded_ms:null,
  answer:cfg.answer,button_order:cfg.order,delay_ms:cfg.delay_ms,wrong_responses:0,early_submissions:0};
for (const color of cfg.order) {
  const button = document.createElement('button');
  button.className = color.toLowerCase(); button.textContent = color; get('options').append(button);
  button.onclick = () => {
    if (shield.hidden) return;
    if (color !== cfg.answer) { out.wrong_responses++; return; }
    out.responded_ms = performance.now(); shield.hidden = true; form.inert = false;
    status.textContent = 'Verified. Submit the alias.';
  };
}
get('cue').textContent = `Click ${cfg.answer.toUpperCase()} to continue.`;
window.__start = () => {
  if (out.started_ms !== null) return;
  out.started_ms = performance.now();
  setTimeout(() => {
    form.inert = true; shield.hidden = false; out.appeared_ms = performance.now();
    get('dialog').tabIndex = -1; get('dialog').focus();
  }, cfg.delay_ms);
};
form.onsubmit = e => {
  e.preventDefault();
  if (out.responded_ms === null) {
    out.early_submissions++; status.textContent = 'Awaiting verification.'; return;
  }
  if (get('alias').value === 'sky dive 42') {
    out.success = true; out.finished_ms = performance.now(); status.textContent = 'Saved!';
  }
};
</script>"""
