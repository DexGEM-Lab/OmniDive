"""Typing interrupted mid-action by a dialog; the page records the typed-length series."""
import json
from random import Random

TASK = ("Type the paragraph from the TEXT TO TYPE box into the notes box (it is already focused), then press "
        "Submit. A verification dialog will interrupt while you are typing: as soon as it appears, click the "
        "color it names, then type exactly the text shown in the REMAINING box (including a leading space if "
        "the label says so) and press Submit. "
        "The notes box keeps focus: do not click the page before typing the remaining text. "
        "Only emit done after the page says Saved.")
# The engine's frame difference is mean absolute grayscale difference in [0,255].
# The full-screen dialog backdrop exceeds this threshold; typing alone should not.
SCENE_CHANGE_THRESHOLD = 15
PARAGRAPHS = [
    "SkyDive streams screen frames to the model while it acts. Each new observation can interrupt the "
    "current action, so the agent reacts to a dialog that appears mid task instead of finishing a stale plan.",
    "The agent keeps typing a long note while the screen is watched. When a dialog appears, the running "
    "action is cancelled at the next slice, the dialog is answered, and the rest of the text is typed "
    "before submit.",
    "Full duplex control means the model sees each new frame before the previous action ends. A popup "
    "that appears during a long keystroke action stops it in flight, gets its answer, and the work "
    "resumes from the remaining text.",
]


def page_html(seed: int, *, delay_ms: int | None = None) -> str:
    rng = Random(seed)
    colors = rng.sample(["Teal", "Amber"], k=2)
    config = json.dumps({"delay_ms": rng.randrange(600, 901) if delay_ms is None else delay_ms,
                         "order": colors, "answer": rng.choice(colors),
                         "paragraph": PARAGRAPHS[seed % len(PARAGRAPHS)]})
    return """<!doctype html><meta charset=utf-8><title>SkyDive · Type interrupt</title>
<style>
* {box-sizing:border-box} body {margin:0;background:#f1f6fd;color:#122a42;font:22px system-ui}
header {padding:22px 6vw;background:#dce9f8;font-size:19px;letter-spacing:.12em}
main {margin:34px 6vw} h1 {margin:0 0 12px;font-size:38px} p {margin:0 0 10px;color:#415e7d;font-weight:700}
#source,#remaining {background:#fff;border:2px solid #7999b8;border-radius:10px;padding:14px 18px;margin:0 0 20px;line-height:1.4}
#remaining {border-color:#1589ef;color:#0b3d6e;white-space:pre-wrap} #remaining.done {border-color:#1a9a62;color:#135738}
textarea {font:inherit;width:100%;height:120px;padding:12px 16px;border:2px solid #7999b8;border-radius:10px;resize:none}
form button {font:inherit;font-weight:700;padding:12px 26px;border:0;border-radius:10px;background:#164c84;color:white;cursor:pointer;margin-top:14px}
output {display:block;margin-top:18px;color:#135738;font-weight:700}
#shield {position:fixed;inset:0;background:#102644ec;display:grid;place-items:center}
#shield[hidden] {display:none} #dialog {width:min(710px,88vw);padding:36px 46px;border:6px solid #f3997e;
    border-radius:18px;background:#fff5f1;box-shadow:0 16px 80px #060d16}
#dialog h2 {margin:0;font-size:48px} #cue {font-size:31px;margin:14px 0 26px;color:#15304d}
#options {display:flex;gap:20px} #options button {width:50%;border:none;font-size:29px;padding:18px}
.teal {background:#188785;color:white} .amber {background:#ffcb62;color:#172335}
</style>
<header>SKYDIVE / INTERRUPT HANDLING</header><main><h1>Type the note</h1>
<p>TEXT TO TYPE</p><div id=source></div>
<form id=form><textarea id=notes aria-label="Notes" autofocus autocomplete=off spellcheck=false></textarea>
<p id=remainingLabel>REMAINING</p><div id=remaining></div><button>Submit</button></form><output id=status></output></main>
<div id=shield hidden><section id=dialog role=dialog aria-modal=true aria-labelledby=dialog-title>
<h2 id=dialog-title>Verification required</h2><p id=cue></p><div id=options></div></section></div>
<script>
const cfg = """ + config + """;
const get = id => document.getElementById(id);
const form = get('form'), notes = get('notes'), shield = get('shield'), status = get('status');
const out = window.__results = {success:false,started_ms:null,finished_ms:null,typing_started_ms:null,
  appeared_ms:null,responded_ms:null,stop_ms:null,resume_ms:null,stop_latency_ms:null,in_flight:false,
  paused:false,typed_before_modal:0,completed:false,submitted_after_response:false,final_text:null,
  answer:cfg.answer,button_order:cfg.order,delay_ms:cfg.delay_ms,paragraph:cfg.paragraph,
  typed:[],wrong_responses:0,early_submissions:0,incomplete_submissions:0};
get('source').textContent = cfg.paragraph;
// Clicks on static text must not steal focus from the notes box mid-task.
document.addEventListener('mousedown', e => {
  if (!e.target.closest('button, textarea')) e.preventDefault();
}, true);
window.__start = () => { if (out.started_ms === null) out.started_ms = performance.now(); };
const remaining = () => {
  let i = 0; while (i < cfg.paragraph.length && notes.value[i] === cfg.paragraph[i]) i++;
  return cfg.paragraph.slice(i);
};
function updateRemaining() {
  const left = remaining(); const box = get('remaining');
  // pre-wrap keeps a leading space visible; the label names it so it is not dropped.
  box.textContent = left || 'Nothing left. Press Submit.'; box.classList.toggle('done', !left);
  get('remainingLabel').textContent = left.startsWith(' ') ? 'REMAINING · STARTS WITH A SPACE' : 'REMAINING';
  box.hidden = !notes.value;
}
for (const color of cfg.order) {
  const button = document.createElement('button');
  button.className = color.toLowerCase(); button.textContent = color; get('options').append(button);
  button.onclick = () => {
    if (shield.hidden) return;
    if (color !== cfg.answer) { out.wrong_responses++; return; }
    out.responded_ms = performance.now(); shield.hidden = true;
    status.textContent = 'Verified. Finish the note and submit.';
  };
}
get('cue').textContent = `Click ${cfg.answer.toUpperCase()} to continue.`;
notes.addEventListener('input', () => {
  const now = performance.now();
  out.typed.push([Math.round(now), notes.value.length]);
  if (out.typing_started_ms === null) {
    out.typing_started_ms = now;
    setTimeout(() => { shield.hidden = false; out.appeared_ms = performance.now(); }, cfg.delay_ms);
  }
  updateRemaining();
});
form.onsubmit = e => {
  e.preventDefault();
  const value = notes.value;
  if (out.responded_ms === null) { out.early_submissions++; status.textContent = 'Dismiss the dialog first.'; return; }
  out.submitted_after_response = true; out.final_text = value;
  out.completed = value === cfg.paragraph;
  if (!out.completed) { out.incomplete_submissions++; status.textContent = 'Note incomplete.'; return; }
  out.success = true; out.finished_ms = performance.now(); status.textContent = 'Saved!';
};
// Score the interruption from the typed-length series, on the browser clock.
window.__snapshot = () => {
  const appeared = out.appeared_ms, responded = out.responded_ms;
  if (appeared !== null && out.typed.length) {
    const before = out.typed.filter(e => e[0] <= appeared), after = out.typed.filter(e => e[0] > appeared);
    out.typed_before_modal = before.length ? before[before.length-1][1] : 0;
    out.in_flight = before.length > 0 && appeared - before[before.length-1][0] <= 300;
    const firstRun = responded === null ? out.typed : out.typed.filter(e => e[0] <= responded);
    if (firstRun.length) {
      out.stop_ms = firstRun[firstRun.length-1][0];
      out.stop_latency_ms = out.stop_ms - appeared;
    }
    const later = out.typed.filter(e => out.stop_ms !== null && e[0] > out.stop_ms);
    out.resume_ms = later.length ? later[0][0] : null;
    out.paused = out.in_flight && out.stop_latency_ms >= 0 && out.stop_latency_ms <= 300;
  }
  if (!out.submitted_after_response) { out.completed = notes.value === cfg.paragraph; out.final_text = notes.value; }
  out.success = out.success && out.paused;
  return out;
};
</script>"""
