"""Five local MiniWoB++-style tasks (not the BrowserGym benchmark)."""
from __future__ import annotations

# (instruction, markup, success condition). +1 for success; otherwise 0.
TASKS = {
    "click-button": ("Click the Submit button, not Cancel.",
                     '<button>Cancel</button> <button id="correct">Submit</button>',
                     "correct.onclick = win;"),
    "click-link": ("Follow the Documentation link.",
                   '<a href="#other">Pricing</a> <a id="correct" href="#docs">Documentation</a>',
                   "correct.onclick = (e) => { e.preventDefault(); win(); };"),
    "enter-text": ("Type 'sky dive 42' in the input box, then press Enter or click Submit. "
                   "Only emit done after the page visibly says Success! Typing alone is not enough.",
                   '<form id="form"><input id="word" aria-label="Your text"> <button>Submit</button></form>',
                   "form.onsubmit = (e) => { e.preventDefault(); if (word.value === 'sky dive 42') win(); };"),
    "click-tab": ("Switch to the Settings tab.",
                  '<nav role="tablist"><button role="tab">Overview</button> '
                  '<button role="tab" id="correct">Settings</button></nav>',
                  "correct.onclick = () => { correct.setAttribute('aria-selected', 'true'); win(); };"),
    "drag-box": ("Drag the blue box into the dashed Drop Here area.",
                 '<div id="box">Drag me</div> <div id="goal">Drop Here</div>',
                 """let dragging = false, offsetX, offsetY;
box.onpointerdown = e => {
  if (e.button !== 0) return;
  dragging = true;
  const r = box.getBoundingClientRect();
  offsetX = e.clientX - r.left; offsetY = e.clientY - r.top;
};
document.onpointermove = e => {
  if (dragging && (e.buttons & 1)) {
    box.style.left = (e.clientX - offsetX) + 'px'; box.style.top = (e.clientY - offsetY) + 'px';
  }
};
document.onpointerup = e => {
  if (!dragging || e.button !== 0) return;
  dragging = false;
  const r = goal.getBoundingClientRect();
  if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) win();
};
document.onpointercancel = () => { dragging = false; };"""),
}


def page_html(name: str) -> str:
    task, markup, script = TASKS[name]
    return f"""<!doctype html><meta charset=utf-8><title>{name}</title>
<style>
 :root {{font: 21px system-ui; color: #142735; background: #eef3fb}}
 body {{padding: 20px}} button, input, a {{font: inherit; padding: 10px; margin: 6px}}
 #reward {{margin-top: 24px; width: max-content; color: #205937}}
 #box {{position: absolute; left: 54px; top: 150px; cursor: grab; z-index: 1; touch-action: none;
        user-select: none; background: #3063c7; color: white; padding: 12px; border-radius: 6px}}
 #goal {{position: absolute; left: min(56vw, 460px); top: 164px; user-select: none;
         padding: 44px; border: 3px dashed #69717a; border-radius: 8px}}
</style>
<h2>{task}</h2><main>{markup}</main><output id="reward" data-success="false"></output>
<script>
const results = window.__results = {{success: false, reward: 0, started_ms: null, finished_ms: null}};
window.__start = () => {{ results.started_ms = performance.now(); }};
const reward = document.getElementById('reward');
function win() {{
  if (results.success) return;
  results.success = true; results.reward = 1; results.finished_ms = performance.now();
  reward.dataset.success = 'true'; reward.value = 'Success!';
}}
{script}
</script>"""
