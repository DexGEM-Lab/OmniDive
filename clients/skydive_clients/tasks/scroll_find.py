"""Find a seeded link below the fold using visual scrolling."""
import json
from random import Random

TASK = ("Find and click the 'Open the SkyDive dossier' link. It is below the fold. "
        "Scroll down in steps of about 510 pixels and inspect each new view. "
        "Ignore the other links. Only emit done once the page says Dossier opened.")


def page_html(seed: int) -> str:
    target = Random(seed).randrange(8, 17)
    return """<!doctype html><meta charset=utf-8><title>SkyDive · Find in archive</title>
<style>
* {box-sizing:border-box} body {margin:0;background:#edf3fa;color:#152b43;font:23px system-ui}
header {position:sticky;top:0;z-index:1;background:#142c49;color:#e5f1ff;padding:21px 8vw;display:flex;justify-content:space-between}
header span {color:#a5c8ed} main {margin:32px auto;width:84vw} h1 {margin:0 0 12px;font-size:42px}
article {margin:16px 0;padding:20px 32px;height:178px;border:2px solid #b7cbe0;border-radius:14px;background:#fff}
article h2 {font-size:27px;margin:0 0 8px} article p {margin:0 0 12px;color:#496780} a {color:#145da2}
article.target {border-color:#30966f;background:#ecfbf3} article.target a {color:#0a6142;font-weight:800}
#result {position:fixed;right:8vw;top:90px;background:#0a6142;color:white;padding:18px 28px;border-radius:12px}
</style><header><b>SKYDIVE / ARCHIVE</b><span>Find the SkyDive dossier</span></header>
<main><h1>Document register</h1><p>Scroll through the archive to locate the dossier.</p><section id=items></section></main>
<output id=result hidden>Dossier opened</output>
<script>
const target = """ + json.dumps(target) + """;
const out = window.__results = {success:false,started_ms:null,finished_ms:null,target_index:target,
  incorrect_clicks:0,scroll_events:0,max_scroll_y:0};
window.__start = () => { if (out.started_ms === null) out.started_ms = performance.now(); };
for (let i = 1; i <= 20; i++) {
  const card = document.createElement('article');
  const wanted = i === target;
  card.className = wanted ? 'target' : '';
  card.innerHTML = `<h2>Record ${String(i).padStart(2,'0')} / 20</h2><p>Archive index • Reference materials</p>`;
  const link = document.createElement('a');
  link.href = '#record-' + i; link.textContent = wanted ? 'Open the SkyDive dossier' : 'Open archive summary';
  link.onclick = e => {
    e.preventDefault(); if (out.started_ms === null || out.success) return;
    if (!wanted) { out.incorrect_clicks++; return; }
    out.success = true; out.finished_ms = performance.now(); document.getElementById('result').hidden = false;
  };
  card.appendChild(link); document.getElementById('items').appendChild(card);
}
window.addEventListener('scroll', () => { out.scroll_events++; out.max_scroll_y = Math.max(out.max_scroll_y, scrollY); });
</script>"""
