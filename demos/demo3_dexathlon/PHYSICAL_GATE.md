# Physical terminal gate

Enable `--mode onchange --gate-done physical` (default gate: `none`). The benchmark accepts `--gate-done physical` and registers each scene's existing catalog oracle before submitting the task. No new scoring tolerance is introduced: `skydive/dexathlon/physical_check.py` owns the pure geometry used by both the independent scorer and gate; `demos/demo3_dexathlon/physical_check.py` exposes the requested demo API without making the installed facade depend on an unpackaged demos directory.

Manual registration, before the first planner request:

```http
POST /session/SESSION_ID/goal
X-Dexathlon-Gateway: http://127.0.0.1:8890
Content-Type: application/json

{"world_id":"WORLD_ID","goal":"ORIGINAL_GOAL","target_slots":["banana"],"target_colors":["yellow"],"oracle_spec":{"eval_mode":"place_destination","destination":{"xy":[-0.212,0.144],"xy_radius":0.12065,"z_floor":0.016,"z_rim":0.15122,"en":"bamboo basket"}}}
```

Use the actual catalog row's full `oracle_spec_json` and `target_slots`, not this illustrative registration. World changes clear registration, override count, and remembered Place instruction. Each task/episode needs fresh registration (registration also resets the six-override budget).

The facade buffers a model's status prefix; nonterminal answers resume ordinary early streaming. A terminal `done` is withheld until the complete JSON is available and a fresh session-specific `/objects` query (700 ms timeout) has passed the same containment/strict pose check as `score_run.py`. Nonempty receipt held objects veto success even when the geometry passes; fresh snapshot held facts also veto success.

On a failed check, an ordered replacement JSON returns `act`: reuse the last Place instruction while held, otherwise compose the catalog's Pick & Hold family. Native two-object strict-pose goals return the original coordinated instruction with `bimanual`. Recovery does not change the VLA, task budgets, or scorer. The default system addendum also adds a 32-word preference for native coordinated instructions; measured runs therefore test the combined gate-plus-hint intervention.

Trace events: `done_overridden` includes model answer, emitted recovery, metrics, reasons, and count; `done_passed` records a passing check; `done_override_cap` passes the model answer after six overrides; `gate_telemetry_unavailable` records a failed/unreachable telemetry fetch; `planner.goal_derived` records an auto-derived goal (its `source` is `instruction`, `preset`, or `preset_slots`). The gate **fails closed**: if `/objects` cannot be fetched or is malformed, if there is no gate gateway URL, or if the merged snapshot cannot confirm the goal, the terminal `done` is withheld and a continuation is issued (bounded by the six-override cap).

When no oracle was registered (the live public edge never calls `POST /session/{id}/goal`) the facade **derives the containment goal** before checking: it parses the request instruction — verb-agnostic `put/place/move/drop X in/into/onto/inside Y` — against the live fixture containers, and falls back to the scene preset's default goal/slots from `/api/bimanual/state` and `/api/bimanual/presets`; the derived `place_destination` spec is cached on the session (cleared on a world change) and logged with the gate decision. It also merges the gateway's `fixtures` containers into the object list so the containment rule can verify from telemetry alone. The override names the remaining condition (`<object> still held; re-place into the <destination>` / `<object> not inside the <destination>`), so a live placement goal is verified the same way as a registered oracle and the planner can recover instead of ending `blocked`. `planner.call.output_text` is the emitted answer, not the rejected model answer.

```sh
PYTHONPATH=. python demos/demo3_dexathlon/run_benchmark.py \
  --qwen-url http://DEDICATED_VLLM:8000 --catalog PATH_TO_CATALOG \
  --cells onchange --gate-done physical --episodes 10 \
  --session-prefix d3e --out PATH_TO_EVIDENCE
```

Keep the existing scene-block facade restarts and 61-second limiter cooldown. Run CPU checks with `python -m pytest -q demos/demo3_dexathlon/tests`.
