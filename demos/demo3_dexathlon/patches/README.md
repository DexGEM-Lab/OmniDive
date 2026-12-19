# Dexathlon Harness Patch (Demo 3)

## What `harness_planner_headers.patch` changes

Adds three per-request HTTP headers on every planner call from `dexgem_harness/bimanual.py`:

- `X-Dexathlon-Session`: the session ID (`self._session_id`, e.g. `live-smoke`)
- `X-Dexathlon-Gateway`: the gateway base URL from `DEXATHLON_GATEWAY_URL` (default `http://127.0.0.1:8890`)
- `X-Dexathlon-World`: the active Stage `world_id` (when a world is loaded)

`BimanualService._call_planner` passes `extra_headers` via `candidate_kwargs` (inspected against `self.planner.next` signature, so custom/mock planners that do not accept `extra_headers` stay unaffected). `AstraVisualPlanner.next` forwards `extra_headers` to `_open_http_stream`, which merges them onto a per-call copy of `self.headers` without mutating shared instance state.

## Apply

```bash
git -C /path/to/Dexathlon_harness apply /path/to/skydive/demos/demo3_dexathlon/patches/harness_planner_headers.patch
```

## Revert

```bash
git -C /path/to/Dexathlon_harness apply -R /path/to/skydive/demos/demo3_dexathlon/patches/harness_planner_headers.patch
```

## Benchmark telemetry

After the Round 1 headers patch, apply `harness_benchmark_telemetry.patch` to the
same harness checkout and restart the harness. The patch publishes one uniquely
indexed timing/decision sample per successful planner call and timestamps physical
object samples using the latest Stage simulation clock. It does not change prompts,
decisions, or control. Revert it before reverting the headers patch.

From the Skydive source root, launch `PYTHONPATH=. python demos/demo3_dexathlon/run_benchmark.py --qwen-url <dedicated-vllm-base-url> --catalog <passed-scenes.json>
--out <artifact-directory>` in the facade environment, with the gateway running and
port 9000 free. The runner restarts the facade per cell and runs the scenes
sequentially to keep untagged `/act` trace records attributable to one episode.
