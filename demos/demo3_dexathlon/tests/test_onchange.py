"""Answer-on-change tests through real HTTP/SSE and a counted fake model."""
import asyncio
from copy import deepcopy
import json
import time

from aiohttp import web
import httpx
import pytest

from skydive.dexathlon.facade import FacadeConfig, create_app, format_sse_content, situation_signature
from test_facade import _sample_harness_request, _start_server, _make_jpeg_bytes


def request_body():
    body = _sample_harness_request()
    body['messages'][1]['content'][0]['text'] = json.dumps({
        'user_goal': 'Put banana in basket', 'active_scene_catalog': [{'id': 'banana'}],
        'executed_steps_history': [{'step': 1}],
        'physical_receipt': {'held_objects': [{'id': 'banana', 'held_by': 'right', 'lift_m': 0.1}],
                             'containment': [], 'watchdog_reason': 'window', 'stalled': False, 'disturbed': False},
    })
    return body


def test_signature_ignores_measurements_images_and_history_details():
    original = request_body()
    changed = deepcopy(original)
    context = json.loads(changed['messages'][1]['content'][0]['text'])
    context['physical_receipt']['held_objects'][0]['lift_m'] = 0.199
    context['physical_receipt']['displacements_m'] = {'banana': 0.5}
    context['executed_steps_history'][0]['reason'] = 'volatile text'
    changed['messages'][1]['content'][0]['text'] = json.dumps(context)
    assert situation_signature(original['messages']) == situation_signature(changed['messages'])
    for catalog in ([{'id': 'other'}], [{'slot': 'banana'}], [{'asset_id': 'banana'}]):
        ctx = deepcopy(context)
        ctx['active_scene_catalog'] = catalog
        changed['messages'][1]['content'][0]['text'] = json.dumps(ctx)
        if catalog == [{'id': 'other'}]:
            assert situation_signature(original['messages']) != situation_signature(changed['messages'])
        else:
            assert situation_signature(original['messages']) == situation_signature(changed['messages'])
    for field, value in [('held_objects', []), ('containment', ['banana inside basket']), ('stalled', True), ('watchdog_reason', 'object_held_steady'), ('disturbed', True), ('disturbed_object_id', 'banana')]:
        ctx = deepcopy(context)
        ctx['physical_receipt'][field] = value
        changed['messages'][1]['content'][0]['text'] = json.dumps(ctx)
        assert situation_signature(original['messages']) != situation_signature(changed['messages'])


@pytest.mark.asyncio
@pytest.mark.parametrize('release', ['timeout', 'physical_change', 'already_changed', 'signature_change', 'isolation', 'abort'])
async def test_onchange_http(tmp_path, release):
    calls = []
    released = False
    async def model(request):
        calls.append(await request.json())
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        await response.write(format_sse_content(json.dumps({'status': 'act', 'hand': 'right_only', 'instruction': 'Place banana.'})))
        await response.write(b'data: [DONE]\n\n')
        return response
    async def objects(request):
        return web.json_response({'objects': [{'id': 'banana', 'pos': [0, 0, 0.02 if released else 0.15], 'z_rest': 0.02, 'z_min': 0 if released else 0.1}],
                                  'hands': [{'side': 'right', 'pos': [0, 0, 0.15]}]})
    async def frame(request):
        return web.Response(body=_make_jpeg_bytes((100, 100, 100)), content_type='image/jpeg')
    upstream = web.Application()
    upstream.router.add_post('/v1/chat/completions', model)
    upstream.router.add_get('/api/bimanual/objects', objects)
    upstream.router.add_get('/api/bimanual/frame', frame)
    upstream_runner, url = await _start_server(upstream)
    app, facade = create_app(FacadeConfig(mode='onchange', vlm_base_url=url, max_hold_ms=350,
                                         frame_poll_hz=30, live_frames=1, trace_dir=str(tmp_path)))
    runner, facade_url = await _start_server(app)
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            headers = {'X-Dexathlon-Session': 'one', 'X-Dexathlon-Gateway': url}
            endpoint = facade_url + '/v1/chat/completions'
            body = request_body()
            response = await client.post(endpoint, json=body, headers=headers)
            assert response.status_code == 200 and len(calls) == 1
            if release == 'already_changed':
                released = True
            if release == 'signature_change':
                ctx = json.loads(body['messages'][1]['content'][0]['text'])
                ctx['physical_receipt']['held_objects'] = []
                body['messages'][1]['content'][0]['text'] = json.dumps(ctx)
            if release == 'isolation':
                headers = {**headers, 'X-Dexathlon-Session': 'two'}
            start = time.monotonic()
            if release == 'abort':
                async with client.stream('POST', endpoint, json=body, headers=headers) as response:
                    line = await anext(response.aiter_lines())
                    assert line.startswith(': waiting')
                await asyncio.sleep(0.12)
                assert len(calls) == 1
            else:
                pending = asyncio.create_task(client.post(endpoint, json=body, headers=headers))
                if release in ('timeout', 'physical_change'):
                    await asyncio.sleep(0.12)
                    assert not pending.done() and len(calls) == 1
                    released = release == 'physical_change'
                response = await pending
                assert response.status_code == 200 and len(calls) == 2
                elapsed = time.monotonic() - start
                if release == 'timeout':
                    assert elapsed >= 0.35
                elif release in ('signature_change', 'isolation', 'already_changed'):
                    assert elapsed < 0.3
                else:
                    assert elapsed < 0.35
                    ctx = json.loads(calls[-1]['messages'][1]['content'][0]['text'])
                    assert ctx['physical_receipt']['held_objects'] == []
            if release == 'timeout':
                # Refreshed evidence can differ in formatting (e.g. no lift_m).
                # The contract compares with the last ANSWERED request, not our rewritten payload.
                pending = asyncio.create_task(client.post(endpoint, json=body, headers=headers))
                await asyncio.sleep(0.12)
                assert not pending.done() and len(calls) == 2
                await pending
            records = [json.loads(line) for line in (tmp_path/'dexathlon-facade.jsonl').read_text().splitlines()]
            hold = [r for r in records if r['type'] == 'planner.hold'][-1]
            assert hold['release_reason'] == {'physical_change': 'change', 'already_changed': 'change', 'signature_change': 'change', 'isolation': 'change'}.get(release, release)
    finally:
        await runner.cleanup()
        await upstream_runner.cleanup()
