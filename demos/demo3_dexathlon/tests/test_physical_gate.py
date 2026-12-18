"""Physical terminal decisions through real HTTP/SSE with fake model and gateway."""
from copy import deepcopy
import json

from aiohttp import web
import httpx
import pytest

from demos.demo3_dexathlon.physical_check import check_goal
from demos.demo3_dexathlon.score_run import score_objects
from skydive.dexathlon.facade import FacadeConfig, create_app, format_sse_content
from test_facade import _start_server

ORACLE = {"eval_mode": "place_destination", "active_role": "right_only",
          "destination": {"slot": "basket", "en": "bamboo basket", "relation": "in",
                          "xy": [0, 0], "xy_radius": 0.12, "z_floor": 0.016, "z_rim": 0.15}}
DONE = {"status": "done", "hand": "none", "instruction": "", "reply": "",
        "subgoal_summary": "Placed.", "reason": "Looks inside.", "step_completed_prev": True}
BASKET = {"id": "basket", "asset_id": "basket", "name": "storage basket",
          "display_name": "storage basket", "category": "container", "role": "fixture",
          "pos": [-0.212, 0.144, 0.0966], "half_extents": [0.0922, 0.0958, 0.0756],
          "half_extents_xy": [0.0922, 0.0958], "center_offset_xy": [0.0024, -0.0021],
          "z_min": 0.0, "z_top": 0.1512, "height_z": 0.1512}


def snapshot(x=0.16):
    return {"objects": [{"id": "banana", "name": "yellow banana", "category": "object",
                         "pos": [x, 0, 0.03], "z_min": 0.01, "z_rest": 0.021}], "hands": []}


def decode(response):
    return json.loads(''.join(json.loads(line[5:].strip())["choices"][0]["delta"]["content"]
                             for line in response.text.splitlines()
                             if line.startswith('data:') and line[5:].strip() != '[DONE]'))


@pytest.mark.parametrize('kind', ['place_destination', 'strict_so3_goal'])
def test_check_goal_matches_scorer_without_mutation(kind):
    spec = ORACLE if kind == 'place_destination' else {
        "eval_mode": kind, "goal_obj_pos": [[0, 0, .03]], "goal_obj_quat": [[1, 0, 0, 0]]}
    for x in [0, .16]:
        payload = snapshot(x)
        payload['objects'][0]['quat_wxyz'] = [1, 0, 0, 0]
        before = deepcopy((payload, spec))
        ok, reasons, metrics = check_goal(payload, spec, kind)
        assert metrics == score_objects(payload, oracle_spec=spec)
        assert ok == metrics['success']
        assert bool(reasons) != ok
        assert (payload, spec) == before


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['outside', 'held', 'reuse_place', 'cap', 'ok', 'unavailable', 'malformed', 'missing_goal', 'coordinated', 'nonstream', 'fixtures_ok', 'fixtures_held', 'preset_fallback', 'ambiguous'])
async def test_physical_done_gate_http(tmp_path, case):
    model_answer = dict(DONE)
    objects_calls = []
    state = snapshot(0 if case in ('ok', 'held') else .16)
    if case == 'reuse_place':
        state['objects'][0].update(pos=[0, 0, .22], z_min=.19)
        state['hands'] = [{'side': 'left', 'pos': [0, 0, .24]}]
    if case in ('fixtures_ok', 'fixtures_held'):
        state['objects'][0].update(pos=[-0.212, 0.144, 0.05], z_min=0.0, z_rest=0.021)
        state['fixtures'] = [BASKET]
        if case == 'fixtures_held':
            state['objects'][0].update(pos=[-0.212, 0.144, 0.17], z_min=0.15, z_rest=0.021)
            state['hands'] = [{'side': 'right', 'pos': [-0.212, 0.144, 0.18]}]
    if case == 'preset_fallback':
        state['objects'][0].update(pos=[-0.212, 0.144, 0.05], z_min=0.0, z_rest=0.021)
        state['fixtures'] = [BASKET]
    if case == 'ambiguous':
        state['objects'][0].update(pos=[-0.212, 0.144, 0.17], z_min=0.15, z_rest=0.021)
        state['fixtures'] = [BASKET]
        state['hands'] = [{'side': 'right', 'pos': [-0.212, 0.144, 0.18]}]
    async def model(request):
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        text = json.dumps(model_answer)
        # Split the terminal status across chunks: no done prefix may leak.
        for chunk in [text[:5], text[5:17], text[17:]]:
            await response.write(format_sse_content(chunk))
        await response.write(b'data: [DONE]\n\n')
        return response
    async def objects(request):
        objects_calls.append(request.query.get('session'))
        if case == 'unavailable':
            raise web.HTTPServiceUnavailable()
        return web.json_response({'objects': [None]}) if case == 'malformed' else web.json_response(state)
    async def state_endpoint(request):
        if case == 'preset_fallback':
            return web.json_response({'scene': 'gen2_eval_E2_0003',
                                      'default_prompt': 'Put the yellow banana into the basket.'})
        raise web.HTTPNotFound()
    upstream = web.Application()
    upstream.router.add_post('/v1/chat/completions', model)
    upstream.router.add_get('/api/bimanual/objects', objects)
    upstream.router.add_get('/api/bimanual/state', state_endpoint)
    up_runner, url = await _start_server(upstream)
    app, facade = create_app(FacadeConfig(mode='onchange', gate_done='physical', vlm_base_url=url,
                                         live_frames=0, max_hold_ms=0, trace_dir=str(tmp_path),
                                         trace_planner_output=True))
    runner, base = await _start_server(app)
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            headers = {'X-Dexathlon-Session': 'one', 'X-Dexathlon-Gateway': url}
            spec = ORACLE if case != 'coordinated' else {
                'eval_mode': 'strict_so3_goal', 'goal_obj_pos': [[0, 0, 0], [0, 0, 0]],
                'goal_obj_quat': [[1, 0, 0, 0], [1, 0, 0, 0]]}
            goal = 'Use both hands together in coordination to manipulate and position the beverage bottle and bottle cap.'
            if case not in ('missing_goal', 'fixtures_ok', 'fixtures_held', 'preset_fallback', 'ambiguous'):
                registration = await client.post(base + '/session/one/goal', headers=headers,
                    json={'oracle_spec': spec, 'target_slots': ['banana'], 'target_colors': ['yellow'], 'goal': goal, 'world_id': 'w1'})
                assert registration.status_code == 200
            user_goal = {'preset_fallback': 'Complete the task.',
                         'ambiguous': 'Pick up the yellow banana and hold it steady.'}.get(
                case, 'Put the yellow banana in the basket')
            context = {'user_goal': user_goal, 'active_scene_catalog': [
                {'slot': 'banana', 'name': 'banana'}], 'physical_receipt': {'held_objects': []}}
            if case in ('held', 'reuse_place'):
                context['physical_receipt']['held_objects'] = [{'id': 'banana', 'held_by': 'left'}]
            body = {'messages': [{'role': 'user', 'content': json.dumps(context)}], 'stream': case != 'nonstream'}
            async def call():
                r = await client.post(base + '/v1/chat/completions', headers=headers, json=body)
                assert r.status_code == 200
                return decode(r) if body['stream'] else json.loads(r.json()['choices'][0]['message']['content'])
            if case == 'reuse_place':
                model_answer.update(status='act', hand='left_only', instruction='Place the yellow banana held in the left hand into the bamboo basket.')
                await call()
                model_answer.update(DONE)
            result = await call()
            if case in ('ok', 'fixtures_ok', 'preset_fallback'):
                assert result == DONE
            else:
                assert result['status'] == 'act'
                assert list(result) == list(DONE)
                if case == 'coordinated':
                    assert result['hand'] == 'bimanual' and result['instruction'] == goal
                elif case in ('held', 'reuse_place'):
                    assert result['hand'] == 'left_only'
                    assert result['instruction'] == 'Place the yellow banana held in the left hand into the bamboo basket.'
                elif case in ('fixtures_held', 'ambiguous'):
                    assert result['hand'] == 'right_only'
                elif case in ('unavailable', 'malformed'):
                    assert result['hand'] == 'right_only'
                    assert 'telemetry unavailable' in result['reason']
                elif case == 'missing_goal':
                    # Telemetry is reachable but shows no container: still not a verified goal.
                    assert result['hand'] == 'right_only'
                    assert result['status'] == 'act'
                else:
                    assert result['instruction'] == 'Pick up the yellow banana from the table with the right hand and hold it steady.'
            if case == 'fixtures_held':
                assert result['instruction'] == 'Place the banana held in the right hand into the storage basket.'
                assert 'storage basket' in result['reason']
            if case == 'ambiguous':
                assert result['instruction'] == 'Place the banana held in the right hand into the destination.'
            if case == 'cap':
                for _ in range(5):
                    assert (await call())['status'] == 'act'
                assert (await call()) == DONE
                assert facade.sessions['one'].done_overrides == 6
            records = [json.loads(line) for line in (tmp_path/'dexathlon-facade.jsonl').read_text().splitlines()]
            types = [r['type'] for r in records]
            assert ('gate_telemetry_unavailable' in types) == (case in ('unavailable', 'malformed'))
            if case == 'cap':
                assert types.count('done_overridden') == 6 and 'done_override_cap' in types
            if case == 'ok':
                assert 'done_passed' in types
            if case == 'fixtures_held':
                derived = [r for r in records if r['type'] == 'planner.goal_derived']
                assert derived and derived[-1]['source'] == 'instruction'
                assert derived[-1]['destination'] == 'storage basket'
            if case == 'preset_fallback':
                derived = [r for r in records if r['type'] == 'planner.goal_derived']
                assert derived and derived[-1]['source'] == 'preset'
                assert derived[-1]['destination'] == 'storage basket'
            if case == 'ambiguous':
                assert 'planner.goal_derived' not in types and 'planner.goal_derive_failed' in types
            if case != 'missing_goal':
                assert all(s == 'one' for s in objects_calls)
    finally:
        await runner.cleanup()
        await up_runner.cleanup()


def test_world_reset_clears_gate_state():
    from skydive.dexathlon.facade import SessionState
    sess = SessionState('one', mode='onchange', gateway_url=None, world_id='old', max_frames=1)
    sess.goal_spec = {'goal': 'old'}
    sess.done_overrides = 6
    sess.last_place_instruction = 'Place old object.'
    sess.clear_for_world_change('new')
    assert sess.goal_spec is None and sess.done_overrides == 0 and sess.last_place_instruction is None
