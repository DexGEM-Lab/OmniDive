import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from skydive.backends.persistent_chat import PersistentOpenAIChatBackend
from skydive.context import PromptContext
from skydive.transport_http import HTTPSessions, create_http_app

from .test_transport_http import live_app


class FakeFork:
    def __init__(self):
        self.app = FastAPI()
        self.sid = None
        self.requests = []
        self.prefix = []
        self.held = False
        self.release = asyncio.Event()
        self.rollback_count = 0
        self.close_count = 0
        self.expire_next = False
        self.app.post('/v1/skydive/append')(self.append)
        self.app.post('/v1/skydive/session/{sid}/rollback')(self.rollback)
        self.app.delete('/v1/skydive/sessions/{sid}')(self.close)

    async def append(self, request: Request):
        body = await request.json()
        self.requests.append(body)
        self.sid = self.sid or body['session_id']
        assert body['session_id'] == self.sid
        if body['append'] and self.expire_next:
            self.expire_next = False
            self.prefix.clear()
            return self.not_found()
        messages = body['messages']
        if body['append']:
            assert messages[:-1] == self.prefix
        else:
            assert not self.prefix
        latest = messages[-1]['content'][0]['text']
        text = 'click 450,500\n' if 'hold' not in latest else 'unfinished '

        async def generate():
            yield self.event({'choices': [{'delta': {'content': text}, 'finish_reason': None}]})
            if 'hold' in latest:
                self.held = True
                await self.release.wait()
                self.held = False
                finish = 'rollback'
            else:
                finish = 'stop'
                self.prefix = messages + [{'role': 'assistant', 'content': text}]
            yield self.event({'choices': [{'delta': {}, 'finish_reason': finish}]})
            if finish != 'rollback':
                yield self.event({'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 3,
                                  'reused_session_tokens': 12 if body['append'] else 0}})
            yield 'data: [DONE]\n\n'

        return StreamingResponse(generate(), media_type='text/event-stream')

    @staticmethod
    def event(value):
        return f'data: {json.dumps(value)}\n\n'

    @staticmethod
    def not_found():
        return StreamingResponse(iter(['expired']), status_code=404)

    async def rollback(self, sid: str):
        assert sid == self.sid and self.held
        self.rollback_count += 1
        self.release.set()
        return {'status': 'rolled_back'}

    async def close(self, sid: str):
        assert sid == self.sid
        self.close_count += 1
        self.prefix.clear()
        return {'status': 'closed'}


def prompt(task, frame):
    ctx = PromptContext(task=task, history='window')
    return ctx.prepare([SimpleNamespace(data_url=f'data:image/jpeg;base64,{frame}')])


async def all_text(burst):
    return ''.join([x async for x in burst])


async def test_full_prefix_rollback_and_transparent_ttl():
    fake = FakeFork()
    async with live_app(fake.app) as base:
        backend = PersistentOpenAIChatBackend(base, 'qwen')
        prime = backend.start_burst(prompt('click', 'prime'))
        assert await all_text(prime) == 'click 450,500\n'
        prefix = fake.prefix[:]
        interrupted = backend.start_burst(prompt('hold', 'discard'))
        async with asyncio.timeout(3):
            it = interrupted.__aiter__()
            assert await anext(it) == 'unfinished '
            await interrupted.abort()
            assert [x async for x in it] == []
        assert interrupted.finish_reason == 'abort' and not interrupted.usage.as_dict()
        assert fake.rollback_count == 1
        next_burst = backend.start_burst(prompt('click again', 'next'))
        assert await all_text(next_burst) == 'click 450,500\n'
        assert fake.requests[-1]['messages'][:-1] == prefix
        assert 'discard' not in json.dumps(fake.requests[-1]['messages'])
        assert next_burst.usage.full_prompt_tokens == 23
        assert next_burst.usage.reused_session_tokens == 12
        fake.expire_next = True
        burst = backend.start_burst(prompt('click', 'expired'))
        assert await all_text(burst) == 'click 450,500\n'
        assert [r['append'] for r in fake.requests] == [False, True, True, True, False]
        assert fake.requests[-1]['messages'] == fake.requests[-2]['messages']
        assert burst.usage.reused_session_tokens == 0
        assert len({r['session_id'] for r in fake.requests}) == 1
        await backend.aclose()
        assert fake.close_count == 1 and not fake.prefix


async def test_bounds_prefix_reopens_same_id():
    fake = FakeFork()
    async with live_app(fake.app) as base:
        backend = PersistentOpenAIChatBackend(base, 'qwen')
        for i in range(13):
            assert await all_text(backend.start_burst(prompt('click', str(i))))
        assert [r['append'] for r in fake.requests] == [False] + 11 * [True] + [False]
        assert len(fake.requests[-1]['messages']) == 2
        assert fake.close_count == 1
        await backend.aclose()


@pytest.mark.parametrize('transport', ['http', 'ws'])
async def test_transport_uses_persistent_backend_for_frame_window(transport):
    from base64 import b64encode
    from io import BytesIO
    from PIL import Image
    from websockets.asyncio.client import connect

    fake = FakeFork()
    async with live_app(fake.app) as base:
        sessions = HTTPSessions({'text': lambda: PersistentOpenAIChatBackend(base, 'qwen')},
                               config={'window_frames': 2, 'max_plan_ahead': 4})
        async with live_app(create_http_app(sessions)) as ingress, asyncio.timeout(8):
            def frame(i):
                buf = BytesIO()
                Image.new('RGB', (96, 96), (i * 90, 35, 10)).save(buf, 'JPEG')
                return {'type': 'video.frame', 'frame_id': i, 't_capture_ms': 1,
                        'data': b64encode(buf.getvalue()).decode()}

            start = {'type': 'session.start', 'mode': 'text', 'task': 'click button'}
            if transport == 'ws':
                async with connect(ingress.replace('http://', 'ws://') + '/v1/skydive/session') as ws:
                    await ws.send(json.dumps(start))
                    assert json.loads(await ws.recv())['type'] == 'session.ready'
                    for i in range(2):
                        await ws.send(json.dumps(frame(i)))
                        while (event := json.loads(await ws.recv()))['type'] != 'plan.end':
                            assert event['type'] != 'error'
                        assert event['usage']['reused_session_tokens'] == (0 if i == 0 else 12)
            else:
                async with httpx.AsyncClient(base_url=ingress) as client:
                    response = await client.post('/v1/skydive/session', json=start)
                    assert response.status_code == 201
                    url = '/v1/skydive/session/' + response.json()['session_id']
                    async with client.stream('GET', url + '/events') as stream:
                        lines = stream.aiter_lines()
                        for i in range(2):
                            response = await client.post(url + '/input', json=frame(i))
                            assert response.status_code == 202
                            async for line in lines:
                                if line.startswith('data:'):
                                    event = json.loads(line[5:])
                                    assert event['type'] != 'error'
                                    if event['type'] == 'plan.end':
                                        break
                            assert event['usage']['reused_session_tokens'] == (0 if i == 0 else 12)
                    assert (await client.delete(url)).status_code == 204
        assert [r['append'] for r in fake.requests] == [False, True]
        assert fake.close_count == 1


async def test_native_wire_contains_only_new_media_and_receipt():
    class Encoder:
        def __init__(self): self.calls = []
        def delta(self, user, last):
            self.calls.append((user, last))
            return [7, 8]
    encoder = Encoder(); requests = []
    async def handle(request):
        body = json.loads(request.content); requests.append(body)
        n = len(requests)
        if n == 1:
            assert body['token_native'] and not body['append']
        else:
            assert body['frontier'] == 'a' * 64
            assert body['delta_token_ids'] == [7, 8]
            assert len(body['messages']) == 1
            assert [p['type'] for p in body['messages'][0]['content']] == ['image_url']
            assert 'prime' not in json.dumps(body['messages'])
        usage = {'prompt_tokens': 10, 'completion_tokens': 1,
                 'reused_session_tokens': 11 if n > 1 else 0,
                 'session_frontier': ('a' if n == 1 else 'b') * 64,
                 'accepted_frontier_tokens': 11 if n == 1 else 22}
        text = 'data: ' + json.dumps({'choices':[{'delta':{'content':'click 1,2\n'},'token_ids':[42], 'finish_reason':'stop'}]}) + '\n\n'
        text += 'data: ' + json.dumps({'choices':[], 'usage':usage}) + '\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=text, headers={'content-type':'text/event-stream'})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = PersistentOpenAIChatBackend('http://fork', 'qwen', client=client, native_encoder=encoder)
        assert await all_text(backend.start_burst(prompt('click', 'prime')))
        assert await all_text(backend.start_burst(prompt('click', 'next')))
        assert encoder.calls[0][1] == 42
        assert backend._accepted_tokens == 22
        assert backend._frontier == 'b' * 64
        backend._open = False
