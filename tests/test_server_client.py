import asyncio
import json

import httpx

from skydive.backends.mock import FakeModelServer, MockBackend
from skydive.client import ClientSession
from skydive.server import EngineServer, parse_config

from .conftest import jpeg_bytes


async def next_client_event(client, timeout=2):
    if not hasattr(client, "_test_events"):
        client._test_events = client.events()
    return await asyncio.wait_for(client._test_events.__anext__(), timeout)


async def until_client(client, event_type):
    events = []
    while True:
        value = await next_client_event(client)
        events.append(value)
        if value["type"] == event_type:
            return events


async def test_server_mock_client_health_and_trace(tmp_path):
    server = EngineServer(
        host="127.0.0.1",
        port=0,
        backend_factory=lambda: MockBackend([["click 5,6\n", "done\n"]]),
        trace_dir=str(tmp_path),
    )
    await server.start()
    client = ClientSession(server.url)
    try:
        async with httpx.AsyncClient() as http:
            response = await http.get(server.http_url + "/healthz")
            assert response.status_code == 200 and response.json() == {"ok": True}
        ready = await client.start("press the button")
        assert ready["config"]["max_plan_ahead"] == 2
        await client.send_frame(1, 100, jpeg_bytes())
        events = await until_client(client, "plan.end")
        assert [item["type"] for item in events].count("action") == 2
        action = next(item for item in events if item["type"] == "action")
        assert action["args"] == {"x": 5, "y": 6, "button": "left", "count": 1}
        await client.feedback(action["seq"], queue_empty=True)
        await client.close()
        summary = (await until_client(client, "trace.summary"))[-1]
        assert summary["stats"]["bursts"] == 1
        assert summary["stats"]["actions"] == 2
        assert list(tmp_path.glob("*.jsonl"))
    finally:
        await client.close()
        await server.stop()


async def test_server_against_fake_openai_model(tmp_path):
    async with FakeModelServer([["click 7,", "8\n", "done verified"]]) as model:
        server = EngineServer(
            host="127.0.0.1",
            port=0,
            backend_factory=lambda: __import__("skydive.backends.openai_chat", fromlist=["OpenAIChatBackend"]).OpenAIChatBackend(
                model.url, "qwen-test", extra_body={"test_flag": True}
            ),
            trace_dir=str(tmp_path),
        )
        await server.start()
        client = ClientSession(server.url)
        try:
            await client.start("task")
            await client.send_frame(9, 900, jpeg_bytes())
            events = await until_client(client, "plan.end")
            actions = [item for item in events if item["type"] == "action"]
            assert [item["name"] for item in actions] == ["click", "done"]
            assert actions[-1]["args"] == {"text": "verified"}
            assert events[-1]["usage"]["cached_tokens"] == 100
            assert model.requests[0]["test_flag"] is True
            image = model.requests[0]["messages"][2]["content"][0]
            assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
        finally:
            await client.close()
            await server.stop()


def test_parse_cli_config():
    assert parse_config(["max_plan_ahead=3", "scene_change_threshold=null", "task=hello"]) == {
        "max_plan_ahead": 3,
        "scene_change_threshold": None,
        "task": "hello",
    }
