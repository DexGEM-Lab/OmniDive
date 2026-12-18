import asyncio

from skydive.backends.mock import FakeModelServer, MockBackend
from skydive.backends.openai_chat import OpenAIChatBackend
from skydive.context import PromptContext


def context(history="append"):
    return PromptContext(task="press the button", history=history)


async def collect(burst):
    return [delta async for delta in burst]


async def test_openai_request_stream_usage_and_cached_tokens():
    async with FakeModelServer([["click 1,", "2\n", "done\n"]]) as server:
        backend = OpenAIChatBackend(
            server.url,
            "qwen-test",
            max_tokens=17,
            temperature=0.2,
            top_p=0.9,
            stop=["\n\n"],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            image_detail="low",
        )
        ctx = context()
        # A real frame is unnecessary for testing the HTTP transport itself.
        ctx.messages = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}]}
        ]
        ctx.max_tokens_per_burst = 19
        ctx.image_max_pixels = 4096
        burst = backend.start_burst(ctx)
        assert await collect(burst) == ["click 1,", "2\n", "done\n"]
        assert burst.finish_reason == "stop"
        assert burst.usage.prompt_tokens == 123
        assert burst.usage.cached_tokens == 100
        assert burst.latency.ttft_ms is not None
        assert burst.latency.total_ms >= burst.latency.ttft_ms
        await backend.aclose()
    request = server.requests[0]
    assert request["_path"] == "/v1/chat/completions"
    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}
    assert request["max_tokens"] == 19
    assert request["temperature"] == 0.2
    assert request["top_p"] == 0.9
    assert request["stop"] == ["\n\n"]
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["messages"][0]["content"][0]["image_url"]["detail"] == "low"
    assert request["mm_processor_kwargs"] == {"max_pixels": 4096}


async def test_openai_abort_closes_response():
    async with FakeModelServer([["click 1,2\n"] * 100], delay=0.01) as server:
        backend = OpenAIChatBackend(server.url, "qwen-test")
        ctx = context()
        ctx.messages = []
        burst = backend.start_burst(ctx)
        iterator = burst.__aiter__()
        assert await iterator.__anext__() == "click 1,2\n"
        await burst.abort()
        assert [item async for item in iterator] == []
        assert burst.finish_reason == "abort"
        for _ in range(100):
            if server.disconnects:
                break
            await asyncio.sleep(0.005)
        assert server.disconnects == 1
        await backend.aclose()


async def test_mock_repeats_final_script_and_aborts_delay():
    backend = MockBackend([["click 1,2\n"], ["done"]], delay=0.01)
    first = backend.start_burst(context())
    assert await collect(first) == ["click 1,2\n"]
    second = backend.start_burst(context())
    waiting = asyncio.create_task(collect(second))
    await asyncio.sleep(0)
    await second.abort()
    assert await waiting == []
    assert second.finish_reason == "abort"
