"""Streaming OpenAI-compatible chat-completions backend."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from typing import Any, AsyncIterator

import httpx

from ..context import PromptContext
from .base import BackendError, Burst, Latency, Usage, usage_from_dict

logger = logging.getLogger(__name__)


class OpenAIBurst:
    def __init__(self, backend: "OpenAIChatBackend", ctx: PromptContext) -> None:
        self.backend = backend
        self.ctx = ctx
        self.finish_reason = "stop"
        self.usage = Usage()
        self.latency = Latency()
        self.error_message: str | None = None
        self._response: httpx.Response | None = None
        self._aborted = False
        self.decode_finished = False
        self.token_ids: list[int] = []
        self.session_frontier: str | None = None
        self.frontier_tokens: int | None = None

    def __aiter__(self) -> AsyncIterator[str]:
        return self._iterate()

    async def abort(self) -> None:
        """Close the HTTP stream; vLLM aborts generation on disconnect."""
        self._aborted = True
        self.finish_reason = "abort"
        response = self._response
        if response is not None:
            try:
                await response.aclose()
            except RuntimeError:
                # An iterator already in the process of closing will run the
                # same cleanup in its async context manager.
                logger.debug("OpenAI response was already closing", exc_info=True)

    @staticmethod
    def _content(delta: Any) -> str:
        if not isinstance(delta, dict):
            return ""
        content = delta.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return ""

    async def _consume(
        self, response: httpx.Response, started: float, *, persistent: bool = False
    ) -> AsyncIterator[str]:
        if response.status_code != 200:
            await response.aread()
            # Upstream validation may echo a full input, including media; never publish it.
            raise BackendError(f"model server HTTP {response.status_code}")
        done, finished = False, False
        async for line in response.aiter_lines():
            if self._aborted and not persistent:
                break
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                self.latency.stream_events.append(
                    {"event": "done", "at_ms": (time.perf_counter() - started) * 1000}
                )
                done = True
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                logger.warning("ignored malformed model SSE data")
                continue
            if chunk.get("error"):
                raise BackendError("model server reported a streaming error")
            if isinstance(chunk.get("usage"), dict):
                self.latency.stream_events.append(
                    {"event": "usage", "at_ms": (time.perf_counter() - started) * 1000}
                )
                for key in ("server_decode_ms", "receipt_rpc_ms"):
                    if key in chunk["usage"]:
                        self.latency.stream_events.append(
                            {"event": key, "value": chunk["usage"][key]}
                        )
                self.usage = usage_from_dict(chunk["usage"])
                self.session_frontier = chunk["usage"].get("session_frontier")
                self.frontier_tokens = chunk["usage"].get("accepted_frontier_tokens")
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            ids = choice.get("token_ids") or []
            self.token_ids.extend(ids)
            content = self._content(choice.get("delta"))
            if ids or content:
                self.latency.stream_events.append(
                    {
                        "event": "chunk",
                        "at_ms": (time.perf_counter() - started) * 1000,
                        "tokens": len(ids) if ids else None,
                        "chars": len(content),
                    }
                )
            if choice.get("finish_reason") is not None:
                self.latency.stream_events.append(
                    {"event": "finish", "at_ms": (time.perf_counter() - started) * 1000}
                )
                finished = self.decode_finished = True
                if not self._aborted:
                    self.finish_reason = str(choice["finish_reason"])
            text = self._content(choice.get("delta"))
            if text and not self._aborted:
                if self.latency.ttft_ms is None:
                    self.latency.ttft_ms = (time.perf_counter() - started) * 1000
                yield text
        if (
            persistent
            and not self._aborted
            and (
                not done
                or not finished
                or self.usage.reused_session_tokens is None
                or self.finish_reason == "rollback"
            )
        ):
            raise BackendError("incomplete persistent session stream")

    async def _iterate(self) -> AsyncIterator[str]:
        started = time.perf_counter()
        self.latency.stream_events.append({"event": "request_start", "mono_s": started})
        try:
            if self._aborted:
                return
            async with self.backend.client.stream(
                "POST", self.backend.endpoint, json=self.backend.request_body(self.ctx)
            ) as response:
                self._response = response
                async for text in self._consume(response, started):
                    yield text
                if self._aborted:
                    self.finish_reason = "abort"
        except asyncio.CancelledError:
            if self._aborted:
                self.finish_reason = "abort"
            raise
        except Exception as exc:
            if self._aborted:
                self.finish_reason = "abort"
            else:
                self.finish_reason = "error"
                self.error_message = str(exc)
                logger.exception("OpenAI streaming burst failed")
        finally:
            self.latency.total_ms = (time.perf_counter() - started) * 1000
            self._response = None


class OpenAIChatBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        max_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: str | list[str] | None = None,
        extra_body: dict[str, Any] | None = None,
        image_detail: str | None = None,
        connect_timeout: float = 5.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = self.base_url + "/v1/chat/completions"
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.stop = stop
        self.extra_body = extra_body or {}
        self.image_detail = image_detail
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=connect_timeout)
        )
        self._owns_client = client is None

    def request_body(self, ctx: PromptContext) -> dict[str, Any]:
        messages = copy.deepcopy(ctx.messages)
        if self.image_detail is not None:
            for message in messages:
                content = message.get("content")
                if isinstance(content, list):
                    for item in content:
                        if item.get("type") == "image_url":
                            item["image_url"]["detail"] = self.image_detail
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.max_tokens
            if ctx.max_tokens_per_burst is None
            else ctx.max_tokens_per_burst,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if self.stop is not None:
            body["stop"] = self.stop
        body.update(self.extra_body)
        if ctx.image_max_pixels is not None:
            mm_kwargs = dict(body.get("mm_processor_kwargs", {}))
            mm_kwargs.setdefault("max_pixels", ctx.image_max_pixels)
            body["mm_processor_kwargs"] = mm_kwargs
        return body

    def start_burst(self, ctx: PromptContext) -> Burst:
        return OpenAIBurst(self, ctx)

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
