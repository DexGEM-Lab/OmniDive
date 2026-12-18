"""Strict-prefix vLLM SSE sessions. One backend instance owns one upstream ID."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, AsyncIterator

import httpx

from ..context import PromptContext
from .base import BackendError, Burst
from .openai_chat import OpenAIBurst, OpenAIChatBackend
from .token_native import NativeSuffixEncoder

logger = logging.getLogger(__name__)


class PersistentOpenAIChatBackend(OpenAIChatBackend):
    session_state_reuse = True

    def __init__(
        self,
        *args: Any,
        native_encoder: NativeSuffixEncoder | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.native_encoder = native_encoder
        self._frontier: str | None = None
        self._last_output_id: int | None = None
        self.endpoint = self.base_url + "/v1/skydive/append"
        # Private random ID, not a client-supplied transport identifier.
        sid = uuid.uuid4().hex
        self.sid = sid
        self._rollback_url = self.base_url + f"/v1/skydive/session/{sid}/rollback"
        self._close_url = self.base_url + f"/v1/skydive/sessions/{sid}"
        self._open = False
        self._prefix: list[dict[str, Any]] = []
        self._accepted_tokens = 0
        self._images = 0
        self._image_bytes = 0

    def configure_wire(self, mode: str) -> None:
        if self._open or self._prefix:
            raise ValueError("upstream wire mode is fixed at session open")
        self.extra_body = dict(self.extra_body)
        self.extra_body.pop("token_native_receipt", None)
        if mode == "full":
            self.native_encoder = None
        elif mode not in ("native", "native-rpc") or self.native_encoder is None:
            raise ValueError("unsupported upstream wire mode")
        if mode == "native-rpc":
            self.extra_body["token_native_receipt"] = "rpc"

    def start_burst(self, ctx: PromptContext) -> Burst:
        return PersistentBurst(self, ctx)

    async def _release(self) -> None:
        # DELETE follows stream closure. A 404 means the lease is already gone.
        response = await self.client.delete(self._close_url, timeout=5)
        if response.status_code not in (200, 404):
            raise BackendError(f"fork session close HTTP {response.status_code}")
        self._open = False
        if self.native_encoder is not None:
            self._clear_prefix()

    def _clear_prefix(self) -> None:
        self._prefix = []
        self._frontier = self._last_output_id = None
        self._accepted_tokens = self._images = self._image_bytes = 0

    async def aclose(self) -> None:
        try:
            if self._open:
                await self._release()
        except (BackendError, httpx.HTTPError):
            logger.warning(
                "could not release fork session; upstream expiry will reclaim it"
            )
        finally:
            self._clear_prefix()
            await super().aclose()


class PersistentBurst(OpenAIBurst):
    backend: PersistentOpenAIChatBackend

    def __init__(
        self, backend: PersistentOpenAIChatBackend, ctx: PromptContext
    ) -> None:
        super().__init__(backend, ctx)
        self._issued = False
        self._rollback: asyncio.Task[bool] | None = None

    async def _request_rollback(self) -> bool:
        try:
            result = await self.backend.client.post(
                self.backend._rollback_url, timeout=5
            )
            if result.is_success and result.json().get("status") == "rolled_back":
                return True
            # No boundary, unknown lease, or the turn completed before the ACK.
            # The local interrupted turn is discarded in all cases, so reopening
            # on the old committed history is the only safe way to continue.
        except (httpx.HTTPError, ValueError):
            logger.warning("fork rollback unavailable; discarding the upstream lease")
        await super().abort()
        return False

    async def abort(self) -> None:
        self._aborted = True
        self.finish_reason = "abort"
        if self._issued:
            if self._rollback is None:
                self._rollback = asyncio.create_task(self._request_rollback())
            await asyncio.shield(self._rollback)

    @staticmethod
    def _media(messages: list[dict[str, Any]]) -> tuple[int, int]:
        urls = [
            part["image_url"]["url"]
            for message in messages
            if isinstance(message["content"], list)
            for part in message["content"]
            if part.get("type") == "image_url"
        ]
        return len(urls), sum(len(url) for url in urls)

    async def _iterate(self) -> AsyncIterator[str]:
        started = time.perf_counter()
        self.latency.stream_events.append({"event": "request_start", "mono_s": started})
        backend = self.backend
        try:
            if self._aborted:
                return
            # The engine still selects the same 2-frame window. At the first turn
            # it seeds the epoch; on continuations append only the newest image.
            # Never rebuild an earlier user turn with the new task or action log.
            body = backend.request_body(self.ctx)
            window = body["messages"]
            latest = window[-1]
            if not isinstance(latest["content"], list):
                raise BackendError("persistent sessions require a multimodal window")
            parts = latest["content"]
            image_parts = [part for part in parts if part.get("type") == "image_url"]
            if not image_parts:
                raise BackendError("persistent sessions require a new observation")
            user = {
                **latest,
                "content": [
                    *(p for p in parts if p.get("type") != "image_url"),
                    image_parts[-1],
                ],
            }
            count, size = self._media([user])
            # Stay clear of the engine's 16-image/16k context hard ceilings and
            # avoid accumulating unbounded base64. Reuse the same ID after close.
            if backend._prefix and (
                backend._images + count > 12
                or backend._image_bytes + size > 6 * 1024**2
                or backend._accepted_tokens > 12000
            ):
                if backend._open:
                    await backend._release()
                backend._clear_prefix()
            if self._aborted:
                return
            messages = [*backend._prefix, user] if backend._prefix else window
            body.update(messages=messages, session_id=backend.sid, append=backend._open)
            self.latency.stream_events.append(
                {
                    "event": "request",
                    "controls": {
                        k: body.get(k)
                        for k in (
                            "max_tokens",
                            "temperature",
                            "top_p",
                            "stop",
                            "stop_token_ids",
                            "guided_json",
                            "structured_outputs",
                            "response_format",
                            "ignore_eos",
                            "min_tokens",
                        )
                    },
                }
            )
            if backend.native_encoder is not None:
                body["token_native"] = True
                if backend._open:
                    if backend._frontier is None:
                        raise BackendError(
                            "native session omitted its accepted frontier"
                        )
                    body["delta_token_ids"] = await asyncio.to_thread(
                        backend.native_encoder.delta, user, backend._last_output_id
                    )
                    body["frontier"] = backend._frontier
                    body["messages"] = [{"role": "user", "content": image_parts[-1:]}]
            generated = []
            self._issued = True
            for attempt in range(2):
                async with backend.client.stream(
                    "POST", backend.endpoint, json=body
                ) as response:
                    self._response = response
                    if (
                        not attempt
                        and body["append"]
                        and response.status_code == 404
                        and not self._aborted
                    ):
                        # An expired lease can be opened with the complete current
                        # prompt. There was no output/commit, so exactly one retry.
                        await response.aread()
                        backend._open = body["append"] = False
                        if backend.native_encoder is not None:
                            # Lost leases start a bounded epoch, not a lossy
                            # reconstruction of accepted special-token text.
                            backend._clear_prefix()
                            messages = window
                            body["messages"] = window
                            body.pop("delta_token_ids", None)
                            body.pop("frontier", None)
                        continue
                    if response.is_success:
                        backend._open = True
                    async for delta in self._consume(
                        response, started, persistent=True
                    ):
                        generated.append(delta)
                        yield delta
                    break
            if not self._aborted:
                prompt_tokens = self.usage.prompt_tokens or 0
                if body["append"]:
                    prompt_tokens += backend._accepted_tokens
                self.usage.full_prompt_tokens = prompt_tokens
                backend._accepted_tokens = prompt_tokens + (
                    self.usage.completion_tokens or 0
                )
                if backend.native_encoder is not None:
                    if (
                        not isinstance(self.session_frontier, str)
                        or not self.token_ids
                        or self.frontier_tokens != backend._accepted_tokens
                    ):
                        raise BackendError(
                            "native stream omitted authoritative frontier/IDs"
                        )
                    backend._frontier = self.session_frontier
                    backend._last_output_id = self.token_ids[-1]
                backend._prefix = [
                    *messages,
                    {"role": "assistant", "content": "".join(generated)},
                ]
                backend._images, backend._image_bytes = self._media(messages)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._aborted:
                self.finish_reason = "error"
                self.error_message = (
                    str(exc)
                    if isinstance(exc, BackendError)
                    else "persistent model request failed"
                )
                logger.warning("persistent burst failed: %s", self.error_message)
        finally:
            self._response = None
            if self._aborted:
                self.finish_reason = "abort"
                self.usage = type(self.usage)()
            restored = self._rollback is not None and await asyncio.shield(
                self._rollback
            )
            if self._issued and (
                (self._aborted and not restored) or self.finish_reason == "error"
            ):
                try:
                    await backend._release()
                except (BackendError, httpx.HTTPError):
                    logger.warning(
                        "fork session cleanup failed after an uncommitted burst"
                    )
            self.latency.total_ms = (time.perf_counter() - started) * 1000
