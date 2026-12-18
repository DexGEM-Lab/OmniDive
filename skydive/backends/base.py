"""Interfaces shared by text-action backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

from ..context import PromptContext


@dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reused_session_tokens: int | None = None
    full_prompt_tokens: int | None = None

    def as_dict(self) -> dict[str, int]:
        return {
            key: value
            for key, value in (
                ("prompt_tokens", self.prompt_tokens),
                ("completion_tokens", self.completion_tokens),
                ("cached_tokens", self.cached_tokens),
                ("reused_session_tokens", self.reused_session_tokens),
                ("full_prompt_tokens", self.full_prompt_tokens),
            )
            if value is not None
        }


@dataclass
class Latency:
    ttft_ms: float | None = None
    total_ms: float | None = None
    stream_events: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.ttft_ms is not None:
            result["ttft_ms"] = self.ttft_ms
        if self.total_ms is not None:
            result["total_ms"] = self.total_ms
        if self.stream_events:
            result["stream_events"] = self.stream_events
        return result


class Burst(Protocol):
    finish_reason: str
    usage: Usage
    latency: Latency
    error_message: str | None

    def __aiter__(self) -> AsyncIterator[str]: ...

    async def abort(self) -> None: ...


class TextActionBackend(Protocol):
    def start_burst(self, ctx: PromptContext) -> Burst: ...

    async def aclose(self) -> None: ...


class BackendError(RuntimeError):
    """A model-server request failed."""


@dataclass
class BurstState:
    finish_reason: str = "stop"
    usage: Usage | None = None
    latency: Latency | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = Usage()
        if self.latency is None:
            self.latency = Latency()


def usage_from_dict(value: Any) -> Usage:
    if not isinstance(value, dict):
        return Usage()
    details = value.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return Usage(
        prompt_tokens=value.get("prompt_tokens"),
        completion_tokens=value.get("completion_tokens"),
        cached_tokens=cached,
        reused_session_tokens=value.get("reused_session_tokens"),
    )
