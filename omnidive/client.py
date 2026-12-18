"""OmniDive streaming session client (HTTPS/SSE and WebSocket)."""

from __future__ import annotations

import os
from typing import Any

from skydive.client import ClientSession as _SkyDiveClientSession
from skydive.protocol import monotonic_ms

DEFAULT_API_URL = os.environ.get("OMNIDIVE_BASE_URL", "http://127.0.0.1:8100")


class ClientSession(_SkyDiveClientSession):
    """Async streaming session client; defaults api_key from OMNIDIVE_API_KEY when unset."""

    def __init__(
        self,
        uri: str = DEFAULT_API_URL,
        *,
        api_key: str | None = None,
        sse_retries: int = 3,
        headers: dict[str, str] | None = None,
    ) -> None:
        resolved_key = os.environ.get("OMNIDIVE_API_KEY") if api_key is None else api_key
        super().__init__(uri, api_key=resolved_key, sse_retries=sse_retries, headers=headers)


__all__ = ["ClientSession", "DEFAULT_API_URL", "monotonic_ms"]
