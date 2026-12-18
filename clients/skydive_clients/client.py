"""WebSocket transport for the JSON session protocol."""
from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import urllib.request
from collections.abc import AsyncIterator, Mapping
from time import monotonic_ns
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

if TYPE_CHECKING:
    from .capture import Frame

Event = dict[str, Any]


def now_ms() -> int:
    return monotonic_ns() // 1_000_000


def _no_proxy_matches(host: str, port: int, scheme: str, no_proxy: str) -> bool:
    host = host.lower().rstrip(".")
    allowed_schemes = {"ws": {"ws", "http"}, "wss": {"wss", "https"}}.get(scheme, {scheme})
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    for raw in no_proxy.split(","):
        entry = raw.strip()
        if not entry:
            continue
        if entry == "*":
            return True
        entry_scheme = ""
        if "://" in entry:
            parsed = urlsplit(entry)
            entry_scheme = parsed.scheme.lower()
            entry_host = (parsed.hostname or "").lower()
            entry_port = parsed.port
        elif entry.startswith("["):
            end = entry.find("]")
            if end == -1:
                continue
            entry_host = entry[1:end].lower()
            rest = entry[end + 1:]
            if rest.startswith(":") and rest[1:].isdigit():
                entry_port = int(rest[1:])
            elif rest:
                continue
            else:
                entry_port = None
        elif entry.count(":") >= 2:
            # Bare IPv6 address or IPv6 CIDR.
            entry_host, entry_port = entry.lower(), None
        elif ":" in entry:
            h, p = entry.rsplit(":", 1)
            if not p.isdigit():
                continue
            entry_host, entry_port = h.lower(), int(p)
        else:
            entry_host, entry_port = entry.lower(), None

        if entry_scheme and entry_scheme != "all" and entry_scheme not in allowed_schemes:
            continue
        if entry_port is not None and entry_port != port:
            continue
        if not entry_host:
            continue

        if ip is not None:
            if "/" in entry_host:
                try:
                    if ip in ipaddress.ip_network(entry_host, strict=False):
                        return True
                except ValueError:
                    pass
                continue
            try:
                if ip == ipaddress.ip_address(entry_host):
                    return True
            except ValueError:
                pass
            continue

        entry_host = entry_host.rstrip(".")
        if entry_host.startswith("*."):
            if host.endswith(entry_host[1:]):
                return True
        else:
            bare = entry_host.lstrip(".")
            if bare and (host == bare or host.endswith("." + bare)):
                return True
    return False


def resolve_ws_proxy(url: str) -> str | None:
    """Resolve the proxy URL for a WebSocket endpoint from env/OS settings.

    Honours WSS_PROXY / WS_PROXY, HTTPS_PROXY (for wss://), HTTP_PROXY (for ws://),
    SOCKS_PROXY / OS SOCKS config, ALL_PROXY, and NO_PROXY, matching httpx's
    proxy environment semantics (including remote DNS for socks5://).
    Returns None for a direct connection.
    """
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if not host or scheme not in {"ws", "wss"}:
        return None
    port = parsed.port or (443 if scheme == "wss" else 80)

    env_proxies = urllib.request.getproxies_environment()
    proxies = env_proxies or urllib.request.getproxies()
    if not proxies:
        return None

    no_proxy = proxies.get("no", "")
    if no_proxy:
        if _no_proxy_matches(host, port, scheme, no_proxy):
            return None
    elif not env_proxies:
        bypass_target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        if urllib.request.proxy_bypass(bypass_target):
            return None

    keys = ("wss", "https", "socks", "all") if scheme == "wss" else ("ws", "http", "socks", "all")
    for key in keys:
        raw = proxies.get(key)
        if not raw or not raw.strip():
            continue
        proxy = raw.strip()
        if "://" not in proxy:
            proxy = f"{'socks5h' if key == 'socks' else 'http'}://{proxy}"
        else:
            p_scheme, _, rest = proxy.partition("://")
            p_lower = p_scheme.lower()
            if key == "socks" and p_lower == "http":
                # urllib's macOS sysconf returns SOCKS proxies with an http:// prefix.
                proxy = f"socks5h://{rest}"
            elif p_lower in {"socks", "socks5"}:
                # Match httpx[socks] remote DNS resolution (RFC 1928 ATYP=DOMAIN).
                proxy = f"socks5h://{rest}"
            elif p_lower != p_scheme:
                proxy = f"{p_lower}://{rest}"
        return proxy
    return None


class SkyDiveClient:
    def __init__(self, url: str, task: str, config: Mapping[str, Any] | None = None,
                 *, mode: str = "text") -> None:
        self.url, self.task, self.mode = url, task, mode
        self.config = dict(config or {})
        self._ws: ClientConnection
        self.summary: Event | None = None

    async def __aenter__(self) -> SkyDiveClient:
        self._ws = await connect(self.url, compression=None, close_timeout=1,
                                 proxy=resolve_ws_proxy(self.url))
        try:
            await self._send("session.start", mode=self.mode, task=self.task, config=self.config)
        except BaseException:
            await self._ws.close()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        try:
            await self._send("session.end")
            await asyncio.wait_for(self._read_summary(), 0.5)
        except (ConnectionClosed, asyncio.TimeoutError):
            pass
        finally:
            await self._ws.close()

    async def _read_summary(self) -> None:
        async for event in self.events():
            if event["type"] == "trace.summary":
                self.summary = event
                return

    async def _send(self, kind: str, **fields: Any) -> None:
        await self._ws.send(json.dumps({"type": kind, **fields}))

    async def send_frame(self, frame: Frame) -> None:
        await self._send("video.frame", frame_id=frame.frame_id, t_capture_ms=frame.t_capture_ms,
                         data=base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                         width=frame.width, height=frame.height)

    async def executed(self, seq: int, t_exec_ms: int, ok: bool, *, queue_empty: bool) -> None:
        await self._send("action.executed", seq=seq, t_exec_ms=t_exec_ms,
                         ok=ok, queue_empty=queue_empty)

    async def dropped(self, seq: int, reason: str, *, queue_empty: bool) -> None:
        await self._send("action.dropped", seq=seq, reason=reason, queue_empty=queue_empty)

    async def interrupt(self, reason: str) -> None:
        await self._send("interrupt", reason=reason)

    async def events(self) -> AsyncIterator[Event]:
        async for message in self._ws:
            yield json.loads(message)
