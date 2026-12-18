"""Dependency metadata and proxy-environment contracts for the CUA client."""
from __future__ import annotations

import tomllib
from pathlib import Path

import httpx
import pytest
from websockets.exceptions import WebSocketException

from skydive_cua_app.transport import WSClient

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
CLIENTS_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_dependency_metadata():
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    clients_project = tomllib.loads(CLIENTS_PYPROJECT.read_text())["project"]
    # A system SOCKS proxy must not break /healthz, SSE, or WebSocket: socksio
    # (via httpx[socks]) and python-socks[asyncio] ship as standard dependencies.
    assert any(dep.startswith("httpx[socks]") for dep in project["dependencies"])
    assert any(dep.startswith("python-socks[asyncio]") for dep in project["dependencies"])
    assert any(dep.startswith("python-socks[asyncio]") for dep in clients_project["dependencies"])
    assert any(dep.startswith("websockets>=15") for dep in clients_project["dependencies"])
    # macOS Quartz/ApplicationServices are selected automatically on darwin;
    # an explicit [macos] extra remains for clarity and older pip versions.
    darwin = [dep for dep in project["dependencies"] if "sys_platform == 'darwin'" in dep]
    assert any("pyobjc-framework-Quartz" in dep for dep in darwin)
    assert any("pyobjc-framework-ApplicationServices" in dep for dep in darwin)
    macos = project["optional-dependencies"]["macos"]
    assert any("pyobjc-framework-Quartz" in dep for dep in macos)
    assert any("pyobjc-framework-ApplicationServices" in dep for dep in macos)


def test_socks_proxy_env_yields_connection_error_not_import(monkeypatch):
    """With ALL_PROXY=socks5://… the client must fail with a clear httpx
    connection error. Without the [socks] extra this path raises ImportError
    inside httpx instead, which caused the reported macOS SOCKS proxy crash."""
    import socksio  # noqa: F401  The [socks] extra must be installed here.

    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "")
    with httpx.Client(trust_env=True, timeout=2) as client:
        with pytest.raises(httpx.HTTPError) as excinfo:
            client.get("http://127.0.0.1:9/healthz")
    assert not isinstance(excinfo.value, ImportError)


@pytest.mark.asyncio
async def test_ws_socks_proxy_env_yields_connection_error_not_import(monkeypatch):
    """With ALL_PROXY=socks5://… the WebSocket transport must fail with a
    connection/proxy error, never ImportError('python-socks')."""
    import python_socks  # noqa: F401  Must be installed for WS SOCKS support.

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "WS_PROXY", "WSS_PROXY",
                "http_proxy", "https_proxy", "ws_proxy", "wss_proxy",
                "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "")
    client = WSClient("wss://gateway.test/v1/skydive/session", None, "test", {})
    with pytest.raises((OSError, WebSocketException)) as excinfo:
        async with client:
            pass
    assert not isinstance(excinfo.value, ImportError)
