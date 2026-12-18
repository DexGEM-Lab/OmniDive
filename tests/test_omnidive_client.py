"""Tests for the public omnidive Python client namespace."""

from __future__ import annotations

from omnidive import ClientSession, DEFAULT_API_URL, monotonic_ms
from omnidive.client import ClientSession as SubmoduleClientSession


def test_omnidive_client_defaults_to_public_api_and_env_key(monkeypatch):
    assert ClientSession is SubmoduleClientSession
    assert DEFAULT_API_URL == "http://127.0.0.1:8100"
    assert isinstance(monotonic_ms(), int)

    monkeypatch.setenv("OMNIDIVE_API_KEY", "unit-test-token")
    session = ClientSession()
    assert session.uri == "http://127.0.0.1:8100/v1/skydive/session"
    assert session._headers["Authorization"] == "Bearer unit-test-token"
    assert session._headers["X-OmniDive-Key"] == "unit-test-token"

    explicit = ClientSession("ws://127.0.0.1:8100", api_key="unit-explicit")
    assert explicit.uri == "ws://127.0.0.1:8100/v1/skydive/session"
    assert explicit._headers["Authorization"] == "Bearer unit-explicit"
