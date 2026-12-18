"""Robot-policy transports, including vLLM-Omni's OpenPI wire protocol."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
import websockets

from ..framestore import StoredFrame

logger = logging.getLogger(__name__)


@dataclass
class PolicyObservation:
    images: dict[str, StoredFrame]
    state: list[float]
    prompt: str
    t_capture_ms: int
    version: int = 0


@dataclass
class PolicyChunk:
    actions: list[list[float]]
    inference_ms: float
    raw: Any = None


class PolicyBackend(Protocol):
    async def act(self, obs: PolicyObservation) -> PolicyChunk: ...

    async def aclose(self) -> None: ...


def _msgpack_module() -> Any:
    try:
        import msgpack
    except ImportError as exc:
        raise RuntimeError("OpenPI support requires the 'msgpack' package") from exc
    return msgpack


def _pack_numpy(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"unsupported NumPy dtype {obj.dtype}")
        array = np.ascontiguousarray(obj)
        return {
            b"__ndarray__": True,
            b"data": array.tobytes(),
            b"dtype": array.dtype.str,
            b"shape": array.shape,
        }
    raise TypeError(f"unsupported MessagePack value {type(obj)!r}")


def _mapping_get(value: dict[Any, Any], key: str) -> Any:
    return value.get(key, value.get(key.encode()))


def _decode_numpy(value: dict[Any, Any]) -> Any:
    if _mapping_get(value, "__ndarray__"):
        data = _mapping_get(value, "data")
        dtype = np.dtype(_mapping_get(value, "dtype"))
        shape = _mapping_get(value, "shape")
        return np.frombuffer(data, dtype=dtype).copy().reshape(tuple(shape))
    if _mapping_get(value, "__npgeneric__"):
        return np.dtype(_mapping_get(value, "dtype")).type(_mapping_get(value, "data"))
    # Legacy vLLM-Omni ndarray marker.
    if _mapping_get(value, "nd") and _mapping_get(value, "type") is not None:
        array = np.frombuffer(_mapping_get(value, "data"), dtype=np.dtype(_mapping_get(value, "type"))).copy()
        return array.reshape(tuple(_mapping_get(value, "shape")))
    return value


def _pack_message(value: Any) -> bytes:
    return _msgpack_module().packb(value, default=_pack_numpy, use_bin_type=True)


def _unpack_message(data: bytes) -> Any:
    return _msgpack_module().unpackb(data, raw=False, strict_map_key=False, object_hook=_decode_numpy)


class OpenPIWSBackend:
    """One-in-flight OpenPI client for ``/v1/realtime/robot/openpi``."""

    def __init__(self, uri: str, *, session_id: str | None = None) -> None:
        parts = urlsplit(uri)
        if parts.path in ("", "/"):
            parts = parts._replace(path="/v1/realtime/robot/openpi")
        self.uri = urlunsplit(parts)
        self.session_id = session_id
        self.handshake: dict[str, Any] | None = None
        self._ws: Any = None
        self._connect_lock = asyncio.Lock()
        self._request_lock = asyncio.Lock()

    async def _connect(self) -> Any:
        async with self._connect_lock:
            if self._ws is not None:
                return self._ws
            ws = await websockets.connect(self.uri, max_size=None)
            try:
                handshake = _unpack_message(await ws.recv())
                if not isinstance(handshake, dict):
                    raise RuntimeError("OpenPI handshake must be a map")
                self.handshake = handshake
            except Exception:
                await ws.close()
                raise
            self._ws = ws
            return ws

    def build_request(self, obs: PolicyObservation) -> dict[str, Any]:
        """Map an engine observation to the model's OpenPI request fields."""
        images = {
            name: np.asarray(frame.image.convert("RGB"), dtype=np.uint8)
            for name, frame in obs.images.items()
        }
        request: dict[str, Any] = {
            **images,
            "state": np.asarray(obs.state, dtype=np.float32),
            "prompt": obs.prompt,
        }
        if self.session_id is not None:
            request["session_id"] = self.session_id
        return request

    async def act(self, obs: PolicyObservation) -> PolicyChunk:
        async with self._request_lock:
            ws = await self._connect()
            request = self.build_request(obs)
            started = time.perf_counter()
            try:
                await ws.send(_pack_message(request))
                raw = _unpack_message(await ws.recv())
                if isinstance(raw, dict) and raw.get("type") == "error":
                    raise RuntimeError(f"OpenPI server: {raw.get('message', 'inference error')}")
                actions_value = raw.get("actions") if isinstance(raw, dict) else raw
                actions = np.asarray(actions_value, dtype=np.float32)
                if actions.ndim == 3 and actions.shape[0] == 1:
                    actions = actions[0]
                if actions.ndim == 1:
                    actions = actions.reshape(1, -1)
                if actions.ndim != 2:
                    raise ValueError(f"OpenPI actions must be [horizon, dimension], got {actions.shape}")
                return PolicyChunk(actions.tolist(), (time.perf_counter() - started) * 1000, raw)
            except Exception:
                await self.aclose()
                raise

    async def aclose(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()


class StreamingOpenPIWSBackend(OpenPIWSBackend):
    """Opt-in latest-observation transport, with an independent receive loop.

    ``observe`` never waits for inference. ``events`` has one consumer (the
    PolicySession); full action horizons retain their original capture identity.
    """

    streaming = True

    def __init__(self, uri: str, *, session_id: str | None = None) -> None:
        super().__init__(uri, session_id=session_id)
        self.epoch = 0
        self._obs_seq = 0
        self._captures: dict[int, int] = {}
        self._started: dict[int, str] = {}
        self._reset_ack: asyncio.Future | None = None
        self.latest_actions: dict[str, Any] | None = None

    async def _connect(self) -> Any:
        async with self._connect_lock:
            if self._ws is not None:
                return self._ws
            ws = await websockets.connect(self.uri, subprotocols=["policy_stream_v1"], max_size=None)
            try:
                handshake = _unpack_message(await ws.recv())
                if ws.subprotocol != "policy_stream_v1" or handshake.get("protocol") != "policy_stream_v1":
                    raise RuntimeError("server did not enable policy_stream_v1")
                await ws.send(_pack_message({"type": "handshake", "protocol": "policy_stream_v1"}))
                self.handshake = handshake
                self.epoch = int(handshake["epoch"])
            except Exception:
                await ws.close()
                raise
            self._ws = ws
            return ws

    async def observe(self, obs: PolicyObservation, *, capture_step: int,
                      capture_age_ticks: float, urgent: bool = False) -> None:
        async with self._request_lock:
            ws = await self._connect()
            seq = self._obs_seq
            self._obs_seq += 1
            self._captures[seq] = obs.t_capture_ms
            # The server retires or fails within 10s. Bound identity metadata
            # too, so a stalled peer cannot grow client memory indefinitely.
            if len(self._captures) > 512:
                raise RuntimeError("policy stream admission stalled")
            await asyncio.wait_for(ws.send(_pack_message({
                "type": "observe", "epoch": self.epoch, "obs_seq": seq,
                "capture_step": capture_step, "capture_age_ticks": capture_age_ticks,
                "urgent": urgent, "obs": self.build_request(obs),
            })), 10.0)

    async def abort(self, obs_seq: int) -> None:
        async with self._request_lock:
            ws = await self._connect()
            await ws.send(_pack_message({"type": "abort", "obs_seq": obs_seq}))

    async def reset(self) -> None:
        async with self._request_lock:
            ws = await self._connect()
            self._reset_ack = asyncio.get_running_loop().create_future()
            self.latest_actions = None
            try:
                await ws.send(_pack_message({"type": "reset"}))
                await asyncio.wait_for(self._reset_ack, 10.0)
            finally:
                self._reset_ack = None

    async def events(self):
        ws = await self._connect()
        async for data in ws:
            message = _unpack_message(data)
            kind = message.get("type")
            if kind == "error":
                raise RuntimeError(f"OpenPI server: {message.get('message')}")
            if kind == "reset" and self._reset_ack is not None:
                if message.get("epoch") != self.epoch + 1:
                    raise RuntimeError("invalid reset epoch acknowledgment")
                self.epoch = message["epoch"]
                self._obs_seq = 0
                self._captures.clear()
                self._started.clear()
                self._reset_ack.set_result(None)
                yield message
                continue
            if message.get("epoch") != self.epoch:
                continue
            seq = message.get("obs_seq")
            if kind == "accepted":
                self._started[seq] = message["request_id"]
                self._captures = {key: value for key, value in self._captures.items()
                                  if key >= seq or key in self._started}
            elif kind == "actions":
                if self._started.get(seq) != message["request_id"]:
                    raise RuntimeError("actions received without accepted identity")
                if self._reset_ack is not None:
                    continue
                actions = np.asarray(message["actions"], dtype=np.float32)
                if actions.ndim == 3 and actions.shape[0] == 1:
                    actions = actions[0]
                if actions.ndim != 2:
                    raise ValueError(f"OpenPI actions must be [horizon, dimension], got {actions.shape}")
                message = {**message, "actions": actions.tolist(),
                           "obs_t_capture_ms": self._captures[seq]}
                self.latest_actions = message
                yield message
            elif kind == "done":
                if self._started.get(seq) != message["request_id"]:
                    raise RuntimeError("done received without accepted identity")
                self._started.pop(seq)
                self._captures.pop(seq, None)
                yield message

    async def act(self, obs: PolicyObservation) -> PolicyChunk:
        raise RuntimeError("streaming policies use observe()/events(), not act()")


class HTTPJSONBackend:
    def __init__(self, url: str, *, timeout: float | None = 30.0) -> None:
        self.url = url
        self.client = httpx.AsyncClient(timeout=timeout)

    async def act(self, obs: PolicyObservation) -> PolicyChunk:
        payload = {
            "images": {
                name: base64.b64encode(frame.jpeg_bytes).decode("ascii")
                for name, frame in obs.images.items()
            },
            "state": [float(value) for value in obs.state],
            "prompt": obs.prompt,
        }
        started = time.perf_counter()
        response = await self.client.post(self.url, json=payload)
        response.raise_for_status()
        body = response.json()
        return PolicyChunk(
            [[float(value) for value in action] for action in body["actions"]],
            (time.perf_counter() - started) * 1000,
            body,
        )

    async def aclose(self) -> None:
        await self.client.aclose()


class MockPolicyBackend:
    def __init__(
        self,
        script: Sequence[Sequence[Sequence[float]]] | None = None,
        *,
        delay: float = 0.0,
    ) -> None:
        self.script = script or [[[0.0, 1.0]]]
        self.delay = delay
        self.observations: list[PolicyObservation] = []
        self.calls = 0
        self.active = 0
        self.max_active = 0

    async def act(self, obs: PolicyObservation) -> PolicyChunk:
        self.observations.append(obs)
        index = min(self.calls, len(self.script) - 1)
        self.calls += 1
        started = time.perf_counter()
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            actions = [[float(value) for value in action] for action in self.script[index]]
            return PolicyChunk(actions, (time.perf_counter() - started) * 1000, {"mock": index})
        finally:
            self.active -= 1

    async def aclose(self) -> None:
        pass
