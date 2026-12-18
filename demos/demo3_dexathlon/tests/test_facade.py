"""CPU tests (with fake upstream aiohttp servers) for skydive.dexathlon.facade."""

from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
import io
import json
from pathlib import Path
import time
from typing import Any

from aiohttp import web
import httpx
from PIL import Image
import pytest

from skydive.dexathlon.facade import (
    DEFAULT_PLANNER_ADDENDUM,
    FacadeConfig,
    extract_text_hash,
    create_app,
    split_cached_sse_chunks,
)


def _make_jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (1280, 720)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_data_url(color: tuple[int, int, int], size: tuple[int, int] = (320, 180)) -> str:
    b64 = base64.b64encode(_make_jpeg_bytes(color, size=size)).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _sample_harness_request(goal: str = "Put banana in basket", img_color=(255, 255, 0)) -> dict[str, Any]:
    return {
        "model": "qwen4-35b-a3b",
        "stream": True,
        "messages": [
            {"role": "system", "content": "You are a tabletop planner."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json.dumps({"user_goal": goal, "next_step_index": 1})},
                    {"type": "text", "text": "[Current view]"},
                    {"type": "image_url", "image_url": {"url": _make_data_url(img_color)}},
                ],
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "bimanual_plan_step",
                "strict": True,
                "schema": {"type": "object", "properties": {"status": {"type": "string"}}},
            },
        },
    }


async def _start_server(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


@pytest.mark.asyncio
async def test_sse_passthrough_chunking_and_structured_output_toggle(tmp_path: Path) -> None:
    received_bodies: list[dict[str, Any]] = []

    async def fake_vlm(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        received_bodies.append(body)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "secret thought"}}]},
            {"choices": [{"delta": {"content": '{"status":"act","hand":"right_only",'}}]},
            {"choices": [{"delta": {"content": '"instruction":"Pick up the yellow banana.",'}}]},
            {"choices": [{"delta": {"content": '"reply":"","subgoal_summary":"Pick","reason":"Start","step_completed_prev":false}'}}]},
        ]
        for ch in chunks:
            await resp.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            await asyncio.sleep(0.01)
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    vlm_app = web.Application()
    vlm_app.router.add_post("/v1/chat/completions", fake_vlm)
    vlm_runner, vlm_url = await _start_server(vlm_app)

    cfg = FacadeConfig(
        vlm_base_url=vlm_url,
        model="qwen4-35b-a3b",
        vla_url="http://127.0.0.1:1",
        mode="passthrough",
        structured_output=True,
        trace_dir=str(tmp_path),
        max_pixels=230400,
    )
    app, facade = create_app(cfg)
    facade_runner, facade_url = await _start_server(app)

    try:
        async with httpx.AsyncClient() as client:
            lines: list[str] = []
            async with client.stream(
                "POST",
                f"{facade_url}/v1/chat/completions",
                json=_sample_harness_request(),
                headers={"X-Dexathlon-Session": "s1"},
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        lines.append(line[5:].strip())

        assert lines[-1] == "[DONE]"
        content_chunks = [json.loads(x)["choices"][0]["delta"]["content"] for x in lines[:-1]]
        assert len(content_chunks) == 3  # reasoning_content filtered out, 3 content chunks streamed
        parsed = json.loads("".join(content_chunks))
        assert parsed["status"] == "act"
        assert parsed["hand"] == "right_only"
        assert "secret thought" not in "".join(content_chunks)

        # Verify upstream payload invariants
        up = received_bodies[0]
        assert up["chat_template_kwargs"] == {"enable_thinking": False}
        assert up["mm_processor_kwargs"] == {"max_pixels": 230400}
        assert "response_format" in up

        original = _sample_harness_request()["messages"]
        assert up["messages"][0] == {
            "role": "system", "content": original[0]["content"] + "\n\n" + DEFAULT_PLANNER_ADDENDUM,
        }
        assert up["messages"][1:] == original[1:]  # JSON, labels and images unchanged
        assert len(DEFAULT_PLANNER_ADDENDUM.split()) <= 160  # original budget + <=40-word coordination hint

        # Verify passthrough with both planner additions disabled.
        facade.config.planner_addendum = ""
        facade.config.structured_output = False
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{facade_url}/v1/chat/completions",
                json=_sample_harness_request(),
                headers={"X-Dexathlon-Session": "s1"},
            ) as resp:
                assert resp.status_code == 200
                await resp.aread()
        assert "response_format" not in received_bodies[1]
        assert received_bodies[1]["messages"] == original

        # Verify JSONL trace written
        trace_path = tmp_path / "dexathlon-facade.jsonl"
        assert trace_path.exists()
        recs = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        assert sum(1 for r in recs if r["type"] == "planner.call") == 2
    finally:
        await facade_runner.cleanup()
        await vlm_runner.cleanup()


@pytest.mark.asyncio
async def test_client_disconnect_cancels_upstream_immediately() -> None:
    upstream_started = asyncio.Event()
    upstream_disconnected = asyncio.Event()

    async def slow_vlm(request: web.Request) -> web.StreamResponse:
        await request.json()
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        upstream_started.set()
        try:
            for i in range(100):
                chunk = {"choices": [{"delta": {"content": f"tok{i} "}}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                await asyncio.sleep(0.05)
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            upstream_disconnected.set()
            raise
        finally:
            if request.transport is None or request.transport.is_closing():
                upstream_disconnected.set()
        return resp

    vlm_app = web.Application()
    vlm_app.router.add_post("/v1/chat/completions", slow_vlm)
    vlm_runner, vlm_url = await _start_server(vlm_app)

    cfg = FacadeConfig(vlm_base_url=vlm_url, vla_url="http://127.0.0.1:1", mode="passthrough")
    app, facade = create_app(cfg)
    facade_runner, facade_url = await _start_server(app)

    try:
        host_port = facade_url.replace("http://", "")
        host, port_s = host_port.split(":")
        body = json.dumps(_sample_harness_request()).encode("utf-8")
        reader, writer = await asyncio.open_connection(host, int(port_s))
        req_raw = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"X-Dexathlon-Session: abort-test\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("utf-8") + body
        writer.write(req_raw)
        await writer.drain()

        await asyncio.wait_for(upstream_started.wait(), timeout=2.0)
        # Read at least the first SSE line, then abruptly close TCP socket
        chunk = await asyncio.wait_for(reader.read(512), timeout=2.0)
        assert b"tok0" in chunk or b"text/event-stream" in chunk

        t_close = time.perf_counter()
        writer.close()
        await writer.wait_closed()

        await asyncio.wait_for(upstream_disconnected.wait(), timeout=2.0)
        cancel_ms = (time.perf_counter() - t_close) * 1000.0
        assert cancel_ms < 500.0, f"upstream cancel took too long: {cancel_ms:.1f} ms"

        # Give facade handler a moment to finish cleanup and bump metrics
        for _ in range(20):
            if facade.metrics_snapshot()["planner"]["disconnects"] >= 1:
                break
            await asyncio.sleep(0.02)
        assert facade.metrics_snapshot()["planner"]["disconnects"] >= 1
    finally:
        await facade_runner.cleanup()
        await vlm_runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [640, 1280])
async def test_live_frame_polling_etag_downscale_and_injection_order(width: int) -> None:
    frame_idx = {"s1": 0}
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    etag_hits = {"304": 0}

    async def fake_gateway_frame(request: web.Request) -> web.Response:
        sid = request.query.get("session") or request.headers.get("X-Dexathlon-Session") or "default"
        idx = frame_idx.get(sid, 0)
        etag = f'"{sid}:world1:{idx}"'
        if request.headers.get("If-None-Match") == etag:
            etag_hits["304"] += 1
            return web.Response(status=304, headers={"ETag": etag})
        jpg = _make_jpeg_bytes(colors[idx % len(colors)], size=(1920, 1080))
        return web.Response(
            status=200,
            body=jpg,
            content_type="image/jpeg",
            headers={"ETag": etag, "X-World-Id": "world1"},
        )

    captured_payloads: list[dict[str, Any]] = []

    async def fake_vlm(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        captured_payloads.append(body)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        out = '{"status":"done","hand":"none","instruction":"","reply":"","subgoal_summary":"ok","reason":"done","step_completed_prev":true}'
        await resp.write(f"data: {json.dumps({'choices':[{'delta':{'content':out}}]})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    gw_app = web.Application()
    gw_app.router.add_get("/api/bimanual/frame", fake_gateway_frame)
    gw_runner, gw_url = await _start_server(gw_app)

    vlm_app = web.Application()
    vlm_app.router.add_post("/v1/chat/completions", fake_vlm)
    vlm_runner, vlm_url = await _start_server(vlm_app)

    cfg = FacadeConfig(
        vlm_base_url=vlm_url,
        vla_url="http://127.0.0.1:1",
        mode="live",
        live_frames=2,
        live_frame_width=width,
        frame_poll_hz=20.0,
    )
    app, facade = create_app(cfg)
    facade_runner, facade_url = await _start_server(app)

    try:
        sess = facade._get_or_create_session("s1", gateway_url=gw_url, world_id="world1")
        # Drive polls ourselves; the scheduled poller could race and take the new ETag.
        sess.poller_task.cancel()
        await asyncio.gather(sess.poller_task, return_exceptions=True)
        # Poll frame 0, then duplicate (304), then frame 1, then frame 2 (keeps newest 2: 1 & 2)
        assert await facade.poll_once(sess) is True
        assert await facade.poll_once(sess) is False
        assert etag_hits["304"] >= 1
        frame_idx["s1"] = 1
        assert await facade.poll_once(sess) is True
        frame_idx["s1"] = 2
        assert await facade.poll_once(sess) is True

        assert len(sess.frames) == 2
        for f in sess.frames:
            with Image.open(io.BytesIO(f.jpeg_bytes)) as im:
                assert im.size == (width, width * 9 // 16)

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{facade_url}/v1/chat/completions",
                json=_sample_harness_request(),
                headers={"X-Dexathlon-Session": "s1", "X-Dexathlon-Gateway": gw_url},
            )
            assert resp.status_code == 200

        upstream = captured_payloads[0]
        assert upstream["mm_processor_kwargs"]["max_pixels"] == width * (width * 9 // 16)
        user_content = upstream["messages"][1]["content"]
        assert ("Higher-resolution live view" in user_content[1]["text"]) == (width > 640)
        # Expected order:
        # 0: context JSON text
        # 1: live view label 1, 2: live image 1
        # 3: live view label 2, 4: live image 2
        # 5: "[Current view]", 6: harness image
        assert user_content[0]["type"] == "text" and "user_goal" in user_content[0]["text"]
        assert user_content[1]["type"] == "text" and user_content[1]["text"].startswith("live view (t=")
        assert user_content[2]["type"] == "image_url"
        assert user_content[3]["type"] == "text" and user_content[3]["text"].startswith("live view (t=")
        assert user_content[4]["type"] == "image_url"
        assert user_content[5] == {"type": "text", "text": "[Current view]"}
        assert user_content[6]["type"] == "image_url"
        # Live images match stored frames (newest 2), distinct from harness image
        assert user_content[2]["image_url"]["url"] == sess.frames[0].data_url
        assert user_content[4]["image_url"]["url"] == sess.frames[1].data_url
    finally:
        await facade_runner.cleanup()
        await vlm_runner.cleanup()
        await gw_runner.cleanup()


@pytest.mark.asyncio
async def test_preanswer_hit_miss_age_and_stale_abort() -> None:
    frame_seq = {"n": 0}

    async def fake_gateway_frame(request: web.Request) -> web.Response:
        idx = frame_seq["n"]
        etag = f'"pre:w1:{idx}"'
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers={"ETag": etag})
        jpg = _make_jpeg_bytes((10 * (idx % 20), 100, 150), size=(640, 360))
        return web.Response(status=200, body=jpg, content_type="image/jpeg", headers={"ETag": etag})

    vlm_calls: list[dict[str, Any]] = []
    slow_next_call = {"enabled": False}
    slow_call_started = asyncio.Event()
    slow_call_aborted = asyncio.Event()
    joined_call_started = asyncio.Event()
    release_joined_call = asyncio.Event()

    async def fake_vlm(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        call_num = len(vlm_calls) + 1
        vlm_calls.append(body)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if slow_next_call["enabled"]:
            slow_next_call["enabled"] = False
            slow_call_started.set()
            try:
                for _ in range(50):
                    await resp.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                    await asyncio.sleep(0.05)
            except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                slow_call_aborted.set()
                raise
            finally:
                if request.transport is None or request.transport.is_closing():
                    slow_call_aborted.set()
            return resp
        if call_num == 2:
            joined_call_started.set()
            await release_joined_call.wait()
        payload = json.dumps(
            {
                "status": "act",
                "hand": "right_only",
                "instruction": f"Pick up the yellow banana call {call_num}.",
                "reply": "",
                "subgoal_summary": "Pick banana",
                "reason": "Moving to banana",
                "step_completed_prev": False,
            },
            separators=(",", ":"),
        )
        await resp.write(f"data: {json.dumps({'choices':[{'delta':{'content':payload}}]})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    gw_app = web.Application()
    gw_app.router.add_get("/api/bimanual/frame", fake_gateway_frame)
    gw_runner, gw_url = await _start_server(gw_app)

    vlm_app = web.Application()
    vlm_app.router.add_post("/v1/chat/completions", fake_vlm)
    vlm_runner, vlm_url = await _start_server(vlm_app)

    cfg = FacadeConfig(
        vlm_base_url=vlm_url,
        vla_url="http://127.0.0.1:1",
        mode="preanswer",
        live_frames=2,
        frame_poll_hz=10.0,
        max_preanswer_age_ms=400.0,
    )
    app, facade = create_app(cfg)
    facade_runner, facade_url = await _start_server(app)

    try:
        headers = {"X-Dexathlon-Session": "pre-s1", "X-Dexathlon-Gateway": gw_url}
        req_a = _request_with_receipt(0.121)

        async with httpx.AsyncClient() as client:
            # 1) First call -> miss, computes synchronously (vlm call #1) and registers spec
            r1 = await client.post(f"{facade_url}/v1/chat/completions", json=req_a, headers=headers)
            assert r1.status_code == 200
            assert "X-Skydive-Preanswer" not in r1.headers
            assert len(vlm_calls) == 1

            # Wait for the speculative call to be in flight, then send equivalent text
            # (different measurement) and release the upstream only after the handler joins.
            await asyncio.wait_for(joined_call_started.wait(), timeout=2.0)
            sess = facade.sessions["pre-s1"]
            req_same = _request_with_receipt(0.136)
            response = asyncio.create_task(client.post(f"{facade_url}/v1/chat/completions", json=req_same, headers=headers))
            for _ in range(40):
                if sess.real_in_flight:
                    break
                await asyncio.sleep(0.005)
            assert sess.real_in_flight and not response.done() and len(vlm_calls) == 2
            release_joined_call.set()
            r2 = await asyncio.wait_for(response, timeout=2.0)
            assert r2.status_code == 200
            assert r2.headers.get("X-Skydive-Preanswer") == "hit"
            assert len(vlm_calls) == 2
            r_hit = await client.post(f"{facade_url}/v1/chat/completions", json=req_a, headers=headers)
            assert r_hit.headers.get("X-Skydive-Preanswer") == "hit"
            assert "call 2" in r2.text
            assert "data: [DONE]" in r2.text

            # 4) Age out cache -> MISS (triggers vlm call #3 synchronously)
            sess.preanswer_cache.frame_ts -= 1.0  # 1000ms old > 400ms
            r3 = await client.post(f"{facade_url}/v1/chat/completions", json=req_a, headers=headers)
            assert r3.status_code == 200
            assert "X-Skydive-Preanswer" not in r3.headers
            assert len(vlm_calls) == 3

            # 5) Trigger slow background pre-answer on new frame, then send DIFFERENT text hash -> ABORT stale!
            slow_next_call["enabled"] = True
            frame_seq["n"] = 2
            await asyncio.wait_for(slow_call_started.wait(), timeout=2.0)

            req_b = _sample_harness_request(goal="Now place banana into blue bowl")
            r4 = await client.post(f"{facade_url}/v1/chat/completions", json=req_b, headers=headers)
            assert r4.status_code == 200
            await asyncio.wait_for(slow_call_aborted.wait(), timeout=2.0)
            metrics = facade.metrics_snapshot()
            assert metrics["planner"]["cached_hits"] == 2
            assert metrics["planner"]["preanswer_aborts"] >= 1
    finally:
        release_joined_call.set()
        await facade_runner.cleanup()
        await vlm_runner.cleanup()
        await gw_runner.cleanup()


def _request_with_receipt(displacement: float) -> dict[str, Any]:
    body = _sample_harness_request()
    part = body["messages"][1]["content"][0]
    context = json.loads(part["text"])
    context["physical_receipt"] = {
        "watchdog_reason": "window", "stalled": False,
        "displacements_m": {"banana": displacement},
        "held_objects": [{"id": "banana", "held_by": "right", "lift_m": displacement}],
    }
    part["text"] = json.dumps(context)
    return body


def test_receipt_hash_normalizes_measurements_not_semantics() -> None:
    first = _request_with_receipt(0)["messages"]
    second = _request_with_receipt(0.147)["messages"]
    assert extract_text_hash(first) == extract_text_hash(second)
    assert extract_text_hash(first, normalize="none") != extract_text_hash(second, normalize="none")
    snapshot = deepcopy(second)
    context = json.loads(second[1]["content"][0]["text"])
    for path, value in [("held_objects", []), ("stalled", True), ("watchdog_reason", "object_held_steady")]:
        altered = deepcopy(context)
        altered["physical_receipt"][path] = value
        snapshot[1]["content"][0]["text"] = json.dumps(altered)
        assert extract_text_hash(first) != extract_text_hash(snapshot)
    for key, value in [("next_step_index", 2), ("executed_steps_history", [{"step": 1}]), ("user_goal", "move bottle")]:
        snapshot[1]["content"][0]["text"] = json.dumps({**context, key: value})
        assert extract_text_hash(first) != extract_text_hash(snapshot)
    assert json.loads(second[1]["content"][0]["text"])["physical_receipt"]["displacements_m"]["banana"] == 0.147


@pytest.mark.asyncio
async def test_health_attestation_and_act_single_flight() -> None:
    health_payload: dict[str, Any] = {
        "status": "ok",
        "jit_warmed": True,
        "generation": "gen2",
        "checkpoint_step": 10000,
        "camera_contract_id": "bimanual-h1-c3-224x224-1x1",
        "hand_style_id": "A1a_open_uncapped_orig",
        "control_hz": 60,
        "replan_steps": 25,
    }
    concurrency = {"current": 0, "max_seen": 0, "total": 0}

    async def fake_healthz(_request: web.Request) -> web.Response:
        return web.json_response(health_payload)

    async def fake_act(request: web.Request) -> web.Response:
        body = await request.json()
        assert "prompt" in body and "state" in body and "images" in body
        concurrency["current"] += 1
        concurrency["max_seen"] = max(concurrency["max_seen"], concurrency["current"])
        concurrency["total"] += 1
        try:
            await asyncio.sleep(0.08)
        finally:
            concurrency["current"] -= 1
        return web.json_response(
            {
                "actions": [[0.0] * 56 for _ in range(50)],
                "generation": "gen2",
                "dt_s": round(1.0 / 60.0, 6),
                "replan_steps": 25,
                "checkpoint_step": 10000,
                "latency_ms": 80.0,
                "batch_size": 1,
            }
        )

    vla_app = web.Application()
    vla_app.router.add_get("/healthz", fake_healthz)
    vla_app.router.add_post("/act", fake_act)
    vla_runner, vla_url = await _start_server(vla_app)

    cfg = FacadeConfig(
        vlm_base_url="http://127.0.0.1:1",
        vla_url=vla_url,
        mode="passthrough",
        act_max_queued=2,
    )
    app, facade = create_app(cfg)
    facade_runner, facade_url = await _start_server(app)

    try:
        async with httpx.AsyncClient() as client:
            # Valid health
            hr = await client.get(f"{facade_url}/health")
            assert hr.status_code == 200
            hdata = hr.json()
            assert hdata["jit_warmed"] is True and hdata["control_hz"] == 60

            # Bad contract -> 503
            health_payload["control_hz"] = 50
            bad_hr = await client.get(f"{facade_url}/health")
            assert bad_hr.status_code == 503
            assert "mismatches" in bad_hr.json()
            health_payload["control_hz"] = 60

            # Single-flight + queue cap 2: launch 4 concurrent /act calls
            # 1 in-flight + 2 queued succeed (200), 4th rejected (429)
            act_body = {
                "prompt": "Pick up banana",
                "state": [0.0] * 86,
                "images": {"base_0_rgb": "aa", "left_wrist_0_rgb": "bb", "right_wrist_0_rgb": "cc"},
                "hand_valid": [True, True],
                "view_valid": [True, True, True],
                "zero_noise": True,
            }
            tasks = [
                asyncio.create_task(client.post(f"{facade_url}/act", json=act_body))
                for _ in range(4)
            ]
            responses = await asyncio.gather(*tasks)
            statuses = sorted(r.status_code for r in responses)
            assert statuses == [200, 200, 200, 429]
            assert concurrency["max_seen"] == 1
            assert concurrency["total"] == 3

            ok_data = next(r.json() for r in responses if r.status_code == 200)
            assert len(ok_data["actions"]) == 50 and len(ok_data["actions"][0]) == 56
            assert ok_data["generation"] == "gen2"
            assert ok_data["replan_steps"] == 25
            assert ok_data["checkpoint_step"] == 10000
            assert ok_data["latency_ms"] >= 50.0

            metrics = (await client.get(f"{facade_url}/metrics")).json()
            assert metrics["act"]["calls"] == 3
            assert metrics["act"]["rejected_queue_full"] == 1
    finally:
        await facade_runner.cleanup()
        await vla_runner.cleanup()


@pytest.mark.asyncio
async def test_session_isolation_across_headers() -> None:
    async def fake_gateway_frame(request: web.Request) -> web.Response:
        sid = request.query.get("session") or "default"
        color = (255, 0, 0) if sid == "alpha" else (0, 0, 255)
        jpg = _make_jpeg_bytes(color, size=(320, 180))
        return web.Response(
            status=200,
            body=jpg,
            content_type="image/jpeg",
            headers={"ETag": f'"{sid}:w:1"', "X-World-Id": f"world-{sid}"},
        )

    gw_app = web.Application()
    gw_app.router.add_get("/api/bimanual/frame", fake_gateway_frame)
    gw_runner, gw_url = await _start_server(gw_app)

    cfg = FacadeConfig(vlm_base_url="http://127.0.0.1:1", vla_url="http://127.0.0.1:1", mode="live")
    app, facade = create_app(cfg)
    facade_runner, _facade_url = await _start_server(app)

    try:
        s_a = facade._get_or_create_session("alpha", gateway_url=gw_url, world_id="world-alpha")
        s_b = facade._get_or_create_session("beta", gateway_url=gw_url, world_id="world-beta")
        await facade.poll_once(s_a)
        await facade.poll_once(s_b)
        assert len(s_a.frames) == 1 and len(s_b.frames) == 1
        assert s_a.frames[0].jpeg_bytes != s_b.frames[0].jpeg_bytes

        # World change on alpha clears only alpha, leaves beta untouched
        facade._get_or_create_session("alpha", gateway_url=gw_url, world_id="world-alpha-2")
        assert len(s_a.frames) == 0
        assert len(s_b.frames) == 1
    finally:
        await facade_runner.cleanup()
        await gw_runner.cleanup()


def test_split_cached_sse_chunks_splits_after_instruction() -> None:
    txt = (
        '{"status":"act","hand":"right_only",'
        '"instruction":"Pick up the yellow banana with the right hand and hold it steady.",'
        '"reply":"","subgoal_summary":"Pick banana","reason":"Starting pick.","step_completed_prev":false}'
    )
    chunks = split_cached_sse_chunks(txt)
    assert len(chunks) >= 2
    assert '"instruction":"Pick up the yellow banana with the right hand and hold it steady."' in chunks[0]
    assert "".join(chunks) == txt

@pytest.mark.asyncio
async def test_remote_gateway_discovery_override_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNIDIVE_GATEWAY_BASE_URL", "https://gateway.example/service/demo/")
    monkeypatch.setenv("OMNIDIVE_GATEWAY_KEY", "unit_test_key")
    monkeypatch.setenv("SKYDIVE_GATEWAY_BASE_URL", "https://wrong-alias.example")
    calls = []

    def gateway(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, request.headers.get("authorization"), request.url.params.get("session")))
        if request.url.path.endswith("/sessions"):
            return httpx.Response(200, json={"sessions": [
                {"session_id": "recent-idle", "idle_s": 0.1, "busy": False},
                {"session_id": "active", "world_id": "world-1", "idle_s": 2, "busy": True},
            ]})
        if request.url.path.endswith("/frame"):
            return httpx.Response(200, content=_make_jpeg_bytes((1, 2, 3)))
        if request.url.path.endswith("/objects"):
            return httpx.Response(200, json={"objects": []})
        return httpx.Response(404)

    def vlm(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n', headers={"Content-Type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as gw, httpx.AsyncClient(transport=httpx.MockTransport(vlm)) as upstream:
        app, facade = create_app(FacadeConfig(mode="onchange", gate_done="physical"), gateway_client=gw, vlm_client=upstream)
        runner, url = await _start_server(app)
        try:
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.post(f"{url}/v1/chat/completions", json={"messages": [], "stream": False}, headers={"X-Dexathlon-Gateway": "http://ignored.example"})
            assert response.status_code == 200
            sess = facade.sessions["active"]
            assert sess.world_id == "world-1"
            assert sess.gateway_url == "https://gateway.example/service/demo"
            assert await facade.poll_once(sess)
            assert await facade._objects_facts(sess) is not None
            sess.goal_spec = {"oracle_spec": {"eval_mode": "place_destination"}}
            objects_before = sum(path.endswith("/objects") for path, _, _ in calls)
            await facade._gate_answer(sess, '{"status":"done"}', [])
            assert sum(path.endswith("/objects") for path, _, _ in calls) == objects_before + 1
            assert any(path.endswith("/sessions") for path, _, _ in calls)
            assert any(path.endswith("/frame") and sid == "active" for path, _, sid in calls)
            assert any(path.endswith("/objects") and sid == "active" for path, _, sid in calls)
            assert all(auth == "Bearer " + "unit_test_key" for _, auth, _ in calls)
        finally:
            await runner.cleanup()


def test_gateway_env_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMNIDIVE_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("OMNIDIVE_GATEWAY_KEY", raising=False)
    monkeypatch.setenv("SKYDIVE_GATEWAY_BASE_URL", "https://alias.example/")
    monkeypatch.setenv("SKYDIVE_GATEWAY_KEY", "alias-key")
    cfg = FacadeConfig()
    assert cfg.gateway_base_url == "https://alias.example"
    assert cfg.gateway_key == "alias-key"

@pytest.mark.asyncio
async def test_hosted_upstreams_use_separate_credentials_and_ignore_proxy(monkeypatch) -> None:
    seen = []

    async def health(request: web.Request) -> web.Response:
        seen.append((request.headers.get('Authorization'), request.headers.get('X-OmniDive-Key')))
        return web.json_response({
            'status': 'ok', 'jit_warmed': True, 'generation': 'gen2',
            'camera_contract_id': 'bimanual-h1-c3-224x224-1x1',
            'hand_style_id': 'A1a_open_uncapped_orig', 'control_hz': 60, 'replan_steps': 25,
        })

    upstream = web.Application()
    upstream.router.add_get('/healthz', health)
    runner, url = await _start_server(upstream)
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY', '')
    cfg = FacadeConfig(vla_url=url, vlm_api_key='platform-test', vlm_trial_key='internal-test',
                       vla_api_key='policy-test')
    app, facade = create_app(cfg)
    proxy_runner, proxy_url = await _start_server(app)
    try:
        assert facade._vlm_headers()['Authorization'] == 'Bearer platform-test'
        assert facade._vlm_headers()['X-OmniDive-Key'] == 'internal-test'
        assert all(secret not in repr(cfg) for secret in ('platform-test', 'internal-test', 'policy-test'))
        async with httpx.AsyncClient(trust_env=False) as client:
            assert (await client.get(proxy_url + '/health')).status_code == 200
        assert seen == [('Bearer policy-test', None)]
    finally:
        await proxy_runner.cleanup()
        await runner.cleanup()
