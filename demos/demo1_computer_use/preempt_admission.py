"""Paired reaction_target replay: put one fresh observation into a live decode.

Use a dedicated Xvfb Chromium with loopback CDP and a private fork server.
The page chooses targets; only model-produced coordinates drive CDP clicks.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import quote

import httpx
from websockets.asyncio.client import connect
from skydive.backends.persistent_chat import PersistentOpenAIChatBackend
from skydive.backends.token_native import NativeSuffixEncoder
from skydive.session import TextSession
from skydive_clients.actuator import CDPActuator
from skydive_clients.executor import to_pixels
from skydive_clients.tasks import reaction_target as target


def now():
    return time.perf_counter_ns() / 1e6


class Page:
    def __init__(self, ws):
        self.ws, self.seq = ws, 0

    async def send(self, method, params=None):
        self.seq += 1
        await self.ws.send(
            json.dumps({"id": self.seq, "method": method, "params": params or {}})
        )
        while True:
            r = json.loads(await self.ws.recv())
            if r.get("id") == self.seq:
                if "error" in r:
                    raise RuntimeError(r["error"])
                return r["result"]

    async def js(self, expr):
        r = await self.send(
            "Runtime.evaluate", dict(expression=expr, returnByValue=True)
        )
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    async def setup(self, seed, interval, nt):
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            dict(width=1280, height=720, deviceScaleFactor=1, mobile=False),
        )
        h = target.page_html(interval, nt, seed)
        await self.send(
            "Page.navigate", dict(url="data:text/html;charset=utf-8," + quote(h))
        )
        for _ in range(100):
            if await self.js(
                'document.readyState === "complete" && typeof __start === "function"'
            ):
                return
            await asyncio.sleep(0.02)
        raise RuntimeError("reaction page not ready")

    async def screen(self):
        return (
            await self.send("Page.captureScreenshot", dict(format="jpeg", quality=85))
        )["data"]

    async def wait_target(self, i):
        expr = f"new Promise(resolve=>{{function tick(){{if (__results.targets.length >= {i} || __results.finished) resolve(__results.targets.at(-1));else requestAnimationFrame(tick)}}tick()}})"
        r = await self.send(
            "Runtime.evaluate",
            dict(expression=expr, awaitPromise=True, returnByValue=True),
        )
        return r["result"]["value"]


class Trial:
    def __init__(self, endpoint, encoder, regime, arm, preempt_remaining_ms=None):
        self.regime = regime
        self.backend = PersistentOpenAIChatBackend(
            endpoint,
            "qwen4-35b-a3b",
            native_encoder=encoder,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.log = []
        self.queue = asyncio.Queue()

        def emit(e):
            row = dict(e, stamp=now())
            self.log.append(row)
            self.queue.put_nowait(row)

        self.s = TextSession(
            self.backend,
            target.TASK,
            dict(
                history="window",
                window_frames=2,
                scene_change_threshold=0.1,
                visual_preemption=arm,
                preempt_remaining_ms=preempt_remaining_ms,
                image_max_pixels=230400,
                max_tokens_per_burst=24,
                coord_space="norm1000",
                max_plan_ahead=2,
            ),
            emit=emit,
            trace_note=lambda typ, **kw: self.log.append(
                dict(type=typ, stamp=now(), **kw)
            ),
        )

    async def frame(self, fid, data):
        await self.s.handle(
            dict(
                type="video.frame",
                frame_id=fid,
                t_capture_ms=round(time.time() * 1000),
                data=data,
            )
        )

    async def read(self):
        r = await asyncio.wait_for(self.queue.get(), 30)
        if r["type"] == "error":
            raise RuntimeError(r)
        return r

    async def prime(self, blank):
        await self.frame(0, blank)
        while True:
            r = await self.read()
            if r["type"] == "action":
                await self.s.handle(
                    dict(type="action.dropped", seq=r["seq"], reason="unsupported")
                )
            if r["type"] == "plan.end":
                break
        assert self.backend._frontier is not None, "no committed native boundary"

    async def score(
        self, old, fresh, page, actuator, target_info, seed, i, arm, interval
    ):
        budget = {"unchanged": 24, "long": 36, "short": 12}[self.regime]
        self.s.context.max_tokens_per_burst = budget
        if self.regime == "long":
            # This controlled old burst is long even if its first DSL line is short.
            self.backend.extra_body["min_tokens"] = budget
        await self.frame(1, old)
        while True:
            r = await self.read()
            if r["type"] == "action.delta":
                break
            if r["type"] == "plan.end":
                raise RuntimeError(("no content", r))
        await asyncio.sleep(0.002)
        self.backend.extra_body.pop("min_tokens", None)
        t_event = now()
        await self.frame(2, fresh)
        attempted = None
        hit = None
        old_end = None
        replanned = None
        while True:
            r = await self.read()
            typ = r["type"]
            if typ == "action":
                # The observer can be waiting on a rollback ACK while the
                # client queue still holds an already-cancelled command.
                cancelled = any(
                    e["type"] == "actions.cancel"
                    and e["stamp"] >= r["stamp"]
                    and r["seq"] >= e["from_seq"]
                    for e in self.log
                )
                if not cancelled and attempted is None and r["name"] == "click":
                    attempted = r
                    await actuator.execute(to_pixels(r, "norm1000", (1280, 720)))
                    click = await page.js("__results.clicks.at(-1)")
                    if click and click["target_id"] == i and click["correct"]:
                        hit = click
                    await self.s.handle(
                        dict(
                            type="action.executed",
                            seq=r["seq"],
                            t_exec_ms=round(now()),
                            ok=True,
                        )
                    )
                elif not cancelled:
                    await self.s.handle(
                        dict(type="action.dropped", seq=r["seq"], reason="unsupported")
                    )
            if typ == "plan.start" and 2 in r["frame_ids"]:
                replanned = r["stamp"]
            if typ == "plan.end":
                if r["finish_reason"] == "error":
                    raise RuntimeError(r)
                if old_end is None:
                    old_end = r
                    a = next(
                        (e for e in self.log if e["type"] == "visual.admission"), None
                    )
                    if (a is None and old == fresh) or (
                        a and a["decision"] == "ignore"
                    ):
                        break
                else:
                    break
        a = next((e for e in self.log if e["type"] == "visual.admission"), {})
        return dict(
            seed=seed,
            target=i,
            interval=interval,
            arm=arm,
            regime=self.regime,
            score=a.get("material"),
            decision=a.get("decision"),
            estimated_ms=a.get("remaining_ms"),
            seen_tokens=a.get("accepted_tokens"),
            actual_old_tokens=old_end["usage"].get("completion_tokens"),
            old_reason=old_end["finish_reason"],
            event_to_old_end=old_end["stamp"] - t_event,
            residual_after_admission=old_end["stamp"] - a["stamp"] if a else None,
            replan_ms=replanned - t_event if replanned is not None else None,
            action_age_ms=attempted["stamp"] - t_event if attempted and hit else None,
            onset_to_hit_ms=hit["clicked_ms"] - target_info["appeared_ms"]
            if hit
            else None,
            correct=bool(hit),
            action=attempted["raw"] if attempted else None,
            action_frame=attempted["frame_id"] if attempted else None,
            target_xy=[target_info["x"], target_info["y"]],
            old_hash=hashlib.sha256(old.encode()).hexdigest(),
            fresh_hash=hashlib.sha256(fresh.encode()).hexdigest(),
            events=self.log,
        )


async def episode(page, encoder, regime, arm, seed, args, f):
    # One distinct real reaction-target screenshot supplies the preceding
    # scene for the first target. After that, use the prior actual target.
    await page.setup(seed + 1000, args.interval, 1)
    await page.js("__start()")
    old = await page.screen()
    await page.setup(seed, args.interval, args.targets)
    blank = await page.screen()
    actuator = CDPActuator(page)
    hits = 0
    for i in range(1, args.targets + 1):
        trial = Trial(args.endpoint, encoder, regime, arm, args.preempt_remaining_ms)
        try:
            await trial.prime(blank)
            if i == 1:
                await page.js("__start()")
            t = await page.wait_target(i)
            if t["id"] != i:
                raise RuntimeError(f"missed scheduled target {i}: {t}")
            fresh = await page.screen()
            r = await trial.score(
                fresh if regime == "unchanged" else old,
                fresh,
                page,
                actuator,
                t,
                seed,
                i,
                arm,
                args.interval,
            )
            print(json.dumps(r), file=f, flush=True)
            hits += r["correct"]
            old = fresh
        finally:
            await trial.s.close()
    print(
        "episode", args.interval, regime, arm, seed, hits, "/", args.targets, flush=True
    )


async def main(args):
    from vllm.tokenizers.registry import get_tokenizer

    enc = NativeSuffixEncoder(
        get_tokenizer(args.weights, tokenizer_mode="qwen4", trust_remote_code=True)
    )
    async with httpx.AsyncClient(trust_env=False) as c:
        ws = next(
            p["webSocketDebuggerUrl"]
            for p in (await c.get(args.cdp + "/json/list")).json()
            if p["type"] == "page"
        )
    async with connect(ws, max_size=2**24) as sock:
        page = Page(sock)
        with args.out.open("x") as f:
            for seed in args.seeds:
                for regime in args.regimes:
                    for arm in (
                        ("always", "admission")
                        if seed % 2 == 0
                        else ("admission", "always")
                    ):
                        await episode(page, enc, regime, arm, seed, args, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="http://127.0.0.1:7134")
    p.add_argument("--cdp", default="http://127.0.0.1:9228")
    p.add_argument("--weights", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--regimes",
        nargs="+",
        choices=("unchanged", "long", "short"),
        default=("unchanged", "long", "short"),
    )
    p.add_argument(
        "--preempt-remaining-ms",
        type=float,
        help="Opt into a remaining-work cutoff (e.g. 55 or 25 ms); default is material-only",
    )
    p.add_argument("--targets", type=int, default=12)
    p.add_argument("--interval", type=float, default=2.5)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 47)))
    asyncio.run(main(p.parse_args()))
