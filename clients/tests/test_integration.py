import base64
import os
import re
import shutil
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from skydive_clients.actuator import CDPActuator
from skydive_clients.run import parse_args, run
from skydive_clients.tasks import data_url, desktop_flow, miniwob
from skydive_clients.testing import FakeServer

pytestmark = pytest.mark.skipif(os.getenv("SKYDIVE_IT") != "1", reason="opt-in Chromium / Xvfb tests")


@pytest.mark.asyncio
@pytest.mark.parametrize("baseline", [False, True])
async def test_chromium_reaction_target_full_run(tmp_path, baseline):
    async def script(peer, event):
        if event["type"] != "video.frame" or peer.seq != 0:
            return
        with Image.open(BytesIO(base64.b64decode(event["data"]))) as image:
            pixels = np.asarray(image, dtype=np.int16)
        ys, xs = np.where((pixels[:, :, 1] > 160) & (pixels[:, :, 1] > pixels[:, :, 0] * 2))
        if len(xs) > 1000:
            await peer.plan(event, {"name": "click", "args": {"x": int(xs.mean()), "y": int(ys.mean())}})

    async with FakeServer(script) as server:
        # The scripted peer returns image pixel coordinates, not norm1000.
        args = ["--url", server.url, "--out", str(tmp_path), "--max-seconds", "4",
                "--interval", "1.5", "--targets", "1", "--width", "640", "--height", "400",
                "--coord-space", "pixel"]
        result = await run(parse_args(args + (["--baseline"] if baseline else [])))
    assert result["success"] and result["correct_clicks"] == 1
    assert result["hits"][0]["action_seq"] == 1 and result["hits"][0]["frame_id"] >= 1
    assert (tmp_path / "overlay.mp4").stat().st_size > 1000


@pytest.mark.asyncio
async def test_chromium_miniwob_all_rewards():
    from playwright.async_api import async_playwright

    async with async_playwright() as driver:
        browser = await driver.chromium.launch()
        context = await browser.new_context(viewport={"width": 800, "height": 480}, device_scale_factor=1)
        page = await context.new_page()
        actor = CDPActuator(await context.new_cdp_session(page))

        async def act(name, **args):
            await actor.execute({"name": name, "args": args})

        async def center(selector):
            box = await page.locator(selector).bounding_box(timeout=3000)
            return round(box["x"] + box["width"] / 2), round(box["y"] + box["height"] / 2)

        for task in miniwob.TASKS:
            await page.goto(data_url(miniwob.page_html(task)))
            await page.evaluate("window.__start()")
            if task == "drag-box":
                x1, y1 = await center("#box")
                x2, y2 = await center("#goal")
                await act("drag", x1=x1, y1=y1, x2=x2, y2=y2, ms=200)
            else:
                x, y = await center("#word" if task == "enter-text" else "#correct")
                await act("click", x=x, y=y)
                if task == "enter-text":
                    await act("type", text="sky dive 42")
                    await act("key", chord="Return")
            assert await page.locator("#reward").get_attribute("data-success") == "true", task
            assert await page.evaluate("window.__results.reward") == 1
        await browser.close()


@pytest.mark.skipif(not os.environ.get("DISPLAY") or not shutil.which("nano"), reason="use xvfb-run with nano")
@pytest.mark.asyncio
async def test_x11_desktop_flow_full_run(tmp_path):
    async def script(peer, event):
        if event["type"] == "session.start":
            answer_path[:] = re.findall(r"'([^']*/answer\.txt)'", event["task"])
        if event["type"] == "video.frame" and peer.seq == 0:
            assert len(answer_path) == 1
            await peer.plan(event, {"name": "type", "args": {"text": f"nano --ignorercfiles {answer_path[0]}"}},
                            {"name": "key", "args": {"chord": "Return"}},
                            {"name": "sleep", "args": {"ms": 250}},
                            {"name": "type", "args": {"text": desktop_flow.TEXT}},
                            {"name": "key", "args": {"chord": "ctrl+o"}},
                            {"name": "key", "args": {"chord": "Return"}})

    answer_path = []
    async with FakeServer(script) as server:
        result = await run(parse_args(["--url", server.url, "--out", str(tmp_path),
                                      "--task", "desktop_flow", "--backend", "x11", "--max-seconds", "8",
                                      "--width", "800", "--height", "600"]))
    assert result["success"], result
    assert desktop_flow.succeeded(tmp_path / "desktop.txt")
