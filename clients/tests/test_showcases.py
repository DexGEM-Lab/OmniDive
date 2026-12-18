import asyncio
import os

import pytest
import pytest_asyncio

from skydive_clients.tasks import data_url, popup_barge_in, scroll_find, slider_track, type_interrupt

pytestmark = pytest.mark.skipif(os.getenv("SKYDIVE_IT") != "1", reason="opt-in Chromium tests")


@pytest_asyncio.fixture
async def page():
    from playwright.async_api import async_playwright

    async with async_playwright() as driver:
        browser = await driver.chromium.launch()
        yield await browser.new_page(viewport={"width": 1280, "height": 720})
        await browser.close()


@pytest.mark.asyncio
async def test_slider_requires_drag_and_integrates_time(page):
    await page.goto(data_url(slider_track.page_html(42, steps=1, interval_ms=3000)))
    await page.evaluate("window.__start()")
    rail = await page.locator("#rail").bounding_box()
    thumb, target = await page.evaluate("[50, window.__results.targets[0].value]")
    end_x = rail["x"] + rail["width"] * target / 100
    start_x = rail["x"] + rail["width"] * thumb / 100
    y = rail["y"] + rail["height"] / 2
    await page.mouse.click(end_x, y)
    assert (await page.evaluate("window.__snapshot()"))["tracking_fraction"] == 0
    await page.mouse.move(start_x, y)
    await page.mouse.down()
    await page.mouse.move(end_x, y, steps=4)
    await page.mouse.up()
    await page.wait_for_function("window.__results.finished")
    result = await page.evaluate("window.__results")
    assert result["drags"] == 1
    assert .25 < result["tracking_fraction"] < 1
    assert result["tracking_fraction"] == pytest.approx(
        result["in_tolerance_ms"] / (result["finished_ms"] - result["started_ms"]))


@pytest.mark.asyncio
async def test_popup_requires_correct_response_then_submission(page):
    await page.goto(data_url(popup_barge_in.page_html(42, delay_ms=70)))
    await page.evaluate("window.__start()")
    await page.locator("[role=dialog]").wait_for()
    answer = await page.evaluate("window.__results.answer")
    await page.get_by_role("button", name="Teal" if answer == "Amber" else "Amber").click()
    assert await page.evaluate("window.__results.responded_ms") is None
    await page.get_by_role("button", name=answer).click()
    await page.get_by_role("textbox").fill("sky dive 42")
    await page.get_by_role("button", name="Submit").click()
    result = await page.evaluate("window.__results")
    assert result["success"] and result["wrong_responses"] == 1
    assert result["started_ms"] < result["appeared_ms"] < result["responded_ms"] < result["finished_ms"]


@pytest.mark.asyncio
async def test_scroll_target_below_fold_and_decoy_does_not_win(page):
    await page.goto(data_url(scroll_find.page_html(42)))
    await page.evaluate("window.__start()")
    target = page.get_by_role("link", name="Open the SkyDive dossier")
    assert (await target.bounding_box())["y"] > 720
    await page.get_by_role("link", name="Open archive summary").first.click()
    assert not await page.evaluate("window.__results.success")
    await target.click()  # Playwright scrolls into view before sending the click.
    await page.wait_for_function("window.__results.max_scroll_y > 720")
    result = await page.evaluate("window.__results")
    assert result["success"] and result["incorrect_clicks"] == 1 and result["max_scroll_y"] > 720


@pytest.mark.asyncio
async def test_type_interrupt_requires_in_flight_pause(page):
    from skydive_clients.actuator import CDPActuator

    await page.goto(data_url(type_interrupt.page_html(42, delay_ms=150)))
    cdp = await page.context.new_cdp_session(page)
    await page.wait_for_function("document.activeElement.id === 'notes'")
    actuator = CDPActuator(cdp)
    paragraph = await page.evaluate("window.__results.paragraph")
    assert 180 <= len(paragraph) <= 220

    async def type_slices(text, stop_after=None):
        for i in range(0, len(text), 12):
            if i:
                await asyncio.sleep(0.075)
            await actuator.execute({"name": "type", "args": {"text": text[i : i + 12]}})
            if stop_after is not None and i >= stop_after:
                return

    # Uninterrupted typing under the dialog: the text completes, so the pause criterion fails.
    await type_slices(paragraph)
    await page.locator("[role=dialog]").wait_for()
    await page.get_by_role("button", name=await page.evaluate("window.__results.answer")).click()
    await page.get_by_role("button", name="Submit").click()
    done = await page.evaluate("window.__snapshot()")
    assert done["completed"] and not done["paused"] and not done["success"]

    # Interrupted typing: the series pauses at the dialog, then resumes with the remaining text.
    await page.goto(data_url(type_interrupt.page_html(43, delay_ms=300)))
    await page.wait_for_function("document.activeElement.id === 'notes'")
    paragraph = await page.evaluate("window.__results.paragraph")
    await type_slices(paragraph, stop_after=48)
    await page.locator("[role=dialog]").wait_for()
    assert await page.evaluate("window.__snapshot().typed.length") == 5
    await page.get_by_role("button", name=await page.evaluate("window.__results.answer")).click()
    left = await page.evaluate("document.getElementById('remaining').textContent")
    assert left and left == paragraph[60:]
    await type_slices(left)
    await page.get_by_role("button", name="Submit").click()
    result = await page.evaluate("window.__snapshot()")
    assert result["success"] and result["paused"] and result["in_flight"]
    assert 0 <= result["stop_latency_ms"] < 250 and 0 < result["typed_before_modal"] <= 60
    assert result["stop_ms"] < result["responded_ms"] < result["resume_ms"]
