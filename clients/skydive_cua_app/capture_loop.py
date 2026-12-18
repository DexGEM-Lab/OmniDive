"""Independent capture with a single replaceable slot and region revisions."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import replace

from skydive_clients.capture import Capture, Frame

from .region import Rect, Region


class LatestCapture:
    def __init__(self, factory: Callable[[Rect], Capture], region: Region) -> None:
        self.factory, self.region = factory, region
        self.replaced = 0
        self._slot: tuple[Frame, int] | None = None
        self._ready = asyncio.Event()
        self._finished = False
        self._producing = True
        self._pause_epoch = 0
        self._unpaused = asyncio.Event()
        self._unpaused.set()

    def pause(self) -> None:
        self._producing = False
        self._pause_epoch += 1
        self._slot = None
        self._unpaused.clear()

    def resume(self) -> None:
        self._producing = True
        self._unpaused.set()

    async def produce(self) -> None:
        frame_id = 0
        source: AsyncIterator[Frame] | None = None
        revision = -1

        async def close() -> None:
            if closer := getattr(source, "aclose", None):
                await closer()

        try:
            while True:
                await self._unpaused.wait()
                epoch = self._pause_epoch
                target = await self.region.refresh()
                if target is None:
                    if source is not None:
                        await close()
                        source = None
                    await asyncio.sleep(0.25)
                    continue
                if revision != self.region.revision or source is None:
                    await close()
                    source = aiter(self.factory(target.rect))
                    revision = self.region.revision
                try:
                    frame = await anext(source)
                except StopAsyncIteration:
                    return
                except Exception:
                    await self.region.refresh()
                    if revision != self.region.revision:
                        continue  # For example, a window moved out of the old grab rect.
                    raise
                await self.region.refresh()
                if revision != self.region.revision or epoch != self._pause_epoch or not self._producing:
                    continue
                frame_id += 1
                self.replaced += self._slot is not None
                self._slot = replace(frame, frame_id=frame_id), revision
                self._ready.set()
        finally:
            self._finished = True
            self._ready.set()
            await close()

    async def __aiter__(self) -> AsyncIterator[Frame]:
        while True:
            await self._ready.wait()
            slot, self._slot = self._slot, None
            self._ready.clear()
            if slot is not None and self._producing:
                frame, revision = slot
                if revision == self.region.revision:
                    # No event loop yield between recording this and starting the send.
                    self.region.sent(frame, revision)
                    yield frame
            if self._finished and self._slot is None:
                return
