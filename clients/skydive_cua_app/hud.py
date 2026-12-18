"""Small non-overlapping Tk console; all Tk operations use the main thread."""
from __future__ import annotations

import asyncio
from collections.abc import Callable

from .controls import Controls, Status
from .region import Rect


def hud_position(monitors: tuple[Rect, ...], target: Rect, size: tuple[int, int]) -> Rect | None:
    w, h = size
    for margin in (12, 0):
        for m in monitors:
            # Tk interprets negative offsets relative to the opposite edge: skip
            # those locations rather than claim placement we cannot guarantee.
            if m.width < w + 2 * margin or m.height < h + 2 * margin:
                continue
            for x, y in ((target.right + margin, m.y + margin), (target.x - w - margin, m.y + margin),
                         (m.x + margin, target.bottom + margin), (m.x + margin, target.y - h - margin),
                         (m.x + margin, m.y + margin), (m.right - w - margin, m.bottom - h - margin)):
                box = Rect(x, y, w, h)
                if x >= 0 and y >= 0 and m.encloses(box) and not target.overlaps(box):
                    return box
    return None


def open_hud(controls: Controls, status: Status, task: str, monitors: tuple[Rect, ...],
             display: str | None, warn: Callable[[str], None]) -> HUD | None:
    try:
        return HUD(controls, status, task, monitors, display, warn)
    except Exception as exc:
        if not isinstance(exc, (ImportError, RuntimeError)) and type(exc).__name__ != "TclError":
            raise
        warn(f"HUD unavailable ({exc}); use STOP file or Ctrl-C")
        return None


class HUD:
    def __init__(self, controls: Controls, status: Status, task: str, monitors: tuple[Rect, ...],
                 display: str | None, warn: Callable[[str], None]) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.controls, self.status, self.monitors, self.warn = controls, status, monitors, warn
        self.rect: Rect | None = None
        self.root = root = tk.Tk(screenName=display, className="OmniDiveCUA")
        root.withdraw()
        root.title("OmniDive CUA")
        root.overrideredirect(True)  # Do not let a tiling WM reposition into the region.
        root.attributes("-topmost", True)
        root.protocol("WM_DELETE_WINDOW", lambda: controls.stop("hud_stop"))
        shell = ttk.Frame(root, padding=8, relief="solid")
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="OmniDive CUA").pack(anchor="w")
        self.line = ttk.Label(shell, width=51)
        self.line.pack(anchor="w")
        prompt = tk.Text(shell, width=48, height=2, wrap="word", takefocus=False)
        prompt.insert("1.0", task)
        prompt.config(state="disabled")
        prompt.pack(fill="x")
        self.actions = tk.Listbox(shell, width=51, height=5, takefocus=False)
        self.actions.pack(fill="both", expand=True)
        self.streaming = ttk.Label(shell, width=51)
        self.streaming.pack(anchor="w")
        buttons = ttk.Frame(shell)
        buttons.pack(anchor="e")
        self.pause = ttk.Button(buttons, text="Pause", command=controls.pause)
        self.resume = ttk.Button(buttons, text="Resume", command=controls.resume)
        for button in (self.pause, self.resume,
                       ttk.Button(buttons, text="Stop", command=lambda: controls.stop("hud_stop"))):
            button.pack(side="left")
        root.update_idletasks()
        self.size = root.winfo_reqwidth(), root.winfo_reqheight()
        self._history: list[str] = []

    def place(self, target: Rect | None) -> None:
        root = self.root
        self.rect = None
        root.withdraw()
        if target is None:
            root.update_idletasks()
            return
        box = hud_position(self.monitors, target, self.size)
        if box is not None:
            root.geometry(f"{box.width}x{box.height}+{box.x}+{box.y}")
            root.deiconify()
            root.update_idletasks()
            actual = Rect(root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height())
            if not target.overlaps(actual) and any(m.encloses(actual) for m in self.monitors):
                self.rect = actual
                return
            root.withdraw()
        root.update_idletasks()
        self.warn(f"HUD hidden: no verified position outside capture region {target}; use STOP file or Ctrl-C")

    async def update(self) -> None:
        while True:
            self.line.config(text=self.status.text())
            self.pause.config(state="disabled" if self.controls.paused else "normal")
            self.resume.config(state="normal" if self.controls.paused else "disabled")
            history = [f"#{seq} {name} | {' '.join(delta.split())}" for seq, name, delta in self.status.actions]
            self.streaming.config(text="Streaming: " + " ".join(self.status.delta.split()) if self.status.delta else "")
            if history != self._history:
                self.actions.delete(0, "end")
                for item in history:
                    self.actions.insert("end", item)
                self._history = history
            self.root.update()
            await asyncio.sleep(0.05)

    def close(self) -> None:
        self.root.destroy()
