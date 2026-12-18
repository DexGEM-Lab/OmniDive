"""Interactive window picker for OmniDive CUA (Tk GUI with click-to-select and terminal fallback)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import sys
from typing import Any

from .region import Rect

PICK_GUI_TIMEOUT = 90.0  # Seconds an unused Tk dialog lingers before the terminal list takes over.


class TkTimeout(Exception):
    """The Tk picker dialog was not used within its allotted time."""


@dataclass(frozen=True)
class WindowChoice:
    window: int
    title: str
    rect: Rect
    owner: str = ""
    pid: int | None = None

    def label(self) -> str:
        head = f"{self.owner} — {self.title}" if self.owner and self.owner != self.title else self.title
        return f"{head} ({self.rect.width}x{self.rect.height})"


def _pick_tk(desktop: Any, display: str | None) -> WindowChoice | None:
    import tkinter as tk
    from tkinter import ttk

    selected: list[WindowChoice] = []
    choices: list[WindowChoice] = list(desktop.list_windows())
    can_click = callable(getattr(desktop, "select_window_click", None))
    if not choices and not can_click:
        raise ValueError("no visible windows available to pick")

    root = tk.Tk(screenName=display, className="OmniDiveCUA")
    root.title("OmniDive Window Picker")
    root.attributes("-topmost", True)
    root.update_idletasks()
    root.lift()
    root.focus_force()
    try:
        from AppKit import NSApplication

        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    except Exception:
        pass  # Not macOS, or the bridge refused; -topmost still floats the dialog.
    timed_out: list[bool] = []

    def on_timeout() -> None:
        timed_out.append(True)
        root.destroy()

    root.after(int(PICK_GUI_TIMEOUT * 1000), on_timeout)
    frame = ttk.Frame(root, padding=12)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Choose a window for OmniDive CUA to observe and control:").pack(anchor="w", pady=(0, 6))

    listbox = tk.Listbox(frame, width=64, height=min(12, max(5, len(choices))), exportselection=False)
    listbox.pack(fill="both", expand=True)

    def populate() -> None:
        listbox.delete(0, "end")
        for item in choices:
            listbox.insert("end", item.label())
        if choices:
            listbox.selection_set(0)
            listbox.activate(0)

    def refresh() -> None:
        choices[:] = list(desktop.list_windows())
        populate()

    def confirm(_event: object = None) -> None:
        idx = listbox.curselection()
        if idx and 0 <= idx[0] < len(choices):
            selected.append(choices[idx[0]])
            root.destroy()

    def click_pick() -> None:
        root.withdraw()
        root.update_idletasks()
        try:
            picked = desktop.select_window_click()
        except Exception:
            picked = None
        if picked is not None:
            selected.append(picked)
            root.destroy()
            return
        root.deiconify()
        refresh()

    populate()
    listbox.bind("<Double-Button-1>", confirm)
    root.bind("<Return>", confirm)
    root.bind("<Escape>", lambda _e: root.destroy())

    bar = ttk.Frame(frame)
    bar.pack(fill="x", pady=(10, 0))
    if can_click:
        ttk.Button(bar, text="Click a window…", command=click_pick).pack(side="left")
    ttk.Button(bar, text="Refresh", command=refresh).pack(side="left", padx=(6 if can_click else 0, 0))
    ttk.Button(bar, text="Cancel", command=root.destroy).pack(side="right")
    ttk.Button(bar, text="Use selected", command=confirm).pack(side="right", padx=(0, 6))

    listbox.focus_set()
    root.mainloop()
    if timed_out:
        raise TkTimeout(f"window picker dialog unused for {PICK_GUI_TIMEOUT:g}s")
    return selected[0] if selected else None


def _pick_tty(choices: list[WindowChoice], *, input_fn: Callable[[str], str] = input,
              output: Any = None) -> WindowChoice:
    if not choices:
        raise ValueError("no visible windows available to pick")
    stream = sys.stderr if output is None else output
    print("Available windows:", file=stream)
    for index, item in enumerate(choices, start=1):
        print(f"  [{index}] {item.label()}", file=stream)
    raw = input_fn(f"Select window [1-{len(choices)}]: ").strip()
    if not raw.isdigit() or not (1 <= int(raw) <= len(choices)):
        raise ValueError("window selection cancelled or invalid")
    return choices[int(raw) - 1]


def pick_window(desktop: Any, *, display: str | None = None, prefer_gui: bool = True,
                input_fn: Callable[[str], str] = input, output: Any = None) -> WindowChoice:
    """Select an onscreen window via Tk dialog (or X11 click), falling back to a
    numbered terminal list — automatically when Tk is unavailable or the dialog
    sits unused past the timeout."""
    if prefer_gui:
        try:
            picked = _pick_tk(desktop, display)
        except TkTimeout:
            print("omnidive-cua: window picker dialog unused; switching to the terminal list",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            if not isinstance(exc, (ImportError, RuntimeError)) and type(exc).__name__ != "TclError":
                raise
        else:
            if picked is None:
                raise ValueError("window selection cancelled")
            return picked
    if input_fn is input and not sys.stdin.isatty():
        raise ValueError("interactive window picker requires Tk or an interactive terminal")
    return _pick_tty(list(desktop.list_windows()), input_fn=input_fn, output=output)
