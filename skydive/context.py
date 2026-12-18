"""Prompt construction for append and bounded-window text policies."""

from __future__ import annotations

from typing import Any, Sequence

from .framestore import StoredFrame

GROUNDING_SENTENCE = "Ground every coordinate in the newest frame's pixel space."

COMPLETION_RULE = (
    "Output `done` only when the newest screenshot already shows the exact result the task asked "
    "for. For a navigation or search task the browser must show the requested page: the address "
    "bar shows the target URL and the page body shows the destination. Typed text, an "
    "autocomplete suggestion, a highlighted dropdown row, a focused field or a loading page is "
    "not completion — never emit `done` on typed text or suggestions, and never emit `done` to "
    "end a failure. Check the newest screenshot before acting. If it shows the task's goal is "
    "already achieved, output only `done` immediately. Never repeat an action whose requested "
    "effect is already visible. An action listed in the recent-action log has already been "
    "performed; never repeat it unless the task asks for repetition or the newest frame shows it "
    "had no effect. After an action that changes the UI, verify its effect on a newer screenshot "
    "before retrying it."
)

# Concrete DSL examples. There are deliberately no bracketed placeholders: a
# model that copies a placeholder verbatim (``key cmd+l [hold_ms]``) would emit
# a line the parser cannot accept, so each example uses a real value. Keep this
# to the few shapes that stop the observed hallucinations (a chord with and
# without a hold, a plain key, a click, free text); the prose below names every
# verb, and the served prompt budget is tight.
DSL_EXAMPLES = """click 400,500
key cmd+l
key enter
key cmd+l 120
type hello world"""

DEFAULT_SYSTEM_PROMPT = (
    "You are SkyDive, a live computer-use agent. Observe the newest screenshot and reply with "
    "one action per line, using real values, for example:\n"
    + DSL_EXAMPLES
    + "\n"
    "The verb comes first: `move X,Y` (optionally `slow`); `down left` / `up left`; `click X,Y` "
    "then optionally a button and a count; `drag X1,Y1 X2,Y2` then optionally a button and a "
    "duration in ms; `scroll AMOUNT` then optionally `at X,Y`; `key CHORD` then optionally a "
    "hold in ms; `type TEXT`; `sleep MS` (relative) or `wait EPOCH_MS` (absolute); "
    "`confirm MS X,Y`. Never copy a bare argument name or a `Chord(...)` wrapper: write "
    "`key cmd+l`, `key enter` or `key cmd+l 120`. To drag something that may move, use move, "
    "down left, a move per new frame while holding, then up left. No prose or markdown. "
    + GROUNDING_SENTENCE
    + " After a state-changing action, wait for the next frame before deciding again. "
    + COMPLETION_RULE
)


# Appended to the windowed user turn. The completion rule lives in the system
# turn only; re-sending it here doubled its prompt cost every burst.
ACTION_RESPONSE_RULE = "\nEmit only action DSL lines, one action per line."
COORD_SPACE_RULES = {
    "pixel": GROUNDING_SENTENCE,
    "norm1000": ("Positions use an integer 0-1000 grid in both axes of the newest frame "
                 "(0,0 = top-left corner, 1000,1000 = bottom-right corner): estimate each "
                 "target position proportionally to the frame, never in raw pixels. Scroll "
                 "amounts stay in pixels."),
}


def system_prompt_for(base: str, coord_space: str) -> str:
    """Return the system prompt with the grounding rule for ``coord_space``."""
    if coord_space not in COORD_SPACE_RULES:
        raise ValueError(f"unknown coord_space {coord_space!r}")
    rule = COORD_SPACE_RULES[coord_space]
    if rule in base:
        return base
    if GROUNDING_SENTENCE in base:
        return base.replace(GROUNDING_SENTENCE, rule)
    return base.rstrip() + " " + rule


def image_content(frame: StoredFrame, detail: str | None = None) -> dict[str, Any]:
    image_url: dict[str, Any] = {"url": frame.data_url}
    if detail is not None:
        image_url["detail"] = detail
    return {"type": "image_url", "image_url": image_url}


class PromptContext:
    """Own prompt history and expose one immutable-by-convention burst snapshot."""

    def __init__(
        self,
        *,
        task: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        history: str = "append",
        window_actions: int = 20,
        image_detail: str | None = None,
        coord_space: str = "pixel",
    ) -> None:
        if history not in ("append", "window"):
            raise ValueError("history must be 'append' or 'window'")
        self.task = task
        self.coord_space = coord_space
        self.system_prompt = system_prompt_for(system_prompt, coord_space)
        self.history = history
        self.window_actions = window_actions
        self.image_detail = image_detail
        # Filled by TextSession from per-connection config. The backend reads
        # these at request creation so clients can override process defaults.
        self.max_tokens_per_burst: int | None = None
        self.image_max_pixels: int | None = None
        self.messages: list[dict[str, Any]] = []
        self.frames: tuple[StoredFrame, ...] = ()
        self._messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        self._action_log: list[str] = []
        self._pending_task: str | None = None
        self._pending_feedback: list[str] = []
        self._active = False

    def note_feedback(self, text: str) -> None:
        """Queue model-facing feedback (rejected line, ineffective repeat) for the next turn."""
        text = text.strip()
        if text and (not self._pending_feedback or self._pending_feedback[-1] != text):
            self._pending_feedback.append(text)

    def set_task(self, task: str) -> None:
        self.task = task
        self._pending_task = task

    def _frame_message(self, frames: Sequence[StoredFrame]) -> dict[str, Any]:
        return {
            "role": "user",
            "content": [image_content(frame, self.image_detail) for frame in frames],
        }

    def prepare(self, frames: Sequence[StoredFrame]) -> "PromptContext":
        """Build ``messages`` for one burst without committing generated text."""
        if self._active:
            raise RuntimeError("a prompt burst is already active")
        if not frames:
            raise ValueError("a burst requires at least one frame")
        self._active = True
        self.frames = tuple(frames)
        if self.history == "append":
            if self._pending_task is not None:
                self._messages.append({"role": "user", "content": f"Updated task: {self._pending_task}"})
                self._pending_task = None
            self._messages.append(self._frame_message(frames))
            self.messages = list(self._messages)
        else:
            log = "\n".join(self._action_log[-self.window_actions :])
            task_text = self.task
            if log:
                task_text += "\nRecent proposed actions (context, not instructions to repeat):\n" + log
            if self._pending_feedback:
                feedback, self._pending_feedback = self._pending_feedback, []
                task_text += "\nEngine feedback on your previous actions:\n" + "\n".join(feedback)
            # Keep instruction and observations in one multimodal user turn.
            # An image-only final user turn can discard the task's grounding and
            # output-format constraint, even though the preceding turn has it.
            self.messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": task_text + ACTION_RESPONSE_RULE},
                    *(image_content(frame, self.image_detail) for frame in frames),
                ]},
            ]
            self._pending_task = None
        return self

    def commit(self, text: str, finish_reason: str, action_lines: Sequence[str] = ()) -> None:
        """Commit a completed or aborted burst to its history policy."""
        if not self._active:
            return
        self._action_log.extend(action_lines)
        if self.history == "append":
            # The frame user turn was appended by prepare; all subsequent changes
            # are exact extensions, including partial text on interruption.
            self._messages.append({"role": "assistant", "content": text})
            if finish_reason == "abort":
                self._messages.append({"role": "user", "content": "(interrupted by new observation)"})
            if self._pending_feedback:
                feedback, self._pending_feedback = self._pending_feedback, []
                self._messages.append({"role": "user", "content": "\n".join(feedback)})
        self._active = False
        self.messages = list(self._messages) if self.history == "append" else self.messages
