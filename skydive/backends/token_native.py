"""Qwen4 native new-turn framing without rendering retained chat history."""
from __future__ import annotations

from typing import Any


class NativeSuffixEncoder:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.seed = [{"role": "user", "content": [{"type": "text", "text": "seed"}]}]
        self.seed_ids = self._render(self.seed)
        self.assistant = tokenizer.encode("x", add_special_tokens=False)
        # Native Qwen4 closes assistant messages with im_end. This is framing,
        # not decoded model output; the previous accepted output IDs own EOS.
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _render(self, messages: list[dict[str, Any]]) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )

    def delta(self, user: dict[str, Any], previous_output_id: int | None) -> list[int]:
        content = []
        for part in user["content"]:
            if part.get("type") == "image_url":
                content.append({"type": "image"})
            elif part.get("type") == "text":
                content.append({"type": "text", "text": part["text"]})
            else:
                raise ValueError("native suffix supports text and image parts")
        raw = self._render([
            *self.seed, {"role": "assistant", "content": "x"},
            {"role": "user", "content": content},
        ])
        prefix = self.seed_ids + self.assistant
        if raw[:len(prefix)] != prefix:
            raise ValueError("native tokenizer changed the constant framing prefix")
        suffix = raw[len(prefix):]
        if previous_output_id == self.im_end and suffix and suffix[0] == self.im_end:
            suffix = suffix[1:]
        return suffix
