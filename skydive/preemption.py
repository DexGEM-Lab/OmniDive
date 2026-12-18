"""Admission of automatic visual interrupts (explicit interrupts bypass this)."""

from __future__ import annotations


def remaining_decode_ms(
    budget: int,
    accepted: int | None,
    elapsed_decode_ms: float | None,
    ms_per_token: float,
    *,
    finished: bool = False,
) -> float:
    """Prefer accepted token IDs, not SSE chunk count (MTP chunks are variable).

    If the stream omits IDs, use time since first content, excluding prefill.
    A budget is an upper-bound forecast: early EOS may shorten the actual tail.
    """
    if finished:
        return 0.0
    if accepted is not None:
        consumed_ms = accepted * ms_per_token
    elif elapsed_decode_ms is not None:
        consumed_ms = ms_per_token + max(
            0.0, elapsed_decode_ms
        )  # at least the first token
    else:
        consumed_ms = 0.0  # No first token yet; do not count prefill as decode.
    return max(0.0, budget * ms_per_token - max(0.0, consumed_ms))


def admit_preemption(
    material: bool, remaining_ms: float, preempt_remaining_ms: float | None = None
) -> bool:
    """Materiality alone admits by default. A numeric cutoff refines that rule."""
    return material and (
        preempt_remaining_ms is None or remaining_ms > preempt_remaining_ms
    )
