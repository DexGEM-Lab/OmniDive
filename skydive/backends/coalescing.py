"""Coalescing admission for cancel-and-replace policy streaming.

A state-delta trigger may supersede an in-flight replacement only when the
replacement still has enough work left to be worth aborting, and never inside a
refractory window after the most recent admission. Triggers that cannot be acted
on immediately are coalesced into one pending trigger and re-evaluated on every
observation tick. A *material* trigger — a state change at least as large as the
modelled disturbance — may supersede a young replacement once it is past the
refractory and above the tail reserve; a non-material trigger must wait until the
replacement has run long enough and still has the full reserve left.

Round-3 rationale: in the closed-loop LIBERO runs, post-jump action age was
dominated by 50 ms false-trigger supersession storms and by the cancelled
parent's abort/worker exit, not by the replacement's own inference time, so a
125 ms inference saving was swamped. These rules keep a real disturbance urgent
while stopping a marginal trigger from aborting a replacement that is about to
finish anyway.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CoalescingPolicy:
    reserve_ms: float = 150.0        # non-material supersession needs this much work left
    tail_ms: float = 55.0            # a material trigger may supersede above this remaining
    min_age_ms: float = 120.0        # non-material triggers never supersede a younger request
    refractory_ms: float = 100.0     # coalesce every trigger this soon after an admission
    material_delta_m: float = 0.105  # state-delta magnitude that counts as a material change

    def material(self, state_delta_m: float) -> bool:
        return float(state_delta_m) >= self.material_delta_m


class TriggerCoalescer:
    """Arbitrate state-delta triggers against the in-flight request.

    ``admit`` marks the moment a request was accepted, ``trigger`` records a new
    trigger, ``complete`` marks that the in-flight request retired, and ``poll``
    re-evaluates a coalesced trigger on each control tick. ``elapsed_ms`` and
    ``remaining_ms`` describe the in-flight request from the controller's own
    estimate; ``remaining_ms is None`` means nothing is in flight.
    """

    def __init__(self, policy: CoalescingPolicy | None = None):
        self.policy = policy or CoalescingPolicy()
        self.admitted_ms: float | None = None
        self.pending = False
        self.pending_material = False
        self.coalesced = 0
        self.granted = 0
        self.superseded = 0
        self.last_reason: str | None = None

    def admit(self, now_ms: float) -> None:
        self.admitted_ms = float(now_ms)
        self.pending = False
        self.pending_material = False

    def complete(self) -> None:
        # The finished request will be followed by one conditioned on the current
        # observation, so a trigger that waited for it needs no supersession.
        self.pending = False
        self.pending_material = False

    def trigger(self, now_ms: float, *, elapsed_ms: float | None = None,
                remaining_ms: float | None = None, state_delta_m: float | None = None,
                material: bool | None = None) -> bool:
        if material is None:
            material = self.policy.material(0.0 if state_delta_m is None else state_delta_m)
        material = bool(material) or (self.pending and self.pending_material)
        allowed, reason = self._decide(now_ms, elapsed_ms, remaining_ms, material)
        self.last_reason = reason
        if allowed:
            self.pending = self.pending_material = False
            self.granted += 1
            self.superseded += reason != 'idle'
            return True
        self.pending, self.pending_material = True, material
        self.coalesced += 1
        return False

    def poll(self, now_ms: float, *, elapsed_ms: float | None = None,
             remaining_ms: float | None = None) -> bool:
        if not self.pending:
            return False
        allowed, reason = self._decide(now_ms, elapsed_ms, remaining_ms, self.pending_material)
        self.last_reason = reason
        if allowed:
            self.pending = self.pending_material = False
            self.granted += 1
            self.superseded += reason != 'idle'
            return True
        return False

    def _decide(self, now_ms: float, elapsed_ms: float | None,
                remaining_ms: float | None, material: bool) -> tuple[bool, str]:
        if remaining_ms is None:
            return True, 'idle'   # nothing to supersede: admit the fresh observation
        policy = self.policy
        since = float('inf') if self.admitted_ms is None else now_ms - self.admitted_ms
        if since < policy.refractory_ms:
            return False, 'refractory'
        if remaining_ms <= policy.tail_ms:
            return False, 'replacement_almost_done'
        if material:
            return True, 'material_trigger'
        if elapsed_ms is not None and elapsed_ms < policy.min_age_ms:
            return False, 'replacement_too_young'
        if remaining_ms <= policy.reserve_ms:
            return False, 'below_reserve'
        return True, 'remaining_work'
