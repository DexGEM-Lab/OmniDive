"""Coalescing admission rules for cancel-and-replace policy streaming."""

from skydive.backends.coalescing import CoalescingPolicy, TriggerCoalescer


def run(policy, *, admitted_at, now, elapsed, remaining, delta=None, material=None):
    coalescer = TriggerCoalescer(policy)
    coalescer.admit(admitted_at)
    granted = coalescer.trigger(now, elapsed_ms=elapsed, remaining_ms=remaining,
                                state_delta_m=delta, material=material)
    return granted, coalescer


def test_material_rule_separates_the_scripted_jump_from_marginal_triggers():
    policy = CoalescingPolicy()
    assert policy.material(0.12) and policy.material(0.115)
    assert not policy.material(0.096) and not policy.material(0.093)


def test_nothing_in_flight_grants_immediately_and_counts_once():
    coalescer = TriggerCoalescer()
    assert coalescer.trigger(1000.0, remaining_ms=None, state_delta_m=0.12)
    assert coalescer.granted == 1 and coalescer.coalesced == 0
    assert coalescer.last_reason == 'idle'


def test_short_replacement_is_never_superseded():
    """A 121 ms replacement: every arrival time is refused by refractory or tail."""
    policy = CoalescingPolicy()
    for material in (False, True):
        for arrival in range(0, 121, 5):
            granted, coalescer = run(policy, admitted_at=1000.0, now=1000.0 + arrival,
                                     elapsed=float(arrival), remaining=121.0 - arrival,
                                     material=material)
            assert not granted, (material, arrival, coalescer.last_reason)
            assert coalescer.last_reason in ('refractory', 'replacement_almost_done')


def test_material_trigger_supersedes_a_long_replacement_once_past_refractory():
    policy = CoalescingPolicy()
    # 280 ms request, 150 ms elapsed: refractory passed, 130 ms left > tail 55 ms.
    granted, coalescer = run(policy, admitted_at=1000.0, now=1150.0, elapsed=150.0,
                             remaining=130.0, material=True)
    assert granted and coalescer.last_reason == 'material_trigger'
    granted, coalescer = run(policy, admitted_at=1000.0, now=1050.0, elapsed=50.0,
                             remaining=230.0, material=True)
    assert not granted and coalescer.last_reason == 'refractory'


def test_non_material_trigger_needs_age_and_full_reserve():
    policy = CoalescingPolicy()
    # too young for a non-material trigger
    granted, coalescer = run(policy, admitted_at=1000.0, now=1130.0, elapsed=130.0,
                             remaining=150.0, material=False)
    assert not granted and coalescer.last_reason == 'below_reserve'
    granted, coalescer = run(policy, admitted_at=1000.0, now=1125.0, elapsed=125.0,
                             remaining=155.0, material=False)
    assert granted and coalescer.last_reason == 'remaining_work'
    # a 400 ms request at 90 ms is young: refractory has passed only after 100 ms
    granted, coalescer = run(policy, admitted_at=1000.0, now=1110.0, elapsed=110.0,
                             remaining=290.0, material=False)
    assert not granted and coalescer.last_reason == 'replacement_too_young'


def test_tail_reserve_stops_a_late_material_trigger():
    policy = CoalescingPolicy()
    granted, coalescer = run(policy, admitted_at=1000.0, now=1240.0, elapsed=240.0,
                             remaining=40.0, material=True)
    assert not granted and coalescer.last_reason == 'replacement_almost_done'


def test_triggers_inside_the_refractory_coalesce_and_fire_once_afterwards():
    coalescer = TriggerCoalescer()
    coalescer.admit(1000.0)
    for tick in (25.0, 50.0, 75.0):   # a 50 ms burst of marginal triggers
        assert not coalescer.trigger(1000.0 + tick, elapsed_ms=tick, remaining_ms=280.0 - tick,
                                     state_delta_m=0.094)
    assert coalescer.pending and not coalescer.pending_material
    assert coalescer.coalesced == 3 and coalescer.granted == 0
    # A material trigger inside the same window upgrades the pending trigger.
    assert not coalescer.trigger(1085.0, elapsed_ms=85.0, remaining_ms=195.0, state_delta_m=0.12)
    assert coalescer.pending_material
    # Polling past the refractory acts on the coalesced trigger once.
    assert not coalescer.poll(1090.0, elapsed_ms=90.0, remaining_ms=190.0)
    assert coalescer.poll(1125.0, elapsed_ms=125.0, remaining_ms=155.0)
    assert coalescer.granted == 1 and not coalescer.pending
    assert not coalescer.poll(1130.0, elapsed_ms=130.0, remaining_ms=150.0)


def test_completion_drops_a_waiting_trigger_without_counting_a_supersession():
    coalescer = TriggerCoalescer()
    coalescer.admit(1000.0)
    assert not coalescer.trigger(1025.0, elapsed_ms=25.0, remaining_ms=90.0, material=True)
    assert coalescer.pending
    coalescer.complete()
    assert not coalescer.pending and coalescer.granted == 0
    assert not coalescer.poll(1200.0, elapsed_ms=200.0, remaining_ms=10.0)


def test_admission_resets_refractory_and_pending_state():
    coalescer = TriggerCoalescer()
    coalescer.admit(1000.0)
    assert not coalescer.trigger(1030.0, elapsed_ms=30.0, remaining_ms=250.0, material=True)
    coalescer.admit(1040.0)
    assert not coalescer.pending
    assert not coalescer.trigger(1100.0, elapsed_ms=60.0, remaining_ms=220.0, material=True)
    assert coalescer.trigger(1150.0, elapsed_ms=110.0, remaining_ms=170.0, material=True)
