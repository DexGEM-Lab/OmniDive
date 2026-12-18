"""Receding chunks are indexed by the simulator tick at capture."""
from collections import deque
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('streamed_eval_alignment',
    Path(__file__).resolve().parents[2] / 'streamed_eval.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def chunk(align, horizon=8):
    stream = module.PolicyStream(None, None, horizon, 1500, align=align)
    stream.capture_steps[100] = 0
    event = {'first_executed_action_index': None, 'first_executed_action_step_age': None,
             'remaining_actions_on_first_execution': None, 'executed_actions': 0, 'fully_stale': False}
    stream.actions = deque((i, np.array([i]), 100, 123.0, event) for i in range(16))
    return stream, event


def test_streaming_defaults_to_elapsed_alignment():
    assert module.PolicyStream(None, None, 8, 1500).align == 'elapsed'


@pytest.mark.parametrize('align,index', [('zero', 0), ('elapsed', 10)])
def test_delayed_chunk_starts_at_requested_index(align, index):
    stream, event = chunk(align)
    action, captured, _ = stream.take_action(10)
    assert action.item() == index and captured == 100
    assert event['first_executed_action_index'] == index
    assert event['first_executed_action_step_age'] == 10
    assert event['remaining_actions_on_first_execution'] == 16-index


def test_elapsed_chunk_exhaustion_and_horizon():
    stream, event = chunk('elapsed')
    assert stream.take_action(16) is None
    assert stream.fully_stale == 1 and event['fully_stale'] and not stream.actions
    stream, event = chunk('elapsed', horizon=2)
    assert stream.take_action(10)[0].item() == 10
    assert stream.take_action(11)[0].item() == 11
    assert not stream.actions and event['executed_actions'] == 2


def test_elapsed_alignment_skips_ticks_that_pass_before_consumption():
    stream, _ = chunk('elapsed')
    assert stream.take_action(5)[0].item() == 5
    assert stream.take_action(8)[0].item() == 8


def test_auto_admission_requires_usable_younger_plan_and_existing_coverage():
    values=dict(elapsed_ms=100,inference_ms=280,drain_ms=20,old_age_ticks=8,
                fresh_age_ticks=0,coverage_ticks=8,horizon=8,restarted=False)
    assert module.auto_admission(**values)
    assert not module.auto_admission(**{**values,'coverage_ticks':5})
    assert not module.auto_admission(**{**values,'restarted':True})
    assert not module.auto_admission(**{**values,'old_age_ticks':0})
    assert not module.auto_admission(**{**values,'fresh_age_ticks':4})
    assert not module.auto_admission(**{**values,'elapsed_ms':270})


def test_plain_observations_never_invent_urgent_invalidations():
    stream=module.PolicyStream(None,None,8,1500)
    stream.observe({'agentview_image':np.zeros((2,2,3),dtype=np.uint8),
                    'robot0_eye_in_hand_image':np.zeros((2,2,3),dtype=np.uint8),'bowl_pos':np.zeros(3)},0)
    stream.observe({'agentview_image':np.zeros((2,2,3),dtype=np.uint8),
                    'robot0_eye_in_hand_image':np.zeros((2,2,3),dtype=np.uint8),'bowl_pos':np.ones(3)},1)
    assert not stream.urgent_pending


def test_visual_mask_assigns_whole_property_when_native_view_is_a_copy():
    from types import SimpleNamespace
    class Option:
        def __init__(self): self._groups=np.ones(6,dtype=np.uint8)
        @property
        def geomgroup(self): return self._groups.copy()
        @geomgroup.setter
        def geomgroup(self,value): self._groups=np.array(value,copy=True)
    option=Option()
    env=SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(_render_context_offscreen=SimpleNamespace(vopt=option))))
    module.configure_visual_geometries(env)
    assert list(option.geomgroup[:2]) == [0,1]


def test_issued_packet_survives_invalidation_and_is_not_relabelled():
    stream, event = chunk('elapsed')
    stream.packet_size = 4
    event['normalized_rows'] = [[float(i)]*10 for i in range(16)]
    stream.issue_packet(6)
    assert [x[0] for x in stream.committed_rows(7)] == [7,8,9]
    stream.actions.clear()
    for i in range(6,10):
        cmd, captured, _ = stream.take_committed(i)
        assert cmd.item() == i and captured == 100
    assert event['first_executed_action_step_age'] == 6
    assert event['executed_actions'] == 4
