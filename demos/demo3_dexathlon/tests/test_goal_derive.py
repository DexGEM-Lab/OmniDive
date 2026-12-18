"""Pure goal-derivation: instruction parsing, verb-agnostic, preset slot mapping."""
import pytest

from skydive.dexathlon.goal_derive import (
    derive_goal_spec,
    destination_from_container,
    parse_containment,
    spec_from_slots,
)

BANANA = {"id": "banana", "name": "yellow banana", "category": "object"}
BASKET = {"id": "basket", "asset_id": "basket", "name": "storage basket", "display_name": "storage basket",
          "category": "container", "pos": [-0.212, 0.144, 0.0966], "half_extents_xy": [0.0922, 0.0958],
          "center_offset_xy": [0.0024, -0.0021], "radius_xy": 0.1174, "z_min": 0.0, "z_top": 0.1512}
BOWL = {**BASKET, "id": "bowl", "name": "bowl", "display_name": "bowl", "pos": [0.088, 0.184, 0.025]}


@pytest.mark.parametrize('instruction', [
    'Pick up the yellow banana with the right hand and place it into the bamboo basket.',
    'put the banana in the basket',
    'Move the banana onto the basket.',
    'drop the banana inside the basket',
    'Place banana into basket.',
])
def test_parse_containment_verb_agnostic(instruction):
    target, container = parse_containment(instruction, [BANANA], [BASKET, BOWL])
    assert target['id'] == 'banana'
    assert container['id'] == 'basket'


def test_derive_goal_spec_matches_registered_shape():
    spec = derive_goal_spec('Place the banana into the basket.', [BANANA], [BASKET, BOWL])
    assert spec['target_slots'] == ['banana']
    assert spec['derived'] is True and spec['derived_source'] == 'instruction'
    dest = spec['oracle_spec']['destination']
    assert spec['oracle_spec']['eval_mode'] == 'place_destination'
    assert dest['slot'] == 'basket' and dest['en'] == 'storage basket'
    assert dest['xy'] == [-0.2096, 0.1419] and dest['z_rim'] == 0.1512
    assert destination_from_container(BASKET)['xy_radius'] == 0.1174


def test_ambiguous_instruction_yields_nothing():
    # A pick-and-hold instruction has no containment verb/preposition.
    assert parse_containment('Pick up the yellow banana and hold it steady.',
                             [BANANA], [BASKET]) == (None, None)
    assert derive_goal_spec('Pick up the yellow banana and hold it steady.',
                            [BANANA], [BASKET]) is None
    # No container in the live scene cannot form a placement goal.
    assert derive_goal_spec('Put the banana into the basket.', [BANANA], []) is None


def test_preset_slot_fallback():
    spec = spec_from_slots(['banana'], ['basket'], [BANANA], [BASKET, BOWL],
                           'Put the yellow banana into the basket.')
    assert spec is not None and spec['derived_source'] == 'preset_slots'
    assert spec['target_slots'] == ['banana']
    assert spec['oracle_spec']['destination']['slot'] == 'basket'
    assert spec_from_slots(['ghost'], ['basket'], [BANANA], [BASKET], 'goal') is None
