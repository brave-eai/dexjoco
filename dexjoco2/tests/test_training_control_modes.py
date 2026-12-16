"""Keep training control modes compatible with the native task registry."""
import json

import pytest

from dexjoco2.tasks import TASK_MAPPING
from tools.training.common.policy_contract import (
    HAND_FIRST, MIDPOINT_FRAME, MODES, ROTATION, read_contract, signature, validate_contract, wrist_names,
)


def test_training_modes_match_native_tasks():
    assert MODES == {spec.mode: spec.active_sides for spec in TASK_MAPPING.values()}


def test_left_only_rejected_before_dataset_access(tmp_path):
    with pytest.raises(ValueError, match='Unsupported control mode'):
        read_contract(tmp_path, 'single_left')


@pytest.mark.parametrize('mode', ['single_left', 'single_right', 'bimanual'])
def test_saved_left_only_contract_rejected_even_with_valid_signature(mode):
    contract = dict(control_mode=mode, sides=['left'])
    contract['signature'] = signature(contract)
    with pytest.raises(ValueError, match='Unsupported control mode|Control sides do not match'):
        validate_contract(contract)


@pytest.mark.parametrize('layout', [HAND_FIRST, 'wrists_then_hands'])
def test_bilateral_dataset_preserves_right_and_bimanual_views(tmp_path, layout):
    sides = ['right', 'left']
    right, left = [[f'{side}.joint_{i}' for i in range(22)] for side in sides]
    rw, lw = map(wrist_names, sides)
    if layout == HAND_FIRST:
        state = action = right + rw + left + lw
        frame = MIDPOINT_FRAME
    else:
        state = rw + lw + right + left
        action = rw + right + lw + left
        frame = 'absolute_world'
    report = dict(passed=True, rotation_6d_convention=ROTATION, selected_sides=sides,
                  task_name='childproof_bottle', state_layout=layout, action_pose_frame=frame,
                  state_pose_frame=frame, converted=[])
    (tmp_path / 'provenance').mkdir()
    (tmp_path / 'provenance/conversion_report.json').write_text(json.dumps(report))
    features = {
        'observation.state': dict(shape=[62], names=state),
        'action': dict(shape=[62], names=action),
    }
    for camera in ['ego', 'wrist_right', 'wrist_left']:
        features[f'observation.images.{camera}'] = dict(dtype='video', shape=[3, 240, 320])
    (tmp_path / 'meta').mkdir()
    (tmp_path / 'meta/info.json').write_text(json.dumps(dict(features=features, fps=30)))

    single = read_contract(tmp_path, 'single_right')
    validate_contract(single)
    assert single['dim'] == 31
    assert single['cameras'] == ['ego', 'wrist_right']
    assert [state[i] for i in single['indices']['observation.state']] == action[:31]
    assert single['indices']['action'] == list(range(31))

    both = read_contract(tmp_path, 'bimanual')
    validate_contract(both)
    assert both['dim'] == 62
    assert both['sides'] == sides
    assert both['cameras'] == ['ego', 'wrist_right', 'wrist_left']
    assert both['indices'] == {'observation.state': list(range(62)), 'action': list(range(62))}
