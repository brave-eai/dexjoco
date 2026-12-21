"""Task selection, recording fields and representative termination rules."""
import numpy as np
import pytest

from dexjoco2.data.samples import normalize_observed_object_pose
from dexjoco2.data.schema import episode_schema
from dexjoco2.simulation.poses import InvalidMeasuredPose, measured_pose
from dexjoco2.tasks import TASK_MAPPING, create_task_config, load_task, load_task_config
from dexjoco2.tasks.assembly.state import AssemblyTaskState
from dexjoco2.tasks.insert_usb.state import InsertUSBTaskState
from dexjoco2.tasks.unlock_phone.state import UnlockPhoneTaskState
from tools.training.common.policy_contract import MODES
from .helpers import task_fields

BIMANUAL = {
    'assembly', 'cabinet_retrieval', 'childproof_bottle', 'hanoi',
    'microwave_cook', 'photograph', 'unlock_phone',
}
SINGLE_RIGHT = {
    'card_swiping', 'click_mouse', 'fold_glasses', 'hammer_nail', 'insert_usb',
    'pick_bucket', 'pipette_transfer', 'power_screwdriving', 'safe_unlocking',
    'water_plant', 'weigh_boxes',
}
STANDING = {'cabinet_retrieval', 'power_screwdriving', 'safe_unlocking'}


def test_available_tasks():
    assert set(TASK_MAPPING) == BIMANUAL | SINGLE_RIGHT
    assert MODES == {spec.mode: spec.active_sides for spec in TASK_MAPPING.values()}


def test_task_and_recording_share_quaternion_tolerance():
    pose = np.array([0., 0., 0., 1.0001, 0., 0., 0.])
    expected = [0., 0., 0., 1., 0., 0., 0.]
    np.testing.assert_array_equal(measured_pose(pose, '/object'), expected)
    np.testing.assert_array_equal(normalize_observed_object_pose(pose[None])[0], expected)
    pose[3] = 1.00011
    with pytest.raises(InvalidMeasuredPose):
        measured_pose(pose, '/object')
    with pytest.raises(ValueError):
        normalize_observed_object_pose(pose[None])


@pytest.mark.parametrize('name', TASK_MAPPING)
def test_task_entry_and_operation_mode(name):
    scene, env = load_task(name)
    assert scene == load_task_config(name).SCENE_PATH
    assert scene.is_file() and scene.parent.name == env.task_name == name
    spec = TASK_MAPPING[name]
    assert spec.active_sides == (('right', 'left') if name in BIMANUAL else ('right',))
    assert spec.posture == ('standing' if name in STANDING else 'seated')


@pytest.mark.parametrize('name', TASK_MAPPING)
@pytest.mark.parametrize('enabled', [True, False])
def test_task_tactile_switch(name, enabled):
    config = create_task_config(name, enable_tactile=enabled)
    assert config.enable_tactile is enabled
    assert config.tactile_method == 'tacmap_li'


@pytest.mark.parametrize('name', TASK_MAPPING)
def test_recorded_state_and_replay_fields(name):
    config = load_task_config(name)
    schema = episode_schema({'task_name': name}, **task_fields(name))
    assert schema['action'].shape == (58,) and not schema['action'].final
    assert schema['wrist_pose'].shape == (2, 7)
    assert schema['robot_joint_position'].shape == schema['robot_joint_velocity'].shape == (2, 29)
    assert config.REPLAY_TOLERANCES.keys() <= config.DATA_FIELDS.keys()
    assert config.REPLAY_TOLERANCES
    for field, tolerance in config.REPLAY_TOLERANCES.items():
        assert schema[field].required and schema[field].final
        assert np.isfinite(tolerance).all() and np.all(np.asarray(tolerance) >= 0)


def test_usb_requires_contact_then_sustained_alignment():
    config = create_task_config('insert_usb', enable_tactile=False)
    state = InsertUSBTaskState(config)
    state.advance(config.success_duration, bottom_contact=False, aligned=True)
    assert not state.done
    state.advance(config.success_duration / 2, bottom_contact=True, aligned=True)
    assert not state.done
    state.advance(config.success_duration / 2, bottom_contact=False, aligned=True)
    assert state.done and state.succeed and not state.truncated
    state.advance(1 / 120, bottom_contact=False, aligned=False)
    assert state.succeed


def test_usb_timeout_is_terminal():
    config = create_task_config('insert_usb', enable_tactile=False)
    state = InsertUSBTaskState(config)
    state.advance(config.time_limit, bottom_contact=False, aligned=False)
    state.advance(config.success_duration, bottom_contact=True, aligned=True)
    assert state.done and state.truncated and not state.succeed


def test_assembly_requires_lifting_separate_parts_before_insertion():
    config = create_task_config('assembly', enable_tactile=False)
    state = AssemblyTaskState(config)
    seated = dict(bottom_contact=True, aligned=True, both_lifted=True, insertion_depth=.05)
    state.advance(config.success_duration, **seated)
    assert not state.done
    state.advance(.01, bottom_contact=False, aligned=False, both_lifted=True, insertion_depth=0.)
    state.advance(config.success_duration, **seated)
    assert state.succeed and not state.truncated


def test_wrong_phone_digit_ends_attempt():
    state = UnlockPhoneTaskState(create_task_config('unlock_phone', enable_tactile=False))
    lifted = dict(lift_height=.03, upright_cosine=1.)
    state.advance(.01, **lifted, contacts=())
    state.advance(.03, **lifted, contacts=())
    state.advance(.01, **lifted, contacts=(9,))
    assert state.failed and state.done and not state.succeed
