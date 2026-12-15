"""Action layout, robot frames and relative Vive motion without hardware."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexjoco2.control.actions import SIDES, step_ratio, validate_action
from dexjoco2.control.executor import ActionExecutor
from dexjoco2.control.hand import HandJointTargets
from dexjoco2.robots.panda_sharpa import (
    ARM_JOINTS, HAND_SLOTS, WristFrame, hand_joint_names, joint_columns,
    load_robot_profile, matrix_to_pose7, pose7_to_matrix,
)
from dexjoco2.teleop.vive import DeltaPoseMapper
from .helpers import action


@pytest.mark.parametrize('active', [('right',), ('right', 'left')])
def test_action_routes_wrist_then_fingers_and_holds_inactive_side(active):
    assert SIDES == ('right', 'left')
    runtime = SimpleNamespace(world=SimpleNamespace(get_physics_dt=lambda: 1 / 120))
    arms = {side: Mock(wrist_pose_matrix=lambda: np.eye(4), solve=Mock(return_value=None))
            for side in SIDES}
    hands = {side: Mock() for side in SIDES}
    executor = ActionExecutor(runtime, controllers=hands, arms=arms, active_sides=active)
    target = action(0)
    target[29:] = np.r_[.4, .3, .1, 0., 1., 0., 0., np.linspace(-.2, .3, 22)]
    executor.apply_request(dict(request_action=validate_action(target),
                                request_arm_update=[True, True], request_hand_blend=[1., 1.]))
    for side, row in zip(SIDES, target.reshape(2, 29)):
        if side in active:
            pos, quat = arms[side].solve.call_args.args
            np.testing.assert_array_equal(np.r_[pos, quat], row[:7])
            hands[side].apply.assert_called_once_with(dict(zip(hand_joint_names(side), row[7:])), 1.)
        else:
            arms[side].solve.assert_not_called()
            hands[side].apply.assert_called_once_with()


@pytest.mark.parametrize('fault', ['length', 'nan', 'right_quaternion', 'left_quaternion'])
def test_invalid_action(fault):
    target = action(0)
    if fault == 'length':
        target = target[:-1]
    elif fault == 'nan':
        target[9] = np.nan
    else:
        target[3 if fault == 'right_quaternion' else 32] = 0.
    with pytest.raises(ValueError):
        validate_action(target)


def test_control_cycle_requires_whole_physics_steps():
    assert step_ratio(120, 30) == 4
    with pytest.raises(ValueError):
        step_ratio(120, 50)


def transform(position=(.3, -.4, .9), angles=(.2, -.5, 1.1)):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
    matrix[:3, 3] = position
    return matrix


@pytest.mark.parametrize('side', SIDES)
def test_wrist_and_camera_world_pose_preserve_rotating_offset(side):
    frame = WristFrame.from_profile(side)
    links = np.stack([transform(), transform((-.2, .8, 1.2), (1., .4, -.7))])
    wrists = frame.to_wrist(links)
    np.testing.assert_allclose(wrists @ np.linalg.inv(frame.link7_to_wrist), links, atol=1e-12)
    poses = matrix_to_pose7(links)
    np.testing.assert_allclose(pose7_to_matrix(frame.pose_to_wrist(poses)), wrists, atol=1e-12)
    # A constant world translation would be wrong when link7 rotates.
    assert not np.allclose(wrists[:, :3, 3] - links[:, :3, 3], frame.link7_to_wrist[:3, 3])
    camera = np.asarray(load_robot_profile()['sides'][side]['link7_to_usd_wrist_camera'])
    np.testing.assert_allclose(wrists @ frame.wrist_to_camera(camera), links @ camera, atol=1e-12)


@pytest.mark.parametrize('side', SIDES)
def test_faas_order_preserves_each_named_joint_under_shuffled_dofs_and_limits(side):
    # Distinct values catch swapped axes; uniform angles cannot detect ordering bugs.
    hand_names = hand_joint_names(side)
    expected_slots = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26]
    assert [HAND_SLOTS[n.removeprefix(side + '_')] for n in hand_names] == expected_slots
    names = tuple(np.random.default_rng(4).permutation(ARM_JOINTS + hand_names))
    limits = np.column_stack((-np.linspace(.2, 1, 29), np.linspace(.3, 1.5, 29)))
    initial = np.linspace(-.05, .05, 29)
    targets = HandJointTargets.build(side, names, limits, initial)
    angles = dict(zip(hand_names, np.linspace(-2, 2, 22)))
    commands = targets.advance(angles, blend=.4)
    for index, name in enumerate(names):
        expected = initial[index]
        if name in angles:
            expected += .4 * (np.clip(angles[name], *limits[index]) - initial[index])
        assert commands[index] == pytest.approx(expected)
    arm, hand, slots = joint_columns(names, side)
    assert [names[i] for i in arm] == list(ARM_JOINTS)
    assert [names[i] for i in hand] == list(hand_names)
    np.testing.assert_array_equal(slots, expected_slots)


def test_relative_tracker_motion_uses_latched_wrist_axes():
    tracker = transform()
    wrist = transform((.2, .4, .7), (.3, .1, .8))
    axes = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    mapper = DeltaPoseMapper(1.5)
    mapper.enable(tracker, wrist, wrist_from_tracker_axes=axes)
    local = transform((.1, 0., 0.), (.3, 0., 0.))
    position, quaternion = mapper.target(tracker @ local)
    expected = np.eye(4)
    expected[:3, 3] = [0., .15, 0.]
    expected[:3, :3] = Rotation.from_euler('y', .3).as_matrix()
    np.testing.assert_allclose(pose7_to_matrix(np.r_[position, quaternion]), wrist @ expected, atol=1e-12)
