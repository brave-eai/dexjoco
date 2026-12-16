"""Exercise native task pose reads without starting Isaac Sim."""
from types import SimpleNamespace

import numpy as np
import pytest

from dexjoco2.control.actions import validate_action
from dexjoco2.control.executor import ExecutionInterrupted
from dexjoco2.data.samples import normalize_observed_object_pose
from dexjoco2.data.schema import COMMON_FIELDS, validate_fields
from dexjoco2.simulation.poses import InvalidMeasuredPose, checked_pose
from dexjoco2.tasks import TASK_MAPPING, load_task
from tools.training.common.sim.sim_worker import is_simulator_fault
from .helpers import action


@pytest.mark.parametrize('name', TASK_MAPPING)
def test_task_and_recording_use_the_same_measured_orientation(name):
    _, task_type = load_task(name)
    path = '/World/Body'
    xyz = np.array([[1., 2., 3.]], dtype=np.float32)
    quat = np.array([[-.5, .5, -.5, .5]], dtype=np.float32) * 1.00005
    original = quat.copy()
    view = SimpleNamespace(get_world_poses=lambda: (xyz, quat))
    task = SimpleNamespace(objects={path: view})
    if name == 'pipette_transfer':
        task.config = SimpleNamespace(pipettor_path='/World/Pipettor')
        task._objects = {path: (view, False)}

    pose = task_type._pose(task, path)
    np.testing.assert_array_equal(pose, [1., 2., 3., -.5, .5, -.5, .5])
    np.testing.assert_array_equal(quat, original)
    recorded = normalize_observed_object_pose(np.hstack((xyz, quat)))
    np.testing.assert_array_equal(recorded[0], pose)
    quat *= 1.0001
    with pytest.raises(InvalidMeasuredPose, match=path):
        task_type._pose(task, path)


@pytest.mark.parametrize('norm', [0.9999, 1.0001])
def test_pose_tolerance_is_inclusive_before_float32_storage(norm):
    pose = [1., 2., 3., norm, 0., 0., 0.]
    expected = [1., 2., 3., 1., 0., 0., 0.]
    np.testing.assert_array_equal(checked_pose(pose), expected)
    np.testing.assert_array_equal(normalize_observed_object_pose(pose), expected)


def test_normalize_only_drifted_rows_without_mutating_physx_buffers():
    values = np.array([[1., 2., 3., 1.0000005, 0., 0., 0.],
                       [4., 5., 6., 0., -.99995, 0., 0.]], dtype=np.float32)
    original = values.copy()
    result = normalize_observed_object_pose(values)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(values, original)
    np.testing.assert_array_equal(result[0], original[0])
    np.testing.assert_array_equal(result[1], [4., 5., 6., 0., -1., 0., 0.])


@pytest.mark.parametrize('norm', [0., 0.99989, 1.00011, np.nan, np.inf])
def test_invalid_object_orientations_fail_in_geometry_and_recording(norm):
    pose = [0., 0., 0., norm, 0., 0., 0.]
    with pytest.raises(ValueError):
        checked_pose(pose)
    with pytest.raises(ValueError):
        normalize_observed_object_pose([pose])


def test_articulation_link_reorders_xyzw_before_normalization():
    _, task_type = load_task('pipette_transfer')
    path = '/World/Pipettor'
    link = np.array([[[1., 2., 3., 0., 0., 0., -1.00005]]])
    physics = SimpleNamespace(get_link_transforms=lambda: link)
    obj = SimpleNamespace(_articulation_view=SimpleNamespace(_physics_view=physics))
    task = SimpleNamespace(config=SimpleNamespace(pipettor_path=path),
                           _objects={path: (obj, True)}, _body_index=0)
    np.testing.assert_array_equal(task_type._pose(task, path), [1., 2., 3., -1., 0., 0., 0.])


def test_live_tolerance_does_not_relax_actions_or_recorded_data():
    target = action(0)
    target[3] = 1.00005
    with pytest.raises(ValueError, match='unit wxyz'):
        validate_action(target)
    poses = np.array([[0., 0., 0., 1.00005, 0., 0., 0.]], dtype=np.float32)
    schema = {'object_pose': COMMON_FIELDS['object_pose']}
    with pytest.raises(ValueError, match='Invalid object_pose quaternion'):
        validate_fields({'object_pose': poses}, schema)
    validate_fields({'object_pose': normalize_observed_object_pose(poses)}, schema)


def test_worker_retries_live_pose_faults_but_not_configuration_errors_or_user_pauses():
    env = SimpleNamespace(native_task=SimpleNamespace(state=SimpleNamespace(physics_error='')))
    assert is_simulator_fault(InvalidMeasuredPose('bad orientation'), None)
    assert not is_simulator_fault(ValueError('invalid reset pose'), env)
    assert not is_simulator_fault(ExecutionInterrupted(), env)
    env.native_task.state.physics_error = 'invalid pipettor link orientation'
    assert is_simulator_fault(ExecutionInterrupted(), env)
