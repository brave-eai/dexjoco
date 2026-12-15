"""Pre-action observations paired with one external target."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from dexjoco2.control.actions import (
    SIDES, validate_action
)
from .schema import COMMON_FIELDS

if TYPE_CHECKING:
    from dexjoco2.tasks.protocol import EpisodeTask


def freeze_sample(fields, images, depths=None):
    """Detach sensor buffers before any subsequent physics or rendering."""
    return tuple({k: np.array(v, copy=True) for k, v in values.items()}
                 for values in (fields, images, depths or {}))


def transition(sample, executor):
    """Complete the already-associated observation/target after execution."""
    fields, images, depths = sample
    action = validate_action(executor.action)
    count = executor.steps_executed
    if not 1 <= count <= executor.cycle_steps:
        raise ValueError('Transition needs a nonempty executed control cycle')
    fields.update(action=action,
                  arm_following_after_action=np.array([executor.arms[s].status == 'Following' for s in SIDES], dtype=bool))
    if executor.debug:
        if len(executor.history) != count:
            raise ValueError('Incomplete debug control history')
        controls = np.zeros((executor.cycle_steps, 2, 29), dtype=np.float64)
        controls[:count] = executor.history
        fields.update(physics_joint_command=controls, physics_step_count=np.int64(count))
    return fields, images, depths


def normalize_observed_object_pose(value):
    """Remove small PhysX quaternion norm drift at the observation boundary.

    Already valid float32 values stay unchanged. This is not a reader repair:
    malformed simulator poses still fail, and requested actions are untouched.
    """
    poses = np.asarray(value, dtype=np.float32).copy()
    if poses.shape[-1:] != (7,):
        raise ValueError('Invalid measured object pose shape')
    if not np.isfinite(poses).all():
        raise ValueError('Nonfinite measured object pose')
    quaternion = poses[..., 3:7].astype(np.float64)
    norm = np.linalg.norm(quaternion, axis=-1)
    if np.any(np.abs(norm - 1.) > 1e-5):
        raise ValueError('Invalid measured object orientation')
    drifted = np.abs(norm - 1.) > 8e-7
    poses[..., 3:7][drifted] = quaternion[drifted] / norm[drifted, None]
    return poses


def observation_fields(observation, session):
    """Convert task-internal link7 poses/native DOFs to the stored robot convention."""
    obs = dict(observation)
    state = obs.pop('state')
    fields = dict(obs)
    link7 = np.asarray(state['tcp_pose'], dtype=np.float64).reshape(2, 7)
    fields['wrist_pose'] = np.stack([session.arms[side].wrist_frame.pose_to_wrist(link7[i])
                                    for i, side in enumerate(SIDES)])
    for name, value in state.items():
        if name in ('tcp_pose', 'gripper_pose') or name.endswith('_ori_pose'):
            continue
        if name in fields:
            raise ValueError(f'Duplicate task observation: {name}')
        fields[name] = np.asarray(value).copy()
    if 'haptic_force' in fields:
        fields['haptic_force_candidate'] = fields.pop('haptic_force')
    for name in ('robot_joint_position', 'robot_joint_velocity'):
        if name in fields:
            values = np.asarray(fields[name])
            fields[name] = np.stack([values[i, np.r_[session.arms[side].targets.arm_indices,
                                                    session.arms[side].targets.hand_indices]]
                                     for i, side in enumerate(SIDES)])
    # Compute frame transforms in float64, then store measured observations
    # using their declared precision. Requests and controller targets are untouched.
    for name in fields:
        spec = COMMON_FIELDS.get(name)
        if spec is not None and spec.group == 'observation' and spec.dtype == 'float32':
            fields[name] = np.asarray(fields[name], dtype=np.float32)
    if 'object_pose' in fields:
        fields['object_pose'] = normalize_observed_object_pose(fields['object_pose'])
    return fields


def terminal_sample(fields, schema):
    """Freeze final state and time for replay validation, without sensor samples."""
    unknown = fields.keys() - schema.keys()
    if unknown:
        raise ValueError(f'Undeclared terminal sample fields: {sorted(unknown)}')
    return freeze_sample({name: value for name, value in fields.items() if schema[name].final}, {})


def pack_observation(task: EpisodeTask, session, *, timestamp, observation=None, debug=False):
    """Common pre-action task state and clocks, with optional candidate-feedback diagnostics."""
    fields = observation_fields(task.observe() if observation is None else observation, session)
    if not debug:
        fields.pop('haptic_force_candidate', None)
    sim = session.runtime.world.current_time
    fields.update(timestamp=np.float64(timestamp), sim_time=np.float64(sim))
    return fields


def initial_object_poses(task):
    """Capture immutable task reference poses once, independently of live object poses."""
    return {name.removesuffix('_ori_pose') + '_pose': np.asarray(value).tolist()
            for name, value in task.observe()['state'].items()
            if name.endswith('_ori_pose')}


def tactile_metadata(sensor, *, haptics_enabled=False, haptic_address=None):
    """Shared sensor and feedback semantics for collection and offline replay."""
    metadata = dict(tactile=dict(sensor.metadata) if sensor is not None else None,
                    haptics_enabled=haptics_enabled)
    if sensor is not None:
        metadata['haptic_force_candidate'] = 'debug only: computed candidate feedback force in N; does not imply publication'
    if haptics_enabled:
        metadata.update(haptic_address=haptic_address,
                        haptic_force_published='last protobuf force sent in N; valid only with finite haptic_publish_time; no delivery acknowledgement',
                        haptic_publish_time='host monotonic seconds, same clock as observation_pack_time; NaN before first publication')
    return metadata


def dataset_metadata(task, session):
    """One observation/action convention for collection and rendered replay."""
    from .schema import training_metadata
    from dexjoco2.robots.panda_sharpa import robot_frame_metadata
    return dict(task.collection_metadata(), **training_metadata(),
                robot_frames=robot_frame_metadata(session), initial_object_poses=initial_object_poses(task))
