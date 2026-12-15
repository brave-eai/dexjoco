"""Action layout, numeric conversions and controller snapshots; no device inputs."""
import numpy as np
from scipy.spatial.transform import Rotation

from dexjoco2.robots.panda_sharpa import SIDES

POSE_SIZE = 7
HAND_JOINT_COUNT = 22
ARM_JOINT_COUNT = 7
SIDE_ACTION_SIZE = POSE_SIZE + HAND_JOINT_COUNT
ACTION_SIZE = len(SIDES) * SIDE_ACTION_SIZE
REQUEST_FIELDS = {'request_action': (ACTION_SIZE,), 'request_arm_update': (2,),
                  'request_hand_blend': (2,), 'request_sim_time': ()}


def active_sides_for_mode(mode):
    if mode == 'single_right':
        return ('right',)
    if mode == 'bimanual':
        return SIDES
    raise ValueError(f'Unknown task operation mode: {mode!r}')


def step_ratio(physics_hz, frequency):
    ratio = physics_hz / frequency if frequency > 0 else np.nan
    if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), rtol=0, atol=1e-5):
        raise ValueError('Control frequencies must divide the physics frequency into integer steps')
    return round(ratio)


def validate_action(action):
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
        raise ValueError('Action must be a finite 58-dimensional target')
    if not np.allclose(np.linalg.norm(action.reshape(len(SIDES), SIDE_ACTION_SIZE)[:, 3:7], axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError('Action requires unit wxyz quaternions')
    return action.copy()


def matrix_pose(matrix):
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return np.concatenate((matrix[:3, 3], q[[3, 0, 1, 2]]))


def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float)
    matrix = np.eye(4)
    matrix[:3, 3] = pose[:3]
    matrix[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    return matrix


def control_request(session, previous_serials):
    """Exact controller inputs for the physical step about to run."""
    action, updated, blend = [], [], []
    for side in SIDES:
        arm, hand = session.arms[side], session.controllers[side]
        if arm.requested_action is None or hand.requested_angles is None:
            raise ValueError('No submitted controller request to record')
        action.extend(np.r_[arm.requested_action, hand.requested_angles])
        updated.append(arm.request_serial != previous_serials[side])
        blend.append(hand.requested_blend)
    return dict(request_action=np.asarray(action), request_arm_update=np.asarray(updated, dtype=bool),
                request_hand_blend=np.asarray(blend), request_sim_time=np.float64(session.runtime.world.current_time))


def joint_command(session):
    """Canonical right/left arm7+hand22 targets, after the controller write."""
    commands = []
    for side in SIDES:
        arm = session.arms[side]
        applied = np.asarray(arm.robot.get_applied_action().joint_positions, dtype=float)
        if applied.shape != arm.targets.positions.shape or not np.isfinite(applied).all():
            raise ValueError(f'{side}: incomplete applied articulation command')
        commands.append(np.concatenate((applied[arm.targets.arm_indices], applied[arm.targets.hand_indices])))
    return np.stack(commands)
