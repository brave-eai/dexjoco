"""Panda-Sharpa frames and named joints shared by control and dataset exporters.

Transforms act on column vectors. Poses are meters and wxyz quaternions;
joint angles retain the robot's native radian signs and zero positions.
The canonical wrist has the hand_wrist origin but deliberately different axes
from the USD hand_wrist body. It is a right-handed frame on both hands.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ('right', 'left')
ARM_JOINTS = tuple(f'panda_joint{i}' for i in range(1, 8))
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
ARM_TIP_FRAME = 'panda_link7'
IK_FRAME = 'canonical_wrist'
BASE_FRAME = 'panda_link0'
WRIST_DEFINITION = ('origin at hand_wrist; canonical x=-flange Y, '
                    'y=flange X (palmward), z=flange Z (straight fingers)')
WRIST_ROTATION_IN_FLANGE = ((0., 1., 0.), (-1., 0., 0.), (0., 0., 1.))
DEFAULT_PROFILE = Path(__file__).with_name('panda_sharpa.json')

# Anatomical slots, NOT articulation/channel indices. This robot-specific
# mapping was supplied by the user; it is not the MANO 21-channel ordering.
SLOT_REFERENCE = 'Sharpa-to-FAAS mapping supplied by the user on 2026-10-29; thumb CMC FE=1, CMC AA=2, MCP FE=3, IP=4, MCP AA=26; pinky CMC=25; slot 27 unused'
HAND_SLOTS = {
    'thumb_CMC_FE': 1, 'thumb_CMC_AA': 2, 'thumb_MCP_FE': 3, 'thumb_IP': 4,
    'index_MCP_AA': 6, 'index_MCP_FE': 7, 'index_PIP': 8, 'index_DIP': 9,
    'middle_MCP_AA': 11, 'middle_MCP_FE': 12, 'middle_PIP': 13, 'middle_DIP': 14,
    'ring_MCP_AA': 16, 'ring_MCP_FE': 17, 'ring_PIP': 18, 'ring_DIP': 19,
    'pinky_MCP_AA': 21, 'pinky_MCP_FE': 22, 'pinky_PIP': 23, 'pinky_DIP': 24,
    'pinky_CMC': 25, 'thumb_MCP_AA': 26,
}


def hand_joint_names(side):
    if side not in SIDES:
        raise ValueError(f'Unknown hand side: {side}')
    return tuple(f'{side}_{name}' for name in sorted(HAND_SLOTS, key=HAND_SLOTS.get))


def joint_columns(names, side):
    """Indices into any articulation order, in arm7 + FAAS-sorted hand22 order."""
    names = tuple(names)
    hands = hand_joint_names(side)
    if len(names) != len(set(names)) or set(names) != set(ARM_JOINTS + hands):
        raise ValueError(f'{side}: robot_joint_names must describe exactly 7 Panda + 22 Sharpa joints')
    return ([names.index(name) for name in ARM_JOINTS],
            [names.index(name) for name in hands],
            np.array(sorted(HAND_SLOTS.values()), dtype=np.int32))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rigid(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape[-2:] != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[..., 3, :], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(np.swapaxes(matrix[..., :3, :3], -1, -2) @ matrix[..., :3, :3],
                               np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(np.linalg.det(matrix[..., :3, :3]), 1, atol=1e-6, rtol=0)):
        raise ValueError('Expected finite proper rigid transforms')
    return matrix


def pose7_to_matrix(poses):
    poses = np.asarray(poses, dtype=np.float64)
    if (poses.shape[-1:] != (7,) or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-6, rtol=0)):
        raise ValueError('Expected xyz+wxyz unit-quaternion poses')
    matrices = np.broadcast_to(np.eye(4), (*poses.shape[:-1], 4, 4)).copy()
    matrices[..., :3, 3] = poses[..., :3]
    matrices[..., :3, :3] = Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix().reshape(*poses.shape[:-1], 3, 3)
    return matrices


def matrix_to_pose7(matrices):
    matrices = rigid(matrices)
    quaternion = Rotation.from_matrix(matrices[..., :3, :3].reshape(-1, 3, 3)).as_quat()
    quaternion = quaternion[:, [3, 0, 1, 2]].reshape(*matrices.shape[:-2], 4)
    return np.concatenate((matrices[..., :3, 3], quaternion), axis=-1)


def load_robot_profile(path=DEFAULT_PROFILE):
    """Load the packaged offline calibration; no Isaac or external assets needed."""
    profile = json.loads(Path(path).read_text())
    if profile['hand_slots'] != HAND_SLOTS or profile['wrist_definition'] != WRIST_DEFINITION:
        raise ValueError('Robot profile does not match the named joint/wrist conventions')
    for side in SIDES:
        for key in ('link7_to_flange', 'flange_to_canonical_wrist',
                    'link7_to_canonical_wrist', 'link7_to_usd_wrist_camera'):
            rigid(profile['sides'][side][key])
        values = profile['sides'][side]
        if not np.allclose(np.asarray(values['link7_to_flange']) @ values['flange_to_canonical_wrist'],
                           values['link7_to_canonical_wrist'], atol=1e-8, rtol=0):
            raise ValueError(f'{side}: inconsistent wrist calibration chain')
    return profile


@dataclass(frozen=True)
class WristFrame:
    """Fixed link7-to-canonical-wrist transform for one loaded robot."""
    link7_to_wrist: np.ndarray

    def __post_init__(self):
        transform = rigid(self.link7_to_wrist).copy()
        if transform.shape != (4, 4):
            raise ValueError('Expected one fixed wrist transform')
        transform.setflags(write=False)
        object.__setattr__(self, 'link7_to_wrist', transform)

    @classmethod
    def from_profile(cls, side, profile=None):
        hand_joint_names(side)  # Validate side before indexing calibration.
        profile = load_robot_profile() if profile is None else profile
        return cls(profile['sides'][side]['link7_to_canonical_wrist'])

    @classmethod
    def from_body_poses(cls, link7_world, flange_world, hand_wrist_world):
        """Calibrate from loaded rigid bodies, including the actual fixed mount.

        Live control uses this calibration, not a potentially different offline
        asset snapshot. Only the hand_wrist origin is used, never its raw axes.
        """
        link7, flange, wrist = map(rigid, (link7_world, flange_world, hand_wrist_world))
        canonical = np.eye(4)
        canonical[:3, :3] = flange[:3, :3] @ WRIST_ROTATION_IN_FLANGE
        canonical[:3, 3] = wrist[:3, 3]
        return cls(np.linalg.inv(link7) @ canonical)

    def to_wrist(self, link7_world):
        return rigid(link7_world) @ self.link7_to_wrist

    def pose_to_wrist(self, link7_pose):
        return matrix_to_pose7(self.to_wrist(pose7_to_matrix(link7_pose)))

    def wrist_to_camera(self, link7_to_camera):
        return np.linalg.inv(self.link7_to_wrist) @ rigid(link7_to_camera)


def robot_frame_metadata(session):
    """Actual per-side calibration and base pose at the episode boundary."""
    return dict(reference_frame='world', quaternion_order='wxyz', position_units='m',
                wrist_definition=WRIST_DEFINITION, slot_reference=SLOT_REFERENCE,
                hand_slot_ids=sorted(HAND_SLOTS.values()),
                sides={side: session.arms[side].frame_metadata() for side in SIDES})


def validate_robot_frames(frames):
    """Require usable recorded base/mount transforms, without matching today's model."""
    for side in SIDES:
        for name in ('world_from_base', 'link7_to_canonical_wrist'):
            try:
                matrix = rigid(frames['sides'][side][name])
                if matrix.shape != (4, 4):
                    raise ValueError('Expected one fixed transform')
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Invalid robot_frames.{side}.{name}: {exc}') from exc
    return frames
