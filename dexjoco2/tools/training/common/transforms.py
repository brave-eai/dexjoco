"""Wrist coordinates, matrix-column rotation 6D and quaternion conversions."""

import numpy as np


def world_from_midpoint(right_base, left_base):
    """Build the Z-up FLU frame at the midpoint of the two panda_link0 origins."""
    bases = np.asarray([right_base, left_base], dtype=np.float64)
    if bases.shape != (2, 4, 4) or not np.isfinite(bases).all():
        raise ValueError("Expected two finite 4x4 world_from_base matrices")
    rotations = bases[:, :3, :3]
    if (not np.allclose(bases[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-5, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-5, rtol=0)):
        raise ValueError("Invalid rigid world_from_base transform")
    right, left = bases[:, :3, 3]
    y = left - right
    y[2] = 0
    separation = np.linalg.norm(y)
    if separation < 1e-6:
        raise ValueError("Base origins do not define a horizontal left direction")
    y /= separation
    z = np.array([0., 0., 1.])
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    frame[:3, 3] = (right + left) / 2
    return frame


def transform_wrist6d(pose, world_from_center, *, to_world=False):
    """Transform wrist xyz and both rotation columns. Supports batches of poses."""
    if world_from_center is None:
        raise ValueError("Midpoint wrist representation requires the two base poses")
    rotation = world_from_center[:3, :3]
    origin = world_from_center[:3, 3]
    axes = pose[..., 3:].reshape(pose.shape[:-1] + (2, 3))
    if to_world:
        xyz = pose[..., :3] @ rotation.T + origin
        axes = axes @ rotation.T
    else:
        xyz = (pose[..., :3] - origin) @ rotation
        axes = axes @ rotation
    return np.concatenate((xyz, axes.reshape(pose.shape[:-1] + (6,))), axis=-1)


def quaternion_to_rotation6d(quaternion):
    """Represent a wxyz quaternion by the first two rotation-matrix columns."""
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape[-1] != 4 or not np.isfinite(q).all():
        raise ValueError("Expected finite wxyz quaternions")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Zero wrist quaternion")
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y + w * z),
            2 * (x * z - w * y),
            2 * (x * y - w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z + w * x),
        ),
        axis=-1,
    )


def rotation6d_to_quaternion(rotation6d):
    """Project predicted 6D axes onto SO(3), then return wxyz."""
    r = np.asarray(rotation6d, dtype=np.float64)
    if r.shape[-1] != 6 or not np.isfinite(r).all():
        raise ValueError("Expected finite 6D wrist rotations")
    a, b = r[..., :3], r[..., 3:]
    a_norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(a_norm < 1e-8):
        raise ValueError("Degenerate first rotation axis")
    a = a / a_norm
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b_norm = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(b_norm < 1e-8):
        raise ValueError("Degenerate second rotation axis")
    b = b / b_norm
    matrix = np.stack((a, b, np.cross(a, b)), axis=-1)
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat()
    return xyzw[:, [3, 0, 1, 2]].reshape(r.shape[:-1] + (4,))


def pose_to_rotation6d(pose):
    p = np.asarray(pose, dtype=np.float64)
    if p.shape[-1] != 7 or not np.isfinite(p).all():
        raise ValueError("Expected finite xyz+wxyz wrist poses")
    return np.concatenate((p[..., :3], quaternion_to_rotation6d(p[..., 3:7])), axis=-1)


def action_to_rotation6d(action):
    a = np.asarray(action, dtype=np.float64)
    if a.shape[-1] != 29 or not np.isfinite(a).all():
        raise ValueError("Expected finite xyz+wxyz+22-joint actions")
    return np.concatenate((pose_to_rotation6d(a[..., :7]), a[..., 7:]), axis=-1)


def action_from_rotation6d(action):
    a = np.asarray(action, dtype=np.float64)
    if a.shape[-1] != 31 or not np.isfinite(a).all():
        raise ValueError("Expected finite xyz+rotation6d+22-joint actions")
    return np.concatenate((a[..., :3], rotation6d_to_quaternion(a[..., 3:9]), a[..., 9:]), axis=-1)
