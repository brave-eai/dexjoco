"""Object poses used by task geometry and live PhysX observations."""
import numpy as np


OBJECT_QUATERNION_TOLERANCE = 1e-4
_NORMALIZE_ABOVE = 8e-7


class InvalidMeasuredPose(ValueError):
    """A live simulator measurement is unusable for this episode."""


def normalize_object_poses(value):
    """Check xyz+wxyz poses and remove small norm drift without modifying the source."""
    poses = np.array(value, dtype=np.float64, copy=True)
    if poses.shape[-1:] != (7,):
        raise ValueError(f'Invalid object pose shape: {poses.shape}')
    if not np.isfinite(poses).all():
        raise ValueError('Nonfinite object pose')
    quaternion = poses[..., 3:]
    norm = np.linalg.norm(quaternion, axis=-1)
    error = np.abs(norm - 1.)
    if np.any(error > OBJECT_QUATERNION_TOLERANCE):
        raise ValueError(f'Invalid object orientation, quaternion norm: {norm}')
    # Preserve already valid measurements, including the sign of the quaternion.
    np.divide(quaternion, norm[..., None], out=quaternion, where=(error > _NORMALIZE_ABOVE)[..., None])
    return poses


def checked_pose(value):
    """Return one float64 pose for task geometry."""
    pose = normalize_object_poses(value)
    if pose.shape != (7,):
        raise ValueError(f'Expected a single object pose, got {pose.shape}')
    return pose


def measured_pose(value, path):
    """Keep simulator failures distinct from bad recipe or configuration inputs."""
    try:
        pose = checked_pose(value)
    except ValueError as exc:
        raise InvalidMeasuredPose(f'{path}: {exc}') from exc
    return pose.astype(np.float32) if np.asarray(value).dtype == np.float32 else pose


def read_object_pose(view, path, *, dtype=None):
    """Read the first body of a single-object Isaac view."""
    positions, orientations = view.get_world_poses()
    return measured_pose(np.concatenate((positions[0], orientations[0]), dtype=dtype), path)
