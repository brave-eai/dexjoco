"""Task geometry in object-relative coordinates."""
import numpy as np


def rotation_wxyz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def checked_pose(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all() or (not np.isclose(np.linalg.norm(a[3:]), 1, rtol=0, atol=1e-05)):
        raise ValueError('Expected finite xyz + normalized wxyz pose')
    return a.copy()

def evaluate_framing(pose, corners, lens_position, horizontal_aperture, vertical_aperture, focal_length, margin=0.0, minimum_height=0.0, maximum_height=1.0):
    """Conservative projection of all eight subject bounds corners.

    Camera source local +Z is optical forward, +Y is image up. A camera facing
    away or enclosing the subject cannot pass. Bounds are normalized image xy.
    """
    pose = checked_pose(pose)
    points = (np.asarray(corners) - pose[:3]) @ rotation_wxyz(pose[3:]) - np.asarray(lens_position)
    if not np.isfinite(points).all():
        raise ValueError('Non-finite subject bounds')
    if np.any(points[:, 2] <= 0.005):
        return (False, np.array([-1.0, -1.0, -1.0, -1.0]))
    projected = points[:, :2] / points[:, 2:3] * [focal_length / horizontal_aperture, focal_length / vertical_aperture]
    projected[:, 0] *= -1
    projected += 0.5
    lo, hi = (projected.min(0), projected.max(0))
    height = hi[1] - lo[1]
    eps = 1e-09
    framed = bool(np.all(lo >= margin - eps) and np.all(hi <= 1 - margin + eps) and (minimum_height - eps <= height <= maximum_height + eps))
    return (framed, np.r_[lo, hi])
