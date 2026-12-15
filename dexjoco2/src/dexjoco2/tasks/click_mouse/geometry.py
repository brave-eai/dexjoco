"""Task geometry in object-relative coordinates."""
import numpy as np


def checked_pose(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all() or (not np.isclose(np.linalg.norm(value[3:]), 1.0, atol=1e-05, rtol=0)):
        raise ValueError('Expected a finite pose with a normalized wxyz quaternion')
    return value.copy()

def rotation_wxyz(value):
    w, x, y, z = value
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def footprint_inside(points, pad_lower, pad_upper, tolerance=0.0, corner_radius=0.0):
    """Every enclosing point must fit, including separately moving buttons."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or (not len(points)) or (not np.isfinite(points).all()):
        raise ValueError('Expected finite mouse geometry points')
    lo, hi = (np.asarray(pad_lower)[:2], np.asarray(pad_upper)[:2])
    if corner_radius > 0:
        center = (lo + hi) / 2
        inner = (hi - lo) / 2 - corner_radius
        distance = np.maximum(np.abs(points[:, :2] - center) - inner, 0)
        return bool(np.all(np.linalg.norm(distance, axis=1) <= corner_radius + tolerance))
    return bool(np.all(points[:, :2] >= lo - tolerance) and np.all(points[:, :2] <= hi + tolerance))
