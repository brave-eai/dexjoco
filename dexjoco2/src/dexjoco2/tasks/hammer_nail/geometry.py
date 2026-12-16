"""Task geometry in object-relative coordinates."""
import numpy as np

from dexjoco2.simulation.poses import OBJECT_QUATERNION_TOLERANCE, checked_pose as checked_pose


def rotation_wxyz(q):
    q = np.asarray(q, dtype=float)
    if (q.shape != (4,) or not np.isfinite(q).all()
            or not np.isclose(np.linalg.norm(q), 1., atol=OBJECT_QUATERNION_TOLERANCE, rtol=0)):
        raise ValueError('Expected a finite normalized wxyz quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
