"""Task geometry and pose calculations."""

import math
import numpy as np
from scipy.spatial.transform import Rotation


def rotation(pose):
    return Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]])


def checked_pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-5, rtol=0)):
        raise ValueError('Expected a finite XYZ + unit WXYZ pose')
    return pose.copy()


def relative_twist(body_pose, cap_pose, reference):
    """Swing/twist projection about bottle +Z, CCW viewed from above the cap."""
    q = ((rotation(body_pose).inv() * rotation(cap_pose)) * reference.inv()).as_quat()
    return 2 * math.atan2(q[2], q[3])


def angle_increment(previous, current):
    return (current - previous + math.pi) % (2 * math.pi) - math.pi
