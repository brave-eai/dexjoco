"""Task geometry and pose calculations."""

import math
import numpy as np

from dexjoco2.simulation.poses import checked_pose


def rotation(pose):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]])


def clockwise_angle(fixture_pose, handle_pose, local_rotation0, local_rotation1):
    """+Y points into the lock: positive Y rotation is clockwise from the front."""
    from scipy.spatial.transform import Rotation
    a = rotation(fixture_pose) * Rotation.from_quat(local_rotation0[[1, 2, 3, 0]])
    b = rotation(handle_pose) * Rotation.from_quat(local_rotation1[[1, 2, 3, 0]])
    relative = (a.inv() * b).as_matrix()
    return math.degrees(math.atan2(relative[0, 2], relative[2, 2]))


def joint_errors(parent, child, anchor0, anchor1, axis):
    """Anchor separation and forbidden hinge tilt, independent of hinge travel."""
    parent, child = checked_pose(parent), checked_pose(child)
    a, b = rotation(parent), rotation(child)
    gap = np.linalg.norm(parent[:3]+a.apply(anchor0)-child[:3]-b.apply(anchor1))
    tilt = math.degrees(math.acos(float(np.clip(a.apply(axis) @ b.apply(axis), -1., 1.))))
    return float(gap), tilt
