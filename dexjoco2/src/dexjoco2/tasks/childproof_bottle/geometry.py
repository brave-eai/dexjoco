"""Task geometry and pose calculations."""

import math
import numpy as np
from scipy.spatial.transform import Rotation

from dexjoco2.simulation.poses import checked_pose as checked_pose


def rotation(pose):
    return Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]])


def relative_twist(body_pose, cap_pose, reference):
    """Swing/twist projection about bottle +Z, CCW viewed from above the cap."""
    q = ((rotation(body_pose).inv() * rotation(cap_pose)) * reference.inv()).as_quat()
    return 2 * math.atan2(q[2], q[3])


def angle_increment(previous, current):
    return (current - previous + math.pi) % (2 * math.pi) - math.pi
