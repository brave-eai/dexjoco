"""Task geometry and pose calculations."""

import math
import numpy as np


def rotation_wxyz(quaternion):
    """Rotation matrix for a live RigidPrim quaternion, without Isaac imports."""
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('Expected a finite nonzero wxyz quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def insertion_geometry(position, quaternion, laptop_world, target_tip, tip_local, entrance, config):
    """Gate end-stop contact using the live USB and laptop poses.

    Only the authored plug orientation is accepted; a flipped plug is invalid.
    Geometric proximity alone never produces success; PhysX contact is required.
    Matrices here use column vectors (transpose Gf matrices when reading USD).
    """
    rotation = rotation_wxyz(quaternion)
    world_tip = np.asarray(position) + rotation @ tip_local
    laptop_rotation = laptop_world[:3, :3]
    local_tip = laptop_rotation.T @ (world_tip - laptop_world[:3, 3])
    error = local_tip - target_tip
    relative = laptop_rotation.T @ rotation
    angle = math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
    aligned = bool(np.isfinite(local_tip).all()
                   and abs(error[0]) <= config.lateral_tolerance
                   and abs(error[1]) <= config.depth_tolerance
                   and abs(error[2]) <= config.height_tolerance
                   and angle <= config.angle_tolerance_degrees)
    return dict(aligned=aligned, insertion_depth=float(local_tip[1] - entrance[1]),
                lateral_error=float(error[0]), depth_error=float(error[1]),
                height_error=float(error[2]), angle_error_degrees=angle), relative
