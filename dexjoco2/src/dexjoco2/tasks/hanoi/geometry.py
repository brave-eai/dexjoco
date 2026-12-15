"""Task geometry in object-relative coordinates."""
import math
import numpy as np


def checked_pose(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all() or (not np.isclose(np.linalg.norm(value[3:]), 1, atol=1e-05, rtol=0)):
        raise ValueError('Expected a finite pose with a normalized wxyz quaternion')
    return value.copy()

def rotation_wxyz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def outer_profile(points):
    """Measure the regular outer polygon at each height of the convex sectors."""
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite disk collider vertices')
    rings = []
    sides = None
    for z in np.unique(points[:, 2]):
        xy = points[points[:, 2] == z, :2]
        radii = np.linalg.norm(xy, axis=1)
        radius = radii.max()
        rim = xy[radii >= radius - 1e-8]
        angles = np.mod(np.arctan2(rim[:, 1], rim[:, 0]), 2 * np.pi)
        # Adjacent sectors duplicate their shared edge (float32 mesh points).
        if sides is None:
            angles = np.sort(angles)
            largest_gap = np.diff(angles, append=angles[0] + 2 * np.pi).max()
            sides = round(2 * np.pi / largest_gap)
        spacing = 2 * np.pi / sides
        slots = np.rint(angles / spacing)
        if (sides < 3 or len(np.unique(slots.astype(int) % sides)) != sides
                or np.max(abs(angles - slots * spacing)) > 1e-6
                or np.any((radii < radius - 1e-8) & (radii > radius * math.cos(spacing / 2)))):
            raise ValueError('Expected aligned regular outer disk rings')
        rings.append((z, radius))
    return np.asarray(rings), sides


def projected_bounds(profile, sides, axis):
    """Project regular polygon rings on a unit axis, without expanding their vertices."""
    spacing = 2 * math.pi / sides
    angle = math.atan2(axis[1], axis[0])
    radial = math.hypot(axis[0], axis[1])
    z = profile[:, 0] * axis[2]
    radius = profile[:, 1] * radial
    hi = z + radius * math.cos(math.remainder(angle, spacing))
    lo = z - radius * math.cos(math.remainder(angle + math.pi, spacing))
    return lo.min(), hi.max()


def measure_stack(poses, velocities, board_pose, outer_profiles, outer_sides, bore_profiles, hole_sides, post, radius, top_z, config):
    """Check flat disk support, actual collider bounds, and the polygonal bore.

    A tilted post cuts an ellipse through each local horizontal bore section.
    Its support along every bore-wall normal must fit at every rounded bore section;
    checking the section endpoints also covers their linear connecting walls.
    """
    poses = np.asarray([checked_pose(p) for p in poses])
    velocities = np.asarray(velocities, dtype=float)
    if velocities.shape != (3, 6) or not np.isfinite(velocities).all():
        raise ValueError('Expected three finite linear/angular velocity vectors')
    board_pose = checked_pose(board_pose)
    board_rotation = rotation_wxyz(board_pose[3:])
    centers = (poses[:, :3] - board_pose[:3]) @ board_rotation
    lower, upper, threaded = ([], [], [])
    for i, pose in enumerate(poses):
        orientation = board_rotation.T @ rotation_wxyz(pose[3:])
        profile = np.asarray(bore_profiles[i])
        lo, hi = projected_bounds(outer_profiles[i], outer_sides[i], orientation[2])
        lower.append(centers[i, 2] + lo)
        upper.append(centers[i, 2] + hi)
        # Either painted face may face up; the disk bore runs through both.
        upright = abs(orientation[2, 2]) >= math.cos(math.radians(config.upright_degrees))
        axis = orientation.T @ np.array([0.0, 0.0, 1.0])
        fits = False
        if upright:
            angles = (np.arange(hole_sides[i]) + 0.5) * 2 * np.pi / hole_sides[i]
            normals = np.column_stack((np.cos(angles), np.sin(angles)))
            origin = orientation.T @ (np.asarray(post) - centers[i])
            lip_centers = origin[None, :] + axis[None, :] * ((profile[:, 0] - origin[2]) / axis[2])[:, None]
            radial_extent = radius * np.sqrt(1 + (normals @ axis[:2] / axis[2]) ** 2)
            fits = np.all(lip_centers[:, :2] @ normals.T + radial_extent[None, :] <= profile[:, 1, None] + config.bore_contact_tolerance_m)
        threaded.append(bool(fits and lower[-1] >= post[2] - config.support_tolerance_m and (upper[-1] <= top_z)))
    lower, upper = (np.array(lower), np.array(upper))
    ordered = bool(centers[0, 2] > centers[1, 2] > centers[2, 2])
    gaps = np.array([lower[2] - post[2], lower[1] - upper[2], lower[0] - upper[1]])
    supported = bool(np.all(abs(gaps) <= config.support_tolerance_m))
    stable = bool(np.all(np.linalg.norm(velocities[:, :3], axis=1) <= config.max_linear_speed) and np.all(np.linalg.norm(velocities[:, 3:], axis=1) <= config.max_angular_speed))
    return dict(blocks_threaded=np.asarray(threaded, dtype=bool), stack_ordered=ordered, stack_supported=supported, stack_stable=stable)
