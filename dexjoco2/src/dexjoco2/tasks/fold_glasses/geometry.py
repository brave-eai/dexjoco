"""Task geometry in object-relative coordinates."""
import math
import numpy as np


def checked_pose(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all() or (not np.isclose(np.linalg.norm(value[3:]), 1.0, atol=1e-05, rtol=0)):
        raise ValueError('Expected a finite pose with a normalized wxyz quaternion')
    return value.copy()

def rotation_wxyz(q):
    q = np.asarray(q, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def load_surface_hulls(stage, paths):
    """Cache exact directional extrema of authored visible meshes in each link.

    Convex-hull vertices preserve bounds under any rigid rotation. They are
    diagnostics, not collision proxies or a new success condition.
    """
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    cache = UsdGeom.XformCache()
    result = []
    for path in paths:
        body = stage.GetPrimAtPath(path)
        inverse = cache.GetLocalToWorldTransform(body).GetInverse()
        parts = []
        for prim in Usd.PrimRange(body):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            imageable = UsdGeom.Imageable(prim)
            if (imageable.ComputeVisibility() == 'invisible'
                    or imageable.ComputePurpose() == 'guide'):
                continue
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
            parts.append(points @ matrix[:3, :3] + matrix[3, :3])
        if not parts:
            raise ValueError(f'No visible glasses surface: {path}')
        points = np.unique(np.concatenate(parts), axis=0)
        if not np.isfinite(points).all():
            raise ValueError(f'Nonfinite glasses surface: {path}')
        result.append(points[ConvexHull(points).vertices])
    return tuple(result)


def measure_geometry(poses, local_coms, body_masses, surface_hulls, inner_min, inner_max, config):
    """Mass-weighted glasses COM and lid angle in the moving case frame."""
    poses = np.asarray([checked_pose(p) for p in poses])
    frame = rotation_wxyz(poses[0, 3:])
    angles = []
    for index, sign in ((1, -1), (2, 1)):
        relative = frame.T @ rotation_wxyz(poses[index, 3:])
        angles.append(sign * math.degrees(math.atan2(relative[1, 0], relative[0, 0])))
    case_r = rotation_wxyz(poses[3, 3:])
    local_coms = np.asarray(local_coms, dtype=float)
    body_masses = np.asarray(body_masses, dtype=float)
    if (local_coms.shape != (3, 3) or body_masses.shape != (3,)
            or not np.isfinite(local_coms).all() or not np.isfinite(body_masses).all()
            or np.any(body_masses <= 0)):
        raise ValueError('Expected three finite local COMs and positive body masses')
    world_coms = np.asarray([pose[:3] + rotation_wxyz(pose[3:]) @ com
                             for pose, com in zip(poses[:3], local_coms)])
    world_com = np.average(world_coms, axis=0, weights=body_masses)
    case_com = case_r.T @ (world_com - poses[3, :3])
    clearance = np.minimum(case_com - inner_min, inner_max - case_com)
    if len(surface_hulls) != 3:
        raise ValueError('Expected surfaces for all three glasses links')
    points_in_case = []
    for pose, vertices in zip(poses[:3], surface_hulls):
        vertices = np.asarray(vertices, dtype=float)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or not np.isfinite(vertices).all()):
            raise ValueError('Expected nonempty finite glasses surface vertices')
        world = vertices @ rotation_wxyz(pose[3:]).T + pose[:3]
        points_in_case.append((world - poses[3, :3]) @ case_r)
    points_in_case = np.concatenate(points_in_case)
    folded = np.abs(np.asarray(angles) - config.fold_target_degrees) <= config.fold_tolerance_degrees + 1e-06
    relative_lid = case_r.T @ rotation_wxyz(poses[4, 3:])
    lid_angle = math.degrees(math.atan2(relative_lid[2, 1], relative_lid[1, 1]))
    case_closed = abs(lid_angle) <= config.lid_closed_tolerance_degrees + 1e-06
    return dict(
        glasses_com_in_case=case_com,
        glasses_bounds_in_case=np.stack((points_in_case.min(0), points_in_case.max(0))),
        lid_angle_degrees=lid_angle, case_closed=bool(case_closed),
        temple_angles_degrees=np.asarray(angles), temples_folded=folded,
        glasses_inside=bool(np.all(clearance >= -config.containment_tolerance)),
    )
