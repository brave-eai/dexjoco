"""Small rigid-placement geometry helpers, independent of USD and Isaac."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def transform_points(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6, rtol=0)):
        raise ValueError('Layout transforms must be finite rigid 4x4 matrices')
    return matrix


def around_pivot(pivot, xy, yaw, frame=None):
    frame = np.eye(3) if frame is None else frame
    rotation = frame @ Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ frame.T
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = pivot + frame @ np.r_[xy, 0.] - rotation @ pivot
    return result


def hull(points):
    points = np.unique(np.asarray(points)[:, :2], axis=0)
    return points[ConvexHull(points).vertices]


def inside_polygon(points, polygon, margin=0.):
    poly = hull(polygon)
    edges = np.roll(poly, -1, axis=0) - poly
    inward = np.column_stack((-edges[:, 1], edges[:, 0]))
    inward /= np.linalg.norm(inward, axis=1)[:, None]
    return bool(np.all(np.einsum('pki,ki->pk', np.asarray(points)[:, None, :2] - poly, inward) >= margin - 1e-8))


def overlap(a, b, clearance=.001):
    """Conservative vertical interval + convex footprint separating-axis test."""
    if min(a[:, 2].max(), b[:, 2].max()) - max(a[:, 2].min(), b[:, 2].min()) <= .0001:
        return False
    a, b = hull(a), hull(b)
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        pa, pb = a @ axes.T, b @ axes.T
        if np.any((pa.max(0) + clearance <= pb.min(0)) | (pb.max(0) + clearance <= pa.min(0))):
            return False
    return True
