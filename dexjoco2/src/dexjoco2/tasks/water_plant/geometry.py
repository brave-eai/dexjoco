"""Task geometry in object-relative coordinates."""
from dataclasses import dataclass
import math

import numpy as np


def checked_pose(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all() or (not np.isclose(np.linalg.norm(a[3:]), 1, rtol=0, atol=1e-05)):
        raise ValueError('Expected finite xyz + normalized wxyz pose')
    return a.copy()

def rotation_wxyz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def triangulate(counts, indices):
    triangles, offset = ([], 0)
    for count in counts:
        face = indices[offset:offset + count]
        triangles.extend(((face[0], face[i], face[i + 1]) for i in range(1, count - 1)))
        offset += count
    return np.asarray(triangles, dtype=np.int32)

@dataclass(frozen=True)
class WateringCylinder:
    center_xy: np.ndarray
    radius: float
    bottom: float
    top: float

    def intersects(self, start, end):
        """Intersect the nozzle's finite centreline with the closed, solid cylinder."""
        step = end - start
        lo, hi = 0., 1.
        tol = 1e-8  # metres, for grazes at the rim and range limit
        if abs(step[2]) < 1e-14:
            if not self.bottom - tol <= start[2] <= self.top + tol:
                return False
        else:
            near, far = sorted(((self.bottom - tol - start[2]) / step[2],
                                (self.top + tol - start[2]) / step[2]))
            lo, hi = max(lo, near), min(hi, far)
            if lo > hi:
                return False

        # Closest radial point on the part of the segment between the end caps.
        offset = start[:2] - self.center_xy
        horizontal = step[:2]
        squared = horizontal @ horizontal
        t = np.clip(-(offset @ horizontal) / squared, lo, hi) if squared > 0 else lo
        nearest = offset + t * horizontal
        return bool(nearest @ nearest <= (self.radius + tol)**2)


class SprayTarget:
    """Derive the support ring and watering volume once in the plant's local frame."""

    def __init__(self, meshes):
        if not meshes or len({name for name, _, _ in meshes}) != len(meshes):
            raise ValueError('Expected distinct target surfaces')
        self.meshes = meshes
        surfaces = {name: points for name, points, _ in meshes}
        leaves = [points for name, points in surfaces.items() if name.startswith('Leaf_')]
        if 'Pot' not in surfaces or 'Soil' not in surfaces or not leaves:
            raise ValueError('Watering target requires pot, soil and foliage geometry')
        pot, soil = surfaces['Pot'], surfaces['Soil']
        self.pot_base = np.unique(pot[np.isclose(pot[:, 2], pot[:, 2].min(), atol=1e-6, rtol=0)], axis=0)
        center = (soil.min(axis=0)[:2] + soil.max(axis=0)[:2]) * .5
        points = np.concatenate([soil, *leaves])
        radius = float(np.linalg.norm(points[:, :2] - center, axis=1).max())
        bottom, top = float(soil[:, 2].max()), float(points[:, 2].max())
        if not np.isfinite([*center, radius, bottom, top]).all() or radius <= 0 or top <= bottom:
            raise ValueError('Invalid watering cylinder')
        self.cylinder = WateringCylinder(center, radius, bottom, top)


def plant_support(pose, base, table, config):
    """Evaluate the actual bottom ring against this reset's tabletop collider."""
    rotation = rotation_wxyz(checked_pose(pose)[3:])
    if rotation[2, 2] <= math.cos(math.radians(config.tip_angle_degrees)):
        return 'plant_tipped', False
    ring = base @ rotation.T + pose[:3]
    low, high = ring.min(axis=0), ring.max(axis=0)
    surface = table[1, 2]
    outside = np.any((low[:2] > table[1, :2]) | (high[:2] < table[0, :2]))
    if high[2] < surface - config.fall_depth_m or (outside and low[2] <= surface):
        return 'plant_off_table', False
    centered = np.all((pose[:2] >= table[0, :2]) & (pose[:2] <= table[1, :2]))
    return '', bool(centered and abs(low[2] - surface) <= config.support_tolerance_m)
