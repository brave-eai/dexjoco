"""Task geometry in object-relative coordinates."""
from dataclasses import dataclass
from functools import cached_property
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

@dataclass(frozen=True)
class BasketGeometry:
    width: float
    depth: float
    height: float
    floor: float
    inner_width_bottom: float
    inner_depth_bottom: float
    inner_width_top: float
    inner_depth_top: float
    corner_radius: float
    soda_radius: float
    soda_height: float
    soda_center_of_mass: tuple = (0.0, 0.0, 0.06)

    base_corners: tuple = ((-.165, -.099, 0.), (-.165, .099, 0.), (.165, -.099, 0.), (.165, .099, 0.))

    def __post_init__(self):
        if np.asarray(self.base_corners).shape != (4, 3) or not np.isfinite(self.base_corners).all():
            raise ValueError('Expected four finite basket base reference points')
        values = np.array([v for k, v in vars(self).items() if k not in ('soda_center_of_mass', 'base_corners')])
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError('Asset dimensions must be positive and finite')
        if np.asarray(self.soda_center_of_mass).shape != (3,) or not np.isfinite(self.soda_center_of_mass).all():
            raise ValueError('Soda center of mass must be a finite 3D point')
        if not self.floor < self.height - self.soda_height or not 2 * self.soda_radius < min(self.inner_width_bottom, self.inner_depth_bottom) or (not self.inner_width_bottom <= self.inner_width_top < self.width) or (not self.inner_depth_bottom <= self.inner_depth_top < self.depth) or (not 2 * self.corner_radius < min(self.inner_width_bottom, self.inner_depth_bottom)):
            raise ValueError('Invalid tapered basket cavity or soda dimensions')

    def corner_heights(self, basket_pose):
        pose = checked_pose(basket_pose)
        return (np.asarray(self.base_corners) @ rotation_wxyz(pose[3:]).T + pose[:3])[:, 2]

    @cached_property
    def side_planes(self):
        angles = np.arange(128) * 2 * np.pi / 128
        xy = np.c_[np.cos(angles), np.sin(angles)]
        extent = np.abs(xy) @ np.array([self.inner_width_bottom / 2 - self.corner_radius, self.inner_depth_bottom / 2 - self.corner_radius]) + self.corner_radius
        slope = np.abs(xy) @ np.array([(self.inner_width_top - self.inner_width_bottom) / 2, (self.inner_depth_top - self.inner_depth_bottom) / 2]) / (self.height - self.floor)
        normals = np.c_[xy, -slope]
        return normals, extent - slope * self.floor

    def sample(self, soda_pose, basket_pose, initial_corner_heights):
        soda_pose, basket_pose = (checked_pose(soda_pose), checked_pose(basket_pose))
        frame = rotation_wxyz(basket_pose[3:]).T
        centre = frame @ (soda_pose[:3] - basket_pose[:3] + rotation_wxyz(soda_pose[3:]) @ self.soda_center_of_mass)
        normals, offsets = self.side_planes
        side = float(np.min((offsets - normals @ centre) / np.linalg.norm(normals, axis=1)))
        initial = np.asarray(initial_corner_heights, dtype=float)
        if initial.shape != (4,) or not np.isfinite(initial).all():
            raise ValueError('Expected four finite initial corner heights')
        floor = float(centre[2] - self.floor)
        rim = float(self.height - centre[2])
        inside = side >= 0 and floor >= 0 and rim >= 0
        return dict(soda_com_inside=bool(inside), basket_corner_lift=self.corner_heights(basket_pose) - initial, soda_com_side_clearance=side, soda_com_floor_clearance=floor, soda_com_rim_clearance=rim)
