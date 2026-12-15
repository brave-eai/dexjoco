"""Task geometry in object-relative coordinates."""
from itertools import product

import numpy as np


def checked_pose(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all() or (not np.isclose(np.linalg.norm(value[3:]), 1, rtol=0, atol=1e-05)):
        raise ValueError('Expected a finite pose with a normalized wxyz quaternion')
    return value.copy()

def rotation_wxyz(value):
    w, x, y, z = value
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def pose_transform(pose):
    pose = checked_pose(pose)
    return pose[:3], rotation_wxyz(pose[3:])


def _project(obj, reference, points):
    position, rotation = obj
    origin, basis = reference
    return (position - origin + points @ rotation.T) @ basis


def relative_points(object_pose, reference_pose, points):
    return _project(pose_transform(object_pose), pose_transform(reference_pose), np.asarray(points))


def box_corners(points):
    return np.array(list(product(*zip(points.min(axis=0), points.max(axis=0)))))


def has_plate_support(support_force, min_support_force):
    if not np.isfinite([support_force, min_support_force]).all() or support_force < 0 or min_support_force <= 0:
        raise ValueError('Plate support requires finite nonnegative load and a positive threshold')
    return support_force >= min_support_force


class TransferGeometry:
    """Live poses and bun footprints shared by the queries of one physics step."""

    def __init__(self, read_pose, hulls, boxes):
        self._read_pose = read_pose
        self._hulls = hulls
        self._boxes = boxes
        self._transforms = {}
        self._footprints = {}

    def transform(self, path):
        if path not in self._transforms:
            self._transforms[path] = pose_transform(self._read_pose(path))
        return self._transforms[path]

    def _check_cavity(self, path, body, lower, upper, *, outside):
        obj, reference = self.transform(path), self.transform(body)
        box = _project(obj, reference, self._boxes[path])
        low, high = box.min(axis=0), box.max(axis=0)
        # Near a face, use the original hull inequalities, including exact contact.
        margin = 1e-10
        if np.any(high < lower - margin) or np.any(low > upper + margin):
            return outside
        if np.all(low > lower + margin) and np.all(high < upper - margin):
            return not outside

        local = _project(obj, reference, self._hulls[path])
        if outside:
            return bool(np.any(local.max(axis=0) < lower) or np.any(local.min(axis=0) > upper))
        return bool(np.all(local >= lower) and np.all(local <= upper))

    def fully_inside(self, path, body, lower, upper):
        return self._check_cavity(path, body, lower, upper, outside=False)

    def outside_cavity(self, path, body, lower, upper):
        return self._check_cavity(path, body, lower, upper, outside=True)

    def over_plate(self, bun, plate, radius, height):
        # Both placement rules use the same footprint but can have different limits.
        key = (bun, plate)
        if key not in self._footprints:
            body, surface = self.transform(bun), self.transform(plate)
            local = _project(body, surface, self._hulls[bun])
            self._footprints[key] = (surface[1][2, 2], np.linalg.norm(local[:, :2], axis=1).max(),
                                     local[:, 2].max())
        upright, extent, top = self._footprints[key]
        return bool(upright > .9 and extent <= radius and top >= height)
