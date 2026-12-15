"""Task geometry in object-relative coordinates."""
from dataclasses import dataclass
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

@dataclass(frozen=True)
class InsertionGeometry:
    rod_radius: float
    rod_length: float
    bore_radius: float
    bore_entrance: float
    bore_bottom: float

    def __post_init__(self):
        values = np.array([self.rod_radius, self.rod_length, self.bore_radius, self.bore_entrance, self.bore_bottom])
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError('Asset dimensions must be positive and finite')
        if self.bore_radius <= self.rod_radius or self.bore_entrance <= self.bore_bottom:
            raise ValueError('Blind bore must admit the rod and have a solid floor')

    def _insertion_depth(self, tip, direction):
        """Axial span of the rod centerline inside the finite cylindrical bore."""
        dz = direction[2]
        if dz <= 0:
            return 0.0
        start = max(0.0, (self.bore_bottom - tip[2]) / dz)
        end = min(self.rod_length, (self.bore_entrance - tip[2]) / dz)
        if end <= start:
            return 0.0

        # Intersect the remaining line segment with the circular cross section.
        xy, slope = tip[:2], direction[:2]
        speed_sq = float(slope @ slope)
        if speed_sq == 0:
            return float((end - start) * dz) if xy @ xy <= self.bore_radius**2 else 0.0
        closest = -float(xy @ slope) / speed_sq
        offset = xy + closest * slope
        chord_sq = self.bore_radius**2 - float(offset @ offset)
        if chord_sq <= 0:
            return 0.0
        half_chord = math.sqrt(chord_sq / speed_sq)
        start = max(start, closest - half_chord)
        end = min(end, closest + half_chord)
        return float(max(0.0, end - start) * dz)

    def sample(self, rod_pose, workpiece_pose, config):
        rod_pose, workpiece_pose = (checked_pose(rod_pose), checked_pose(workpiece_pose))
        frame = rotation_wxyz(workpiece_pose[3:]).T
        centre = frame @ (rod_pose[:3] - workpiece_pose[:3])
        direction = frame @ rotation_wxyz(rod_pose[3:])[:, 2]
        if direction[2] < 0:
            direction = -direction
        tip = centre - direction * self.rod_length / 2
        depth = self.bore_entrance - tip[2]
        distance = np.clip(depth / max(direction[2], 1e-12), 0.0, self.rod_length)
        mouth = tip + direction * distance
        lateral = float(max(np.linalg.norm(tip[:2]), np.linalg.norm(mouth[:2])))
        angle = math.degrees(math.acos(float(np.clip(direction[2], 0.0, 1.0))))
        bottom_error = float(tip[2] - self.bore_bottom)
        aligned = abs(bottom_error) <= config.depth_tolerance and lateral <= self.bore_radius - self.rod_radius + config.radial_contact_tolerance + 1e-07 and (angle <= config.angle_tolerance_degrees)
        inserted_depth = self._insertion_depth(tip, direction)
        return dict(aligned=bool(aligned), insertion_depth=float(inserted_depth), bottom_error=bottom_error, lateral_error=lateral, angle_error_degrees=angle)
