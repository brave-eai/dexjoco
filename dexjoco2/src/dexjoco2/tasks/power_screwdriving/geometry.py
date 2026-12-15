"""Task geometry and pose calculations."""

import math
import numpy as np
from dataclasses import dataclass


def rotation(pose):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]])


@dataclass(frozen=True)
class SocketGeometry:
    head_across_flats: float = .014
    head_bottom: float = .031
    head_top: float = .038
    head_bevel: float = .0005
    socket_across_flats: float = .0146
    mouth_across_flats: float = .018
    mouth_x: float = .098
    lead_depth: float = .002
    cavity_depth: float = .006
    engage_depth: float = .0045
    release_depth: float = .0035
    fit_tolerance: float = .00015
    retained_fit_tolerance: float = .0005
    max_axis_angle_degrees: float = 15.

    def __post_init__(self):
        values = np.asarray(list(vars(self).values()), dtype=float)
        if (not np.isfinite(values).all() or np.any(values <= 0)
                or not self.head_bottom < self.head_top
                or self.head_bevel >= self.head_top-self.head_bottom
                or not self.head_across_flats < self.socket_across_flats <= self.mouth_across_flats
                or not self.lead_depth < self.release_depth <= self.engage_depth < self.cavity_depth
                or self.max_axis_angle_degrees > 180):
            raise ValueError('Invalid screw head/socket dimensions')

    @property
    def body_mouth(self):
        return np.array([.065+self.mouth_x, 0., .185])

    def measure(self, screw, spindle, previously_engaged=False):
        rh, rs = rotation(screw), rotation(spindle)
        top = screw[:3] + rh.apply([0., 0., self.head_top])
        center = rs.inv().apply(top-spindle[:3])
        depth = self.mouth_x-center[0]
        # Test both ends of the full-width hex section inside the straight
        # socket bore. Checking the centre alone would accept a wrong phase.
        angles = np.arange(6)*math.pi/3
        radius = self.head_across_flats/(2*math.cos(math.pi/6))
        z = [self.head_top-self.head_bevel,
             self.head_top-max(self.head_bevel, depth-self.lead_depth)]
        vertices = np.array([[radius*math.cos(a), radius*math.sin(a), h] for h in z for a in angles])
        local = rs.inv().apply(screw[:3]+rh.apply(vertices)-spindle[:3])
        normals = np.column_stack((np.cos(angles+math.pi/6), np.sin(angles+math.pi/6)))
        margin = self.socket_across_flats/2-float(np.max(local[:, 1:] @ normals.T))
        phase = math.degrees(math.atan2(local[0, 2]-center[2], local[0, 1]-center[1]))
        phase = (phase+30.) % 60.-30.
        minimum = self.release_depth if previously_engaged else self.engage_depth
        # Keep an already seated socket engaged through small solver contact
        # compression/backlash. Initial acquisition uses the tighter bound.
        tolerance = self.retained_fit_tolerance if previously_engaged else self.fit_tolerance
        tilt = math.degrees(math.acos(float(np.clip(-rs.apply([1., 0., 0.]) @ rh.apply([0., 0., 1.]), -1., 1.))))
        fits = bool(minimum <= depth <= self.cavity_depth+tolerance and margin >= -tolerance
                    and tilt <= self.max_axis_angle_degrees)
        return dict(socket_depth_m=float(depth), hex_phase_error_degrees=float(phase),
                    hex_fit_margin_m=margin, socket_engaged=fits,
                    socket_axis_error_degrees=tilt,
                    bit_lateral_error_m=float(np.linalg.norm(center[1:])))
