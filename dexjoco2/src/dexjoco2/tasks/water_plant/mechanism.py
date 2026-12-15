"""Transient pressure load on the spray bottle's single trigger hinge."""
import math

import numpy as np


class PumpDrive:
    def __init__(self, bottle):
        self.view = bottle._articulation_view._physics_view
        self.index = np.array([0], dtype=np.uint32)
        # Keep this episode's native (possibly randomized) return drive.
        self.return_damping = self.view.get_dof_dampings().copy()
        self.return_limit = self.view.get_dof_max_forces().copy()
        self.fraction = 0.

    def update(self, travel, angle, config):
        # Use the solver's implicit damper so withdrawing a finger mid-stroke
        # cannot turn the previous frame's pressure into an outward impulse.
        depth = math.degrees(angle) - config.press_angle_degrees
        fraction = min(1., max(0., depth / config.pump_ramp_degrees)) if travel > 0 else 0.
        if fraction == self.fraction:
            return
        if bool(fraction) != bool(self.fraction):
            limit = np.full_like(self.return_limit, config.pump_drive_limit_nm) if fraction else self.return_limit
            self.view.set_dof_max_forces(limit, self.index)
        damping = self.return_damping + fraction * config.pump_damping_nm_s_rad
        self.view.set_dof_dampings(damping, self.index)
        self.fraction = fraction
