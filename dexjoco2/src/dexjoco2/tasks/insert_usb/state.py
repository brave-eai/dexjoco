"""Simulation-independent task progress and termination rules."""

import math
import numpy as np
from dataclasses import dataclass
from .config import InsertUSBConfig


@dataclass
class InsertUSBTaskState:
    config: InsertUSBConfig
    elapsed: float = 0.0
    contact_duration: float = 0.0
    steps: int = 0
    succeed: bool = False
    truncated: bool = False
    bottom_contact: bool = False
    aligned: bool = False

    def advance(self, dt, bottom_contact, aligned):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('A task step must advance positive, finite simulation time')
        if self.truncated:
            return
        self.steps += 1
        self.elapsed += dt
        self.bottom_contact, self.aligned = bool(bottom_contact), bool(aligned)
        # Physical contact starts a seating interval; pose alone can sustain it.
        if self.aligned and (self.bottom_contact or self.inserted):
            self.contact_duration += dt
        else:
            self.contact_duration = 0.0
        self.succeed |= self.contact_duration + 1e-9 >= self.config.success_duration
        if self.config.time_limit is not None and not self.succeed:
            self.truncated = self.elapsed + 1e-9 >= self.config.time_limit

    @property
    def inserted(self):
        return self.contact_duration > 0.0

    @property
    def done(self):
        return self.succeed or self.truncated

    @property
    def status(self):
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        if self.inserted:
            return 'Inserted'
        return 'Running' if self.steps else 'Waiting'


class GuideState:
    """Pure transition logic, shared by live control and physical replay."""
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.phase = 0  # free, aligning, sliding
        self.elapsed = self.settled = 0.
        self.retention_depth = 0.
        self.axial_mode = 0  # sliding, pulling to seat, seated, withdrawing
        self.peak_depth = 0.

    def advance(self, geometry, velocity, dt, *, bottom_contact=False):
        c = self.config
        depth, x, z, angle = (geometry[k] for k in
            ('insertion_depth', 'lateral_error', 'height_error', 'angle_error_degrees'))
        if (not c.enabled or not np.isfinite([depth, x, z, angle, *velocity]).all()
                or depth < c.release_depth or abs(x) > .002 or abs(z) > .002 or angle > 20):
            self.reset()
            return
        if self.phase == 0:
            if (c.capture_depth <= depth <= c.seated_depth + .0004 and abs(x) <= c.capture_width
                    and abs(z) <= c.capture_height and angle <= c.capture_angle):
                self.phase = 1
        if self.phase:
            self.elapsed = min(c.ramp_seconds, self.elapsed + dt)
        if self.phase == 1:
            settled = (self.elapsed >= c.ramp_seconds and max(abs(x), abs(z)) <= c.lock_position
                       and angle <= c.lock_angle and np.linalg.norm(velocity[[0, 2]]) <= c.lock_speed
                       and np.linalg.norm(velocity[3:]) <= c.lock_angular_speed)
            self.settled = self.settled + dt if settled else 0.
            if self.settled + 1e-9 >= c.settle_seconds:
                self.phase = 2
                self.retention_depth = depth
        # Axial seating is independent of the lateral/rotational hard lock.
        # Entering the final zone is sufficient, including at rest.
        ready = max(abs(x), abs(z)) <= c.lock_position and angle <= c.lock_angle
        if self.axial_mode == 3 and depth < c.seated_depth - c.snap_distance - c.unseat_travel:
            self.axial_mode = 0
        if self.axial_mode == 0 and c.seated_depth - c.snap_distance <= depth <= c.seated_depth + .0004:
            self.axial_mode, self.peak_depth = 1, depth
        if self.axial_mode == 1:
            self.peak_depth = max(self.peak_depth, depth)
            if depth < self.peak_depth - c.unseat_travel:
                self.axial_mode = 3
                self.retention_depth = depth
        if self.axial_mode == 2 and depth < c.seated_depth - c.unseat_travel:
            self.axial_mode = 3
            self.retention_depth = depth
        if ready and bottom_contact and abs(depth-c.seated_depth) <= .00015:
            self.axial_mode = 2
        if self.axial_mode in (1, 2):
            self.retention_depth = c.seated_depth
            return
        if self.phase == 2 or self.axial_mode == 3:
            # A yielding static-friction anchor resists manual sliding in both
            # directions. After unseating, use the lighter withdrawal hold.
            if self.axial_mode == 3:
                travel = c.retention_force / c.retention_stiffness
                self.retention_depth = float(np.clip(self.retention_depth, depth, depth+travel))
            else:
                # Leave room for solver transients before shifting the dry
                # friction anchor; the drive still caps resistance at 10 N.
                travel = c.insertion_yield_travel
                self.retention_depth = float(np.clip(self.retention_depth, depth-travel, depth+travel))

    def observation(self):
        return np.array([self.phase, self.elapsed, self.settled, self.retention_depth,
                         self.axial_mode, self.peak_depth], dtype=np.float64)
