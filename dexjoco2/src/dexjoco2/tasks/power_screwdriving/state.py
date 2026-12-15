"""Simulation-independent task progress and termination rules."""

import math
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dataclasses import dataclass


@dataclass
class PowerScrewdrivingState:
    elapsed: float = 0.
    steps: int = 0
    picked_up: bool = False
    trigger_pressed: bool = False
    bit_contact: bool = False
    socket_engaged: bool = False
    valid_operation: bool = False
    feed_m: float = 0.
    succeed: bool = False
    truncated: bool = False

    def drive(self, config, pitch, travel, dt, target_angle):
        """Compute the next motor request before the physics step."""
        if self.valid_operation and self.trigger_pressed and not self.truncated:
            delta = min(config.spindle_rpm * (2 * math.pi / 60) * dt,
                        max(0., travel - self.feed_m) / pitch * (2 * math.pi))
            self.feed_m = min(travel, self.feed_m + delta * pitch / (2 * math.pi))
            target_angle += delta
        rpm = (config.spindle_rpm if self.valid_operation else config.search_rpm) if self.trigger_pressed and not self.truncated else 0.
        return rpm, target_angle

    def advance(self, dt, *, insertion_m, success_depth_m, time_limit=TASK_TIME_LIMIT_S):
        """Evaluate actual displacement after physics, independently of drive targets."""
        if self.truncated:
            return
        self.elapsed += dt
        self.steps += 1
        self.succeed |= bool(insertion_m >= success_depth_m)
        self.truncated = bool(not self.succeed and time_limit is not None
                              and self.elapsed + 1e-9 >= time_limit)

    @property
    def done(self):
        return self.succeed or self.truncated

    @property
    def status(self):
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        if self.valid_operation:
            return 'Driving screw'
        if self.trigger_pressed and not self.socket_engaged:
            return 'Searching hex engagement'
        return 'Align socket and press trigger'
