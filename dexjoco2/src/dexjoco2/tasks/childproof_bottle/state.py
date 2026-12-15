"""Simulation-independent pressure clutch, opening and irreversible cap-drop rules."""

import math
import numpy as np
from dataclasses import dataclass
from .config import ChildproofBottleConfig, FAILURE_REASONS


@dataclass
class BottleTaskState:
    config: ChildproofBottleConfig
    elapsed: float = 0.0
    steps: int = 0
    press_force_n: float = 0.0
    clutch_engaged: bool = False
    engagement_elapsed_s: float = 0.0
    angle_delta_rad: float = 0.0
    accumulated_angle_rad: float = 0.0
    unlocked: bool = False
    guide_enabled: bool = True
    lift_m: float = 0.0
    clearance_m: float = 0.0
    open_duration: float = 0.0
    cap_held: bool = False
    unheld_elapsed_s: float = 0.0
    unheld_fall_m: float = 0.0
    _unheld_peak_z: float | None = None
    failure_reason: str = ''
    failure_time_s: float = -1.0
    unlock_time_s: float = -1.0
    unlock_force_n: float = 0.0
    unlock_step: int = -1
    turn_resistance_limit_nm: float = 0.0
    guide_position_correction_max_m: float = 0.0
    guide_angle_correction_max_rad: float = 0.0
    succeed: bool = False
    truncated: bool = False

    def advance(self, dt, force_n, angle_delta, lift_m, clearance_m, *,
                cap_held, cap_height_m, cap_environment_contact):
        values = [dt, force_n, angle_delta, lift_m, clearance_m, cap_height_m]
        if not np.isfinite(values).all() or dt <= 0 or force_n < 0:
            raise ValueError('Task measurements must be finite, with positive dt and nonnegative force')
        if type(cap_held) is not bool or type(cap_environment_contact) is not bool:
            raise ValueError('Cap contact measurements must be booleans')
        if self.failed or self.truncated:
            return
        was_unlocked = self.unlocked
        self.steps += 1
        self.elapsed += dt
        self.press_force_n = float(force_n)
        self.angle_delta_rad = float(angle_delta)
        if force_n < self.config.release_force_n:
            # No delayed transmission after unloading, in either direction.
            self.clutch_engaged = False
            self.engagement_elapsed_s = 0.
        elif not self.clutch_engaged:
            if self.pressing:
                self.engagement_elapsed_s = min(self.config.engagement_duration_s,
                                                self.engagement_elapsed_s + dt)
                self.clutch_engaged = self.engagement_elapsed_s + 1e-9 >= self.config.engagement_duration_s
            else:
                self.engagement_elapsed_s = 0.
        self.lift_m, self.clearance_m = float(lift_m), float(clearance_m)
        if not self.unlocked and self.clutch_engaged:
            target = math.radians(self.config.unlock_angle_degrees)
            self.accumulated_angle_rad = max(0., min(target, self.accumulated_angle_rad + angle_delta))
            if self.accumulated_angle_rad + 1e-9 >= target:
                self.unlocked = True
                self.unlock_time_s, self.unlock_force_n, self.unlock_step = self.elapsed, force_n, self.steps
        if was_unlocked and clearance_m >= self.config.guide_clearance_m:
            self.guide_enabled = False
        self.cap_held = cap_held
        # Success is final; the recording tail may include releasing the cap.
        if not self.succeed and not self.guide_enabled and not cap_held:
            self.unheld_elapsed_s += dt
            self._unheld_peak_z = max(cap_height_m, self._unheld_peak_z if self._unheld_peak_z is not None else cap_height_m)
            self.unheld_fall_m = max(0., self._unheld_peak_z - cap_height_m)
            dropped = (self.unheld_elapsed_s + 1e-9 >= self.config.drop_grace_s
                       and self.unheld_fall_m + 1e-9 >= self.config.drop_distance_m)
            if cap_environment_contact or dropped:
                self.failure_reason = 'cap_dropped'
                self.failure_time_s = self.elapsed
                self.open_duration = 0.
                return
        else:
            self.unheld_elapsed_s = self.unheld_fall_m = 0.
            self._unheld_peak_z = None
        # Opening must remain held: throwing the cap cannot finish the task.
        opened = (was_unlocked and not self.guide_enabled and cap_held
                  and lift_m + 1e-9 >= self.config.open_lift_m and clearance_m > 0)
        self.open_duration = self.open_duration + dt if opened else 0.
        self.succeed |= self.open_duration + 1e-9 >= self.config.success_duration
        if self.config.time_limit is not None and not self.succeed:
            self.truncated = self.elapsed + 1e-9 >= self.config.time_limit

    @property
    def pressing(self):
        return self.press_force_n >= self.config.press_force_n

    @property
    def failed(self):
        return bool(self.failure_reason)

    @property
    def failure_code(self):
        return FAILURE_REASONS.index(self.failure_reason)

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def status(self):
        if self.failed:
            return 'Failed: cap dropped; Reset to retry'
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        if self.unlocked:
            return 'Unlocked: lift along bottle axis' if self.guide_enabled else 'Unlocked: keep cap held'
        return 'Press and turn' if self.clutch_engaged else 'Locked'
