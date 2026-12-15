"""Simulation-independent task progress, integrity checks and input history."""

import numpy as np
from dataclasses import dataclass, field
from .config import (ANGLE_EPSILON_DEGREES, CONSTRAINT_LIMITS, FAILURE_REASONS,
                     LOCKED_ANGLE_TOLERANCE_DEGREES, TRAVEL_ANGLE_TOLERANCE_DEGREES,
                     SafeUnlockingConfig)


@dataclass
class SafeTaskState:
    config: SafeUnlockingConfig
    elapsed: float = 0.
    steps: int = 0
    entered_code: str = ''
    rejected_codes: int = 0
    unlocked: bool = False
    angle_degrees: float = 0.
    door_unlocked: bool = False
    door_angle_degrees: float = 0.
    succeed: bool = False
    truncated: bool = False
    failure_reason: str = ''
    first_violation_step: int = -1
    first_violation_time_s: float = -1.
    violation_measurements: dict = field(default_factory=dict)
    peak_errors: dict = field(default_factory=dict)
    keypad_events: list = field(default_factory=list)

    def press_key(self, key):
        if not ((type(key) is int and 0 <= key <= 9) or
                (type(key) is str and key in ('delete', 'confirm'))):
            raise ValueError('Expected 0..9, delete or confirm')
        if self.done or self.unlocked:
            return False
        # Full physical-step history is saved in task_result; the frame counter
        # indexes it even when a press and release occur between recorded frames.
        self.keypad_events.append(dict(key=key, step=self.steps, elapsed_s=self.elapsed))
        if key == 'delete':
            self.entered_code = self.entered_code[:-1]
        elif key == 'confirm':
            if self.entered_code == self.config.password:
                self.unlocked = True
            else:
                self.rejected_codes += 1
                self.entered_code = ''
        else:
            self.entered_code += str(key)
        return True

    def advance(self, dt, angle_degrees, door_angle_degrees=0., *, constraint_errors=None):
        if not np.isfinite([dt, angle_degrees, door_angle_degrees]).all() or dt <= 0:
            raise ValueError('Task measurements must be finite and dt must be positive')
        errors = dict.fromkeys(CONSTRAINT_LIMITS, 0.) if constraint_errors is None else constraint_errors
        if (set(errors) != set(CONSTRAINT_LIMITS)
                or not np.isfinite(list(errors.values())).all() or any(v < 0 for v in errors.values())):
            raise ValueError('Expected all finite, nonnegative safe constraint errors')
        if self.failed or self.truncated:
            return
        self.elapsed += dt
        self.steps += 1
        # The physical handle has a 0..90 degree travel. Absolute authored-frame
        # angles avoid losing pre-unlock solver slop and cannot accumulate turns.
        self.angle_degrees = float(angle_degrees)
        self.door_angle_degrees = float(door_angle_degrees)
        if self.succeed:
            return  # Completion remains latched; do not invent post-success failures.
        measurements = dict(errors, locked_handle_degrees=abs(angle_degrees) if not self.unlocked else 0.,
                            locked_door_degrees=abs(door_angle_degrees) if not self.door_unlocked else 0.)
        for name, value in measurements.items():
            self.peak_errors[name] = max(self.peak_errors.get(name, 0.), float(value))
        reason = ''
        if not self.unlocked and abs(angle_degrees) > LOCKED_ANGLE_TOLERANCE_DEGREES:
            reason = 'locked_handle_moved'
        elif not self.door_unlocked and abs(door_angle_degrees) > LOCKED_ANGLE_TOLERANCE_DEGREES:
            reason = 'locked_door_moved'
        elif not -TRAVEL_ANGLE_TOLERANCE_DEGREES <= angle_degrees <= 90 + TRAVEL_ANGLE_TOLERANCE_DEGREES:
            reason = 'handle_out_of_range'
        elif not -TRAVEL_ANGLE_TOLERANCE_DEGREES <= door_angle_degrees <= 100 + TRAVEL_ANGLE_TOLERANCE_DEGREES:
            reason = 'door_out_of_range'
        else:
            reason = next((name + '_exceeded' for name, limit in CONSTRAINT_LIMITS.items()
                           if errors[name] > limit), '')
        if reason:
            self.failure_reason = reason
            self.first_violation_step = self.steps
            self.first_violation_time_s = self.elapsed
            self.violation_measurements = dict(measurements, angle_degrees=float(angle_degrees),
                                               door_angle_degrees=float(door_angle_degrees))
            return
        if self.unlocked and angle_degrees >= self.config.success_angle_degrees - ANGLE_EPSILON_DEGREES:
            self.door_unlocked = True
        self.succeed = bool(self.door_unlocked and door_angle_degrees >= self.config.door_success_angle_degrees)
        if self.config.time_limit is not None and not self.succeed:
            self.truncated = self.elapsed + 1e-9 >= self.config.time_limit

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
            return 'Mechanism failure: ' + self.failure_reason
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        if self.door_unlocked:
            return 'Pull the handle: open door to 30 deg'
        if self.unlocked:
            return 'Turn handle clockwise 90 deg'
        return 'Enter 12, then Return to unlock the handle'
