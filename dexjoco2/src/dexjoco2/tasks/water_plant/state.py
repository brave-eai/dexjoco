"""Pump stroke, watering duration and latched watering failures."""
from dataclasses import dataclass
import math

from .config import WaterPlantConfig


@dataclass
class WaterPlantTaskState:
    config: WaterPlantConfig
    elapsed: float = 0.
    steps: int = 0
    spray_active: bool = False
    spray_count: int = 0
    plant_hit: bool = False
    hit_seconds: float = 0.
    longest_hit_seconds: float = 0.
    failure_reason: str = ''
    failure_time: float | None = None
    succeed: bool = False
    truncated: bool = False
    _peak_angle: float = 0.
    _stroke_counted: bool = False

    def pump_travel(self, dt, angle):
        """Only new inward travel above the pump take-up point displaces water."""
        if not (math.isfinite(dt) and dt > 0 and math.isfinite(angle)):
            raise ValueError('Expected a positive time step and finite trigger angle')
        previous = max(self._peak_angle, math.radians(self.config.press_angle_degrees))
        travel = angle - previous
        return travel if travel >= math.radians(self.config.min_press_speed_deg_s) * dt else 0.

    def advance(self, dt, angle, aimed_at_target=False, *, plant_failure='', on_table=True):
        travel = self.pump_travel(dt, angle)
        released = angle <= math.radians(self.config.release_angle_degrees)
        self._peak_angle = 0. if released else max(angle, self._peak_angle)
        self.elapsed += dt
        self.steps += 1
        self.spray_active = travel > 0
        if released:
            self._stroke_counted = False
        if self.spray_active and not self._stroke_counted:
            self.spray_count += 1
            self._stroke_counted = True
        self.plant_hit = self.spray_active and aimed_at_target
        self.hit_seconds = self.hit_seconds + dt if self.plant_hit else 0.
        self.longest_hit_seconds = max(self.longest_hit_seconds, self.hit_seconds)

        if self.failed or self.truncated:
            return
        off_target = self.spray_active and not self.plant_hit
        if plant_failure or off_target:
            self.failure_reason = plant_failure or 'off_target_spray'
            self.failure_time = self.elapsed
            self.succeed = False
        elif released and on_table and self.watered:
            self.succeed = True
        elif not self.succeed and self.config.time_limit is not None:
            self.truncated = self.elapsed + 1e-9 >= self.config.time_limit

    @property
    def watered(self):
        return self.longest_hit_seconds + 1e-9 >= self.config.required_hit_seconds

    def aim_status(self, aligned):
        if self.done or self.watered:
            return self.status
        if not aligned:
            return 'Aim the nozzle at the plant within spray range'
        if self.plant_hit:
            return f'Watering {self.hit_seconds:.2f} / {self.config.required_hit_seconds:.2f} s'
        if self._stroke_counted:
            return 'On target - release and squeeze again'
        return 'On target - squeeze the trigger'

    @property
    def failed(self):
        return bool(self.failure_reason)

    @property
    def done(self):
        return self.succeed or self.truncated or self.failed

    @property
    def status(self):
        if self.failed:
            return f'Failed: {self.failure_reason}'
        if self.succeed:
            return 'Success: watered the target plant'
        if self.truncated:
            return 'Timed out'
        if self.watered:
            return 'Release the trigger with the target plant on the table'
        return 'Aim at the target plant and squeeze the trigger steadily'
