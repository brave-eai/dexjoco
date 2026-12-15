"""Simulation-independent task progress and termination rules."""

import math
from dataclasses import dataclass
from .config import CabinetRetrievalConfig


@dataclass
class CabinetTaskState:
    config: CabinetRetrievalConfig
    elapsed: float = 0.0
    steps: int = 0
    region_duration: float = 0.0
    corn_in_region: bool = False
    apple_in_region: bool = False
    failure_reason: str = ''
    succeed: bool = False
    truncated: bool = False

    def advance(self, dt, corn_in_region, apple_in_region, *, corn_on_floor=False):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Step time must be positive and finite')
        if self.truncated or self.failed:
            return
        self.steps += 1
        self.elapsed += dt
        self.corn_in_region = bool(corn_in_region)
        self.apple_in_region = bool(apple_in_region)
        if not self.succeed:
            if self.apple_in_region:
                self.failure_reason = 'wrong_object'
            elif corn_on_floor:
                self.failure_reason = 'corn_on_floor'
        self.region_duration = self.region_duration + dt if self.corn_in_region and not self.failed else 0.0
        self.succeed |= not self.failed and self.region_duration + 1e-9 >= self.config.success_duration
        self.truncated = bool(not self.succeed and not self.failed and self.config.time_limit is not None
                              and self.elapsed + 1e-9 >= self.config.time_limit)

    @property
    def failed(self):
        return bool(self.failure_reason)

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def status(self):
        if self.succeed:
            return 'Success'
        if self.failure_reason == 'corn_on_floor':
            return 'Failed: corn touched the floor'
        if self.failure_reason == 'wrong_object':
            return 'Failed: apple visible in ego camera'
        if self.truncated:
            return 'Timed out'
        if self.corn_in_region:
            return 'Keep corn visible in ego camera'
        return 'Bring corn into ego-camera view'
