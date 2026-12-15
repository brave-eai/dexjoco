"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass
import math
from .config import AssemblyConfig


@dataclass
class AssemblyTaskState:
    config: AssemblyConfig
    elapsed: float = 0.0
    steps: int = 0
    contact_duration: float = 0.0
    bottom_contact: bool = False
    aligned: bool = False
    airborne_insertion_ready: bool = False
    succeed: bool = False
    truncated: bool = False

    def advance(self, dt, *, bottom_contact, aligned, both_lifted, insertion_depth):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Task time must advance by positive finite simulation seconds')
        if not math.isfinite(insertion_depth) or insertion_depth < 0:
            raise ValueError('Insertion depth must be finite and nonnegative')
        if self.truncated:
            return
        available = dt if self.succeed or self.config.time_limit is None else min(dt, max(0.0, self.config.time_limit - self.elapsed))
        self.elapsed += dt
        self.steps += 1
        self.bottom_contact, self.aligned = (bool(bottom_contact), bool(aligned))
        # Begin with separate parts in the air. Setting either part down disarms the attempt.
        self.airborne_insertion_ready = bool(both_lifted and (self.airborne_insertion_ready or insertion_depth == 0.))
        seated = self.airborne_insertion_ready and self.bottom_contact and self.aligned
        self.contact_duration = self.contact_duration + available if seated else 0.0
        self.succeed |= self.contact_duration + 1e-09 >= self.config.success_duration
        self.truncated = not self.succeed and self.config.time_limit is not None and (self.elapsed + 1e-09 >= self.config.time_limit)

    @property
    def done(self):
        return self.succeed or self.truncated

    @property
    def status(self):
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        if not self.airborne_insertion_ready:
            return 'Lift both parts with the rod outside the bore'
        return 'Seated at bore floor' if self.bottom_contact and self.aligned else 'Insert rod to bore floor'
