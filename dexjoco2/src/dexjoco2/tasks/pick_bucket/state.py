"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass, field
import numpy as np
import math
from .config import PickBucketConfig


@dataclass
class PickBucketTaskState:
    config: PickBucketConfig
    elapsed: float = 0.0
    steps: int = 0
    success_hold: float = 0.0
    soda_com_inside: bool = False
    basket_corner_lift: np.ndarray = field(default_factory=lambda: np.zeros(4))
    handle_grasped: bool = False
    succeed: bool = False
    truncated: bool = False

    def advance(self, dt, *, soda_com_inside, basket_corner_lift, handle_grasped):
        lift = np.asarray(basket_corner_lift, dtype=float)
        if lift.shape != (4,) or not np.isfinite(lift).all():
            raise ValueError('Expected four finite corner lifts')
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Task time and lift measurement must be finite; dt must be positive')
        if self.truncated:
            return
        available = dt if self.succeed or self.config.time_limit is None else min(dt, max(0.0, self.config.time_limit - self.elapsed))
        self.elapsed += dt
        self.steps += 1
        self.soda_com_inside, self.basket_corner_lift = (bool(soda_com_inside), lift.copy())
        self.handle_grasped = bool(handle_grasped)
        valid = self.soda_com_inside and self.handle_grasped and bool(np.all(lift + 1e-07 >= self.config.lift_height))
        self.success_hold = self.success_hold + available if valid else 0.0
        self.succeed |= valid and available > 0 and self.success_hold + 1e-09 >= self.config.success_duration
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
        return 'Grasp handle and lift all four basket corners with soda inside'
