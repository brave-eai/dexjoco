"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass
import math
import numpy as np
from .config import HanoiConfig


@dataclass
class HanoiTaskState:
    config: HanoiConfig
    elapsed: float = 0.0
    steps: int = 0
    stack_duration: float = 0.0
    blocks_threaded: tuple[bool, ...] = (False, False, False)
    stack_ordered: bool = False
    stack_supported: bool = False
    stack_stable: bool = False
    succeed: bool = False
    failed: bool = False
    truncated: bool = False

    def advance(self, dt, *, blocks_threaded, stack_ordered, stack_supported, stack_stable, illegal_stack=False):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Step time must be positive and finite')
        if np.asarray(blocks_threaded).shape != (3,):
            raise ValueError('Expected a threaded flag for each block')
        if self.truncated or self.failed:
            return
        self.elapsed += dt
        self.steps += 1
        self.blocks_threaded = tuple((bool(v) for v in blocks_threaded))
        self.stack_ordered = bool(stack_ordered)
        self.stack_supported = bool(stack_supported)
        self.stack_stable = bool(stack_stable)
        if illegal_stack and not self.succeed:
            self.failed = True
            self.stack_duration = 0.0
            return
        valid = all(self.blocks_threaded) and self.stack_ordered and self.stack_supported and self.stack_stable
        self.stack_duration = self.stack_duration + dt if valid else 0.0
        self.succeed |= self.stack_duration + 1e-09 >= self.config.success_duration
        self.truncated = bool(not self.succeed and self.config.time_limit is not None and (self.elapsed + 1e-09 >= self.config.time_limit))

    @property
    def done(self):
        return self.failed or self.succeed or self.truncated

    @property
    def failure_reason(self):
        return 'larger_disk_on_smaller' if self.failed else ''

    @property
    def status(self):
        if self.failed:
            return 'Failed: larger disk on a smaller disk'
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        missing = [name for name, threaded in zip(('small', 'medium', 'large'), self.blocks_threaded)
                   if not threaded]
        if missing:
            return 'Seat on right post: ' + ', '.join(missing)
        if not self.stack_ordered:
            return 'Order disks small over medium over large'
        if not self.stack_supported:
            return 'Seat the disks flat against the base and each other'
        if not self.stack_stable:
            return 'Wait for the disks to stop moving'
        return 'Holding stable stack'
