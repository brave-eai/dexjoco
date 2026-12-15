"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass
import math
from .config import FoldGlassesConfig


@dataclass
class FoldGlassesTaskState:
    config: FoldGlassesConfig
    elapsed: float = 0.0
    steps: int = 0
    temples_folded: tuple = (False, False)
    glasses_inside: bool = False
    case_closed: bool = False
    succeed: bool = False
    truncated: bool = False

    def advance(self, dt, *, temples_folded, glasses_inside, case_closed):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive and finite')
        if self.truncated:
            return
        self.elapsed += dt
        self.steps += 1
        self.temples_folded = tuple((bool(v) for v in temples_folded))
        if len(self.temples_folded) != 2:
            raise ValueError('Expected two temple fold states')
        self.glasses_inside = bool(glasses_inside)
        self.case_closed = bool(case_closed)
        self.succeed |= all(self.temples_folded) and self.glasses_inside and self.case_closed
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
        if not all(self.temples_folded):
            return 'Fold both temples'
        return 'Close the glasses case' if self.glasses_inside else 'Place glasses in case'
