"""Discard only the empty box after it has been released and settled."""
from dataclasses import dataclass
import math

from .config import WeighBoxesConfig


@dataclass
class WeighBoxesTaskState:
    config: WeighBoxesConfig
    empty_index: int = 0
    elapsed: float = 0.
    steps: int = 0
    box_in_bin: tuple = (False, False)
    box_settled: tuple = (False, False)
    box_hand_contact: tuple = (False, False)
    disposal_duration: tuple = (0., 0.)
    succeed: bool = False
    failed: bool = False
    truncated: bool = False

    def advance(self, dt, *, box_in_bin, box_settled, box_hand_contact):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Step time must be positive and finite')
        if any(len(pair) != 2 for pair in (box_in_bin, box_settled, box_hand_contact)):
            raise ValueError('Expected measurements for both boxes')
        if self.truncated or self.failed:
            return
        self.steps += 1
        self.elapsed += dt
        self.box_in_bin = tuple(map(bool, box_in_bin))
        self.box_settled = tuple(map(bool, box_settled))
        self.box_hand_contact = tuple(map(bool, box_hand_contact))
        self.disposal_duration = tuple(t + dt if inside and still and not held else 0.
                                       for t, inside, still, held in zip(self.disposal_duration, self.box_in_bin,
                                                                         self.box_settled, self.box_hand_contact))
        heavy = 1 - self.empty_index
        threshold = self.config.success_duration - 1e-9
        if self.disposal_duration[heavy] >= threshold:
            self.failed = True
            self.succeed = False
        elif self.disposal_duration[self.empty_index] >= threshold and not self.box_in_bin[heavy]:
            self.succeed = True
        limit = self.config.time_limit
        self.truncated = not self.done and limit is not None and self.elapsed + 1e-9 >= limit

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def status(self):
        if self.failed:
            return 'The loaded screw box was discarded'
        if self.succeed:
            return 'The empty screw box is in the bin'
        if self.truncated:
            return 'Timed out'
        return 'Heft the two boxes and discard the empty one'
