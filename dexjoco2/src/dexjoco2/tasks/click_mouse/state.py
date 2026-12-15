"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass
import math
from .config import ClickMouseConfig


@dataclass
class ClickMouseTaskState:
    config: ClickMouseConfig
    elapsed: float = 0.0
    steps: int = 0
    mouse_on_pad: bool = False
    pad_contact: bool = False
    left_contact: bool = False
    left_pressed: bool = False
    click_count: int = 0
    screen_on: bool = False
    screen_elapsed: float = 0.0
    succeed: bool = False
    failed: bool = False
    truncated: bool = False

    def advance(self, dt, *, mouse_on_pad, pad_contact, left_contact, left_travel_m):
        if not math.isfinite(dt) or dt <= 0 or (not math.isfinite(left_travel_m)):
            raise ValueError('Finite positive dt and finite travel required')
        if self.truncated:
            return
        self.elapsed += dt
        self.steps += 1
        self.mouse_on_pad = bool(mouse_on_pad)
        self.pad_contact = bool(pad_contact)
        self.left_contact = bool(left_contact)
        new_press = not self.left_pressed and left_travel_m >= self.config.press_depth_m
        if left_travel_m <= self.config.release_depth_m:
            self.left_pressed = False
        elif new_press:
            self.left_pressed = True
        if self.screen_on:
            self.screen_elapsed += dt
        if self.failed:
            return
        if new_press and left_contact:
            self.click_count += 1
            if not (mouse_on_pad and pad_contact):
                self.failed = True
                self.succeed = False
                return
            self.screen_on = True
        if self.screen_on and self.screen_elapsed + 1e-10 >= self.config.success_delay_seconds:
            self.succeed = True
        self.truncated = bool(not self.succeed and self.config.time_limit is not None and (self.elapsed + 1e-9 >= self.config.time_limit))

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def status(self):
        if self.failed:
            return 'left click off pad; reset to retry'
        if self.succeed:
            return 'success'
        if self.truncated:
            return 'time_limit'
        if self.screen_on:
            return f'screen awake {self.screen_elapsed:.2f}/{self.config.success_delay_seconds:.2f}s'
        return 'click left button' if self.mouse_on_pad else 'move whole mouse onto pad'
