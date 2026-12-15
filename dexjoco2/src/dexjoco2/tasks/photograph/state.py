"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass
import math
import numpy as np
from .config import PhotographConfig


@dataclass
class PhotographTaskState:
    config: PhotographConfig
    elapsed: float = 0.0
    steps: int = 0
    subject_framed: bool = False
    axis_aligned: bool = False
    axis_angle_degrees: float = 180.0
    shutter_contact: bool = False
    shutter_pressed: bool = False
    shutter_press_count: int = 0
    flash_remaining: float = 0.0
    succeed: bool = False
    truncated: bool = False

    def advance(self, dt, *, framed, axis_cosine, contact, travel):
        if not math.isfinite(dt) or dt <= 0 or (not np.isfinite([axis_cosine, travel]).all()):
            raise ValueError('Invalid physical measurements')
        self.elapsed += dt
        self.steps += 1
        self.subject_framed = bool(framed)
        self.axis_angle_degrees = math.degrees(math.acos(float(np.clip(axis_cosine, -1, 1))))
        self.axis_aligned = bool(axis_cosine >= math.cos(math.radians(self.config.axis_tolerance_degrees)) - 1e-12)
        self.shutter_contact = bool(contact)
        self.flash_remaining = max(0.0, self.flash_remaining - dt)
        exposure = False
        if not self.shutter_pressed and travel >= self.config.press_depth_m:
            self.shutter_pressed = True
            # Travel latches even without contact: arriving later at an already
            # depressed shutter must not create a fresh exposure.
            exposure = self.shutter_contact
            if exposure:
                self.shutter_press_count += 1
                self.flash_remaining = self.config.flash_seconds
        elif self.shutter_pressed and travel <= self.config.release_depth_m:
            self.shutter_pressed = False
        if not self.done:
            self.succeed |= self.subject_framed and exposure
            self.truncated = bool(not self.succeed and self.config.time_limit is not None and (self.elapsed + 1e-09 >= self.config.time_limit))

    @property
    def done(self):
        return self.succeed or self.truncated

    @property
    def status(self):
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        if not self.subject_framed:
            return 'Frame the whole sculpture in the camera image'
        if self.shutter_pressed:
            return 'Release the shutter before taking another photo'
        return 'Press the shutter through its resistance to take a photo'
