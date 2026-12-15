"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass
import math
import numpy as np
from .config import PASSCODE, UnlockPhoneConfig


@dataclass
class UnlockPhoneTaskState:
    config: UnlockPhoneConfig
    elapsed: float = 0.0
    steps: int = 0
    screen_on: bool = False
    wake_elapsed: float = 0.0
    lift_height: float = 0.0
    upright_angle_degrees: float = 90.0
    key_contacts: tuple = ()
    highlight_steps: tuple = (0,) * 10
    entered_code: str = ''
    input_armed: bool = False
    held_digit: int | None = None
    release_elapsed: float = 0.0
    failed: bool = False
    failure_reason: str = ''
    unlocked: bool = False
    unlock_elapsed: float = 0.0
    succeed: bool = False
    truncated: bool = False

    def advance(self, dt, *, lift_height, upright_cosine, contacts, stand_contact=False):
        if not np.isfinite([dt, lift_height, upright_cosine]).all() or dt <= 0:
            raise ValueError('Invalid physical measurements')
        keys = tuple(sorted(set(contacts)))
        if any((type(k) is not int or not 0 <= k <= 9 for k in keys)):
            raise ValueError('Invalid digit contacts')
        self.highlight_steps = tuple((max(0, n - 1) for n in self.highlight_steps))
        if self.truncated:
            return
        previous_keys = self.key_contacts
        self.elapsed += dt
        self.steps += 1
        self.lift_height = float(lift_height)
        self.upright_angle_degrees = math.degrees(math.acos(float(np.clip(upright_cosine, -1, 1))))
        self.key_contacts = keys
        if self.screen_on:
            self.wake_elapsed += dt
        if self.failed:
            return
        if self.unlocked:
            self.unlock_elapsed += dt
            self.succeed |= self.desktop_elapsed + 1e-09 >= self.config.success_delay_seconds
        elif not self.screen_on:
            self.screen_on = bool(lift_height >= self.config.lift_height_m - 1e-09 and (not stand_contact))
            self.input_armed = False
            self.release_elapsed = 0.0
            if self.screen_on and len(keys) > 1:
                self.failed = True
                self.failure_reason = 'simultaneous_keys'
            elif self.screen_on and keys and (keys != (int(PASSCODE[0]),)):
                self.failed = True
                self.failure_reason = 'wrong_key'
        elif len(keys) > 1:
            self.failed = True
            self.failure_reason = 'simultaneous_keys'
        elif not keys:
            self.release_elapsed += dt
            if self.release_elapsed + 1e-09 >= self.config.release_seconds:
                self.input_armed = True
                self.held_digit = None
                self.unlocked = self.entered_code == PASSCODE
        else:
            digit = keys[0]
            self.release_elapsed = 0.0
            if self.input_armed:
                self.input_armed = False
                self.held_digit = digit
                expected = PASSCODE[len(self.entered_code):len(self.entered_code) + 1]
                if str(digit) != expected:
                    self.failed = True
                    self.failure_reason = 'wrong_key'
                else:
                    self.entered_code += str(digit)
            elif self.held_digit is not None and digit != self.held_digit:
                self.failed = True
                self.failure_reason = 'missing_release'
            elif self.held_digit is None and digit != int(PASSCODE[0]):
                self.failed = True
                self.failure_reason = 'wrong_key'
        if self.screen_on and (not self.unlocked):
            self.highlight_steps = tuple((self.config.highlight_duration_steps if k in keys and k not in previous_keys else n for k, n in enumerate(self.highlight_steps)))
        self.truncated = bool(not (self.succeed or self.failed) and self.config.time_limit is not None and (self.elapsed + 1e-09 >= self.config.time_limit))

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def desktop_visible(self):
        return self.unlocked and self.unlock_elapsed + 1e-09 >= self.config.transition_seconds / 2

    @property
    def desktop_elapsed(self):
        return max(0.0, self.unlock_elapsed - self.config.transition_seconds) if self.unlocked else 0.0

    @property
    def screen_brightness(self):
        if not self.screen_on:
            return 0.0
        wake_brightness = min(1.0, self.wake_elapsed / self.config.wake_transition_seconds)
        if not self.unlocked:
            return wake_brightness
        half = self.config.transition_seconds / 2
        return wake_brightness * float(np.clip(abs(self.unlock_elapsed - half) / half, 0.0, 1.0))

    @property
    def status(self):
        if self.succeed:
            return f'Success: {PASSCODE}'
        if self.failed:
            return 'Failed: ' + self.failure_reason + '; Reset to retry'
        if self.truncated:
            return 'Timed out'
        if not self.screen_on:
            return 'Lift the phone off the stand to wake the lock screen'
        if self.unlocked and self.unlock_elapsed < self.config.transition_seconds:
            return 'Unlocking: fade to desktop'
        if self.unlocked:
            return f'Desktop: {self.desktop_elapsed:.2f} / 1.00 s'
        if self.entered_code == PASSCODE:
            return 'Release the last key'
        return f'Enter {PASSCODE} one key at a time ({len(self.entered_code)}/{len(PASSCODE)})'
