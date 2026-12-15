"""Simulation-independent task progress and termination rules."""

import math
import numpy as np
from dataclasses import dataclass, field
from .config import CardSwipingConfig, FAILURE_REASONS


@dataclass
class CardSwipingTaskState:
    """Record onsets in one uninterrupted, physically sampled slot visit.

    Repeated contact refreshes that pair's timestamp only after separation.
    Continuous overlap is one contact, not a fresh event every physics frame.
    Leaving the slot clears all progress and breaks swept-pose continuity.
    Each marker must cross A then B along the slot's A-to-B direction.
    Backtracking beyond the tolerance clears progress; expired events are discarded within a visit.
    """
    config: CardSwipingConfig
    elapsed: float = 0.
    steps: int = 0
    succeed: bool = False
    truncated: bool = False
    failure_reason: str = ''
    failure_time_s: float = -1.
    swipe_completed_at: float | None = None
    contacts: np.ndarray = field(default_factory=lambda: np.full((2, 2), np.nan))
    in_slot: bool = False
    attempt: int = 0
    _previous: dict | None = field(default=None, repr=False)
    _furthest: np.ndarray | None = field(default=None, repr=False)

    def _expire(self, now):
        self.contacts[now-self.contacts > self.config.swipe_time_limit+1e-9] = np.nan

    def advance(self, dt, *, sample, geometry, in_slot, dropped_off_table):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Task time must advance by positive finite simulation seconds')
        geometry.validate_sample(sample)
        if not isinstance(in_slot, (bool, np.bool_)):
            raise ValueError('in_slot must be a boolean')
        if not isinstance(dropped_off_table, (bool, np.bool_)):
            raise ValueError('dropped_off_table must be a boolean')
        if self.truncated or self.failed:
            return
        start = self.elapsed
        self.elapsed += dt
        self.steps += 1
        entered = in_slot and not self.in_slot
        self.in_slot = bool(in_slot)
        # A drop also invalidates an earlier swipe while recording continues.
        # Keep swipe_completed_at as evidence of that earlier event.
        if dropped_off_table:
            self.failure_reason = 'card_dropped_off_table'
            self.failure_time_s = self.elapsed
            self.succeed = False
            self.contacts.fill(np.nan)
            self._previous = None
            return
        if self.swipe_completed:
            return
        if not in_slot:
            self.contacts.fill(np.nan)
            self._previous = None
            self._check_timeout()
            return
        if entered:
            self.attempt += 1
        previous = self._previous
        self._previous = {k: v.copy() for k, v in sample.items()}
        direction = geometry.direction
        position = sample['points'] @ direction
        # Measure retreat from each marker's furthest position since progress began.
        # A slow reversal across several physics steps still clears partial hits.
        if previous is None or not np.isfinite(self.contacts).any():
            self._furthest = position
        elif np.any(self._furthest - position > self.config.reverse_tolerance_m + 1e-12):
            self.contacts.fill(np.nan)
            self._furthest = position
        else:
            self._furthest = np.maximum(self._furthest, position)
        if previous is None:
            # First observation has no earlier pose from which to infer motion.
            # Only the entrance gate may seed an attempt without motion evidence.
            events = [(1., int(g), int(m)) for g, m in np.argwhere(geometry.overlaps(sample))
                      if g == 0]
        else:
            motion = (sample['points'] - previous['points']) @ direction
            was_touching = geometry.overlaps(previous)
            events = [(f, g, m) for f, g, m in geometry.crossings(previous, sample)
                      if not was_touching[g, m] and motion[m] > 1e-9]
        for fraction, gate, marker in sorted(events):
            when = start+fraction*dt
            if self.config.time_limit is not None and when > self.config.time_limit+1e-9:
                break
            self._expire(when)
            if gate == 1 and not np.isfinite(self.contacts[0, marker]):
                continue
            self.contacts[gate, marker] = when
            if np.isfinite(self.contacts).all():
                # Start at this observation's end, when the screen can first
                # show success, rather than an interpolated substep time.
                self.swipe_completed_at = self.elapsed
                self.succeed = True
                break
        if not self.swipe_completed:
            self._expire(self.elapsed)
        self._check_timeout()

    def _check_timeout(self):
        self.truncated = bool(not self.succeed and self.config.time_limit is not None
                              and self.elapsed+1e-9 >= self.config.time_limit)

    @property
    def swipe_completed(self):
        return self.swipe_completed_at is not None

    @property
    def first_contact_time(self):
        valid = self.contacts[np.isfinite(self.contacts)]
        return float(valid.min()) if valid.size else None

    @property
    def last_contact_time(self):
        valid = self.contacts[np.isfinite(self.contacts)]
        return float(valid.max()) if valid.size else None

    @property
    def swipe_duration(self):
        if self.first_contact_time is None:
            return 0.
        return self.last_contact_time-self.first_contact_time

    @property
    def failed(self):
        return bool(self.failure_reason)

    @property
    def failure_code(self):
        return FAILURE_REASONS.index(self.failure_reason)

    @property
    def status(self):
        if self.failed:
            return 'Failed: card dropped off table; Reset to retry'
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        return f'Detector contacts {int(np.isfinite(self.contacts).sum())}/4'

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated


class SwipeGuideState:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.phase = 0  # free, aligning, sliding along Y at a fixed height
        self.elapsed = self.settled = 0.
        self.orientation_index = -1

    def advance(self, sample, velocity, dt):
        c = self.config
        finite = np.isfinite([sample[k] for k in ('depth', 'overlap', 'lateral_error', 'angle', 'lock_floor_error')]).all()
        if not math.isfinite(dt) or dt <= 0 or not finite or not np.isfinite(velocity).all():
            raise ValueError('Swipe guide requires finite samples and positive finite time')
        if not c.enabled or sample['past_end' if self.phase == 2 else 'outside']:
            self.reset()
            return
        if self.phase == 1 and (abs(sample['lateral_error']) > .003 or sample['angle'] > 20):
            self.reset()
            return
        if self.phase == 0:
            if not (sample['floor_lift'] <= c.capture_floor_lift and sample['angle'] <= c.capture_angle
                    and abs(sample['lateral_error']) <= .003
                    and any(overlap >= c.capture_overlap and depth >= c.capture_depth
                            for overlap, depth in sample['patches'])):
                return
            self.phase, self.orientation_index = 1, sample['orientation_index']
        self.elapsed = min(c.ramp_seconds, self.elapsed+dt)
        if self.phase == 1:
            settled = (self.elapsed >= c.ramp_seconds and abs(sample['lateral_error']) <= c.lock_position
                       and sample['fits'] and sample['lock_floor_error'] <= c.lock_floor_tolerance_m
                       and sample['angle'] <= c.lock_angle and abs(velocity[0]) <= c.lock_speed
                       and np.linalg.norm(velocity[3:]) <= c.lock_angular_speed)
            self.settled = self.settled+dt if settled else 0.
            if self.settled+1e-9 >= c.settle_seconds:
                self.phase = 2

    @property
    def weight(self):
        t = self.elapsed/self.config.ramp_seconds if self.phase else 0.
        return t*t*(3-2*t)
