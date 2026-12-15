"""Hands-only teleop lifecycle, separate from the viewer and input transport."""
import time

import numpy as np

from dexjoco2.control.hand import IsaacHandController, checked_active_sides
from dexjoco2.robots.panda_sharpa import hand_joint_names
from dexjoco2.control.actions import SIDES
from .input_filter import TeleopInputFilter


class HandsTeleopSession:
    def __init__(self, runtime, source, timeout=0.25, engage_duration=0.3, require_mocap=True, *,
                 filter_config=None, active_sides=SIDES):
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be positive and finite')
        if not np.isfinite(engage_duration) or engage_duration < 0:
            raise ValueError('engage_duration must be nonnegative and finite')
        self.runtime, self.source = runtime, source
        self.active_sides = checked_active_sides(active_sides)
        self.timeout, self.engage_duration = timeout, engage_duration
        self.require_mocap = require_mocap
        self.require_provenance = False
        self.enabled = False
        self.engaging = False
        self._engage_started = 0.0
        self.reason = 'Press Enable when required inputs are ready'
        self._generation = -1
        self.controllers = {}
        self.input_filter = TeleopInputFilter(filter_config)
        self.applied_snapshot = None
        self.sync()

    def sync(self):
        """Rebuild maps after Reset and stop following on Pause or native Stop."""
        if self._generation != self.runtime.reset_generation:
            controllers = {}
            for robot in self.runtime.robots.values():
                names = set(robot.dof_names)
                for side in SIDES:
                    if set(hand_joint_names(side)).issubset(names):
                        if side in controllers:
                            raise ValueError(f'Multiple {side} hands in scene')
                        controllers[side] = IsaacHandController(robot, side)
            if set(controllers) != set(SIDES):
                raise ValueError('Hands-only example requires one right and one left Panda-Sharpa')
            self.controllers = controllers
            self._generation = self.runtime.reset_generation
            self.hold('Scene reset; enable again when ready')
        if self.enabled and not self.runtime.world.is_playing():
            self.hold('Simulation paused or stopped; enable again when ready')

    def statuses(self, snapshot=None, now=None):
        snapshot = self.source.snapshot() if snapshot is None else snapshot
        now = time.monotonic() if now is None else now
        statuses = {side: snapshot.status(side, now, self.timeout, self.require_mocap) for side in self.active_sides}
        if self.require_provenance:
            for side in self.active_sides:
                if statuses[side] == 'Ready' and snapshot.hands[side].source is None:
                    statuses[side] = 'Missing action source; start scripts/teleop/retarget_manus.py'
                elif statuses[side] == 'Ready' and snapshot.hands[side].source.stamp_encoding != 1:
                    statuses[side] = 'Missing UTC timestamp; start scripts/teleop/start_manus.py'
        return statuses

    @property
    def mode_label(self):
        return 'Right arm only' if self.active_sides == ('right',) else 'Bimanual'

    def enable(self):
        self.sync()
        if self.enabled:
            return True
        if self.runtime.world.is_stopped():
            self.reason = 'Press Play to rebuild physics after Stop'
            return False
        statuses = self.statuses()
        if any(status != 'Ready' for status in statuses.values()):
            self.reason = f'{self.mode_label}: required hands must have fresh, valid input'
            return False
        self.runtime.world.play()
        self.input_filter.reset()
        for side in self.active_sides:
            self.controllers[side].begin_engagement()
        self._engage_started = time.monotonic()
        self.enabled = True
        self.engaging = self.engage_duration > 0
        self.reason = 'Engaging Manus smoothly' if self.engaging else 'Following Manus; arms hold their initial targets'
        return True

    def hold(self, reason='Holding last commanded targets'):
        self.enabled = False
        self.engaging = False
        self.reason = reason
        self.input_filter.reset()

    def hand_target(self, side, frame):
        if self.input_filter.config.mode == 'none':
            return frame.angles
        names = hand_joint_names(side)
        targets = self.controllers[side].targets
        indices = targets.hand_indices
        values = np.clip([frame.angles[name] for name in names], targets.lower[indices], targets.upper[indices])
        sample_time = frame.source.completed_ns * 1e-9 if frame.source else frame.receive_time
        return dict(zip(names, self.input_filter.hand(side, values, sample_time)))

    def _before_apply(self, snapshot, now):
        """Allow a combined session to update arm slots before the single write."""

    def _input_loss_detail(self, snapshot, now):
        """Keep ages from the triggering snapshot, even if input recovers before logging."""
        actions = ', '.join(
            (f'{side}={max(0.0, now - snapshot.hands[side].receive_time):.3f}s'
             if side in snapshot.hands else f'{side}=missing')
            for side in self.active_sides) if snapshot.hands is not None else 'missing'
        raw = f'{max(0.0, now - snapshot.mocap.receive_time):.3f}s' if snapshot.mocap is not None else 'missing'
        return f'HandAction age[{actions}], raw mocap age={raw}, timeout={self.timeout:.3f}s'

    def _engagement_blend(self, now):
        blend = 1.0
        if self.enabled and self.engaging:
            progress = np.clip((now - self._engage_started) / self.engage_duration, 0.0, 1.0)
            blend = progress * progress * (3 - 2 * progress)
            if progress >= 1:
                self.engaging = False
                self.reason = 'Following Manus; arms hold their initial targets'
        return blend

    def before_step(self, runtime):
        if runtime is not self.runtime:
            raise ValueError('Unexpected scene runtime')
        self.sync()
        snapshot = self.source.snapshot()
        now = time.monotonic()
        if self.enabled:
            invalid = {side: status for side, status in self.statuses(snapshot, now).items() if status != 'Ready'}
            if invalid:
                detail = ', '.join(f'{side}: {status}' for side, status in invalid.items())
                self.hold(f'Input lost or invalid ({detail}; {self._input_loss_detail(snapshot, now)}); enable again when ready')
        blend = self._engagement_blend(now)
        self._before_apply(snapshot, now)
        for side, controller in self.controllers.items():
            controller.apply(self.hand_target(side, snapshot.hands[side])
                             if self.enabled and side in self.active_sides else None, blend)
        if self.enabled:
            self.applied_snapshot = snapshot
