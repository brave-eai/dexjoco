"""Task-selected Vive arms plus the Manus lifecycle and single DOF writes."""
import time

import numpy as np

from dexjoco2.control.arm import IsaacArmController
from dexjoco2.control.actions import SIDES
from .hands_session import HandsTeleopSession
from .vive import DEFAULT_POSE_SCALE, DeltaPoseMapper


class BimanualTeleopSession(HandsTeleopSession):
    preparation_tolerance = 0.05  # radians, each active hand joint
    preparation_stable_duration = 0.1
    preparation_settle_timeout = 5.0

    def __init__(self, runtime, source, vive_source, timeout=1.0, engage_duration=0.3,
                 require_mocap=True, pose_scale=DEFAULT_POSE_SCALE, arm_control_hz=60, *,
                 filter_config=None, active_sides=SIDES):
        if not np.isfinite(arm_control_hz) or not 0 < arm_control_hz <= 1 / runtime.world.get_physics_dt():
            raise ValueError('arm_control_hz must be positive and no higher than physics frequency')
        self.preparing = False
        self._stable_since = None
        self._stable_reference = None
        self.vive_source = vive_source
        self.arm_period = 1 / arm_control_hz
        self.mappers = {side: DeltaPoseMapper(pose_scale) for side in SIDES}
        self.arms = {}
        self._arm_generation = -1
        self._next_arm_update = 0.0
        super().__init__(runtime, source, timeout, engage_duration, require_mocap,
                         filter_config=filter_config, active_sides=active_sides)

    def sync(self):
        super().sync()
        if self._arm_generation != self.runtime.reset_generation:
            self.arms = {side: IsaacArmController(controller, wrist_frame=self.runtime.wrist_frames[side])
                         for side, controller in self.controllers.items()}
            from dexjoco2.control.actions import matrix_pose
            for side, arm in self.arms.items():
                if side not in self.active_sides:
                    arm.target_pose = arm.wrist_pose_matrix()
                    arm.requested_action = matrix_pose(arm.target_pose)
                    arm.status = 'Inactive; holding'
            self._arm_generation = self.runtime.reset_generation

    def statuses(self, snapshot=None, now=None):
        now = time.monotonic() if now is None else now
        hands = super().statuses(snapshot, now)
        vive = self.vive_source.snapshot().status(now, self.timeout, self.active_sides)
        return {side: status if status != 'Ready' else vive for side, status in hands.items()}

    def enable(self, *, preparation=False):
        if self.enabled:
            return True
        # Latch only participating trackers; inactive joints keep reset targets.
        self.sync()
        vive = self.vive_source.snapshot()
        if vive.status(time.monotonic(), self.timeout, self.active_sides) != 'Ready':
            self.reason = vive.status(time.monotonic(), self.timeout, self.active_sides)
            return False
        if not super().enable():
            return False
        for side in self.active_sides:
            arm = self.arms[side]
            arm.begin_engagement()
            # The established tracker axes correspond to link7 axes. Change
            # their basis to wrist axes, without shifting the rotation center.
            self.mappers[side].enable(vive.poses[side], arm.wrist_pose_matrix(),
                wrist_from_tracker_axes=arm.wrist_frame.link7_to_wrist[:3, :3].T)
            self.pose_target(side, vive)  # Seed at the newly latched canonical wrist.
        self.preparing = preparation
        self._preparation_started = self.runtime.world.current_time
        self._stable_since = self._stable_reference = None
        self.engaging = self.engaging or preparation
        self._next_arm_update = self.runtime.world.current_time
        self.reason = 'Engaging Manus; following Vive arms' if self.engaging else 'Following Vive arms and Manus hands'
        if preparation:
            self.reason = 'Preparing hands; arms holding starting targets'
        return True

    def hold(self, reason='Holding last commanded arm and hand targets'):
        self.preparing = False
        self._stable_since = self._stable_reference = None
        super().hold(reason)
        for mapper in self.mappers.values():
            mapper.disable()
        for side, arm in self.arms.items():
            arm.status = 'Holding' if side in self.active_sides else 'Inactive; holding'

    def _input_loss_detail(self, snapshot, now):
        detail = super()._input_loss_detail(snapshot, now)
        vive = self.vive_source.snapshot()
        age = f'{max(0.0, now - vive.receive_time):.3f}s' if vive.poses is not None else 'missing'
        return f'{detail}, Vive age={age}'

    def _before_apply(self, snapshot, now):
        if not self.enabled:
            return
        vive = self.vive_source.snapshot()
        status = vive.status(now, self.timeout, self.active_sides)
        if status != 'Ready':
            self.hold(f'{status} ({self._input_loss_detail(snapshot, now)}); enable again when ready')
            return
        self.applied_vive = vive
        if self.preparing:
            return
        if not self.engaging:
            self.reason = 'Following Vive arms and Manus hands'
        clock = self.runtime.world.current_time
        if clock + 1e-9 < self._next_arm_update:
            return
        self._next_arm_update = clock + self.arm_period
        for side in self.active_sides:
            arm = self.arms[side]
            position, quaternion = self.pose_target(side, vive)
            joints = arm.solve(position, quaternion)
            if joints is not None:
                # The hand controller applies all 29 targets exactly once below.
                arm.targets.positions[arm.targets.arm_indices] = joints

    def _engagement_blend(self, now):
        if not self.preparing:
            return super()._engagement_blend(now)
        elapsed = (self.runtime.world.current_time - self._preparation_started
                   + self.runtime.world.get_physics_dt())
        progress = np.clip(elapsed / self.engage_duration, 0., 1.) if self.engage_duration else 1.
        return progress * progress * (3 - 2 * progress)

    def finish_preparation(self):
        """Check after physics; latch the formal origin only once hands settle."""
        from dexjoco2.robots.panda_sharpa import hand_joint_names
        self.sync()
        if not self.enabled:
            return False
        if not self.preparing:
            return True
        snapshot, vive = self.source.snapshot(), self.vive_source.snapshot()
        now = time.monotonic()
        if (any(s != 'Ready' for s in self.statuses(snapshot, now).values())
                or vive.status(now, self.timeout, self.active_sides) != 'Ready'):
            self.hold('Input lost during preparation; start again when ready')
            return False
        clock = self.runtime.world.current_time
        elapsed = clock - self._preparation_started
        if elapsed >= self.engage_duration + self.preparation_settle_timeout:
            self.hold('Hands did not settle during preparation; start again when ready')
            return False
        if elapsed + 1e-9 < self.engage_duration:
            return False
        states = []
        for side in self.active_sides:
            hand = self.controllers[side]
            targets, indices = hand.targets, hand.targets.hand_indices
            raw = np.clip([snapshot.hands[side].angles[k] for k in hand_joint_names(side)],
                          targets.lower[indices], targets.upper[indices])
            target = targets.positions[indices]
            actual = np.asarray(hand.robot.get_joint_positions())[indices]
            values = np.stack((raw, target, actual))
            if (not np.isfinite(values).all()
                    or np.max(np.abs(values[[0, 2]] - target)) > self.preparation_tolerance):
                self._stable_since = self._stable_reference = None
                self.reason = 'Preparing hands; keep the starting gesture steady'
                return False
            states.append(values)
        states = np.stack(states)
        if (self._stable_reference is None
                or np.max(np.abs(states - self._stable_reference)) > self.preparation_tolerance):
            self._stable_since, self._stable_reference = clock, states.copy()
        if clock - self._stable_since + 1e-9 < self.preparation_stable_duration:
            self.reason = 'Preparing hands; waiting for a stable starting gesture'
            return False
        # Only teleop mapping changes here. Physical/controller targets still
        # match the last prelude request, so replay reconstructs frame zero.
        self.input_filter.reset_pose()
        for side in self.active_sides:
            arm = self.arms[side]
            self.mappers[side].enable(vive.poses[side], arm.wrist_pose_matrix(),
                wrist_from_tracker_axes=arm.wrist_frame.link7_to_wrist[:3, :3].T)
            self.pose_target(side, vive)
        self.applied_vive = vive
        self.preparing = self.engaging = False
        self.reason = 'Following Vive arms and Manus hands'
        return True

    def pose_target(self, side, vive):
        # Mapping, filtering, saved actions and IK share the canonical wrist.
        position, quaternion = self.mappers[side].target(vive.poses[side])
        return self.input_filter.pose(side, position, quaternion, vive.receive_time)

    def read_target(self):
        """Sample hardware once at the next external-action boundary; no IK."""
        from dexjoco2.robots.panda_sharpa import hand_joint_names
        now = time.monotonic()
        snapshot, vive = self.source.snapshot(), self.vive_source.snapshot()
        if (not self.enabled or self.engaging
                or any(v != 'Ready' for v in self.statuses(snapshot, now).values())
                or vive.status(now, self.timeout, self.active_sides) != 'Ready'):
            raise RuntimeError('Fresh enabled Vive/Manus inputs required at action boundary')
        values, raw = [], []
        for side in SIDES:
            if side not in self.active_sides:
                arm = self.arms[side]
                held = [*arm.requested_action, *arm.targets.positions[arm.targets.hand_indices]]
                values.extend(held)
                raw.extend(held)
                continue
            position, quaternion = self.mappers[side].target(vive.poses[side])
            raw.extend((*position, *quaternion, *[snapshot.hands[side].angles[k] for k in hand_joint_names(side)]))
            position, quaternion = self.input_filter.pose(side, position, quaternion, vive.receive_time)
            hand = self.hand_target(side, snapshot.hands[side])
            values.extend((*position, *quaternion, *[hand[k] for k in hand_joint_names(side)]))
        self.raw_action = np.asarray(raw, dtype=np.float64)
        self.applied_snapshot, self.applied_vive = snapshot, vive
        return np.asarray(values, dtype=np.float64)
