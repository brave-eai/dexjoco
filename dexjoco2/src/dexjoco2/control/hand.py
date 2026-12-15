"""Sharpa joint ordering, validation and Isaac position targets.

Importing this module does not require Isaac Sim. Isaac types are loaded only
when applying an action, after the simulator has started.
"""
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np

from dexjoco2.robots.panda_sharpa import SIDES, ARM_JOINTS, hand_joint_names, joint_columns


def checked_active_sides(sides):
    sides = tuple(sides)
    if sides not in (('right',), SIDES):
        raise ValueError('Active sides must be right only or right, left')
    return sides


def validate_angles(angles: Mapping, side):
    expected = set(hand_joint_names(side))
    if set(angles) != expected:
        missing, extra = expected - set(angles), set(angles) - expected
        raise ValueError(f'{side}: missing={sorted(missing)}, unexpected={sorted(extra)}')
    if not np.isfinite(list(angles.values())).all():
        raise ValueError(f'{side}: non-finite joint angle')


@dataclass
class HandJointTargets:
    """Hold seven arm targets; advance 22 hand targets in actual DOF order."""
    side: str
    names: tuple
    hand_indices: np.ndarray
    arm_indices: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    positions: np.ndarray
    engage_start: np.ndarray

    @classmethod
    def build(cls, side, names, limits, initial):
        names = tuple(names)
        if len(names) != len(set(names)):
            raise ValueError('Duplicate articulation DOF names')
        required = set(hand_joint_names(side)) | set(ARM_JOINTS)
        if set(names) != required:
            raise ValueError(f'{side}: expected exactly seven Panda and 22 Sharpa DOFs; got {names}')
        limits, initial = np.asarray(limits, dtype=float), np.asarray(initial, dtype=float)
        if limits.shape != (len(names), 2) or initial.shape != (len(names),):
            raise ValueError('Invalid limit or initial position shape')
        if not np.isfinite(initial).all() or np.isnan(limits).any() or (limits[:, 0] > limits[:, 1]).any():
            raise ValueError('Invalid articulation limits or initial positions')
        arm_columns, hand_columns, _ = joint_columns(names, side)
        hand_indices = np.array(hand_columns, dtype=int)
        arm_indices = np.array(arm_columns, dtype=int)
        return cls(side, names, hand_indices, arm_indices, limits[:, 0], limits[:, 1],
                   initial.copy(), initial[hand_indices].copy())

    def begin_engagement(self, actual):
        """Start at measured finger positions while preserving held arm targets."""
        actual = np.asarray(actual, dtype=float)
        if actual.shape != self.positions.shape or not np.isfinite(actual).all():
            raise ValueError('Invalid measured joint positions')
        indices = self.hand_indices
        self.engage_start = np.clip(actual[indices], self.lower[indices], self.upper[indices])
        self.positions[indices] = self.engage_start

    def advance(self, angles, blend=1.0):
        validate_angles(angles, self.side)
        if not np.isfinite(blend) or not 0 <= blend <= 1:
            raise ValueError('blend must be between zero and one')
        indices = self.hand_indices
        desired = np.array([angles[name] for name in hand_joint_names(self.side)])
        desired = np.clip(desired, self.lower[indices], self.upper[indices])
        self.positions[indices] = self.engage_start + blend * (desired - self.engage_start)
        return self.positions.copy()


class IsaacHandController:
    def __init__(self, robot, side):
        from isaacsim.core.utils.types import ArticulationAction
        self.robot = robot
        self._action_type = ArticulationAction
        properties = robot.dof_properties
        positions = robot.get_joint_positions()
        action = robot.get_applied_action()
        if action is not None and action.joint_positions is not None:
            targets = np.asarray(action.joint_positions, dtype=float)
            if targets.shape == positions.shape and np.isfinite(targets).all():
                positions = targets
        self.targets = HandJointTargets.build(
            side, robot.dof_names, np.column_stack((properties['lower'], properties['upper'])),
            positions)
        self._zero_velocities = np.zeros(len(self.targets.names))
        self.requested_angles = None
        self.requested_blend = 1.0

    def begin_engagement(self):
        self.targets.begin_engagement(self.robot.get_joint_positions())

    def apply(self, angles=None, blend=1.0):
        if angles is not None:
            self.requested_angles = np.array([angles[n] for n in hand_joint_names(self.targets.side)], dtype=float)
            self.requested_blend = float(blend)
            self.targets.advance(angles, blend)
        else:
            # A held hand still submits a real joint target, without hardware input.
            self.requested_angles = self.targets.positions[self.targets.hand_indices].copy()
            self.requested_blend = 1.0
        self.robot.apply_action(self._action_type(
            joint_positions=self.targets.positions.copy(),
            joint_velocities=self._zero_velocities))
