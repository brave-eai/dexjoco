"""Panda/Sharpa bindings and copied observations in right/left order."""

import numpy as np
from dexjoco2.control.actions import SIDES
from dexjoco2.robots.panda_sharpa import hand_joint_names
from typing import NamedTuple


class RobotObservation(NamedTuple):
    tcp_pose: np.ndarray
    gripper_pose: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray


def bind_robots(robots):
    """Find available sides; each environment decides which sides it requires."""
    bindings = {}
    for robot in robots:
        names = tuple(robot.dof_names)
        for side in SIDES:
            hand = hand_joint_names(side)
            if set(hand).issubset(names):
                if side in bindings:
                    raise ValueError(f'Duplicate {side} robot')
                bindings[side] = (
                    robot, np.array([names.index(name) for name in hand]),
                    robot._articulation_view.get_body_index('panda_link7'),
                )
    return bindings


def read_robot_observation(bindings, *, allow_missing=False):
    """Copy one boundary observation; optional missing sides support task fixtures."""
    tcp, hands, joints, velocities = [], [], [], []
    for side in SIDES:
        if allow_missing and side not in bindings:
            continue
        robot, indices, link = bindings[side]
        pose = np.asarray(robot._articulation_view._physics_view.get_link_transforms()[0][link])
        q = robot.get_joint_positions()
        tcp.append(pose[[0, 1, 2, 6, 3, 4, 5]].copy())  # PhysX xyzw -> wxyz
        hands.append(q[indices].copy())
        joints.append(q.copy())
        velocities.append(robot.get_joint_velocities().copy())
    return RobotObservation(
        np.concatenate(tcp) if tcp else np.empty(0),
        np.concatenate(hands) if hands else np.empty(0),
        np.stack(joints) if joints else np.empty((0, 0)),
        np.stack(velocities) if velocities else np.empty((0, 0)),
    )
