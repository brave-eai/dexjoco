"""Kinematic screw actuation and drill contact measurements."""

import numpy as np
from dataclasses import fields
from .config import BOARD
from .geometry import SocketGeometry, rotation


def drill_joint_state(poses, velocities, trigger_rest_x):
    """Recover spindle rotation and trigger translation from recorded links.

    Linear joint speed excludes velocity induced by rotation of the floating
    body. Order is Body, Spindle, Trigger; quaternions are wxyz.
    """
    poses, velocities = np.asarray(poses), np.asarray(velocities)
    if (poses.shape != (3, 7) or velocities.shape != (3, 6)
            or not np.isfinite(poses).all() or not np.isfinite(velocities).all()):
        raise ValueError('Drill playback requires three finite body poses and velocities')
    body, spindle, trigger = poses
    rb = rotation(body)
    relative = (rb.inv() * rotation(spindle)).as_matrix()
    delta = trigger[:3] - body[:3]
    axis = rb.apply([1., 0., 0.])
    q = np.array([np.arctan2(relative[2, 1], relative[1, 1]),
                  rb.inv().apply(delta)[0] - trigger_rest_x])
    qd = np.array([(velocities[1, 3:] - velocities[0, 3:]) @ axis,
                   (velocities[2, :3] - velocities[0, :3]
                    - np.cross(velocities[0, 3:], delta)) @ axis])
    return q, qd


def screw_pose(initial_poses, angle, feed):
    from scipy.spatial.transform import Rotation
    axis = rotation(initial_poses[BOARD + '/Board']).apply([0., 0., 1.])
    pose = initial_poses[BOARD + '/Screw'].copy()
    pose[:3] -= axis * feed
    q = (rotation(pose) * Rotation.from_rotvec([0., 0., -angle])).as_quat()
    pose[3:] = q[[3, 0, 1, 2]]
    return pose


def write_screw_pose(runtime, objects, initial_poses, angle, feed, last_command, *, kinematic_target=False):
    # Stop invalidates PhysX views and restores authored USD transforms.
    # The next Play rebuilds the views; sync then restores the screw pose.
    if runtime.world.is_stopped():
        return last_command
    command = (float(angle), float(feed))
    if command == last_command:
        return last_command
    pose = screw_pose(initial_poses, *command)
    body = objects[BOARD + '/Screw']
    if kinematic_target:
        # PhysX moves a kinematic target through this physics step,
        # supplying contact velocity without any dynamic free axis.
        target = pose[[0, 1, 2, 4, 5, 6, 3]][None].astype(np.float32)
        body._physics_view.set_kinematic_targets(target, np.array([0], dtype=np.uint32))
    else:
        body.set_world_poses(pose[None, :3], pose[None, 3:])
    # Never set velocities, apply forces, or wake up the kinematic actor.
    return command


def read_contacts(headers, contacts, head_id, tip_ids, lost_event):
    for h in headers:
        pair = frozenset((h.collider0, h.collider1))
        if head_id in pair and tip_ids.intersection(pair):
            if h.type == lost_event:
                contacts.discard(pair)
            else:
                contacts.add(pair)


def socket_geometry_from_stage(stage, path, board_path=BOARD):
    return SocketGeometry(**{field.name: float(stage.GetPrimAtPath(
        board_path if field.name.startswith('head_') else path
    ).GetAttribute('socket_geometry:' + field.name).Get()) for field in fields(SocketGeometry)})
