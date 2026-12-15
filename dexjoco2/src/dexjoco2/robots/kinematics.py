"""Capture fixed wrist mounts and include the task frame in the IK model."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .panda_sharpa import ARM_TIP_FRAME, IK_FRAME, SIDES, WristFrame, hand_joint_names


def wrist_urdf(urdf_path, wrist_frame):
    """Extend the arm's kinematics with the calibrated canonical wrist frame.

    The installed robot model stays untouched. Lula reads this derived URDF
    once when loading the solver; fixed tool geometry is part of its FK/IK.
    """
    root = ET.parse(urdf_path).getroot()
    links = {link.attrib['name'] for link in root.findall('link')}
    joint_name = 'canonical_wrist_mount'
    if ARM_TIP_FRAME not in links:
        raise ValueError(f'IK model is missing {ARM_TIP_FRAME}')
    if IK_FRAME in links or any(j.get('name') == joint_name for j in root.findall('joint')):
        raise ValueError('IK source model already defines the canonical wrist mount')
    transform = wrist_frame.link7_to_wrist
    ET.SubElement(root, 'link', name=IK_FRAME)
    joint = ET.SubElement(root, 'joint', name=joint_name, type='fixed')
    ET.SubElement(joint, 'parent', link=ARM_TIP_FRAME)
    ET.SubElement(joint, 'child', link=IK_FRAME)
    ET.SubElement(joint, 'origin',
                  xyz=' '.join(format(v, '.17g') for v in transform[:3, 3]),
                  rpy=' '.join(format(v, '.17g') for v in
                               Rotation.from_matrix(transform[:3, :3]).as_euler('xyz')))
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def capture_wrist_frames(robots):
    """Snapshot fixed mounts once, before any controller moves the robots.

    PhysX world poses have finite precision. Re-estimating a fixed transform
    after motion would change the IK model when a controller is recreated.
    The runtime owns these immutable frames throughout resets/re-engagement.
    """
    frames = {}
    for robot in robots:
        for side in SIDES:
            if not set(hand_joint_names(side)).issubset(robot.dof_names):
                continue
            if side in frames:
                raise ValueError(f'Duplicate {side} robot wrist calibration')
            view = robot._articulation_view
            poses = np.asarray(view._physics_view.get_link_transforms()[0], dtype=float)

            def body(name):
                index = view.get_body_index(name)
                if index is None or not 0 <= index < len(poses):
                    raise ValueError(f'Missing wrist calibration body: {name}')
                pose = poses[index]
                matrix = np.eye(4)
                matrix[:3, 3] = pose[:3]
                matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
                return matrix

            frames[side] = WristFrame.from_body_poses(
                body(ARM_TIP_FRAME), body(f'{side}_hand_flange'), body(f'{side}_hand_wrist'))
    return frames
