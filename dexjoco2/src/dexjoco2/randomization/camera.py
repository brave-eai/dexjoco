"""Episode-fixed camera mounting perturbations, separate from task sensors."""
import hashlib
import json
import random

import numpy as np
from scipy.spatial.transform import Rotation

from dexjoco2.simulation.camera_calibration import (
    CAMERA_NAMES, checked_matrix, validate_configuration,
)

COMPONENTS = ('position', 'rotation')


def camera_frames(stage, configuration):
    """Read live parents and the robot's horizontal frame before export authoring."""
    from pxr import UsdGeom
    cache = UsdGeom.XformCache()
    parents = {}
    for name in CAMERA_NAMES:
        path = configuration['cameras'][name]['parent']
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f'Missing camera parent: {path}')
        parents[name] = checked_matrix(np.asarray(cache.GetLocalToWorldTransform(prim)).T, path)
    bases = [checked_matrix(np.asarray(cache.GetLocalToWorldTransform(p)).T, str(p.GetPath()))
             for p in stage.Traverse()
             if p.GetName() == 'panda_link0' and p.GetPath().HasPrefix('/World/Robot')]
    if (len(bases) != 2 or abs(bases[0][2, 0]) > 1e-6
            or not np.allclose(bases[0][:3, 0], bases[1][:3, 0], atol=1e-6)):
        raise ValueError('Camera randomization requires two parallel horizontal robot bases')
    forward = bases[0][:3, 0].copy()
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    up = np.array([0., 0., 1.])
    return parents, np.column_stack((forward, np.cross(up, forward), up))


def sample_camera_configuration(configuration, parents, ego_basis, rng, *, components):
    """Sample from the selected baseline; never accumulate a previous perturbation.

    Ego translation is in the horizontal robot frame. Ego rotation is a local
    XYZ Euler increment (pitch, yaw, roll); wrists translate in link7 and rotate
    about an isotropic local axis. Optics and image geometry are unchanged.
    """
    if set(components) != set(COMPONENTS) or any(type(v) is not bool for v in components.values()):
        raise ValueError('Camera components must be position/rotation boolean switches')
    result = validate_configuration(configuration)
    if not any(components.values()):
        return result, []
    basis = np.eye(4)
    basis[:3, :3] = ego_basis
    checked_matrix(basis, 'ego translation basis')
    seed = rng.getrandbits(128)

    def stream(name, component):
        key = json.dumps([seed, name, component], separators=(',', ':')).encode()
        return random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))

    selections = []
    for name in CAMERA_NAMES:
        row = result['cameras'][name]
        parent = checked_matrix(parents[name], name + '.parent')
        frame = 'world' if name == 'ego' else 'parent'
        base = np.array(row['local_to_' + frame])
        applied = base.copy()
        limit = .03 if name == 'ego' else .01
        delta = np.zeros(3)
        rotation = Rotation.identity()
        angles = None
        if components['position']:
            position_rng = stream(name, 'position')
            delta = np.array([position_rng.uniform(-limit, limit) for _ in range(3)])
            applied[:3, 3] += ego_basis @ delta if name == 'ego' else delta
        if components['rotation']:
            rotation_rng = stream(name, 'rotation')
            if name == 'ego':
                angles = [rotation_rng.uniform(-limit, limit) for limit in (5., 5., 2.)]
                rotation = Rotation.from_euler('xyz', angles, degrees=True)
            else:
                axis = np.array([rotation_rng.gauss(0, 1) for _ in range(3)])
                length = np.linalg.norm(axis)
                if length == 0:
                    axis, length = np.array([1., 0., 0.]), 1.
                rotation = Rotation.from_rotvec(axis / length * np.radians(rotation_rng.uniform(-5., 5.)))
            applied[:3, :3] = base[:3, :3] @ rotation.as_matrix()
        world_before = base if name == 'ego' else parent @ base
        local_before = np.linalg.solve(parent, base) if name == 'ego' else base
        world_after = applied if name == 'ego' else parent @ applied
        local_after = np.linalg.solve(parent, applied) if name == 'ego' else applied
        row.update(local_to_world=world_after.tolist(), local_to_parent=local_after.tolist())
        selections.append(dict(camera=name, parent=row['parent'],
            position_frame='robot_horizontal' if name == 'ego' else 'panda_link7',
            position_offset_m=delta.tolist(), position_limit_per_axis_m=limit,
            rotation_frame='original_camera_local', rotation_vector_rad=rotation.as_rotvec().tolist(),
            rotation_angle_degrees=float(np.degrees(rotation.magnitude())),
            pitch_yaw_roll_degrees=angles,
            original=dict(local_to_world=world_before.tolist(), local_to_parent=local_before.tolist()),
            applied=dict(local_to_world=world_after.tolist(), local_to_parent=local_after.tolist())))
    return validate_configuration(result), selections
