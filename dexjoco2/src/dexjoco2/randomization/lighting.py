"""Episode-scoped indoor illumination sampled from the authored scene baseline."""
import hashlib
from importlib import import_module
import json
import logging
import math
import random

import numpy as np
from scipy.spatial.transform import Rotation

from .lighting_geometry import SurfaceBarriers, clear_sweep, transform_probes

COMPONENTS = ('intensity', 'temperature', 'position', 'direction')
TEMPERATURE_BANDS = ((2700., 3500.), (3500., 4500.), (4500., 6500.))
MAX_POSE_ATTEMPTS = 64


def stream(seed, *keys):
    key = json.dumps([seed, *keys], separators=(',', ':')).encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))


def log_uniform(rng, low, high):
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def ball(rng, radius):
    direction = np.array([rng.gauss(0, 1) for _ in range(3)])
    length = np.linalg.norm(direction)
    return direction * (radius * rng.random() ** (1 / 3) / length) if length else np.zeros(3)


def displacement(rng, role):
    if role == 'ceiling':
        angle, radius = rng.uniform(0, 2 * math.pi), .1 * math.sqrt(rng.random())
        return np.array([radius * math.cos(angle), radius * math.sin(angle), rng.uniform(-.05, .05)])
    return ball(rng, .02 if role == 'strip' else .15)


def tilt(rng):
    # Uniform solid-angle cone about the original local -Z axis, with no roll.
    angle = math.acos(rng.uniform(math.cos(math.radians(10)), 1))
    azimuth = rng.uniform(0, 2 * math.pi)
    return np.array([math.cos(azimuth), math.sin(azimuth), 0.]) * angle


def finite(value, label, *, nonnegative=False):
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all() or (nonnegative and np.any(array < 0)):
        raise ValueError(f'Invalid lighting value: {label}')
    return array


def usd_float(value, label):
    array = finite(value, label)
    if np.any(np.abs(array) > np.finfo(np.float32).max):
        raise ValueError(f'Lighting value exceeds USD float precision: {label}')
    return np.asarray(value, dtype=np.float32).tolist()


def snapshot(stage, target):
    from pxr import UsdGeom
    prim = stage.GetPrimAtPath(target.path)
    if (not prim or not prim.IsActive() or prim.IsInstanceProxy()
            or prim.GetTypeName() not in ('RectLight', 'DiskLight', 'SphereLight')
            or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible'):
        raise ValueError(f'Missing or unsupported active indoor light: {target.path}')
    fields = ('intensity', 'exposure', 'color', 'enableColorTemperature', 'colorTemperature', 'normalize')
    values = {name: prim.GetAttribute('inputs:' + name).Get() for name in fields}
    for name in ('intensity', 'color', 'colorTemperature'):
        finite(values[name], target.path + '.' + name, nonnegative=True)
    finite(values['exposure'], target.path + '.exposure')
    if values['normalize'] not in (False, True, 0., 1.):
        raise ValueError(f'Invalid light normalization: {target.path}')
    if values['colorTemperature'] <= 0 or len(values['color']) != 3:
        raise ValueError(f'Invalid light color/temperature: {target.path}')
    values['color'] = list(values['color'])
    matrix = finite(np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T, target.path)
    scale = np.linalg.norm(matrix[:3, :3], axis=0)
    if (np.any(scale < 1e-8) or not np.allclose((matrix[:3, :3] / scale).T @ (matrix[:3, :3] / scale),
                                              np.eye(3), atol=1e-5)
            or np.linalg.det(matrix[:3, :3]) <= 0):
        raise ValueError(f'Light transform requires positive scale and no shear: {target.path}')
    probes = [[0., 0., 0.]]
    shape = {}
    names = ('width', 'height') if prim.GetTypeName() == 'RectLight' else ('radius',)
    for name in names:
        value = float(prim.GetAttribute('inputs:' + name).Get())
        finite(value, target.path + '.' + name, nonnegative=True)
        shape[name] = value
    if prim.GetTypeName() != 'SphereLight' and any(value <= 0 for value in shape.values()):
        raise ValueError(f'Area light requires positive dimensions: {target.path}')
    if prim.GetTypeName() == 'RectLight':
        probes += [[x * shape['width'] / 2, y * shape['height'] / 2, 0.] for x in (-1, 1) for y in (-1, 1)]
    else:
        probes += [[shape['radius'] * math.cos(a), shape['radius'] * math.sin(a), 0.]
                   for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        if prim.GetTypeName() == 'SphereLight':
            probes += [[0., 0., -shape['radius']], [0., 0., shape['radius']]]
    emissions = {}
    for path in target.emissions:
        attr = stage.GetAttributeAtPath(path)
        if not attr or attr.GetConnections():
            raise ValueError(f'Missing or connected fixture emission: {path}')
        value = finite(attr.Get(), path, nonnegative=True)
        if value.shape != (3,):
            raise ValueError(f'Fixture emission must be RGB: {path}')
        emissions[path] = value.tolist()
    return dict(prim_path=target.path, light_type=prim.GetTypeName(), attributes=values,
                world_matrix=matrix.tolist(), shape=shape, emissions=emissions), np.asarray(probes)


def plan_lighting(stage, policy, seed, components):
    """Validate all targets and build a complete plan before authoring any edits."""
    from pxr import UsdLux
    snapshots = [(group, target, *snapshot(stage, target)) for group in policy.groups for target in group.lights]
    barriers = SurfaceBarriers(stage) if components['position'] or components['direction'] else None
    global_scale = log_uniform(stream(seed, 'intensity'), .75, 1.33)
    temperature_rng = stream(seed, 'temperature')
    band = temperature_rng.choice(TEMPERATURE_BANDS)
    room_temperature = temperature_rng.uniform(*band)
    plan = []
    for group, target, original, probes in snapshots:
        group_rng = stream(seed, group.name, 'intensity')
        group_scale = log_uniform(group_rng, * ((.85, 1.15) if group.role == 'ceiling' else (.75, 1.25)))
        jitter = log_uniform(stream(seed, target.path, 'intensity'), .95, 1.05)
        multiplier = float(np.clip(global_scale * group_scale * jitter, *policy.intensity_limits))
        temperature = float(np.clip(room_temperature + stream(seed, group.name, 'temperature').uniform(-200, 200)
                                    + stream(seed, target.path, 'temperature').uniform(-150, 150), 2700, 6500))
        base = np.array(original['world_matrix'])
        world = base.copy()
        base_probes = transform_probes(base, probes)
        # Include the full swept emitter envelope, not only its origin.
        margin = .16 + 2 * np.linalg.norm(base_probes - base[:3, 3], axis=1).max() * math.sin(math.radians(5))
        triangles = barriers.nearby(base_probes, margin, target.fixture) if barriers else np.empty((0, 3, 3))
        warnings, attempts = [], 0
        directional = original['light_type'] != 'SphereLight'
        if components['position'] or (components['direction'] and directional):
            group_position = displacement(stream(seed, group.name, 'position'), group.role)
            group_tilt = tilt(stream(seed, group.name, 'direction'))
            for attempts in range(1, MAX_POSE_ATTEMPTS + 1):
                # First keep the group layout; if obstructed, try the full allowed
                # local envelope without moving any other light or geometry.
                weight = .8 if attempts <= MAX_POSE_ATTEMPTS // 2 else 0.
                delta = weight * group_position + (1 - weight) * displacement(
                    stream(seed, target.path, 'position', attempts), group.role)
                rotation = weight * group_tilt + (1 - weight) * tilt(stream(seed, target.path, 'direction', attempts))
                world = base.copy()
                if components['position']:
                    world[:3, 3] += delta
                if components['direction'] and directional:
                    scale = np.linalg.norm(base[:3, :3], axis=0)
                    world[:3, :3] = (base[:3, :3] / scale) @ Rotation.from_rotvec(rotation).as_matrix() @ np.diag(scale)
                if clear_sweep(base_probes, transform_probes(world, probes), triangles):
                    break
            else:
                world = base.copy()
                warnings.append('No collision-free emitter pose after 64 attempts; retained authored pose.')
        values = dict(original['attributes'])
        if components['intensity']:
            values['intensity'] = usd_float(values['intensity'] * multiplier, target.path + '.intensity')
        if components['temperature']:
            temperature = usd_float(temperature, target.path + '.colorTemperature')
            values.update(color=[1., 1., 1.], enableColorTemperature=True, colorTemperature=temperature)
        emissions = {}
        color = np.asarray(UsdLux.BlackbodyTemperatureAsRgb(temperature), dtype=float)
        luminance = np.array([.2126, .7152, .0722])
        for path, value in original['emissions'].items():
            value = np.array(value)
            if components['temperature']:
                value = color * ((value @ luminance) / (color @ luminance))
            if components['intensity']:
                value *= multiplier
            emissions[path] = usd_float(value, path)
        direction0 = -base[:3, 2] / np.linalg.norm(base[:3, 2])
        direction1 = -world[:3, 2] / np.linalg.norm(world[:3, 2])
        plan.append(dict(prim_path=target.path, sampling_group=group.name, role=group.role,
                         original=original, applied=dict(attributes=values, world_matrix=world.tolist(), emissions=emissions),
                         global_intensity_multiplier=global_scale, group_intensity_multiplier=group_scale,
                         intensity_multiplier=multiplier if components['intensity'] else 1.,
                         temperature_band_k=list(band), room_temperature_k=room_temperature,
                         position_offset_m=(world[:3, 3] - base[:3, 3]).tolist(),
                         direction_offset_degrees=math.degrees(math.acos(float(np.clip(direction0 @ direction1, -1, 1)))),
                         pose_attempts=attempts, warnings=warnings))
    return plan


def lighting(stage, task, rng, *, components=None):
    components = dict.fromkeys(COMPONENTS, True) if components is None else dict(components)
    if set(components) != set(COMPONENTS) or any(type(value) is not bool for value in components.values()):
        raise ValueError('Lighting components must be four boolean switches')
    if not any(components.values()):
        return []
    from pxr import Gf, Sdf, Usd, UsdGeom
    policy = import_module(f'dexjoco2.tasks.{task}.randomization').LIGHTING
    # A separate, empty session gives the authored baseline even when the same
    # randomizer is applied twice. Existing replay appearance overrides stay on
    # the live stage; no preceding light result is used as a sampling baseline.
    baseline = Usd.Stage.Open(stage.GetRootLayer(), Sdf.Layer.CreateAnonymous('lighting_baseline'))
    seed = rng.getrandbits(128)
    plan = plan_lighting(baseline, policy, seed, components)
    # Obstacle geometry is unchanged by the replay appearance randomizers.
    # Check live targets too, before touching the session, including emitters.
    for group in policy.groups:
        for target in group.lights:
            snapshot(stage, target)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for row in plan:
            prim = stage.GetPrimAtPath(row['prim_path'])
            applied = row['applied']
            fields = []
            if components['intensity']:
                fields.append('intensity')
            if components['temperature']:
                fields += ['color', 'enableColorTemperature', 'colorTemperature']
            for field in fields:
                value = applied['attributes'][field]
                prim.GetAttribute('inputs:' + field).Set(Gf.Vec3f(*value) if field == 'color' else value)
            if components['position'] or (components['direction'] and row['original']['light_type'] != 'SphereLight'):
                xform = UsdGeom.Xformable(prim)
                reset = xform.GetResetXformStack()
                parent = np.eye(4) if reset else np.asarray(UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0)).T
                local = np.linalg.solve(parent, np.array(applied['world_matrix']))
                name = 'xformOp:transform:replayLighting'
                attr = prim.GetAttribute(name)
                op = UsdGeom.XformOp(attr) if attr else xform.AddTransformOp(opSuffix='replayLighting')
                op.Set(Gf.Matrix4d(local.T.tolist()))
                xform.SetXformOpOrder([op], resetXformStack=reset)
            if components['intensity'] or components['temperature']:
                for path, value in applied['emissions'].items():
                    stage.GetAttributeAtPath(path).Set(Gf.Vec3f(*value))
            for warning in row['warnings']:
                logging.getLogger(__name__).warning('%s: %s', row['prim_path'], warning)
    return plan
