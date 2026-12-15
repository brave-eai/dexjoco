"""Episode physical parameters, applied before PhysX creation and restored absolutely.

No asset edits, process-global config mutation, range clipping on replay, or draws
on restoration. Independent keyed streams make unrelated groups/layouts irrelevant.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import numpy as np
from .physics_config import ConfigScale, FrictionScale, MassScale, UsdScale


def multiplier(seed, task, index, name, spread):
    digest = hashlib.sha256(f'{seed}:{task}:{index}:{name}'.encode()).digest()
    return float(np.random.default_rng(int.from_bytes(digest[:16], 'little')).uniform(1-spread, 1+spread))


def _value(value):
    if isinstance(value, (float, int)):
        return float(value)
    return [float(v) for v in value]


def _finite(value, *, zero=False):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"Expected numeric physical value: {value!r}")
    a = raw.astype(float)
    if not np.isfinite(a).all() or np.any(a < 0) or (not zero and np.any(a == 0)):
        raise ValueError(f'Invalid physical value: {value!r}')
    return a


class PhysicsRandomization:
    def __init__(self, stage, task, policy):
        self.stage, self.task, self.policy = stage, task, policy
        self.enabled, self.seed = False, 0
        self.bindings = []
        self.current = None
        self.restoring = False
        self.entries, self.groups, self.materials = {}, {}, {}
        for group in policy.groups:
            target = group.target
            keys = []
            if isinstance(target, ConfigScale):
                default = target.config_class()
                for field, unit in target.fields:
                    keys.append(self._add(f'{target.scope}.{field}', getattr(default, field), unit,
                                          scope=target.scope, field=field))
            else:
                from pxr import Usd, UsdPhysics, UsdShade
                for path in target.paths:
                    prim = stage.GetPrimAtPath(path)
                    if not prim:
                        raise ValueError(f'Missing physics target: {path}')
                    if isinstance(target, MassScale):
                        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                            raise ValueError(f'Mass target is not a rigid body: {path}')
                        attrs = (('physics:mass', 'kg'), ('physics:diagonalInertia', 'kg*m^2'))
                    elif isinstance(target, FrictionScale):
                        if not prim.HasAPI(UsdPhysics.MaterialAPI):
                            raise ValueError(f'Friction target is not a physics material: {path}')
                        destination = path
                        colliders = []
                        for root in (target.roots or ('/World',)):
                            root_prim = stage.GetPrimAtPath(root)
                            if not root_prim:
                                raise ValueError(f'Missing friction subtree: {root}')
                            for collider in Usd.PrimRange(root_prim):
                                if collider.HasAPI(UsdPhysics.CollisionAPI):
                                    material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial('physics')
                                    if material and str(material.GetPath()) == path:
                                        colliders.append(str(collider.GetPath()))
                        if not colliders:
                            raise ValueError(f'Friction material has no selected colliders: {path}')
                        if target.roots:
                            destination = '/World/PhysicsRandomization/' + group.name
                            with Usd.EditContext(stage, stage.GetSessionLayer()):
                                material = UsdShade.Material.Define(stage, destination)
                                material.GetPrim().GetInherits().AddInherit(path)
                                for collider in colliders:
                                    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(collider)).Bind(
                                        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                                        materialPurpose='physics')
                            prim = material.GetPrim()
                        mode = prim.GetAttribute('physxMaterial:frictionCombineMode').Get() or 'average'
                        self.materials[destination] = dict(source=path, colliders=colliders, combine_mode=mode)
                        path = destination
                        attrs = (('physics:staticFriction', '1'), ('physics:dynamicFriction', '1'))
                    elif isinstance(target, UsdScale):
                        attrs = target.attributes
                    else:
                        raise TypeError(target)
                    for attr, unit in attrs:
                        attribute = prim.GetAttribute(attr)
                        value = attribute.Get() if attribute else None
                        if value is None:
                            raise ValueError(f'Missing physical attribute: {path}.{attr}')
                        keys.append(self._add(path+'.'+attr, _value(value), unit,
                                              path=path, attribute=attr))
            self.groups[group.name] = keys

    def _add(self, key, value, unit, **target):
        if key in self.entries:
            raise ValueError(f'Overlapping physical groups: {key}')
        array = _finite(value, zero=True)
        if target.get('attribute') == 'physics:mass' and float(array) <= 0:
            raise ValueError(f'Mass must be explicitly positive: {key}')
        if target.get('attribute') == 'physics:diagonalInertia':
            if array.shape != (3,) or (np.any(array == 0) and not np.all(array == 0)):
                raise ValueError(f'Inertia must be positive or automatic: {key}')
        self.entries[key] = dict(base=value, unit=unit, **target)
        return key

    def configure(self, enabled, seed):
        if type(enabled) is not bool or type(seed) is not int or seed < 0:
            raise ValueError('Physics randomization requires a boolean and nonnegative integer seed')
        self.enabled, self.seed = enabled, seed

    def sample(self, index, *, nominal=False):
        enabled = self.enabled and not nominal
        groups = {}
        for group in self.policy.groups:
            scale = multiplier(self.seed, self.task, index, group.name, group.spread) if enabled else 1.
            groups[group.name] = dict(range=[1-group.spread, 1+group.spread], multiplier=scale,
                values={key: dict(**deepcopy(self.entries[key]),
                    value=(np.asarray(self.entries[key]['base'])*scale).tolist()) for key in self.groups[group.name]})
        return dict(enabled=enabled, seed=self.seed, reset_index=index, groups=groups,
                    materials=deepcopy(self.materials), readback={})

    def validate(self, recipe):
        from dexjoco2.data.differences import report_difference
        if (not isinstance(recipe, dict) or set(recipe) != {'enabled', 'seed', 'reset_index', 'groups', 'materials', 'readback'}
                or type(recipe['enabled']) is not bool
                or any(type(recipe[k]) is not int or recipe[k] < 0 for k in ('seed', 'reset_index'))
                or not isinstance(recipe['groups'], dict)):
            raise ValueError('Invalid physics reset recipe')
        expected = self.sample(recipe['reset_index'], nominal=True)
        # Group/range drift is diagnostic; actual recorded target values are authoritative.
        saved_keys = set()
        for name, group in recipe['groups'].items():
            if not isinstance(group, dict) or set(group) != {'range', 'multiplier', 'values'}:
                raise ValueError('Invalid physics group record')
            limits = _finite(group['range'])
            scale = _finite(group['multiplier'])
            if limits.shape != (2,) or limits[0] > limits[1] or scale.shape != ():
                raise ValueError('Invalid physical sampling metadata')
            if not limits[0] <= float(scale) <= limits[1] or (not recipe['enabled'] and scale != 1):
                raise ValueError('Physical multiplier contradicts its recorded sampling metadata')
            if name in expected['groups'] and group['range'] != expected['groups'][name]['range']:
                report_difference('physics.range.'+name, group['range'], expected['groups'][name]['range'])
            if not isinstance(group['values'], dict):
                raise ValueError('Invalid physics values')
            for key, entry in group['values'].items():
                if key in saved_keys or key not in self.entries:
                    raise ValueError(f'Missing or ambiguous executable physics target: {key}')
                saved_keys.add(key)
                current = self.entries[key]
                if set(entry) != set(current) | {'value'}:
                    raise ValueError(f'Invalid physical parameter record: {key}')
                for field in set(current)-{'base'}:
                    if entry[field] != current[field]:
                        raise ValueError(f'Invalid physical parameter target/unit: {key}')
                value, base = _finite(entry['value'], zero=True), _finite(entry['base'], zero=True)
                if value.shape != np.asarray(current['base']).shape or base.shape != value.shape:
                    raise ValueError(f'Invalid physical parameter shape: {key}')
                if not np.allclose(value, base*float(scale), rtol=1e-6, atol=1e-12):
                    raise ValueError(f'Inconsistent physical multiplier: {key}')
                if current.get('attribute') == 'physics:mass' and value <= 0:
                    raise ValueError('Recorded mass must be positive')
                if current.get('attribute') == 'physics:diagonalInertia':
                    if np.any(value == 0) and not np.all(value == 0):
                        raise ValueError('Partial automatic inertia is invalid')
                    if 2*value.max() > value.sum() + 1e-10:
                        raise ValueError('Principal inertias violate the triangle inequality')
                if entry['base'] != current['base']:
                    report_difference('physics.baseline.'+key, entry['base'], current['base'])
        if saved_keys != set(self.entries):
            raise ValueError('Physics recipe must contain every configured parameter')
        if not isinstance(recipe['materials'], dict):
            raise ValueError('Invalid physics materials record')
        for material in recipe['materials'].values():
            if (not isinstance(material, dict) or set(material) != {'source', 'colliders', 'combine_mode'}
                    or not isinstance(material['source'], str)
                    or not isinstance(material['colliders'], list)
                    or any(not isinstance(p, str) or not p.startswith('/') for p in material['colliders'])
                    or material['combine_mode'] not in ('average', 'min', 'multiply', 'max')):
                raise ValueError('Invalid physics material binding record')
        if recipe['materials'] != self.materials:
            report_difference('physics.materials', recipe['materials'], self.materials)
        if not isinstance(recipe['readback'], dict):
            raise ValueError('Invalid physics readback')
        for values in recipe['readback'].values():
            if not isinstance(values, dict) or set(values) != {'mass', 'inertia'}:
                raise ValueError('Invalid mass readback')
            inertia = np.asarray(values['inertia'], dtype=float)
            if (_finite(values['mass']).shape != () or inertia.shape != (3, 3)
                    or not np.isfinite(inertia).all() or not np.allclose(inertia, inertia.T, atol=1e-10)
                    or np.min(np.linalg.eigvalsh(inertia)) <= 0):
                raise ValueError('Invalid mass/inertia readback')
        return deepcopy(recipe)

    def _values(self, scope):
        if self.current is None:
            return {}
        return {entry['field']: entry['value'] for g in self.current['groups'].values()
                for entry in g['values'].values() if entry.get('scope') == scope}

    def bind(self, owner, scope):
        # Preserve non-randomized options, including tactile and assist switches.
        if not self.restoring and self.current is not None and not self.current['enabled']:
            for group in self.current['groups'].values():
                for key, entry in group['values'].items():
                    if entry.get('scope') == scope:
                        value = float(getattr(owner.config, entry['field']))
                        _finite(value, zero=True)
                        self.entries[key]['base'] = value
                        entry['base'] = entry['value'] = value
        self.bindings.append((owner, scope))
        owner.config = replace(owner.config, **self._values(scope))

    def apply(self, recipe, *, restoring=False):
        from pxr import Gf, Usd
        self.current = self.validate(recipe)
        self.restoring = restoring
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for group in self.current['groups'].values():
                for entry in group['values'].values():
                    if 'path' in entry:
                        attr = self.stage.GetPrimAtPath(entry['path']).GetAttribute(entry['attribute'])
                        value = entry['value']
                        attr.Set(Gf.Vec3f(*value) if isinstance(value, list) else value)
                        # Persist the actual authored precision, not an unrounded
                        # float64 request for a USD float/float3 property.
                        entry['value'] = _value(attr.Get())
            for owner, scope in self.bindings:
                owner.config = replace(owner.config, **self._values(scope))

    def prepare_articulations(self, runtime):
        # Isaac caches first-initialization gains and reapplies them at World.reset.
        # Refresh that cache from the just-authored USD while stopped, before the
        # warm-up. No values are passed: set_gains only refreshes its defaults.
        # Otherwise collection silently keeps nominal springs while a fresh replay
        # process starts with the sampled springs, despite identical USD inputs.
        if runtime.reset_generation:
            for path, robot in {**runtime.robots, **runtime.mechanisms}.items():
                if path.startswith('/World/Objects/'):
                    robot._articulation_view.set_gains(save_to_usd=True)

    def verify(self, runtime):
        """Check native gains, mass and inertia after World.reset, including automatic inertia."""
        from dexjoco2.data.differences import report_difference
        actual = {}
        values = {key: entry for g in self.current['groups'].values() for key, entry in g['values'].items()}
        for robot in {**runtime.robots, **runtime.mechanisms}.values():
            view = robot._articulation_view._physics_view
            for i, path in enumerate(view.dof_paths[0]):
                for field, getter in (('stiffness', view.get_dof_stiffnesses), ('damping', view.get_dof_dampings)):
                    for axis in ('linear', 'angular'):
                        key = f'{path}.drive:{axis}:physics:{field}'
                        if key in values:
                            expected = values[key]['value'] * (180/np.pi if axis == 'angular' else 1.)
                            value = float(np.asarray(getter())[0, i])
                            if not np.isclose(value, expected, rtol=1e-6, atol=1e-9):
                                raise RuntimeError(f'Physical drive did not take effect: {key}: {value} != {expected}')
        for group in self.policy.groups:
            if not isinstance(group.target, MassScale):
                continue
            for path in group.target.paths:
                view = runtime.world.physics_sim_view.create_rigid_body_view(path)
                if view.count != 1:
                    raise RuntimeError(f'Cannot read physical body: {path}')
                mass = float(np.asarray(view.get_masses()).reshape(-1)[0])
                inertia = np.asarray(view.get_inertias()).reshape(3, 3)
                if not np.isfinite(inertia).all() or np.min(np.linalg.eigvalsh(inertia)) <= 0:
                    raise RuntimeError(f'Invalid effective inertia: {path}')
                entry = next(g['values'][path+'.physics:mass'] for g in self.current['groups'].values()
                             if path+'.physics:mass' in g['values'])
                if not np.isclose(mass, entry['value'], rtol=1e-5):
                    raise RuntimeError(f'Physical mass did not take effect: {path}: {mass} != {entry["value"]}')
                diagonal = next(g['values'][path+'.physics:diagonalInertia']['value']
                    for g in self.current['groups'].values() if path+'.physics:diagonalInertia' in g['values'])
                if np.any(diagonal) and not np.allclose(np.linalg.eigvalsh(inertia), sorted(diagonal), rtol=2e-4, atol=1e-10):
                    raise RuntimeError(f'Physical inertia did not take effect: {path}')
                actual[path] = dict(mass=mass, inertia=inertia.tolist())
        for path, saved in self.current['readback'].items():
            if (path not in actual or not np.isclose(saved['mass'], actual[path]['mass'], rtol=1e-5)
                    or not np.allclose(saved['inertia'], actual[path]['inertia'], rtol=1e-5, atol=1e-10)):
                report_difference('physics.readback.'+path, saved, actual.get(path))
        self.current['readback'] = actual
        runtime.layout.current['physics'] = deepcopy(self.current)


def bind_physics_config(owner, runtime, scope='task'):
    layout = vars(runtime).get('layout')
    physics = vars(layout).get('physics') if layout is not None else None
    if physics is not None:
        physics.bind(owner, scope)
