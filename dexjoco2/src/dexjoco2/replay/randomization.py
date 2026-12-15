"""Episode-scoped replay augmentation, authored only in the USD session layer."""
import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import random


from dexjoco2.paths import resource_root
from dexjoco2.randomization.lighting import COMPONENTS as LIGHTING_COMPONENTS, lighting
from dexjoco2.randomization.camera import COMPONENTS as CAMERA_COMPONENTS, camera_frames, sample_camera_configuration


def appearance_candidates(library):
    """The base asset plus the current catalog, without a second original slot."""
    from pxr import Usd

    catalog = library.with_name('catalog.json')
    rows = json.loads(catalog.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'Appearance catalog must be a nonempty list: {catalog}')
    names = [row.get('variant') if isinstance(row, dict) else None for row in rows]
    if (any(not isinstance(name, str) or not name or name == 'original' for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(f'Appearance catalog requires distinct non-original variants: {catalog}')
    source = Usd.Stage.Open(str(library))
    if not source or not source.GetDefaultPrim():
        raise ValueError(f'Appearance library requires a default prim: {library}')
    available = set(source.GetDefaultPrim().GetVariantSet('appearance').GetVariantNames())
    if not set(names) <= available:
        raise ValueError(f'Appearance catalog variants missing from {library}: {sorted(set(names) - available)}')
    return ['original', *sorted(names)]


def plan_appearances(targets, groups, task, rng):
    """Resolve group members by asset name or exact instance path before sampling."""
    members = {}
    for name, objects in groups.items():
        if not name or len(objects) < 2 or len(set(objects)) != len(objects):
            raise ValueError(f'Appearance group requires a name and distinct members: {task}/{name}')
        grouped = []
        for obj in objects:
            key = 'prim_path' if obj.startswith('/') else 'object'
            matches = [target for target in targets if target[key] == obj]
            if len(matches) != 1:
                raise ValueError(f'Appearance group {task}/{name} requires exactly one {obj}; found {len(matches)}')
            path = matches[0]['prim_path']
            if path in members:
                raise ValueError(f'Object belongs to multiple appearance groups: {task}/{obj}')
            members[path] = name
            grouped.append(matches[0])
        if any(target['candidates'] != grouped[0]['candidates'] for target in grouped[1:]):
            raise ValueError(f'Appearance group candidates must match: {task}/{name}')

    # Independent keyed streams keep unrelated objects stable when a group or
    # another object is added. The caller already scopes this RNG to the episode.
    seed = rng.getrandbits(128)
    choices = {}
    plan = []
    for target in sorted(targets, key=lambda target: target['prim_path']):
        group = members.get(target['prim_path'])
        unit = ('group', group) if group is not None else ('object', target['prim_path'])
        if unit not in choices:
            key = json.dumps([seed, task, *unit], separators=(',', ':')).encode()
            stream = random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))
            choices[unit] = stream.choice(target['candidates'])
        plan.append(dict(target, selection=choices[unit], sampling_group=group))
    return plan


def core_appearance(stage, task, rng):
    """Discover object-local appearance libraries through composed core assets.

    Each catalog variant and the base asset are equally likely. Task-owned
    groups share one choice; other objects sample independently. Objects
    without a library keep their authored appearance.
    """
    root = resource_root()
    core = root / 'assets/tasks' / task / 'core'
    targets = []
    # Collect before editing: adding a reference can invalidate USD traversal.
    for prim in stage.Traverse():
        for spec in prim.GetPrimStack():
            asset = Path(spec.layer.realPath)
            if (asset.name != 'asset.usda' or asset.parent.parent != core
                    or str(spec.path) != '/' + spec.layer.defaultPrim):
                continue
            library = asset.parent / 'appearances/library.usda'
            if library.is_file():
                targets.append(dict(prim_path=str(prim.GetPath()), object=asset.parent.name,
                                    library=library, candidates=appearance_candidates(library)))
            break

    policy = import_module(f'dexjoco2.tasks.{task}.randomization')
    plan = plan_appearances(targets, getattr(policy, 'APPEARANCE_GROUPS', {}), task, rng)
    return apply_appearances(stage, plan)


def apply_appearances(stage, plan):
    """Apply a validated appearance plan without changing source asset layers."""
    from pxr import Sdf, Usd
    root = resource_root()
    selections = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for target in plan:
            path, library, selected = (target[key] for key in ('prim_path', 'library', 'selection'))
            prim = stage.GetPrimAtPath(path)
            if selected == 'original':
                # Use the existing base reference, including for libraries that
                # have no original variant. Also undo a previous sampled look.
                prim.GetReferences().RemoveReference(Sdf.Reference(str(library)))
                prim.GetVariantSet('appearance').BlockVariantSelection()
            else:
                # Scene placement/physics opinions retain their strength.
                prim.GetReferences().AddReference(str(library), position=Usd.ListPositionFrontOfPrependList)
                if not prim.GetVariantSet('appearance').SetVariantSelection(selected):
                    raise ValueError(f'Could not select {selected} on {path}')
            selections.append(dict(prim_path=path, library=library.relative_to(root).as_posix(),
                                   variant_set=None if selected == 'original' else 'appearance',
                                   selection=selected, candidates=target['candidates'],
                                   sampling_group=target['sampling_group']))
    return selections


def environment_appearance(stage, task, rng, scope):
    """Sample only task-declared, reviewed environment assets and their instances."""
    policy = import_module(f'dexjoco2.tasks.{task}.randomization').ENVIRONMENT_APPEARANCES[scope]
    root = resource_root() / 'assets/tasks' / task / 'environment'
    discovered = {asset: [] for asset in policy}
    # Asset identity, rather than a scene node name, also handles nested instances.
    for prim in stage.Traverse():
        for spec in prim.GetPrimStack():
            path = Path(spec.layer.realPath)
            if path.name != 'asset.usda' or not path.is_relative_to(root):
                continue
            if str(spec.path) != '/' + spec.layer.defaultPrim:
                continue
            asset = path.parent.relative_to(root).as_posix()
            if asset in discovered:
                discovered[asset].append(str(prim.GetPath()))
            break
    targets, groups = [], {}
    for asset, config in sorted(policy.items()):
        if not discovered[asset]:
            raise ValueError(f'Missing declared environment appearance asset: {task}/{asset}')
        library = root / asset / 'appearances/library.usda'
        candidates = appearance_candidates(library)
        if not config['include_original']:
            candidates.remove('original')
        group = config['group']
        unit = ('group', group) if group is not None else ('asset', asset)
        if unit in groups and groups[unit] != candidates:
            raise ValueError(f'Environment appearance group candidates differ: {task}/{scope}/{group}')
        groups[unit] = candidates
        for path in sorted(set(discovered[asset])):
            targets.append(dict(prim_path=path, library=library, candidates=candidates,
                                sampling_group=group, unit=unit))
    seed = rng.getrandbits(128)
    choices = {}
    plan = []
    for target in targets:
        unit = target.pop('unit')
        if unit not in choices:
            key = json.dumps([seed, task, scope, *unit], separators=(',', ':')).encode()
            choices[unit] = random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big')).choice(target['candidates'])
        plan.append(dict(target, selection=choices[unit]))
    return apply_appearances(stage, plan)


def workspace_appearance(stage, task, rng):
    return environment_appearance(stage, task, rng, 'workspace')


def background_appearance(stage, task, rng):
    return environment_appearance(stage, task, rng, 'background')


# New replay randomizers share the master switch, individual switches, independent
# RNG streams and metadata. Each handler runs once before physics initialization.
RANDOMIZERS = {'core_appearance': core_appearance,
              'workspace_appearance': workspace_appearance,
              'background_appearance': background_appearance,
              'lighting': lighting}


def add_randomization_arguments(parser):
    parser.add_argument('--random', action=argparse.BooleanOptionalAction, default=False,
                        help='Enable replay randomization (default: off); --no-random disables all kinds.')
    for name in (*RANDOMIZERS, 'camera'):
        parser.add_argument('--random-' + name.replace('_', '-'),
                            action=argparse.BooleanOptionalAction, default=True,
                            help=f'Include {name} when --random is enabled (default: included).')
    for name in LIGHTING_COMPONENTS:
        parser.add_argument('--random-lighting-' + name, action=argparse.BooleanOptionalAction, default=True,
                            help=f'Randomize indoor light {name} when lighting is enabled (default: included).')
    for name in CAMERA_COMPONENTS:
        parser.add_argument('--random-camera-' + name, action=argparse.BooleanOptionalAction, default=True,
                            help=f'Randomize export camera {name} when camera randomization is enabled.')
    parser.add_argument('--random-seed', type=int,
                        help='Reproduce replay randomization for each source episode; default: fresh entropy.')


class ReplayRandomization:
    def __init__(self, args, task, episode_id):
        self.task = task
        self.episode_id = episode_id
        enabled = bool(getattr(args, 'random', False))
        configured = {name: bool(getattr(args, 'random_' + name, True)) for name in (*RANDOMIZERS, 'camera')}
        seed = getattr(args, 'random_seed', None)
        if seed is None and enabled and any(configured.values()):
            seed = random.SystemRandom().getrandbits(64)
        self.metadata = dict(enabled=enabled, seed=seed, kinds={
            name: dict(configured=value, enabled=enabled and value, selections=[])
            for name, value in configured.items()})
        if 'lighting' in self.metadata['kinds']:
            self.metadata['kinds']['lighting']['components'] = {
                name: bool(getattr(args, 'random_lighting_' + name, True)) for name in LIGHTING_COMPONENTS}
        self.metadata['kinds']['camera']['components'] = {
            name: bool(getattr(args, 'random_camera_' + name, True)) for name in CAMERA_COMPONENTS}

    def stream(self, name):
        key = f'{self.metadata["seed"]}:{self.episode_id}:{name}'.encode()
        return random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))

    @property
    def camera_randomized(self):
        return bool(self.metadata['kinds']['camera']['selections'])

    def camera_configuration(self, stage, configuration, source):
        # Export cameras are created after restoring source state/calibration;
        # stage setup is too early and would also alter task visibility sensors.
        details = self.metadata['kinds']['camera']
        details.update(configuration_source=source, selections=[])
        if not details['enabled'] or not any(details['components'].values()):
            return configuration
        parents, basis = camera_frames(stage, configuration)
        result, details['selections'] = sample_camera_configuration(
            configuration, parents, basis, self.stream('camera'), components=details['components'])
        return result

    def apply(self, stage):
        for name, handler in RANDOMIZERS.items():
            details = self.metadata['kinds'][name]
            if not details['enabled']:
                continue
            # Stable per source and kind: batch order and new randomizers cannot
            # perturb an existing choice. Record the seed even with fresh entropy.
            rng = self.stream(name)
            options = {'components': details['components']} if name == 'lighting' else {}
            details['selections'] = handler(stage, self.task, rng, **options)
