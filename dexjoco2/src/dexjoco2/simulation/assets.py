"""Full task asset fingerprints and informational replay difference reports."""

import hashlib
import json
from pathlib import Path

from dexjoco2.paths import resource_root


def file_sha256(path):
    """Hash large meshes and textures without loading the whole file into RAM."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def scene_group_hashes(task):
    """Fingerprint the canonical scene and every file in the task asset directory.

    Includes every task asset and the explicit shared environment dependency
    closure, including unselected appearance variants and their provenance.
    """
    root = resource_root()
    directory = root / 'assets/tasks' / task
    files = [root / 'src/dexjoco2/tasks' / task / 'scene.usda']
    files.extend(sorted(path for path in directory.rglob('*') if path.is_file()))
    files.extend(environment_dependencies(task))
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in files}


def environment_dependencies(task):
    """Read the generated shared dependency closure without requiring USD/Kit."""
    root = resource_root()
    manifest = root / 'assets/tasks' / task / 'environment/shared/appearance_dependencies.json'
    if not manifest.is_file():
        return []  # Tasks without shared environment looks have no dependencies.
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or any(not isinstance(p, str) for p in entries):
        raise ValueError(f'Invalid environment dependency manifest: {manifest}')
    if len(set(entries)) != len(entries):
        raise ValueError(f'Duplicate environment dependency: {manifest}')
    shared = (root / 'assets/environment/shared').resolve()
    paths = []
    for entry in entries:
        relative = Path(entry)
        path = root / relative
        if (relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(shared)
                or not path.is_file()):
            raise ValueError(f'Missing or invalid shared environment dependency: {entry}')
        paths.append(path)
    return paths


def scene_asset_metadata(task, scene_path):
    """Capture one manifest plus the actual entry scene (possibly a wrapper)."""
    hashes = scene_group_hashes(task)
    root = resource_root()
    canonical = root / 'src/dexjoco2/tasks' / task / 'scene.usda'
    scene_hash = (hashes[canonical.relative_to(root).as_posix()]
                  if Path(scene_path).resolve() == canonical.resolve() else file_sha256(scene_path))
    return dict(scene_sha256=scene_hash, scene_asset_file_sha256=hashes)


def asset_difference_report(task, source, current):
    """Describe byte differences without deciding whether replay may execute."""
    saved = source['scene_asset_file_sha256']
    active = current['scene_asset_file_sha256']
    prefix = f'assets/tasks/{task}/'
    changes = dict(added=[], removed=[], modified=[])
    for path in sorted(saved.keys() | active.keys()):
        before, after = saved.get(path), active.get(path)
        if before == after:
            continue
        relative = path.removeprefix(prefix)
        group = ('scene' if path == f'src/dexjoco2/tasks/{task}/scene.usda' else
                 'environment_shared' if path.startswith('assets/environment/shared/') else
                 'core' if relative.startswith('core/') else
                 'workspace' if relative.startswith('environment/workspace/') else
                 'background' if relative.startswith('environment/background/') else 'other')
        status = 'added' if path not in saved else 'removed' if path not in active else 'modified'
        changes[status].append(dict(path=path, group=group, source_sha256=before, replay_sha256=after))
    scene = dict(source_sha256=source['scene_sha256'], replay_sha256=current['scene_sha256'],
                 changed=source['scene_sha256'] != current['scene_sha256'])
    return dict(matches_source=not scene['changed'] and not any(changes.values()),
                scene=scene, **changes)
