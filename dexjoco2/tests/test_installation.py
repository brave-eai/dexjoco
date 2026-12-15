"""Check resource paths without opening a USD stage."""
import re
from pathlib import Path

import pytest

from dexjoco2 import paths
from dexjoco2.robots.panda_sharpa import WristFrame
from dexjoco2.tasks import TASK_MAPPING


def test_checkout_and_robot_profiles():
    assert paths.source_root() == Path(__file__).resolve().parents[1]
    for side in ('right', 'left'):
        assert WristFrame.from_profile(side).link7_to_wrist.shape == (4, 4)


def test_resource_and_output_paths_are_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'source_root', lambda: None)
    monkeypatch.delenv('DEXJOCO2_RESOURCE_ROOT', raising=False)
    with pytest.raises(FileNotFoundError, match='DEXJOCO2_RESOURCE_ROOT'):
        paths.resource_root()
    bundle = tmp_path / 'bundle'
    (bundle / 'assets').mkdir(parents=True)
    scene = bundle / 'src/dexjoco2/tasks/example/scene.usda'
    scene.parent.mkdir(parents=True)
    scene.write_text('#usda 1.0\n')
    monkeypatch.setenv('DEXJOCO2_RESOURCE_ROOT', str(bundle))
    monkeypatch.setenv('DEXJOCO2_OUTPUT_ROOT', str(tmp_path / 'results'))
    assert paths.task_scene('example') == scene
    assert paths.asset_root() == bundle / 'assets'
    assert paths.output_root() == tmp_path / 'results'
    with pytest.raises(ValueError):
        paths.task_scene('../example')
    with pytest.raises(FileNotFoundError, match='Task scene is missing'):
        paths.task_scene('absent')


@pytest.mark.parametrize('task', TASK_MAPPING)
def test_scene_references_resolve_inside_assets(task):
    scene = paths.task_scene(task)
    references = re.findall(r'@([^@]+)@', scene.read_text())
    assert references, scene
    asset_root = paths.asset_root().resolve()
    for reference in references:
        asset = (scene.parent / reference).resolve()
        assert asset.is_relative_to(asset_root) and asset.is_file(), reference
