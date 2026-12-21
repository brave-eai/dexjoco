"""Check resource paths without opening a USD stage."""
from importlib.util import find_spec
import re
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from dexjoco2 import paths
from dexjoco2.robots.panda_sharpa import WristFrame
from dexjoco2.tasks import TASK_MAPPING


@pytest.mark.parametrize('command,option', [
    ('dexjoco2-demo', '--task'),
    ('dexjoco2-check-assets', '--task'),
    pytest.param('dexjoco2-view', '--scene', marks=pytest.mark.skipif(
        find_spec('isaaclab') is None, reason='Viewer options require Isaac Lab')),
    ('dexjoco2-collect', '--task'),
    ('dexjoco2-manus', '--build-only'),
    ('dexjoco2-vive', '--list-devices'),
])
def test_installed_command_outside_checkout(command, option, tmp_path, monkeypatch):
    monkeypatch.delenv('PYTHONPATH', raising=False)
    executable = Path(sysconfig.get_path('scripts')) / command
    help_text = subprocess.check_output([executable, '--help'], cwd=tmp_path, text=True)
    assert command in help_text and option in help_text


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


def test_collection_uses_one_sdk_without_a_prebuilt_client(tmp_path, monkeypatch):
    from dexjoco2.teleop.launcher import build_parser, make_plan

    sdk = tmp_path / 'sharpa-manus-sdk'
    include = sdk / 'retargeting_alg_release_V5.0/include'
    proto = sdk / 'client/third_party/protobuf/src'
    for path in (sdk / 'client/SharpaManusClient.cpp',
                 sdk / 'client/ManusSDK/lib/libManusSDK_Integrated.so',
                 proto / '.libs/libprotobuf.a', proto / 'protoc',
                 include / 'hand_retargeting_optimizer.so',
                 include / 'proto_hand/sharpa_hand.proto', include / 'proto_hand/sharpa_hand_pb2.py'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (proto / 'protoc').chmod(0o755)
    config = tmp_path / 'teleop.toml'
    config.write_text('[paths]\nsdk_root = "sharpa-manus-sdk"\n')
    monkeypatch.setenv('DEXJOCO2_SDK_ROOT', str(tmp_path / 'other'))
    args = build_parser().parse_args(['--task', 'insert_usb', '--config', str(config),
                                      '--retarget-python', sys.executable, '--dry-run'])
    client, worker, vive, collector = make_plan(args, [])
    assert client.cwd == sdk / 'client'
    assert client.command[:4] == [sys.executable, '-u', '-m', 'dexjoco2.teleop.start_manus']
    assert client.command[-2:] == ['--sdk-root', str(sdk)]
    assert vive.command[:4] == [sys.executable, '-u', '-m', 'dexjoco2.teleop.send_vive_pose']
    assert '--two-trackers' in vive.command
    assert worker.command[worker.command.index('--include-dir') + 1] == str(include)
    assert collector.sdk_root == sdk
    assert collector.command[:4] == [sys.executable, '-u', '-m', 'dexjoco2.cli.collect']
    (proto / '.libs/libprotobuf.a').unlink()
    with pytest.raises(ValueError, match='libprotobuf'):
        make_plan(args, [])


def test_unrecognized_manus_source_is_never_patched():
    from dexjoco2.teleop.start_manus import patched_source

    with pytest.raises(ValueError, match='v1.2.0'):
        patched_source(b'unknown client')
