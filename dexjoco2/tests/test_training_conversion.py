"""Check the conversion inputs without installing the LeRobot training stack."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from tools.training import dexjoco2lerobot as converter
from tools.training.common.policy_contract import WRENCH_CONVENTION
from .helpers import write_episode


@pytest.fixture
def core(tmp_path):
    frames = {side: dict(world_from_base=np.eye(4), link7_to_canonical_wrist=np.eye(4))
              for side in ('right', 'left')}
    frames['left']['world_from_base'][1, 3] = 1.
    path = write_episode(tmp_path / 'core/insert_usb', robot_frames=dict(sides=frames))
    meta = json.loads((path / 'metadata.json').read_text())
    path = path.rename(path.parent / meta['episode_id'])
    contacts = {k: meta[k] for k in ('task_name', 'episode_id', 'frames', 'data_fps')}
    contacts.update(conventions=dict(WRENCH_CONVENTION, sides=meta['hands'], fingers=meta['fingers']),
                    features={'finger_wrench': dict(shape=[2, 5, 6], dtype='float32')})
    (path / 'contacts.json').write_text(json.dumps(contacts))
    zarr.save_array(str(path / 'contacts.zarr/finger_wrench'), np.zeros((3, 2, 5, 6), np.float32))
    return path


def test_conversion_preserves_real_zeros_and_joint_values(core):
    _, arrays, _, state, _, durations, *_ = converter.load_episode(core, 'insert_usb', ['core'])
    np.testing.assert_array_equal(state[:, 0], np.array([0., .04, .08], np.float32))
    np.testing.assert_allclose(durations * 120, [4, 4, 3])
    wrench = converter.raw_frame(arrays['observation.finger_wrench.right'], 0)
    np.testing.assert_array_equal(wrench, np.zeros((5, 6), np.float32))


@pytest.mark.parametrize('relative', [
    'episode.zarr/data/observation/robot_joint_position/0.0.0',
    'episode.zarr/data/observation/wrist_pose/0.0.0',
    'episode.zarr/data/action/0.0',
    'episode.zarr/data/timestamp/0',
    'episode.zarr/final_observation/timestamp/0',
    'contacts.zarr/finger_wrench/0.0.0.0',
])
@pytest.mark.parametrize('damage', ['missing', 'empty'])
def test_conversion_rejects_incomplete_chunks(core, relative, damage):
    chunk = core / relative
    assert chunk.stat().st_size > 0
    if damage == 'missing':
        chunk.unlink()
    else:
        chunk.write_bytes(b'')
    with pytest.raises(ValueError, match='Missing or empty Zarr chunk') as error:
        converter.load_episode(core, 'insert_usb', ['core'])
    assert str(chunk) in str(error.value)
    if 'final_observation' not in relative:
        assert 'rows [0, 3)' in str(error.value)


def test_conversion_rejects_undecodable_joint_chunk(core):
    chunk = core / 'episode.zarr/data/observation/robot_joint_position/0.0.0'
    chunk.write_bytes(b'invalid compressed data')
    with pytest.raises(ValueError, match='Unreadable Zarr array: .*robot_joint_position'):
        converter.load_episode(core, 'insert_usb', ['core'])


@pytest.mark.parametrize('key, value', [('shape', [2, 2, 29]), ('dtype', '<f8')])
def test_conversion_rejects_wrong_joint_layout(core, key, value):
    descriptor = core / 'episode.zarr/data/observation/robot_joint_position/.zarray'
    layout = json.loads(descriptor.read_text())
    layout[key] = value
    descriptor.write_text(json.dumps(layout))
    with pytest.raises(ValueError, match='Unexpected array layout.*robot_joint_position'):
        converter.load_episode(core, 'insert_usb', ['core'])


@pytest.mark.parametrize('field', ['tactile', 'finger_wrench'])
def test_legacy_sensor_checks_include_partial_last_chunk(core, field):
    meta = json.loads((core / 'metadata.json').read_text())
    meta['tactile'] = dict(WRENCH_CONVENTION, sides=meta['hands'], fingers=meta['fingers'],
                           resolution=[240, 240], tactile_unit='mm')
    (core / 'metadata.json').write_text(json.dumps(meta))
    obs = core / 'episode.zarr/data/observation'
    for name, shape in [('tactile', (2, 5, 240, 240)), ('finger_wrench', (2, 5, 6))]:
        zarr.save_array(str(obs / name), np.zeros((3, *shape), np.float32), chunks=(2, *shape))
    chunk, = (obs / field).glob('1.*')
    chunk.unlink()
    with pytest.raises(ValueError, match='Missing or empty Zarr chunk') as error:
        converter.load_episode(core, 'insert_usb')
    assert f'{chunk} rows [2, 3)' in str(error.value)


def test_failed_validation_does_not_publish_partial_output(core, tmp_path, monkeypatch):
    args = SimpleNamespace(input_root=tmp_path, output=tmp_path / 'converted',
                           task='insert_usb', rgb_source=None)

    def fail_after_write(args, source, output, candidates, packages, skipped):
        output.mkdir()
        (output / 'conversion_progress.json').write_text('{}')
        assert not args.output.exists()
        (core / 'episode.zarr/data/observation/robot_joint_position/0.0.0').unlink()
        converter.load_episode(candidates[0], args.task, packages)

    monkeypatch.setattr(converter, 'write_and_validate', fail_after_write)
    with pytest.raises(ValueError, match='robot_joint_position'):
        converter.convert(args)
    assert not args.output.exists()
    assert not list(tmp_path.glob('.conversion-*'))


def test_only_publish_validated_output_once(core, tmp_path, monkeypatch):
    args = SimpleNamespace(input_root=tmp_path, output=tmp_path / 'converted',
                           task='insert_usb', rgb_source=None)

    def write_sample(args, source, output, candidates, packages, skipped):
        assert candidates == [core]
        _, _, _, state, *_ = converter.load_episode(core, args.task, packages)
        output.mkdir()
        np.save(output / 'state.npy', state)
        assert not args.output.exists()
        return len(state)

    monkeypatch.setattr(converter, 'write_and_validate', write_sample)
    converter.convert(args)
    with pytest.raises(FileExistsError):
        converter.convert(args)
    np.testing.assert_allclose(np.load(args.output / 'state.npy')[:, 0], [0., .04, .08])
