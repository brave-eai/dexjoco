"""Exercise selective downloads and tactile assembly with tiny offline recordings."""
import io
import json
import tarfile
from uuid import uuid4

import numpy as np
import pytest
import zarr

from tools.data.public_dataset.archives import FILES, INDEX, MANIFEST, PACKAGES, archive, digest, extract
from tools.data.public_dataset.assemble_tactile import assemble
from tools.data.public_dataset.download import download
from tools.training import dexjoco2lerobot as converter
from tools.training.common.policy_contract import HAND_FIRST, WRENCH_CONVENTION, decode_policy_action
from .helpers import action, write_episode


def write_tar(path, member):
    with tarfile.open(path, 'w') as tar:
        info = tarfile.TarInfo(member)
        info.size = 2
        tar.addfile(info, io.BytesIO(b'{}'))


@pytest.fixture
def release(tmp_path):
    root = tmp_path / 'release'
    names = FILES | {archive(p, 'insert_usb') for p in PACKAGES}
    for name in names:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('unused')
    for package in ('rgb_standard', 'rgb_randomized'):
        write_tar(root / archive(package, 'insert_usb'), f'{package}/insert_usb/{uuid4()}/capture.json')
    (root / MANIFEST).write_text(''.join(f'{digest(root / name)}  {name}\n' for name in sorted(names)))
    return root


def test_selective_download_and_no_overwrite(release, tmp_path):
    requested = []

    def get(name):
        requested.append(name)
        return release / name

    dest = tmp_path / 'data'
    download(get, dest, ['insert_usb'], ['rgb_standard'])
    assert set(requested) == INDEX | {MANIFEST, 'rgb_standard/insert_usb.tar'}
    assert len(list(dest.glob('rgb_standard/insert_usb/*/capture.json'))) == 1
    with pytest.raises(FileExistsError):
        download(get, dest, None, ['rgb_standard'])


def test_bad_checksum_leaves_no_task(release, tmp_path):
    (release / 'rgb_standard/insert_usb.tar').write_bytes(b'truncated')
    dest = tmp_path / 'data'
    with pytest.raises(ValueError, match='SHA-256'):
        download(release.joinpath, dest, None, ['rgb_standard'])
    assert not (dest / 'rgb_standard').exists()


def test_mismatched_packages_are_not_installed(release, tmp_path):
    dest = tmp_path / 'data'
    with pytest.raises(ValueError, match='UUID'):
        download(release.joinpath, dest, None, ['rgb_standard', 'rgb_randomized'])
    assert not (dest / 'rgb_standard').exists() and not (dest / 'rgb_randomized').exists()


def test_reject_unsafe_member(tmp_path):
    path = tmp_path / 'task.tar'
    write_tar(path, f'rgb_standard/insert_usb/{uuid4()}/../other')
    with pytest.raises(ValueError, match='Unsafe'):
        extract(path, tmp_path / 'stage', 'rgb_standard', 'insert_usb')


def test_read_raw_step_from_parquet_index(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from examples.read_dataset import read_step

    uid = str(uuid4())
    index = tmp_path / 'metadata/episodes.parquet'
    index.parent.mkdir()
    pq.write_table(pa.table({'task': ['insert_usb'], 'episode_id': [uid], 'frames': [2]}), index)
    maps = np.zeros((2, 2, 5, 4, 4), np.float32)
    maps[1] = 1
    zarr.save_array(str(tmp_path / 'tactile' / 'insert_usb' / uid / 'maps.zarr'), maps)

    row, samples, _ = read_step(tmp_path, 'insert_usb', step=1)
    assert row['episode_id'] == uid
    np.testing.assert_array_equal(samples['tactile'], maps[1])


def test_assemble_preserves_recorded_arrays_and_rejects_missing_chunks(tmp_path):
    uid = str(uuid4())
    core, tactile, target = [tmp_path / p / uid for p in ('core', 'tactile', 'assembled')]
    common = dict(task_name='insert_usb', episode_id=uid, frames=1, data_fps=30)
    zarr.open_group(str(core / 'episode.zarr'), mode='w-').create_group('data/observation')
    (core / 'metadata.json').write_text(json.dumps(dict(common, tactile=None, features={}, quality={})))
    (core / 'contacts.json').write_text(json.dumps(common))
    arrays = dict(tactile=np.ones((1, 2, 5, 4, 4), np.float32), finger_wrench=np.zeros((1, 2, 5, 6), np.float32),
                  contact_report_fresh=np.ones((1, 2, 5), bool), contact_sim_time=np.zeros(1), tactile_sim_time=np.zeros(1))
    features = {}
    for name, values in arrays.items():
        path = tactile / 'maps.zarr' if name == 'tactile' else core / 'contacts.zarr' / name
        zarr.save_array(str(path), values)
        features[name] = dict(shape=values.shape[1:], dtype=values.dtype.name, path=f'data/observation/{name}')
    (tactile / 'maps.json').write_text(json.dumps(dict(common, features=features, quality={}, tactile={})))
    assemble(core, tactile, target)
    combined = zarr.open_group(str(target / 'episode.zarr'), mode='r')
    for name, values in arrays.items():
        np.testing.assert_array_equal(combined['data/observation/' + name][:], values)
    assert json.loads((core / 'metadata.json').read_text())['tactile'] is None
    (tactile / 'maps.zarr/0.0.0.0.0').unlink()
    with pytest.raises(ValueError, match='Missing'):
        assemble(core, tactile, tmp_path / 'incomplete')
    assert not (tmp_path / 'incomplete').exists()


def test_conversion_round_trip_and_missing_joint_chunk(tmp_path):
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

    _, _, actions, states, *_ = converter.load_episode(path, 'insert_usb', ['core'])
    np.testing.assert_allclose(states[:, 0], [0., .04, .08])
    contract = dict(sides=meta['hands'], state_layout=HAND_FIRST)
    decoded = decode_policy_action(actions[0], contract, converter.episode_midpoint(meta))
    np.testing.assert_allclose(decoded.ravel(), action(0), atol=1e-6)

    (path / 'episode.zarr/data/observation/robot_joint_position/0.0.0').unlink()
    with pytest.raises(ValueError, match='Missing.*chunk.*robot_joint_position'):
        converter.load_episode(path, 'insert_usb', ['core'])


def test_multitask_fixture_without_comparison_list(tmp_path):
    from tools.training.multi_task.sim_worker import read_fixture

    directory = write_episode(tmp_path / 'core/insert_usb')
    metadata = json.loads((directory / 'metadata.json').read_text())
    assert 'replay_comparison_fields' not in metadata
    episode = read_fixture('insert_usb', directory)
    assert episode.frames == metadata['frames']
