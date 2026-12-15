"""Check recorded pads, offline distance tables and contact forces."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexjoco2.sensors.finger_bounds import load_finger_limits
from dexjoco2.sensors.sharpa_tactile import FINGERS, SIDES, contact_wrench
from dexjoco2.tasks import create_task_config
from examples.replay_demo import bundled_episode
from .helpers import read_episode


def test_real_recording_uses_ten_pads_in_sensor_order(tmp_path, monkeypatch):
    monkeypatch.setenv('DEXJOCO2_OUTPUT_ROOT', str(tmp_path))
    episode = read_episode(bundled_episode())
    sensor = episode.metadata['tactile']
    assert tuple(sensor['sides']) == SIDES == ('right', 'left')
    assert tuple(sensor['fingers']) == FINGERS == ('thumb', 'index', 'middle', 'ring', 'pinky')
    depth = episode.data['tactile']
    assert depth.shape == (episode.frames, 2, 5, 240, 240) and depth.dtype == np.float32
    assert sensor['tactile_unit'] == episode.schema['tactile'].units == 'mm'
    assert episode.data['finger_wrench'].shape == (episode.frames, 2, 5, 6)
    assert sensor['wrench_units'] == ['N'] * 3 + ['N*m'] * 3
    assert sensor['wrench_components'] == ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']


def test_tacmap_li_limits_match_pad_order_and_resolution():
    paths = [f'/Robot/{side}_{finger}_elastomer' for side in SIDES for finger in FINGERS]
    limits, metadata = load_finger_limits(paths, 1)
    assert [p['family'] for p in metadata['pads']] == ['TH', '4F', '4F', '4F', '4F'] * 2
    assert not metadata['source_warnings']
    assert limits.shape == (10, 240 * 240) and limits.dtype == np.float32
    reduced, _ = load_finger_limits(paths, 4)
    np.testing.assert_array_equal(reduced.reshape(10, 60, 60), limits.reshape(10, 240, 240)[:, ::4, ::4])


def test_tactile_method_selection():
    config = create_task_config('insert_usb', enable_tactile=True, tactile_method='tacmap')
    assert config.tactile_method == 'tacmap'
    with pytest.raises(ValueError, match='tactile_method'):
        create_task_config('insert_usb', enable_tactile=True, tactile_method='unknown')


def contact(force, position, dt, normal=(0, 0, 1)):
    return SimpleNamespace(impulse=np.asarray(force) * dt,
                           position=np.asarray(position), normal=np.asarray(normal))


def test_no_contact_gives_zero_load():
    wrench, normal = contact_wrench([], [], np.zeros(3), (0, 0, 0, 1), 1, 1 / 120)
    np.testing.assert_array_equal(wrench, np.zeros(6))
    assert normal == 0.


@pytest.mark.parametrize('hz', [60, 120, 240])
def test_wrench_includes_friction_but_feedback_only_uses_normal_force(hz):
    dt = 1 / hz
    contacts = [contact((0, 0, 12), (.02, 0, 0), dt)]
    friction = [contact((3, 0, 0), (0, .01, 0), dt)]
    wrench, normal = contact_wrench(contacts, friction, np.zeros(3), (0, 0, 0, 1), 1, dt)
    np.testing.assert_allclose(wrench, [3, 0, 12, 0, -.24, -.03], atol=1e-7)
    assert normal == pytest.approx(12.)


def test_collider_sign_and_pad_local_frame():
    dt = 1 / 120
    rot = Rotation.from_euler('xyz', [20, 30, 60], degrees=True)
    origin = np.array([1, 2, 3])
    contacts = [contact(-rot.apply([0, 0, 12]), origin + rot.apply([.02, 0, 0]),
                        dt, normal=-rot.apply([0, 0, 1]))]
    wrench, normal = contact_wrench(contacts, [], origin, rot.as_quat(), -1, dt)
    np.testing.assert_allclose(wrench, [0, 0, 12, 0, -.24, 0], atol=1e-7)
    assert normal == pytest.approx(12.)
