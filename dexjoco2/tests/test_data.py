"""Round-trip small episodes and reject incomplete or corrupted recordings."""
import imageio_ffmpeg
import numpy as np
import pytest
import zarr

from dexjoco2.data.episode_reader import episode_paths, latest_episode_path
from dexjoco2.data.samples import terminal_sample
from dexjoco2.data.video import rgb_encoder
from dexjoco2.tasks import TASK_MAPPING, load_task_config
from .helpers import action, observation, read_episode, start_writer, write_episode


@pytest.mark.parametrize('task', TASK_MAPPING)
def test_robot_and_task_state_round_trip(tmp_path, task):
    source = write_episode(tmp_path, task)
    episode = read_episode(source, task)
    assert episode.active_sides == TASK_MAPPING[task].active_sides
    assert episode.success and episode.frames == 3
    np.testing.assert_array_equal(episode.action, [action(i) for i in range(3)])
    np.testing.assert_array_equal(episode.counts, [4, 4, 3])
    np.testing.assert_array_equal(episode.done, [False, False, True])
    np.testing.assert_array_equal(episode.wrist_pose(0), observation(0, task)['wrist_pose'])
    np.testing.assert_array_equal(episode.wrist_pose(3), observation(11, task)['wrist_pose'])
    assert 'action' not in episode.final
    assert 'tactile' not in episode.data and 'finger_wrench' not in episode.data
    for name, field in load_task_config(task).DATA_FIELDS.items():
        if field.required:
            assert name in episode.data
            assert (name in episode.final) == field.final


def test_deferred_rgb_needs_no_video(tmp_path):
    source = write_episode(tmp_path, camera_paths={'ego': '/ego'}, rgb_capture='deferred_to_replay')
    episode = read_episode(source)
    assert episode.metadata['camera_paths'] == {'ego': '/ego'}
    assert not episode.metadata['image_shapes'] and not list(source.rglob('*.mp4'))


def sensor_frame(row):
    fields = observation(4 * row)
    fields.update(
        action=action(row), tactile=np.full((2, 5, 4, 4), row * .1, np.float32),
        finger_wrench=np.zeros((2, 5, 6), np.float32),
        contact_report_fresh=np.ones((2, 5), bool),
        tactile_sim_time=fields['sim_time'], contact_sim_time=fields['sim_time'],
    )
    return fields


@pytest.fixture
def recording(tmp_path):
    writer = start_writer(tmp_path, tactile={}, camera_paths={'ego': '/ego'}, save_depth=True)
    try:
        for row in range(3):
            images = {'ego': np.full((16, 16, 3), row * 50, np.uint8)}
            depths = {'ego': np.full((16, 16), row + .5, np.float32)}
            assert writer.submit(sensor_frame(row), images, depths), writer.error
        writer.finish(True, final_observation=terminal_sample(observation(11), writer.schema))
    finally:
        writer.close()
    assert writer.saved, writer.error
    return writer.path


def test_sensors_stop_before_the_separate_final_state(recording):
    episode = read_episode(recording)
    assert episode.frames == 3
    video = recording / 'videos/ego.mp4'
    assert imageio_ffmpeg.count_frames_and_secs(str(video))[0] == episode.frames
    assert episode.metadata['depth']['units'] == 'm'
    for row in range(episode.frames):
        np.testing.assert_array_equal(episode.depth('ego', row), row + .5)
        np.testing.assert_array_equal(episode.data['tactile'][row], sensor_frame(row)['tactile'])
    with pytest.raises(IndexError):
        episode.depth('ego', episode.frames)
    assert 'tactile' not in episode.final and 'finger_wrench' not in episode.final
    assert 'depths' not in episode.root['final_observation']


@pytest.mark.parametrize('damage', ['missing', 'truncated', 'wrong_fps'])
def test_bad_rgb_is_rejected(recording, damage):
    path = recording / 'videos/ego.mp4'
    if damage == 'missing':
        path.unlink()
    elif damage == 'truncated':
        path.write_bytes(path.read_bytes()[:64])
    else:
        with rgb_encoder(path, (16, 16), 15, 18, 'veryfast') as send:
            for _ in range(3):
                send(np.zeros((16, 16, 3), np.uint8))
    with pytest.raises(ValueError, match='ego.mp4'):
        read_episode(recording)


@pytest.mark.parametrize('path', [
    'initialization/request_action', 'data/action', 'data/observation/robot_joint_position',
    'data/observation/tactile', 'data/observation/finger_wrench', 'final_observation/timestamp',
])
def test_missing_chunks_cannot_be_read_as_zeros(recording, path):
    array = recording / 'episode.zarr' / path
    chunk = next(p for p in array.iterdir() if not p.name.startswith('.'))
    chunk.unlink()
    with pytest.raises(ValueError, match='Missing.*chunk') as error:
        read_episode(recording)
    assert path in str(error.value)


@pytest.mark.parametrize('field,value', [
    ('tactile', np.nan), ('finger_wrench', np.inf),
    ('tactile_sim_time', 1.), ('contact_sim_time', -1.),
])
def test_reject_invalid_sensor_values_and_clocks(recording, field, value):
    store = zarr.open_group(str(recording / 'episode.zarr'), mode='r+')
    store['data/observation/' + field][1] = value
    with pytest.raises(ValueError, match='nonfinite|clock|sensor timing'):
        read_episode(recording)


@pytest.mark.parametrize('failure,expected', [
    ('cancel', 'cancelled'), ('nan_action', 'finite 58-dimensional'),
    ('nan_tactile', 'nonfinite'), ('wrong_time', 'Simulation time intervals'),
    ('missing_rgb', 'Camera streams'),
])
def test_failed_save_keeps_partial_out_of_episode_list(tmp_path, failure, expected):
    complete = write_episode(tmp_path)
    cameras = {'ego': '/ego'} if failure == 'missing_rgb' else {}
    writer = start_writer(tmp_path, tactile={}, camera_paths=cameras, success_sim_time=None)
    try:
        fields = sensor_frame(0)
        if failure == 'nan_action':
            fields['action'][0] = np.nan
        if failure == 'nan_tactile':
            fields['tactile'][0, 0, 0, 0] = np.nan
        writer.submit(fields, {})
        if failure == 'cancel':
            writer.fail('cancelled')
        else:
            final = observation(4)
            if failure == 'wrong_time':
                final['sim_time'] += 2.
            writer.finish(False, end_reason='task_failure', keep_failed=True,
                          final_observation=terminal_sample(final, writer.schema))
    finally:
        writer.close()
    assert expected in writer.error and not writer.saved and not writer.path.exists()
    assert writer.partial.exists()
    assert episode_paths(tmp_path) == [complete / 'episode.zarr']
    assert latest_episode_path(tmp_path) == complete / 'episode.zarr'
