"""Read the real bundled USB recording and build the example's initial action."""
import numpy as np

from dexjoco2.control.actions import SIDES, validate_action
from dexjoco2.replay.state import validate_state_playback
from dexjoco2.robots.panda_sharpa import WristFrame
from examples import replay_demo
from examples.run_env import initial_targets
from .helpers import read_episode


def test_bundled_episode(tmp_path, monkeypatch):
    monkeypatch.setenv('DEXJOCO2_OUTPUT_ROOT', str(tmp_path))
    source = replay_demo.bundled_episode()
    assert source.is_relative_to(tmp_path)
    assert replay_demo.bundled_episode() == source
    episode = read_episode(source)
    assert episode.success and episode.frames == 220 and episode.fps == 30
    assert episode.action.shape == (220, 58)
    assert episode.active_sides == ('right',)
    assert episode.initialization['request_action'].shape[0] > 0
    assert episode.final['timestamp'][()] > episode.timestamps[-1]
    validate_state_playback(episode)


def test_initial_targets_use_wrist_offsets_and_keep_hand_order():
    frames = {}
    for side, offset in zip(SIDES, [0.1, -0.1]):
        transform = np.eye(4)
        transform[0, 3] = offset
        frames[side] = WristFrame(transform)
    links = np.array([1., 0., 0., 1., 0., 0., 0.] * 2)
    fingers = np.arange(44) / 100
    targets = initial_targets({'state': {'tcp_pose': links, 'gripper_pose': fingers}}, frames)
    validate_action(targets.ravel())
    np.testing.assert_allclose(targets[:, 0], [1.1, 0.9])
    np.testing.assert_array_equal(targets[:, 7:].ravel(), fingers)
