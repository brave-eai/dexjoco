"""Action scheduling, comparison reports and recorded-state export without rendering."""
import argparse
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from dexjoco2.control.actions import SIDES
from dexjoco2.control.executor import ActionExecutor
from dexjoco2.data.differences import collect_replay_differences, report_replay_fields
from dexjoco2.data.episode_writer import EpisodeWriter
from dexjoco2.data.metadata import read_metadata, write_metadata
from dexjoco2.data.samples import terminal_sample
from dexjoco2.replay.export import replay_tactile_enabled
from dexjoco2.replay.runner import ReplayRunner
from dexjoco2.replay.state import recorded_fields, validate_state_playback
from dexjoco2.replay.state_export import state_metadata
from dexjoco2.robots.panda_sharpa import WristFrame
from dexjoco2.tasks.insert_usb.config import REPLAY_TOLERANCES
from scripts.replay_data import configure_parser
from .helpers import observation, read_episode, task_fields, write_episode


def test_replay_script_defaults_to_actions():
    parser = argparse.ArgumentParser()
    configure_parser(parser)
    args = ['--task', 'insert_usb']
    assert parser.parse_args(args).replay_mode == 'action'
    assert parser.parse_args([*args, '--replay-mode', 'state']).replay_mode == 'state'


@pytest.fixture
def source(tmp_path):
    return read_episode(write_episode(tmp_path))


@pytest.mark.parametrize('drift_tick', [None, 4, 11])
def test_action_replay_includes_final_state_and_reports_drift(source, drift_tick):
    # Supply a clock and observations in place of Isaac. The runner and executor
    # still have to schedule each recorded target exactly once.
    world = SimpleNamespace(current_time=1 / 120, get_physics_dt=lambda: 1 / 120)
    runtime = SimpleNamespace(world=world)
    state = SimpleNamespace(succeed=False, done=False)
    requests = []

    def solve(position, quaternion):
        requests.append(np.r_[position, quaternion])

    arms = {
        side: SimpleNamespace(solve=solve, wrist_pose_matrix=lambda: np.eye(4),
                              wrist_frame=WristFrame(np.eye(4)),
                              targets=SimpleNamespace(arm_indices=np.arange(7), hand_indices=np.arange(7, 29)))
        for side in SIDES
    }
    hands = {side: SimpleNamespace(apply=lambda *args: None) for side in SIDES}
    session = ActionExecutor(runtime, controllers=hands, arms=arms, active_sides=source.active_sides)

    def update(*, before_step, **kwargs):
        before_step(runtime)
        world.current_time += 1 / 120
        state.done = state.succeed = session.tick + 1 == 11

    def observe():
        fields = observation(session.tick)
        fields['state'] = dict(tcp_pose=fields.pop('wrist_pose'))
        if session.tick == drift_tick:
            fields['object_pose'][0, 0] += .002
        return fields

    task = SimpleNamespace(state=state, observe=observe, update=update)
    runner = ReplayRunner(source, session, task, task_tolerances=REPLAY_TOLERANCES)
    for count in (4, 4, 3):
        assert not runner.observe().final
        assert runner.advance() == count
    assert runner.observe().final
    np.testing.assert_array_equal(requests, source.action[:, :7])
    report = runner.completion()['replay_validation']
    assert report['source_horizon_reached'] and report['success_reproduced']
    assert report['observed_boundaries'] == 4 and report['final_observed']
    assert report['passed'] is (drift_tick is None)
    assert [w['field'] for w in report['warnings']] == ([] if drift_tick is None else ['object_position'])


def test_configuration_differences_warn_but_changed_timestep_stops_replay(source, monkeypatch):
    actual = dict(device='cpu', physics_dt=1 / 120)
    monkeypatch.setattr('dexjoco2.data.episode_reader.simulation_configuration', lambda runtime: actual)
    source.metadata.update(simulation_configuration=dict(device='gpu', physics_dt=1 / 120),
                           success_duration=.6)
    task = SimpleNamespace(report_replay_metadata=lambda saved: report_replay_fields(
        saved, {'success_duration': 1.}, ('success_duration',)))
    before = deepcopy(source.metadata)
    with collect_replay_differences() as changes:
        assert source.check_configuration(None, task) == actual
    assert {item['field'] for item in changes} == {'simulation_configuration.device', 'success_duration'}
    assert source.metadata == before
    actual['physics_dt'] = 1 / 60
    with pytest.raises(ValueError, match='physics_dt'):
        source.check_configuration(None, task)


@pytest.mark.parametrize('field', ['action_pose_frame', 'wrist_definition', 'hands',
                                   'hand_joint_names', 'hand_slot_ids', 'quaternion_order'])
def test_reject_ambiguous_action_layout(tmp_path, field):
    directory = write_episode(tmp_path)
    metadata = read_metadata(directory)
    metadata[field] = 'unknown'
    write_metadata(directory, metadata)
    with pytest.raises(ValueError, match=field):
        read_episode(directory)


@pytest.mark.parametrize('recorded', [False, True])
@pytest.mark.parametrize('requested', [None, False, True])
def test_action_replay_tactile_selection(recorded, requested):
    episode = SimpleNamespace(data={'tactile': object()} if recorded else {})
    assert replay_tactile_enabled(episode, requested=requested) is (recorded if requested is None else requested)
    assert ('tactile' in episode.data) is recorded


def test_state_replay_cannot_generate_missing_tactile(source):
    validate_state_playback(source)
    with pytest.raises(ValueError, match='cannot generate tactile'):
        validate_state_playback(source, tactile=True)


@pytest.mark.parametrize('final', [False, True])
@pytest.mark.parametrize('fault', ['missing', 'nan', 'quaternion', 'shape'])
def test_corrupt_state_is_rejected_including_terminal(source, final, fault):
    fields = {k: np.asarray(v[()] if final else v[:]) for k, v in
              (source.final if final else source.data).items()}
    if fault == 'missing':
        fields.pop('object_pose')
    elif fault == 'nan':
        fields['robot_joint_position'].flat[0] = np.nan
    elif fault == 'quaternion':
        fields['object_pose'][..., 3:] = 0
    else:
        fields['object_pose'] = fields['object_pose'][..., :6]
    if final:
        source.final = fields
    else:
        source.data = fields
    with pytest.raises(ValueError):
        validate_state_playback(source)


def test_state_export_preserves_actions_outcome_times_and_final(tmp_path):
    directory = write_episode(tmp_path / 'source')
    before = {p: p.read_bytes() for p in directory.rglob('*') if p.is_file()}
    source = read_episode(directory)
    args = SimpleNamespace(debug=False, save_depth=False, renderer='rtx')
    metadata = state_metadata(source, args, tactile=False)
    writer = EpisodeWriter(tmp_path / 'output', metadata, source.fps, blocking=True, **task_fields('insert_usb'))
    try:
        writer.set_initialization(source.initialization)
        for row in range(source.frames):
            assert writer.submit(recorded_fields(source, row, writer.schema), {}), writer.error
        final = recorded_fields(source, source.frames, writer.schema)
        writer.finish(source.success, end_reason=source.metadata['end_reason'],
                      final_observation=terminal_sample(final, writer.schema))
    finally:
        writer.close()
    assert writer.saved, writer.error
    output = read_episode(writer.path)
    assert output.metadata['replay_mode'] == 'state'
    assert output.metadata['state_playback']['physics_steps'] == 0
    assert output.success_location == source.success_location
    assert output.metadata['end_reason'] == source.metadata['end_reason']
    for name in source.data:
        np.testing.assert_array_equal(output.data[name][:], source.data[name][:])
    for name in source.final:
        np.testing.assert_array_equal(output.final[name][()], source.final[name][()])
    assert before == {p: p.read_bytes() for p in directory.rglob('*') if p.is_file()}
