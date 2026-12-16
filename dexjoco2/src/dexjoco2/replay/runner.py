"""Physical replay and comparison, independent of cameras, encoders and hardware."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation
from dataclasses import dataclass

from dexjoco2.data.outcome import end_reason, EpisodeEnding
from dexjoco2.control.executor import ActionExecutor
from dexjoco2.control.actions import active_sides_for_mode
from .validation import ReplayValidation
from dexjoco2.data.samples import observation_fields

if TYPE_CHECKING:
    from dexjoco2.tasks.protocol import EpisodeTask


def observation_errors(episode, row, observation, *, comparison_fields=()):
    """Compare measured states; live object poses are diagnostics, never controls."""
    original = episode.wrist_pose(row)
    measured = np.asarray(observation['wrist_pose']).reshape(2, 7)
    errors = dict(wrist_position=np.linalg.norm(original[:, :3] - measured[:, :3], axis=1),
                  wrist_orientation=(Rotation.from_quat(original[:, [4, 5, 6, 3]]).inv()
                                   * Rotation.from_quat(measured[:, [4, 5, 6, 3]])).magnitude())
    for name in ('robot_joint_position', 'robot_joint_velocity', 'object_pose', 'object_velocity'):
        source_data = episode.final if row == episode.frames else episode.data
        if name in source_data and name in observation:
            source = np.asarray(source_data[name][()] if row == episode.frames else source_data[name][row])
            value = np.asarray(observation[name])
            if source.shape != value.shape:
                raise ValueError(f'Replay observation shape differs: {name}')
            error_name = 'object_position' if name == 'object_pose' else name
            errors[error_name] = (np.linalg.norm(value[:, :3] - source[:, :3], axis=1)
                            if name == 'object_pose' else np.max(np.abs(value - source), axis=1))
            if name == 'object_pose':
                errors['object_orientation'] = (Rotation.from_quat(source[:, [4, 5, 6, 3]]).inv()
                    * Rotation.from_quat(value[:, [4, 5, 6, 3]])).magnitude()
            if name == 'object_velocity':
                errors['object_linear_velocity'] = np.linalg.norm(value[:, :3] - source[:, :3], axis=1)
                errors['object_angular_velocity'] = np.linalg.norm(value[:, 3:] - source[:, 3:], axis=1)
    for name in dict.fromkeys([*episode.metadata.get('replay_comparison_fields', []), *comparison_fields]):
        source_data = episode.final if row == episode.frames else episode.data
        source = np.asarray(source_data[name][()] if row == episode.frames else source_data[name][row], dtype=float)
        measured = np.asarray(observation[name], dtype=float)
        if source.shape != measured.shape:
            raise ValueError(f'Replay task observation shape differs: {name}')
        errors[name] = np.abs(measured - source)
    return {name: np.asarray(value, dtype=np.float64) for name, value in errors.items()}


class ReplaySession(ActionExecutor):
    """Executor with task-specific episode-start reconstruction."""
    def restore_start(self, episode, task, *, on_prelude_step=None):
        """Reconstruct frame zero, optionally reporting sim time before each prelude request."""
        self.active_sides = active_sides_for_mode(episode.metadata.get('operation_mode'))
        # The saved action numbers refer to the recorded wrist, not a newly
        # estimated or redefined tool frame. Include that mount in the IK model.
        from dexjoco2.robots.panda_sharpa import WristFrame
        from dexjoco2.data.differences import report_difference
        for side, arm in self.arms.items():
            recorded = np.asarray(episode.metadata['robot_frames']['sides'][side]['link7_to_canonical_wrist'])
            if not np.allclose(recorded, arm.wrist_frame.link7_to_wrist, atol=1e-6, rtol=0):
                report_difference(f'robot_frames.sides.{side}.link7_to_canonical_wrist',
                                  recorded.tolist(), arm.wrist_frame.link7_to_wrist.tolist())
            if not np.array_equal(recorded, arm.wrist_frame.link7_to_wrist):
                arm.set_wrist_frame(WristFrame(recorded))
            arm.wrist_calibration_source = 'recorded episode wrist definition in the IK model'

        if hasattr(task, 'restore_replay_camera'):
            task.restore_replay_camera(episode.metadata)
        from dexjoco2.tasks.common.replay_geometry import restore_replay_geometry
        restore_replay_geometry(task, episode.metadata)
        task.reset_from_recipe(episode.reset_recipe)
        # Controllers survive reset, but their cached targets must not.
        for hand in self.controllers.values():
            hand.targets.positions[:] = hand.robot.get_applied_action().joint_positions
        self.runtime.world.play()
        self.initialize_inactive_arms()
        for side in self.active_sides:
            self.controllers[side].begin_engagement()
            self.arms[side].begin_engagement()
        from dexjoco2.control.actions import joint_command
        self.prelude_joint_action = []

        def apply_prelude(_, request):
            if on_prelude_step is not None:
                on_prelude_step(float(self.runtime.world.current_time))
            self.apply_request(request)
            if self.debug:
                self.prelude_joint_action.append(joint_command(self).tolist())

        for request in episode.prelude_requests():
            task.update(render=False, before_step=lambda _, r=request: apply_prelude(_, r))
        self.initialization = {k: v.copy() for k, v in episode.initialization.items()}
        self.reset_clock()
        self.runtime.sync_render_pose()


@dataclass(frozen=True)
class ReplayFrame:
    """One observed boundary. Sensor buffers must be frozen before advance()."""
    index: int
    observation: dict
    errors: dict
    final: bool


class ReplayRunner:
    """Drive a restored session without choosing a rendering or storage policy.

    Call observe(), optionally capture/freeze data, then advance(). The final
    boundary is observed once without inventing an extra action. The exporter
    owns rendering and persistence around this lifecycle.
    """
    def __init__(self, episode, session, task: EpisodeTask, *, task_tolerances: Mapping[str, ArrayLike]):
        self.episode, self.session, self.task = episode, session, task
        self.ending = EpisodeEnding(episode.metadata['post_success_seconds'], replay=True)
        self.row = 0
        self.final_row = episode.frames
        self._observed = False
        self.validation = ReplayValidation(episode, task_tolerances=task_tolerances)

    @property
    def finished(self):
        return self.row == self.final_row

    def observe(self):
        if getattr(self.task.state, 'physics_error', False):
            raise RuntimeError('Replay physics error')
        observation = self.task.observe()
        errors = observation_errors(self.episode, self.row, observation_fields(observation, self.session),
                                    comparison_fields=self.validation.task_fields)
        if not self._observed:
            self.validation.observe(errors)
        self._observed = True
        return ReplayFrame(self.row, observation, errors, self.finished)

    def advance(self):
        if self.finished:
            raise RuntimeError('Replay has reached its final observation')
        if not self._observed:
            raise RuntimeError('Observe the current replay boundary before advancing')
        expected = int(self.episode.counts[self.row])
        count = self.session.step(self.task, self.episode.action[self.row], steps=expected,
                                  stop_condition=lambda: self.ending.update(
                                      self.task.state, self.session.runtime.world.current_time,
                                      action_boundary=self.session.steps_executed == expected))
        if count != expected and not (self.ending.finished and 0 < count < expected):
            raise RuntimeError(f'Replay ended early at transition {self.row}')
        self.row += 1
        self._observed = False
        if self.ending.finished:
            self.final_row = self.row
        return count

    @property
    def truncated(self):
        return bool(getattr(self.task.state, 'truncated', False)
                    or (self.row == self.episode.frames and not self.task.state.done))

    def completion(self):
        episode, session = self.episode, self.session
        horizon = bool(session.tick == episode.counts.sum())
        reason = end_reason(self.task.state, source_horizon=self.finished)
        return dict(**self.ending.metadata(), source_frames=episode.frames,
                    source_duration_s=float(episode.counts.sum() / episode.physics_hz),
                    replay_duration_s=session.tick / session.physics_hz,
                    source_horizon_reached=horizon, end_reason=reason,
                    replay_validation=self.validation.report(source_horizon_reached=horizon,
                        final_observed=self.finished and self._observed,
                        success=self.task.state.succeed, reason=reason))
