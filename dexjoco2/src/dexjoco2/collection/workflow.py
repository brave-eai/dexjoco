"""Task-selected teleoperation collection lifecycle, input pairing and samples.

The shared teleop loop calls these hooks; keyboard callbacks only queue requests.
No Isaac imports at module scope, so packing and writer tests run without Kit.
"""
from collections import deque
from enum import Enum
import time

import numpy as np

from dexjoco2.tasks.protocol import EpisodeTask
from dexjoco2.collection.config import CollectionConfig
from dexjoco2.control.actions import joint_command, control_request
from dexjoco2.data.initialization import pack_prelude
from dexjoco2.data.outcome import end_reason, EpisodeEnding
from dexjoco2.data.samples import freeze_sample, transition, terminal_sample
from dexjoco2.control.executor import ExecutionInterrupted
from dexjoco2.control.protocol import StepControl
from dexjoco2.collection.samples import pack_sample, pack_action_source
from dexjoco2.collection.teleop_metadata import capture_mapping, record_retarget_filter
from dexjoco2.data.metadata import metadata_snapshot
from dexjoco2.collection.metadata import collection_metadata
from dexjoco2.collection.saving import PendingSaves
from dexjoco2.simulation.state import simulation_checkpoint


class CollectionPhase(Enum):
    """Foreground lifecycle; pending writers finish independently of this phase."""
    READY = 'ready'
    PREPARING = 'preparing'
    ENGAGING = 'engaging'
    RECORDING = 'recording'
    RESET_REQUIRED = 'reset_required'
    CLOSED = 'closed'


class CollectionWorkflow:
    owns_task_end = True

    def __init__(self, session, task: EpisodeTask, config: CollectionConfig, *, cameras, feedback,
                 writer_factory, executor_factory):
        self.session, self.task = session, task
        self.cameras, self.feedback = cameras, feedback
        self.writer_factory, self.executor_factory = writer_factory, executor_factory
        self.ending = EpisodeEnding(config.post_success_seconds)
        self.config = config
        self.requests = deque()
        self.writer = None
        self.current_sample = None
        self.executor = None
        self.saves = PendingSaves()
        self.complete = False
        self._save_error = ''
        self.status = 'Ready: ; starts collection, R discards and resets'
        self._generation = session.runtime.reset_generation
        self._next_sample = float('inf')
        self._start_sim = self._start_wall = 0.0
        self.phase = CollectionPhase.READY
        self._control_buffer = []
        self._request_buffer = []
        self._start_deadline = None
        self.preview_tactile = None
        self.preview_serial = 0

    @property
    def control(self) -> StepControl:
        return self

    @property
    def can_start(self):
        """UI availability; _start repeats checks when the command is processed."""
        return (self.phase in (CollectionPhase.READY, CollectionPhase.RESET_REQUIRED)
                and not self.complete and not self._save_error and self.saves.count < 2
                and not self._success_limit_pending()
                and all(value == 'Ready' for value in self.session.statuses().values()))

    def _success_limit_pending(self):
        return (self.config.successes_needed and self.saves.successes
                + self.saves.requested_successes >= self.config.successes_needed)

    def request(self, request):
        # Coalesce repeats; callbacks never start physics or write files.
        if self.phase != CollectionPhase.CLOSED and request not in self.requests:
            self.requests.append(request)

    def process_requests(self) -> None:
        if self.phase == CollectionPhase.CLOSED:
            return
        self._poll_writers()
        while self.requests:
            request = self.requests.popleft()
            if request == 'reset':
                self._save_error = ''
                self._reset('Discarded by R / Reset')
            elif request == 'start':
                self._start()
        if self.phase == CollectionPhase.PREPARING:
            world = self.session.runtime.world
            if (self._generation != self.session.runtime.reset_generation
                    or world.is_playing() or world.is_stopped()):
                self._abort('Scene changed during preparation; start again')
            elif any(s != 'Ready' for s in self.session.statuses().values()):
                self._abort('Input lost during preparation; start again when ready')
            else:
                remaining = self._start_deadline - time.monotonic()
                if remaining > 0:
                    self.status = f'Preparing: {remaining:.1f}s; move hands to your starting pose'
                else:
                    self._start_deadline = None
                    self._begin_collection()

    def _start(self):
        if self._save_error:
            self.status = self._save_error + '; resolve save error, then R / Reset'
            return
        if self.phase not in (CollectionPhase.READY, CollectionPhase.RESET_REQUIRED) or self.complete:
            return
        if self._success_limit_pending():
            self.status = 'Saving requested successes before exit'
            return
        if self.saves.count >= 2:
            self.status = 'Finishing previous saves; wait before starting'
            return
        if (self.task.state.steps or self.phase == CollectionPhase.RESET_REQUIRED
                or self.session.runtime.world.is_playing()):
            self._reset('New episode')
        if any(s != 'Ready' for s in self.session.statuses().values()):
            self.status = 'Task-required hands and Vive trackers must be ready before starting'
            return
        self._generation = self.session.runtime.reset_generation
        if self.config.start_delay:
            self.phase = CollectionPhase.PREPARING
            self._start_deadline = time.monotonic() + self.config.start_delay
            self.status = f'Preparing: {self.config.start_delay:.1f}s before following and recording'
            print(f'COLLECTION_COUNTDOWN seconds={self.config.start_delay:g}', flush=True)
        else:
            self._begin_collection()

    def _begin_collection(self):
        # Both collection and replay start from this reset procedure, before
        # any engagement physics. Preserve initialization inputs, not live poses.
        # Rebuild the previewed layout before engagement without drawing a
        # different placement. Replay executes this same reset recipe.
        preview_recipe = self.task.capture_reset_recipe()
        self.task.reset_from_recipe(preview_recipe)
        self.session.sync()
        reset_recipe = self.task.capture_reset_recipe()
        # The countdown is paused; the physical hand transition starts here.
        # Vive is relatched after settling, immediately before frame zero.
        if not self.session.enable(preparation=True):
            self.phase = CollectionPhase.READY
            self.status = self.session.reason
            return
        self.ending = EpisodeEnding(self.config.post_success_seconds)
        self.cameras.set_enabled(True)
        self._generation = self.session.runtime.reset_generation
        self.phase = CollectionPhase.ENGAGING
        try:
            metadata = collection_metadata(self.task, self.session, self.cameras, self.config,
                                           ending=self.ending, haptics_enabled=self.feedback.publisher is not None)
            metadata['reset_recipe'] = reset_recipe
            self.writer = self.writer_factory(metadata=metadata_snapshot(metadata))
        except (TypeError, ValueError, OSError) as exc:
            self._save_error = 'SAVE ERROR: ' + str(exc)
            self._abort(self._save_error)
            return
        self.executor = self.executor_factory()
        self.current_sample = None
        self._control_buffer = []
        self._request_buffer = []
        self.status = 'Engaging; recording starts after hand transition'
        print('COLLECTION_START', flush=True)

    def needs_render(self) -> bool:
        if self.config.defer_rgb:
            return False  # The GUI still renders its free view at the normal display rate.
        # Keep the active render-product set stable throughout an episode.
        # Gating Hydra textures at the sampling frequency corrupts both the
        # viewport and recorded cameras (RTX temporal/tiled rendering).
        # Reading/writing samples is throttled below; texture updates are not.
        self.cameras.set_enabled(self.writer is not None)
        if not self.writer or self.session.engaging:
            return False
        if self.phase == CollectionPhase.ENGAGING and self.config.headless:
            # There is no display frame to start capture in headless mode.
            return True
        now = self.session.runtime.world.current_time
        # Render once at the actual sample step, including in headless runs.
        due = now + self.session.runtime.world.get_physics_dt() + 1e-9 >= self._next_sample
        return due

    def after_step(self, rendered: bool = False) -> None:
        self.feedback.after_step(rendered)
        if not self.writer:
            return
        world = self.session.runtime.world
        if self._generation != self.session.runtime.reset_generation:
            self._abort('Scene reset during collection')
            return
        if not self.session.enabled or not world.is_playing():
            self._abort('Input lost or simulation paused/stopped: ' + self.session.reason)
            return
        now = world.current_time
        if self.phase == CollectionPhase.ENGAGING and not self._finish_preparation(now):
            return
        completed = self.executor.action is not None and self.executor.steps_executed >= self.executor.cycle_steps
        terminal = self.ending.update(self.task.state, now,
                                      action_boundary=completed or self.current_sample is None)
        if terminal and self.current_sample is None:
            self._reset('Task ended before the first action; discarded')
            return
        if self.current_sample is not None and not completed and not terminal:
            return
        if not rendered:
            if terminal or self.config.defer_rgb:
                self.session.runtime.sync_render_pose()
            else:
                self.session.runtime.prepare_render()
                world.render()
        if self.current_sample is None:
            self._initialize_first_sample()
        elif self.executor.steps_executed:
            result = transition(self.current_sample, self.executor)
            if not self.writer.submit(*result):
                self._reset(self.writer.error or 'Writer stopped')
                return
        self._capture_sample(now, terminal=terminal)
        if terminal:
            self._finish_episode()

    def _finish_preparation(self, now):
        if self.task.state.done:
            self._reset('Task ended during preparation; discarded')
            return False
        if not self.session.finish_preparation():
            self.status = self.session.reason
            if not self.session.enabled:
                self._abort(self.session.reason)
            return False
        self.phase = CollectionPhase.RECORDING
        self._start_sim, self._start_wall = now, time.monotonic()
        self._next_sample = now
        return True

    def _initialize_first_sample(self):
        """Keep preparation inputs and the settled state before the first action."""
        if self.config.debug:
            self.writer.metadata['prelude_joint_action'] = [c.tolist() for c in self._control_buffer]
            self.writer.metadata['initial_sim_state'] = simulation_checkpoint(self.session.runtime, self.task)
        self.writer.set_initialization(pack_prelude(self._request_buffer))
        capture_mapping(self.writer.metadata, self.session)
        self._control_buffer, self._request_buffer = [], []
        self.executor.reset_clock()

    def _capture_sample(self, now, *, terminal=False):
        """Freeze the next pre-action observation, or the separate terminal observation."""
        fields = pack_sample(self.task, self.session, timestamp=self.executor.tick / self.executor.physics_hz,
                             haptic=self.feedback.publisher, debug=self.config.debug and not terminal)
        if terminal:
            self.current_sample = terminal_sample(fields, self.writer.schema)
            return
        images, depths = ({}, {}) if self.config.defer_rgb else self.cameras.capture()
        self.preview_tactile = fields.get('tactile')
        self.preview_serial += 1
        self.current_sample = freeze_sample(fields, images, depths)
        self._next_sample = now + self.executor.cycle_steps * self.session.runtime.world.get_physics_dt()
        self.status = f'Recording {self.writer.submitted} transitions / {now - self._start_sim:.1f}s'
        if self.ending.success_sim_time is not None:
            self.status += f' | Success; recording tail {now - self.ending.success_sim_time:.1f}/{self.config.post_success_seconds:g}s'
        elapsed_wall = time.monotonic() - self._start_wall
        if elapsed_wall > .1:
            speed = (now - self._start_sim) / elapsed_wall
            self.status += f' | {speed:.2f}x realtime'

    def _finish_episode(self):
        succeeded = self.task.state.succeed
        try:
            result = metadata_snapshot(self.task.info(), '$.task_result')
        except (TypeError, ValueError) as exc:
            self.writer.fail(f'{type(exc).__name__}: {exc}')
            self.saves.add(self.writer)
            self.writer = None
            self._save_error = 'SAVE ERROR: ' + str(exc)
            self._abort(self._save_error)
            return
        self.writer.metadata.update(self.ending.metadata(), task_result=result)
        reason = end_reason(self.task.state)
        self.writer.finish(succeeded, end_reason=reason,
                           final_observation=self.current_sample)
        self.saves.add(self.writer)
        self.writer = None
        self._reset(('Episode ended; saving successful trajectory.' if succeeded
                     else f"Episode ended ({result.get('failure_reason') or reason}); trajectory discarded.") + ' ; starts the next episode')

    def advance(self, *, render: bool = False, timings: dict | None = None) -> object:
        """Interactive adapter to the same physical executor used offline."""
        if self.phase != CollectionPhase.RECORDING or self.current_sample is None:
            return self.task.update(render=render, before_step=self.before_step, timings=timings)
        if not self.session.enabled or not self.session.runtime.world.is_playing():
            return self.task.update(render=render, timings=timings)
        if any(status != 'Ready' for status in self.session.statuses().values()):
            self._abort('Input lost during action cycle')
            return
        if self.executor.action is None or self.executor.steps_executed == self.executor.cycle_steps:
            try:
                self.executor.begin(self.session.read_target())
                record_retarget_filter(self.writer.metadata, self.session)
                self.current_sample[0].update(pack_action_source(
                    self.session, debug=self.config.debug))
            except RuntimeError as exc:
                self._abort(str(exc))
                return
        try:
            return self.executor.advance(self.task, render=render, timings=timings)
        except ExecutionInterrupted as exc:
            self._abort(str(exc))

    def before_step(self, runtime):
        serials = {s: arm.request_serial for s, arm in self.session.arms.items()}
        self.session.before_step(runtime)
        if self.writer and self.session.enabled:
            # Record prelude writes before physics and Kit rendering callbacks.
            if self.config.debug:
                self._control_buffer.append(joint_command(self.session))
            self._request_buffer.append(control_request(self.session, serials))

    def _abort(self, reason):
        if self.writer:
            if self._save_error:
                self.writer.fail(reason)
            else:
                self.writer.finish(False)
            self.saves.add(self.writer)
            self.writer = None
        self.phase = CollectionPhase.RESET_REQUIRED
        self.current_sample = None
        self.executor = None
        self._control_buffer, self._request_buffer = [], []
        self._start_deadline = None
        self._next_sample = float('inf')
        self.preview_tactile = None
        self.preview_serial += 1
        if self.cameras:
            self.cameras.set_enabled(False)
        self.status = reason
        self.session.hold(reason)
        if self.session.runtime.world.is_playing():
            self.session.runtime.world.pause()
        print(f'COLLECTION_END {reason}', flush=True)
        self.feedback.zero()

    def _reset(self, reason):
        self._abort(reason)
        self.session.hold(reason)
        self.task.reset()
        self.session.sync()
        self._generation = self.session.runtime.reset_generation
        self.phase = CollectionPhase.READY

    def _poll_writers(self):
        try:
            self.saves.poll()
        except RuntimeError as exc:
            self._save_error = str(exc)
            self._abort(self._save_error)
            self.requests.clear()
            return
        if self.config.successes_needed and self.saves.successes >= self.config.successes_needed:
            self.complete = True

    def update(self) -> None:
        self.feedback.update()
        if self.writer and (not self.session.enabled or not self.session.runtime.world.is_playing()
                            or self._generation != self.session.runtime.reset_generation):
            self._abort('Input lost or scene paused/stopped/reset: ' + self.session.reason)
        self._poll_writers()

    def close(self):
        """Finish episode-owned writers; the application closes borrowed resources."""
        if self.phase == CollectionPhase.CLOSED:
            return
        try:
            if self.writer or self._start_deadline is not None:
                self._abort('Exit before success; discarded')
            else:
                self.feedback.zero()
        finally:
            try:
                self.saves.close()
            finally:
                self.phase = CollectionPhase.CLOSED
