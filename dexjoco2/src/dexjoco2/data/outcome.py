"""Episode identity and terminal outcomes, shared by collection and replay."""
import math
from uuid import UUID, uuid4

END_FLAGS = {
    'success': (True, False),
    'time_limit': (False, True),
    'source_horizon': (False, True),
    'task_failure': (False, False),
    'physics_error': (False, True),
}


def validate_identity(metadata):
    for key in ('episode_id', 'source_episode_id', 'root_episode_id'):
        value = metadata[key]
        if key == 'source_episode_id' and value is None and not metadata.get('replay'):
            continue
        if not isinstance(value, str) or str(UUID(value)) != value:
            raise ValueError(f'Invalid {key}')
    if metadata.get('replay'):
        if metadata['episode_id'] in (metadata['source_episode_id'], metadata['root_episode_id']):
            raise ValueError('Replay must have a new episode_id')
    elif metadata['source_episode_id'] is not None or metadata['root_episode_id'] != metadata['episode_id']:
        raise ValueError('Collected episode must be its own lineage root')


def new_identity(metadata):
    """Always allocate a fresh ID; source IDs are supplied explicitly by replay."""
    episode_id = str(uuid4())
    result = dict(episode_id=episode_id,
                  source_episode_id=metadata['source_episode_id'] if metadata.get('replay') else None,
                  root_episode_id=metadata['root_episode_id'] if metadata.get('replay') else episode_id)
    validate_identity(dict(metadata, **result))
    return result


def end_reason(state, *, source_horizon=False):
    if state.succeed:
        return 'success'
    if getattr(state, 'physics_error', False):
        return 'physics_error'
    if getattr(state, 'truncated', False):
        return 'time_limit'
    if state.done:
        return 'task_failure'
    if source_horizon:
        return 'source_horizon'
    raise ValueError('Episode has not ended')


def outcome_flags(reason, *, replay):
    if reason not in END_FLAGS:
        raise ValueError(f'Unknown episode end reason: {reason}')
    if reason == 'source_horizon' and not replay:
        raise ValueError('Only replay can end at source_horizon')
    return END_FLAGS[reason]


class EpisodeEnding:
    """Track first success at physics resolution and decide when recording ends.

    Replay consumes the source horizon, including its tail, rather than adding
    another tail or cutting it short when success is detected earlier.
    """
    def __init__(self, post_success_seconds, *, replay=False):
        if not math.isfinite(post_success_seconds) or post_success_seconds < 0:
            raise ValueError('post-success-seconds must be nonnegative and finite')
        self.post_success_seconds = float(post_success_seconds)
        self.replay = replay
        self.success_sim_time = None
        self.finished = False

    def update(self, state, sim_time, *, action_boundary):
        if state.done and not state.succeed:
            self.success_sim_time = None
        if state.succeed and self.success_sim_time is None:
            self.success_sim_time = float(sim_time)
        elapsed = 0. if self.success_sim_time is None else sim_time - self.success_sim_time
        # PhysX may round dt to float32; do not add an entire cycle for that
        # rounding when the requested tail ends exactly at an action boundary.
        tail_elapsed = elapsed >= self.post_success_seconds or math.isclose(
            elapsed, self.post_success_seconds, rel_tol=1e-7, abs_tol=1e-9)
        self.finished = bool(
            (state.done and not state.succeed)
            or (not self.replay and self.success_sim_time is not None and action_boundary and tail_elapsed))
        return self.finished

    def metadata(self):
        return dict(post_success_seconds=self.post_success_seconds,
                    success_sim_time=self.success_sim_time)


def locate_success(success_sim_time, sim_boundaries, timestamps):
    """Locate a physics-resolution event among T+1 recorded state boundaries.

    Exact-boundary success belongs to the action that just finished. A success
    already present at observation zero has no in-episode causal action.
    """
    import numpy as np
    if success_sim_time is None:
        return None
    sim = np.asarray(sim_boundaries, dtype=float)
    stamps = np.asarray(timestamps, dtype=float)
    if (sim.ndim != 1 or len(sim) < 2 or stamps.shape != sim.shape
            or not np.isfinite(sim).all() or not np.isfinite(stamps).all()
            or np.any(np.diff(sim) <= 0) or np.any(np.diff(stamps) <= 0)
            or not isinstance(success_sim_time, (int, float)) or isinstance(success_sim_time, bool)
            or not np.isfinite(success_sim_time)
            or not sim[0] - 1e-7 <= success_sim_time <= sim[-1] + 1e-7):
        raise ValueError('Invalid first success simulation time')
    # Snap only within simulator-clock rounding tolerance, not a data frame.
    event = float(np.clip(success_sim_time, sim[0], sim[-1]))
    near = np.flatnonzero(np.abs(sim - event) <= 1e-7)
    if near.size:
        event = float(sim[near[0]])
    boundary = int(np.searchsorted(sim, event, side='left'))
    return dict(sim_time=float(success_sim_time), timestamp=float(np.interp(event, sim, stamps)),
                action_index=boundary - 1 if boundary else None,
                observation_index=boundary, observation_is_final=boundary == len(sim) - 1)
