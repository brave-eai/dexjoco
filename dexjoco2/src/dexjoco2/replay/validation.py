"""Nonblocking state-error assessment at every recorded boundary."""
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike
from dexjoco2.data.quality import ErrorStatistics, ROBOT_ERRORS


# Strict numerical reproduction: only floating-point roundoff is tolerated.
# Positions: m; orientations/joints: rad; joint velocity: rad/s.
# Every check is absolute (no relative tolerance), including the final boundary.
STATE_TOLERANCES = {
    'wrist_position': 1e-6,
    'wrist_orientation': 1e-6,
    'robot_joint_position': 1e-6,
    'robot_joint_velocity': 1e-6,
    'object_position': 1e-6,
    'object_orientation': 1e-6,
    'object_linear_velocity': 1e-6,
    'object_angular_velocity': 1e-6,
}


class ReplayValidation:
    """Compare essential state at every boundary, keeping only maxima and the start."""
    def __init__(self, episode, *, task_tolerances: Mapping[str, ArrayLike]):
        self.episode = episode
        self.tolerances = dict(STATE_TOLERANCES)
        if 'object_pose' not in episode.data:
            for name in ('object_position', 'object_orientation'):
                self.tolerances.pop(name)
        if 'object_velocity' not in episode.data:
            for name in ('object_linear_velocity', 'object_angular_velocity'):
                self.tolerances.pop(name)
        self.task_fields = tuple(task_tolerances)
        for name, tolerance in task_tolerances.items():
            limit = np.array(tolerance, dtype=float, copy=True)
            if not np.isfinite(limit).all() or np.any(limit < 0):
                raise ValueError(f'Replay tolerance must be finite and nonnegative: {name}')
            self.tolerances[name] = limit
        self.maxima = {}
        self.active_sides = episode.active_sides
        self.active = np.array([side in self.active_sides for side in ('right', 'left')])
        self.statistics = ErrorStatistics(self.active_sides)
        self.initial = None
        self.boundaries = 0

    def _checks(self, errors):
        checks = {}
        for name, tolerance in self.tolerances.items():
            if name not in errors:
                raise ValueError(f'Missing replay comparison: {name}')
            value = np.asarray(errors[name], dtype=float)
            limit = np.asarray(tolerance, dtype=float)
            if not np.isfinite(value).all():
                raise ValueError(f'Nonfinite replay state error: {name}')
            evaluated = self.active if name in ROBOT_ERRORS else np.ones(value.shape, dtype=bool)
            checks[name] = dict(max_error=np.where(evaluated, value, None).tolist(), tolerance=limit.tolist(),
                                passed=bool(np.all((value <= limit)[evaluated])))
            if name in ROBOT_ERRORS:
                checks[name]['evaluated_sides'] = list(self.active_sides)
        return checks

    def observe(self, errors):
        checks = self._checks(errors)
        if self.initial is None:
            failures = []
            for name, check in checks.items():
                if check['passed']:
                    continue
                values, limits = np.broadcast_arrays(errors[name], self.tolerances[name])
                for index in np.argwhere(values > limits):
                    at = tuple(index)
                    if name in ROBOT_ERRORS and not self.active[at[0]]:
                        continue
                    label = f'{name}{list(at)}'
                    if name.startswith('object_') and at:
                        paths = self.episode.metadata.get('object_pose_paths', [])
                        if at[0] < len(paths):
                            label += f' ({paths[at[0]]})'
                    elif name.startswith(('wrist_', 'robot_joint_')) and at:
                        label += f' ({("right", "left")[at[0]]})'
                    failures.append(f'{label}: error={values[at]:.6g}, tolerance={limits[at]:.6g}')
            self.initial = dict(passed=not failures, checks=checks, differences=failures)
        for name in self.tolerances:
            self.maxima[name] = np.maximum(self.maxima.get(name, 0.), errors[name])
        self.statistics.add(errors)
        self.boundaries += 1

    def report(self, *, source_horizon_reached, final_observed, success, reason):
        checks = self._checks(self.maxima) if self.maxima else {}
        state_passed = bool(final_observed and checks and all(c['passed'] for c in checks.values()))
        outcome_matches = reason == self.episode.metadata['end_reason']
        warnings = [dict(field=name, **check,
                         message=f'Replay state error exceeds tolerance: {name}')
                    for name, check in checks.items() if not check['passed']]
        return dict(passed=bool(source_horizon_reached and outcome_matches and state_passed),
                    source_horizon_reached=source_horizon_reached,
                    source_success=self.episode.success, replay_success=bool(success),
                    success_reproduced=bool(success) if self.episode.success else None,
                    outcome_matches_source=outcome_matches, state_within_tolerance=state_passed,
                    final_observed=final_observed, observed_boundaries=self.boundaries,
                    initial_state=self.initial, checks=checks, warnings=warnings)
