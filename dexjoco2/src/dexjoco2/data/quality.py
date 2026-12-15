"""Bounded per-episode statistics; never retain tactile/depth frame histories."""
import numpy as np
from dexjoco2.control.actions import SIDES, active_sides_for_mode


class EpisodeQuality:
    def __init__(self, metadata, fps):
        self.fps = fps
        self.active = active_sides_for_mode(metadata.get('operation_mode', 'bimanual'))
        self.frames = 0
        self.duration = 0.
        self.previous_time = None
        self.interval_anomalies = 0
        self.short_terminal = 0
        self.rates = {}
        self.depth = {}
        self.errors = ErrorStatistics(self.active)

    def _rate(self, name, value):
        value = np.asarray(value, dtype=bool)
        total, count = self.rates.get(name, (np.zeros(value.shape, dtype=np.int64), 0))
        self.rates[name] = (total + value, count + 1)

    def _sensors(self, fields, depths):
        if 'tactile' in fields:
            pads = np.asarray(fields['tactile'])
            self._rate('tactile_contact', np.any(np.isfinite(pads) & (pads > 0), axis=(-2, -1)))
        for name, depth in depths.items():
            valid = int(np.count_nonzero(np.isfinite(depth) & (depth > 0)))
            total, pixels = self.depth.get(name, (0, 0))
            self.depth[name] = (total + valid, pixels + depth.size)
        self.errors.add({key.removesuffix('_source_error'): value for key, value in fields.items()
                         if key.endswith('_source_error')})

    def _boundary(self, timestamp, *, final=False):
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            raise ValueError('Invalid observation timestamp')
        if self.previous_time is None:
            if abs(timestamp) > 1e-9:
                raise ValueError('First timestamp must be zero')
        else:
            duration = timestamp - self.previous_time
            if duration <= 0:
                raise ValueError('Observation timestamps must increase')
            short = final and duration < 1/self.fps - 1e-7
            self.short_terminal += int(short)
            self.interval_anomalies += int(not short and abs(duration - 1/self.fps) > 1e-7)
            self.duration += duration
        self.previous_time = timestamp

    def add(self, fields, depths):
        self._boundary(fields['timestamp'])
        self.frames += 1
        if 'glove_node_pose_valid' in fields:
            self._rate('glove_node_pose_valid', fields['glove_node_pose_valid'])
        if 'vive_pose' in fields:
            self._rate('vive_pose_valid', np.isfinite(fields['vive_pose']).all(axis=(-2, -1)))
        if 'arm_following_after_action' in fields:
            self._rate('arm_following_after_action', fields['arm_following_after_action'])
        self._sensors(fields, depths)

    def finish(self, fields):
        self._boundary(fields['timestamp'], final=True)
        self._sensors(fields, {})
        rates = {name: dict(samples=count, true_count=total.tolist(), fraction=(total/count).tolist())
                 for name, (total, count) in self.rates.items()}
        # Missing modalities are absent, never assigned a fabricated perfect score.
        for name in ('glove_node_pose_valid', 'vive_pose_valid', 'arm_following_after_action'):
            if name in rates:
                rates[name] = {side: dict(samples=rates[name]['samples'],
                    valid_count=rates[name]['true_count'][SIDES.index(side)],
                    invalid_count=rates[name]['samples'] - rates[name]['true_count'][SIDES.index(side)],
                    valid_fraction=rates[name]['fraction'][SIDES.index(side)]) for side in self.active}
        return dict(frames=self.frames, duration_s=self.duration,
                    sampling=dict(interval_anomalies=self.interval_anomalies,
                                  short_terminal_intervals=self.short_terminal),
                    **rates,
                    depth_valid_pixels={name: dict(valid_count=valid, pixels=pixels, fraction=valid/pixels)
                                        for name, (valid, pixels) in self.depth.items()},
                    source_errors=self.errors.summary())


ROBOT_ERRORS = ('wrist_position', 'wrist_orientation', 'robot_joint_position', 'robot_joint_velocity')


class ErrorStatistics:
    """Per-component finite counts, means and maxima without retaining histories."""
    def __init__(self, active_sides=SIDES):
        self.active = np.array([side in active_sides for side in SIDES])
        self.values = {}
        self.boundaries = 0

    def add(self, errors):
        if not errors:
            return
        self.boundaries += 1
        for name, value in errors.items():
            value = np.asarray(value, dtype=float)
            finite = np.isfinite(value)
            if name in ROBOT_ERRORS:
                finite = finite & self.active
            total, maximum, counts = self.values.get(name, (np.zeros_like(value), np.zeros_like(value),
                                                           np.zeros(value.shape, dtype=np.int64)))
            self.values[name] = (total + np.where(finite, value, 0),
                                np.maximum(maximum, np.where(finite, value, 0)), counts + finite)

    def summary(self):
        return {name: dict(samples=self.boundaries,
                          mean=np.where(counts, total/np.maximum(counts, 1), None).tolist(),
                          max=np.where(counts, maximum, None).tolist(), finite_samples=counts.tolist())
                for name, (total, maximum, counts) in self.values.items()}
