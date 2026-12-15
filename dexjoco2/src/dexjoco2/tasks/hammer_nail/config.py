"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene, resource_root
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
SCENE_PATH = task_scene('hammer_nail')
ASSETS = resource_root() / 'assets/tasks/hammer_nail'
MECHANISM = 'hammer_only_insertion_depth'
NORMAL_ALIGNMENT_MIN = 0.8
NAIL_TOP_TOLERANCE_M = 0.0006
NAIL_RADIUS_TOLERANCE_M = 0.0002
# Numerical load floor, not a calibrated impact or wood penetration threshold.
INWARD_FORCE_EPSILON_N = 0.001
FAILURE_REASONS = ('', 'non_hammer_nail_load')
REPLAY_FIELDS = ('face_contact', 'normal_force', 'peak_force', 'insertion_depth',
                 'hammer_impulse', 'hammer_contact_count', 'failure_code', 'failure_time_s')

@dataclass(frozen=True)
class HammerNailConfig:
    hammer_path: str = '/World/Objects/Hammer'
    nail_path: str = '/World/Objects/Board/Nail'
    insertion_depth_threshold: float = 0.008
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('insertion_depth_threshold',):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite or None')
        if not isinstance(self.enable_tactile, bool):
            raise ValueError('enable_tactile must be a boolean')
        if isinstance(self.tactile_resolution_step, bool) or not isinstance(self.tactile_resolution_step, int) or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        for path in (self.hammer_path, self.nail_path):
            if not isinstance(path, str) or not path.startswith('/') or path.endswith('/'):
                raise ValueError(f'Expected an absolute prim path: {path}')
        if self.hammer_path == self.nail_path or self.hammer_path.startswith(self.nail_path + '/') or self.nail_path.startswith(self.hammer_path + '/'):
            raise ValueError('Hammer and nail must be independent bodies')
DATA_FIELDS = {
    'face_contact': task_field('bool'),
    'normal_force': task_field(units='N'),
    'peak_force': task_field(units='N'),
    'insertion_depth': task_field(units='m'),
    'hammer_impulse': task_field(units='N s'),
    'hammer_contact_count': task_field('int64'),
    'failure_code': task_field('int64'),
    'failure_time_s': task_field(units='s'),
}
REPLAY_TOLERANCES = {name: 0. if name in ('face_contact', 'hammer_contact_count', 'failure_code')
                     else 1e-6 for name in REPLAY_FIELDS}
REPLAY_DIFFERENCE_FIELDS = ('task_name', 'mechanism', 'replay_comparison_fields', 'object_pose_paths', 'articulation_joint_names', 'contact_pair', 'insertion_depth_threshold', 'time_limit', 'normal_alignment_min', 'nail_top_tolerance', 'nail_radius_tolerance', 'force_units', 'force_sampling', 'inward_force_epsilon_n', 'failure_reasons', 'nail_guide')
