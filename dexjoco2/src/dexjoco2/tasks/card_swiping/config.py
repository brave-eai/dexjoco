"""Task parameters, scene paths and data contract constants."""

import math
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.paths import task_scene, resource_root

from dexjoco2.data.schema import task_field
from dexjoco2.tasks import TASK_TIME_LIMIT_S


SCENE_PATH = task_scene('card_swiping')

ASSETS = resource_root() / 'assets/tasks/card_swiping'

MECHANISM = 'four_pair_swipe'
FAILURE_REASONS = ('', 'card_dropped_off_table')
WORKTOP_PATH = '/World/Environment/Workspace/service_counter/continuous_stone_worktop'

REPLAY_FIELDS = ('detector_contact_times', 'swipe_completed', 'swipe_guide_state',
                 'swipe_in_slot', 'swipe_attempt', 'failure_code', 'failure_time_s')


@dataclass(frozen=True)
class CardSwipingConfig:
    card_path: str = '/World/Objects/bank_card'
    pos_path: str = '/World/Objects/pos_center'
    swipe_time_limit: float = 4.0
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1
    swipe_assist: bool = True
    drop_margin_m: float = .002
    reverse_tolerance_m: float = .003

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        if not math.isfinite(self.drop_margin_m) or self.drop_margin_m < 0:
            raise ValueError('drop_margin_m must be nonnegative and finite')
        if not math.isfinite(self.reverse_tolerance_m) or self.reverse_tolerance_m < 0:
            raise ValueError('reverse_tolerance_m must be nonnegative and finite')
        for name in ('swipe_time_limit',):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite or None')
        if (isinstance(self.tactile_resolution_step, bool) or not isinstance(self.tactile_resolution_step, int)
                or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step):
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        for path in (self.card_path, self.pos_path):
            if not path.startswith('/') or path.endswith('/'):
                raise ValueError(f'Expected an absolute prim path: {path}')
        if self.card_path == self.pos_path:
            raise ValueError('Card and POS must be different bodies')


@dataclass(frozen=True)
class SwipeGuideConfig:
    enabled: bool = True
    capture_depth: float = .0005
    capture_overlap: float = .0015
    capture_angle: float = 8.
    capture_slop: float = .00015
    capture_floor_lift: float = .0008
    ramp_seconds: float = .25
    settle_seconds: float = .04
    lock_position: float = .0001
    lock_angle: float = .3
    lock_speed: float = .02
    lock_angular_speed: float = .5
    linear_stiffness: float = 6000.
    linear_damping: float = 6.
    linear_force: float = .5
    angular_stiffness: float = .4
    angular_damping: float = .008
    angular_force: float = .006
    upward_damping: float = 3.
    upward_force: float = .25
    slide_damping: float = 3.  # N s/m along the slot, after alignment.
    slide_force: float = .4  # N; cap resistance so deliberate dragging remains possible.
    lock_floor_tolerance_m: float = .0002

    def __post_init__(self):
        if not math.isfinite(self.lock_floor_tolerance_m) or self.lock_floor_tolerance_m < 0:
            raise ValueError('lock_floor_tolerance_m must be nonnegative and finite')


DATA_FIELDS = {
    'detector_contact_times': task_field(shape=(2, 2), units='s'),
    'swipe_completed': task_field('bool'),
    'swipe_guide_state': task_field(shape=(5,)),
    'swipe_in_slot': task_field('bool'),
    'swipe_attempt': task_field('int32'),
    'failure_code': task_field('int64'),
    'failure_time_s': task_field(units='s'),
}

# Behavior parameters only; descriptions and sensor/export settings are informational.
REPLAY_DIFFERENCE_FIELDS = (
    'task_name', 'mechanism', 'pos_mounting', 'swipe_assist.model', 'swipe_assist.enabled',
    'swipe_assist.capture_depth', 'swipe_assist.capture_overlap', 'swipe_assist.capture_angle',
    'swipe_assist.capture_slop', 'swipe_assist.capture_floor_lift', 'swipe_assist.ramp_seconds',
    'swipe_assist.settle_seconds', 'swipe_assist.lock_position', 'swipe_assist.lock_angle',
    'swipe_assist.lock_floor_tolerance_m',
    'swipe_assist.lock_speed', 'swipe_assist.lock_angular_speed', 'swipe_assist.linear_stiffness',
    'swipe_assist.linear_damping', 'swipe_assist.linear_force', 'swipe_assist.angular_stiffness',
    'swipe_assist.angular_damping', 'swipe_assist.angular_force', 'swipe_assist.upward_damping',
    'swipe_assist.upward_force', 'swipe_assist.slide_damping', 'swipe_assist.slide_force',
    'time_limit', 'replay_comparison_fields',
    'detector_contact_times_missing', 'object_pose_paths', 'articulation_joint_names', 'swipe_time_limit',
    'detector_order', 'reverse_tolerance_m', 'detector_gates', 'detector_markers', 'detector_geometry',
    'success_rule', 'swipe_assist.geometry',
    'drop_geometry', 'failure_rule', 'failure_reasons',
)

# Absolute tolerances for essential mechanism state; discrete states must match.
REPLAY_TOLERANCES = {
    'failure_code': 0.0,
    'failure_time_s': 1e-6,
    'swipe_in_slot': 0.0,
    'swipe_attempt': 0.0,
    'swipe_completed': 0.0,
    'swipe_guide_state': (0.0, 1e-6, 1e-6, 0.0, 1e-6),
}
