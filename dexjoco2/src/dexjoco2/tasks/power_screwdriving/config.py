"""Task parameters, scene paths and data contract constants."""

import math
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.paths import task_scene

from dexjoco2.data.schema import task_field
from dexjoco2.tasks import TASK_TIME_LIMIT_S


SCENE_PATH = task_scene('power_screwdriving')

MECHANISM = 'hex_socket_stable_drill'
TRIGGER_TRAVEL_M = .006

BOARD = '/World/Objects/board_screw'

DRILL = '/World/Objects/power_drill'


@dataclass(frozen=True)
class PowerScrewdrivingConfig:
    time_limit: float | None = TASK_TIME_LIMIT_S
    spindle_rpm: float = 120.
    search_rpm: float = 20.
    alignment_tolerance_degrees: float = 15.
    pickup_height_m: float = .03
    trigger_threshold_m: float = .0045
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError("time_limit must be positive and finite, or None")
        for name in ('spindle_rpm', 'search_rpm', 'alignment_tolerance_degrees', 'pickup_height_m',
                     'trigger_threshold_m'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.spindle_rpm > 120 or self.alignment_tolerance_degrees > 15:
            raise ValueError('Use a slow spindle (<=120 rpm) and alignment tolerance <=15 degrees')
        if self.search_rpm > self.spindle_rpm:
            raise ValueError('search_rpm must not exceed spindle_rpm')
        if self.trigger_threshold_m > TRIGGER_TRAVEL_M:
            raise ValueError('Trigger threshold exceeds the physical 6 mm travel')
        if (type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0
                or 240 % self.tactile_resolution_step):
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')


DATA_FIELDS = {
    'picked_up': task_field('bool'),
    'trigger_pressed': task_field('bool'),
    'bit_contact': task_field('bool'),
    'valid_operation': task_field('bool'),
    'socket_engaged': task_field('bool'),
    'feed_m': task_field(),
    'alignment_degrees': task_field(),
    'trigger_travel_m': task_field(),
    'insertion_m': task_field(),
    'spindle_speed_rad_s': task_field(),
    'socket_depth_m': task_field(),
    'hex_phase_error_degrees': task_field(),
    'hex_fit_margin_m': task_field(),
    'bit_lateral_error_m': task_field(),
    'commanded_rpm': task_field(),
}

REPLAY_FIELDS = tuple(DATA_FIELDS)

# Behavior parameters only; descriptions and sensor/export settings are informational.
REPLAY_DIFFERENCE_FIELDS = (
    'task_name', 'mechanism', 'replay_comparison_fields', 'time_limit', 'object_pose_paths',
    'articulation_joint_names', 'drill_motion', 'thread_pitch_m_per_rev', 'success_depth_m', 'task_config.spindle_rpm',
    'task_config.search_rpm', 'task_config.alignment_tolerance_degrees', 'task_config.pickup_height_m',
    'task_config.trigger_threshold_m',
)

# Absolute tolerances for essential mechanism state; discrete states must match.
REPLAY_TOLERANCES = {
    'picked_up': 0.0,
    'trigger_pressed': 0.0,
    'socket_engaged': 0.0,
    'valid_operation': 0.0,
    'feed_m': 1e-6,
    'insertion_m': 1e-6,
}
