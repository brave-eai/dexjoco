"""Task parameters, scene paths and data contract constants."""

import math
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.paths import task_scene

from dexjoco2.data.schema import task_field
from dexjoco2.tasks import TASK_TIME_LIMIT_S


SCENE_PATH = task_scene('safe_unlocking')

SAFE_PATH = '/World/Objects/task_safe'

MECHANISM = 'keypad12_pocket_stop_confirm_handle90_mounted_variable_brake_stop0_door30'

ANGLE_EPSILON_DEGREES = 1e-4  # Roundoff at the physical 90-degree end stop.

# Generous numerical integrity limits, not measured material properties.
# Detect broken constraints without treating ordinary solver slop as failure.
LOCKED_ANGLE_TOLERANCE_DEGREES = 2.
TRAVEL_ANGLE_TOLERANCE_DEGREES = 2.
CONSTRAINT_LIMITS = dict(button_lateral_m=.001, button_overtravel_m=.001,
                         button_rotation_degrees=2., handle_anchor_m=.002,
                         handle_axis_degrees=2., door_anchor_m=.002, door_axis_degrees=2.)
FAILURE_REASONS = ('', 'locked_handle_moved', 'locked_door_moved',
                   'handle_out_of_range', 'door_out_of_range',
                   *(name + '_exceeded' for name in CONSTRAINT_LIMITS))

REPLAY_FIELDS = ('keypad_depths', 'keypad_pressed', 'keypad_code_length', 'keypad_code_matches',
                 'rejected_codes', 'unlocked', 'angle_degrees',
                 'door_unlocked', 'door_angle_degrees', 'keypad_event_count',
                 'failed', 'failure_code', 'first_violation_step')

KEYPAD_KEYS = (*range(1, 10), 'delete', 0, 'confirm')

DOOR_PATH = SAFE_PATH + '/SAFE_ROOT___620_x_500_x_850_mm/DOOR_PIVOT___rotate_local_Z_to_open'


@dataclass(frozen=True)
class SafeUnlockingConfig:
    handle_path: str = SAFE_PATH + '/TaskHandle'
    fixture_path: str = DOOR_PATH
    anchor_path: str = SAFE_PATH + '/CabinetAnchor'
    joint_path: str = SAFE_PATH + '/HandleJoint'
    latch_path: str = SAFE_PATH + '/HandleLatch'
    door_joint_path: str = SAFE_PATH + '/DoorHinge'
    door_latch_path: str = SAFE_PATH + '/DoorLatch'
    button_path_prefix: str = SAFE_PATH + '/KeypadButton_'
    running_mid_nm: float = 1.
    running_edge_nm: float = 1.8
    static_extra_nm: float = .2
    password: str = '12'
    success_angle_degrees: float = 90.
    door_success_angle_degrees: float = 30.
    button_press_depth_m: float = .0015
    button_release_depth_m: float = .0004
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        if any(not math.isfinite(v) or v <= 0 for v in (self.running_mid_nm, self.running_edge_nm, self.static_extra_nm)):
            raise ValueError("Handle resistance amplitudes must be positive and finite")
        if self.password != '12' or self.success_angle_degrees != 90 or self.door_success_angle_degrees != 30:
            raise ValueError('This task requires 12 and Return, a clockwise quarter-turn, and a 30 degree door opening')
        if not 0 <= self.button_release_depth_m < self.button_press_depth_m < .003:
            raise ValueError('Button hysteresis must fit the 3 mm button travel')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite, or None')
        if (type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0
                or 240 % self.tactile_resolution_step):
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        for name in ('handle_path', 'fixture_path', 'anchor_path', 'joint_path',
                     'latch_path', 'door_joint_path', 'door_latch_path', 'button_path_prefix'):
            path = getattr(self, name)
            if not path.startswith('/') or path.endswith('/'):
                raise ValueError(f'Expected an absolute prim path: {path}')

    @property
    def button_paths(self):
        return tuple(self.button_path_prefix + str(key).title() for key in KEYPAD_KEYS)


DATA_FIELDS = {
    'keypad_depths': task_field(shape=(12,), units='m'),
    'keypad_pressed': task_field('bool', (12,)),
    'keypad_code_length': task_field('int64'),
    'rejected_codes': task_field('int64'),
    'keypad_code_matches': task_field('bool'),
    'unlocked': task_field('bool'),
    'door_unlocked': task_field('bool'),
    'angle_degrees': task_field(units='deg'),
    'door_angle_degrees': task_field(units='deg'),
    'keypad_event_count': task_field('int64'),
    'failed': task_field('bool'),
    'failure_code': task_field('int64'),
    'first_violation_step': task_field('int64'),
}

# Behavior parameters only; descriptions and sensor/export settings are informational.
REPLAY_DIFFERENCE_FIELDS = (
    'mechanism', 'time_limit', 'replay_comparison_fields', 'angle_epsilon_degrees',
    'object_pose_paths', 'articulation_joint_names', 'password', 'password_submission',
    'success_angle_degrees', 'door_success_angle_degrees', 'button_press_depth_m',
    'button_release_depth_m', 'handle_resistance_profile', 'integrity_limits', 'failure_reasons',
)

# Absolute tolerances for essential mechanism state; discrete states must match.
REPLAY_TOLERANCES = {
    'keypad_pressed': 0.0,
    'keypad_code_length': 0.0,
    'keypad_code_matches': 0.0,
    'rejected_codes': 0.0,
    'unlocked': 0.0,
    'door_unlocked': 0.0,
    'angle_degrees': 1e-6,
    'door_angle_degrees': 1e-6,
    'keypad_event_count': 0.0,
    'failed': 0.0,
    'failure_code': 0.0,
    'first_violation_step': 0.0,
}
