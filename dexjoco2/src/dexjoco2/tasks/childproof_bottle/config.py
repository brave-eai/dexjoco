"""Task parameters, scene paths and data contract constants."""

import math
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.paths import task_scene

from dexjoco2.data.schema import task_field
from dexjoco2.tasks import TASK_TIME_LIMIT_S


SCENE_PATH = task_scene('childproof_bottle')

_ROOT = '/World/Objects/TaskBottle/Medicine_Bottle_100mL'

MECHANISM = 'pressure_clutch_guided_release'
FAILURE_REASONS = ('', 'cap_dropped')


@dataclass(frozen=True)
class ChildproofBottleConfig:
    bottle_path: str = _ROOT + '/Bottle_Assembly'
    cap_path: str = _ROOT + '/Cap_Assembly'
    joint_path: str = _ROOT + '/ScrewConstraint'
    guide_path: str = _ROOT + '/NeckGuide'
    press_force_n: float = 10.0
    release_force_n: float = 6.0
    engagement_duration_s: float = 0.0  # Engage on the first step meeting the pressure threshold.
    drop_grace_s: float = 0.10
    drop_distance_m: float = 0.02
    unlock_angle_degrees: float = 90.0
    open_lift_m: float = 0.02
    guide_clearance_m: float = 0.001
    free_turn_torque_nm: float = 0.0005
    breakaway_torque_nm: float = 0.04
    running_torque_nm: float = 0.025
    unlocked_turn_torque_nm: float = 0.005
    detached_angular_damping_per_s: float = 5.0
    turn_brake_damping_nms: float = 10.0
    turn_slip_speed_rad_s: float = 0.02
    success_duration: float = 1.0
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1
    randomize_objects: bool = False
    seed: int = 0
    # Extra exact collider paths for physical test tools; robot hands are found
    # from the live articulation links. Environment/table contacts never count.
    press_collider_paths: tuple[str, ...] = ()

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('press_force_n', 'unlock_angle_degrees', 'open_lift_m', 'success_duration',
                     'release_force_n', 'drop_grace_s', 'drop_distance_m', 'guide_clearance_m',
                     'free_turn_torque_nm', 'breakaway_torque_nm', 'running_torque_nm',
                     'unlocked_turn_torque_nm', 'detached_angular_damping_per_s',
                     'turn_brake_damping_nms', 'turn_slip_speed_rad_s'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if not math.isfinite(self.engagement_duration_s) or self.engagement_duration_s < 0:
            raise ValueError('engagement_duration_s must be finite and nonnegative')
        if self.release_force_n >= self.press_force_n:
            raise ValueError('release_force_n must be below press_force_n')
        if not (self.free_turn_torque_nm < self.running_torque_nm <= self.breakaway_torque_nm
                and self.unlocked_turn_torque_nm < self.running_torque_nm):
            raise ValueError('Turn resistance requires low free/unlocked torque and running <= breakaway torque')
        if self.turn_brake_damping_nms * self.turn_slip_speed_rad_s <= self.breakaway_torque_nm:
            raise ValueError('Turn damping must reach breakaway torque below the sliding-speed threshold')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite, or None')
        if (type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0
                or 240 % self.tactile_resolution_step):
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if type(self.randomize_objects) is not bool or type(self.enable_tactile) is not bool:
            raise ValueError('randomize_objects and enable_tactile must be booleans')
        for path in (self.bottle_path, self.cap_path, self.joint_path, self.guide_path,
                     *self.press_collider_paths):
            if not isinstance(path, str) or not path.startswith('/') or path.endswith('/'):
                raise ValueError(f'Expected an absolute prim path: {path}')
        if self.bottle_path == self.cap_path:
            raise ValueError('Bottle and cap must be distinct')


DATA_FIELDS = {
    'press_force_n': task_field(units='N'),
    'clutch_engaged': task_field('bool'),
    'engagement_elapsed_s': task_field(units='s'),
    'accumulated_angle_rad': task_field(units='rad'),
    'guide_enabled': task_field('bool'),
    'unlocked': task_field('bool'),
    'lift_m': task_field(units='m'),
    'clearance_m': task_field(units='m'),
    'open_duration': task_field(units='s'),
    'cap_held': task_field('bool'),
    'unheld_elapsed_s': task_field(units='s'),
    'unheld_fall_m': task_field(units='m'),
    'failure_code': task_field('int64'),
    'failure_time_s': task_field(units='s'),
    'unlock_time_s': task_field(units='s'),
    'unlock_force_n': task_field(units='N'),
    'unlock_step': task_field('int64'),
    'turn_resistance_limit_nm': task_field(units='N*m'),
    'guide_position_correction_max_m': task_field(units='m'),
    'guide_angle_correction_max_rad': task_field(units='rad'),
}

REPLAY_DIFFERENCE_FIELDS = (
    'mechanism', 'replay_comparison_fields', 'press_force_n', 'release_force_n', 'engagement_duration_s',
    'drop_grace_s', 'drop_distance_m', 'failure_reasons', 'rotation_gate',
    'unlock_angle_degrees', 'open_lift_m', 'success_duration', 'time_limit', 'guide_clearance_m', 'pressure_sources',
    'object_pose_paths', 'articulation_joint_names', 'guide_stabilization',
    'turn_resistance', 'pressure_measurement',
)

REPLAY_TOLERANCES = {
    name: 0.0 if field.dtype in ('bool', 'int64') else 1e-6
    for name, field in DATA_FIELDS.items()
}
