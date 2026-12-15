"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene, resource_root
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
SCENE_PATH = task_scene('microwave_cook')
ASSET_PATH = resource_root() / 'assets/tasks/microwave_cook/core'
MICROWAVE = '/World/Objects/microwave'
PLATE = '/World/Objects/plate'
BUN = '/World/Objects/bun'
TARGET_PLATE = '/World/Objects/target_plate'
TONGS = '/World/Objects/food_tongs'
CAMERA_PATH = '/World/Cameras/ego'
MECHANISM = 'spring_food_tongs_lift_bun_place_on_inner_plate_close_then_start'

@dataclass(frozen=True)
class MicrowaveCookConfig:
    microwave_path: str = MICROWAVE
    plate_path: str = PLATE
    bun_path: str = BUN
    target_plate_path: str = TARGET_PLATE
    tongs_path: str = TONGS
    floor_path: str = '/World/Environment/Background/Architecture/floor'
    door_joint_name: str = 'DoorHinge'
    button_joint_name: str = 'ButtonSlide'
    door_closed_degrees: float = 2.0
    door_detent_torque_nm: float = 4.0
    door_detent_release_degrees: float = 4.0
    button_press_depth_m: float = 0.00045
    button_release_depth_m: float = 0.00015
    containment_tolerance_m: float = 0.001
    grasp_min_force_n: float = 0.05
    lift_height_m: float = 0.03
    placement_hold_s: float = 0.2
    placement_max_speed_m_s: float = 0.05
    bun_pickup_height_m: float = 0.005
    bun_rest_hold_s: float = 1.0
    bun_bad_contact_hold_s: float = 0.2
    bun_rest_max_speed_m_s: float = 0.01
    bun_rest_max_angular_speed_rad_s: float = 0.2
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('grasp_min_force_n', 'lift_height_m', 'placement_hold_s', 'placement_max_speed_m_s',
                     'bun_pickup_height_m', 'bun_rest_hold_s', 'bun_bad_contact_hold_s',
                     'bun_rest_max_speed_m_s', 'bun_rest_max_angular_speed_rad_s'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if not math.isfinite(self.door_detent_torque_nm) or self.door_detent_torque_nm <= 0:
            raise ValueError('door_detent_torque_nm must be positive and finite')
        if not math.isfinite(self.door_detent_release_degrees) or not 0 < self.door_detent_release_degrees < 105:
            raise ValueError('door_detent_release_degrees must lie in (0, 105)')
        if not math.isfinite(self.door_closed_degrees) or not 0 < self.door_closed_degrees <= 5:
            raise ValueError('door_closed_degrees must lie in (0, 5]')
        if not 0 <= self.button_release_depth_m < self.button_press_depth_m <= 0.0008:
            raise ValueError('Button hysteresis must fit the authored 0.8 mm stroke')
        if not math.isfinite(self.containment_tolerance_m) or not 0 <= self.containment_tolerance_m <= 0.002:
            raise ValueError('containment_tolerance_m must lie in [0, .002]')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite, or None')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        paths = (self.microwave_path, self.plate_path, self.bun_path, self.target_plate_path, self.tongs_path, self.floor_path)
        if any((not p.startswith('/') or p.endswith('/') for p in paths)):
            raise ValueError('Task paths must be absolute prim paths')
        if len(set(paths)) != len(paths):
            raise ValueError('Task objects must have distinct paths')
BOOL_FIELDS = ('target_plate_inside', 'bun_inside', 'bun_grasped', 'bun_lifted_with_tongs', 'bun_picked_up',
               'bun_on_target_plate', 'placement_ready', 'tongs_outside', 'door_closed',
               'button_pressed', 'button_ever_pressed', 'bun_on_plate', 'bun_bad_contact', 'tongs_floor_contact', 'failed')
DATA_FIELDS = {name: task_field('bool', shape=()) for name in BOOL_FIELDS}
DATA_FIELDS.update({
    'door_angle_degrees': task_field('float64', shape=(1,), units='deg'),
    'button_travel': task_field('float64', shape=(1,), units='m'),
    'button_press_count': task_field('int64', shape=()),
    'bun_lift_m': task_field('float64', shape=(), units='m'),
    'placement_hold': task_field('float64', shape=(), units='s'),
    'jaw_forces': task_field('float64', shape=(2,), units='N'),
    'failure_code': task_field('int64', shape=()),
    'bun_off_plate_rest_s': task_field('float64', shape=(), units='s'),
    'bun_bad_contact_s': task_field('float64', shape=(), units='s'),
    'microwave_joint_position': task_field('float64', shape=(2,)),
    'microwave_joint_velocity': task_field('float64', shape=(2,)),
    'tongs_joint_position': task_field('float64', shape=(1,), units='rad'),
    'tongs_joint_velocity': task_field('float64', shape=(1,), units='rad/s'),
})
REPLAY_FIELDS = tuple(DATA_FIELDS)
REPLAY_TOLERANCES = {name: (0. if name in (*BOOL_FIELDS, 'button_press_count', 'failure_code') else 1e-6)
                     for name in REPLAY_FIELDS}
REPLAY_DIFFERENCE_FIELDS = (
    'task_name', 'mechanism', 'time_limit', 'replay_comparison_fields', 'target_object_paths',
    'microwave_path', 'target_plate_path', 'tongs_path', 'floor_path', 'door_angle_unit', 'button_travel_unit',
    'microwave_joint_names', 'microwave_joint_units', 'tongs_joint_names',
    'door_closed_degrees', 'door_detent_torque_nm', 'door_detent_release_degrees',
    'button_press_depth_m', 'button_release_depth_m', 'containment_tolerance_m',
    'grasp_min_force_n', 'lift_height_m', 'placement_hold_s', 'placement_max_speed_m_s',
    'target_plate_radius', 'target_plate_height', 'cavity_lower', 'cavity_upper',
    'containment_points', 'object_pose_paths', 'articulation_joint_names',
    'plate_support_geometry', 'bun_pickup_height_m', 'bun_rest_hold_s', 'bun_bad_contact_hold_s',
    'bun_rest_max_speed_m_s', 'bun_rest_max_angular_speed_rad_s',
    'failure_code_values',
)
