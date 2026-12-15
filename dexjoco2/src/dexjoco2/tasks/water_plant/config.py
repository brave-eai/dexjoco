"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene
import numpy as np
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import Field, task_field
SCENE_PATH = task_scene('water_plant')
BOTTLE = '/World/Objects/SprayBottle'
BODY = BOTTLE + '/Body'
TRIGGER = BOTTLE + '/Trigger'
MIST = BODY + '/Mist'
JOINT = BOTTLE + '/TriggerHinge'
MECHANISM = 'metered_trigger_pump'
MIST_PACKET_COUNT = 16


@dataclass
class WaterPlantConfig:
    press_angle_degrees: float = 13.0
    release_angle_degrees: float = 6.0
    min_press_speed_deg_s: float = 2.0
    pump_damping_nm_s_rad: float = 1.0
    pump_drive_limit_nm: float = .88
    pump_ramp_degrees: float = 1.5
    required_hit_seconds: float = .10
    tip_angle_degrees: float = 60.
    fall_depth_m: float = .02
    support_tolerance_m: float = .005
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1
    randomize_objects: bool = False
    seed: int = 0

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        if not np.isfinite([self.press_angle_degrees, self.release_angle_degrees]).all():
            raise ValueError('Configuration must be finite')
        if not 0 <= self.release_angle_degrees < self.press_angle_degrees <= 25:
            raise ValueError('Trigger thresholds must fit the 0–25 degree stroke')
        if not all(math.isfinite(x) and x > 0 for x in (
                self.min_press_speed_deg_s, self.required_hit_seconds, self.fall_depth_m,
                self.support_tolerance_m, self.pump_damping_nm_s_rad, self.pump_drive_limit_nm,
                self.pump_ramp_degrees)) or not 0 < self.tip_angle_degrees <= 90:
            raise ValueError('Invalid pump or plant stability thresholds')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('Tactile resolution must be a positive divisor of 240')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('Time limit must be positive and finite')
        if type(self.enable_tactile) is not bool or type(self.randomize_objects) is not bool:
            raise ValueError('Tactile/randomization flags must be boolean')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('Seed must be a nonnegative integer')
DATA_FIELDS = {
    'trigger_angle': task_field('float64', shape=(1,), units='rad'),
    'trigger_angular_velocity': task_field('float64', shape=(1,), units='rad/s'),
    'spray_active': task_field('bool', shape=()),
    'spray_count': task_field('int64', shape=()),
    'plant_hit': task_field('bool', shape=()),
}
REPLAY_FIELDS = tuple(DATA_FIELDS)
# Visual state is independent of action execution and physical comparison.
DATA_FIELDS['mist_packets'] = Field('task', 'float32', (MIST_PACKET_COUNT, 9), final=True)
REPLAY_TOLERANCES = dict.fromkeys(REPLAY_FIELDS, 0.0)
REPLAY_TOLERANCES.update(trigger_angle=1e-6, trigger_angular_velocity=1e-6)
REPLAY_DIFFERENCE_FIELDS = (
    'task_name', 'mechanism', 'time_limit', 'press_angle_degrees', 'release_angle_degrees',
    'physics_hz', 'spray_mode', 'min_press_speed_deg_s', 'pump_damping_nm_s_rad',
    'pump_drive_limit_nm', 'pump_ramp_degrees', 'required_hit_seconds', 'tip_angle_degrees',
    'fall_depth_m', 'support_tolerance_m', 'tabletop_bounds', 'replay_comparison_fields',
    'object_pose_paths', 'target_path', 'success_condition', 'articulation_joint_names',
)
