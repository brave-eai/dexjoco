"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene, resource_root
import numpy as np
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
ROOT = resource_root()
SCENE_PATH = task_scene('photograph')
CAMERA = '/World/Objects/Camera'
BODY = CAMERA + '/Body'
SHUTTER = CAMERA + '/camera_body_top_cap'
JOINT = CAMERA + '/ShutterSlide'
LENS = BODY + '/LensCamera'
MECHANISM = 'full_sculpture_in_image_external_shutter_press'
REPLAY_FIELDS = ('subject_framed', 'axis_aligned', 'shutter_contact', 'shutter_pressed', 'shutter_travel', 'shutter_velocity', 'subject_image_bounds', 'axis_angle_degrees', 'screen_flash', 'shutter_press_count')

@dataclass(frozen=True)
class PhotographConfig:
    axis_tolerance_degrees: float = 10.0  # Diagnostic only, not a success gate.
    framing_margin: float = 0.0
    minimum_image_height: float = 0.0
    maximum_image_height: float = 1.0
    press_depth_m: float = 0.00075
    release_depth_m: float = 0.00025
    flash_seconds: float = 0.1
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_live_view: bool = True
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        vals = [self.axis_tolerance_degrees, self.framing_margin, self.minimum_image_height, self.maximum_image_height, self.press_depth_m, self.release_depth_m, self.flash_seconds]
        if not np.isfinite(vals).all():
            raise ValueError('Configuration must be finite')
        if not 0 < self.axis_tolerance_degrees <= 10:
            raise ValueError('Axis tolerance must lie in (0,10]')
        if not 0 <= self.framing_margin < 0.5:
            raise ValueError('Invalid frame margin')
        if not 0 <= self.minimum_image_height < self.maximum_image_height <= 1 - 2 * self.framing_margin:
            raise ValueError('Invalid subject image height range')
        if not 0 <= self.release_depth_m < self.press_depth_m <= 0.0015:
            raise ValueError('Press thresholds must fit the 1.5 mm stroke')
        if self.flash_seconds <= 0:
            raise ValueError('Flash duration must be positive')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('Invalid tactile resolution step')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('Invalid time limit')
DATA_FIELDS = {'subject_framed': task_field('bool', shape=()), 'axis_aligned': task_field('bool', shape=()), 'shutter_contact': task_field('bool', shape=()), 'shutter_pressed': task_field('bool', shape=()), 'shutter_travel': task_field('float64', shape=(1,)), 'shutter_velocity': task_field('float64', shape=(1,)), 'subject_image_bounds': task_field('float64', shape=(4,)), 'axis_angle_degrees': task_field('float64', shape=()), 'screen_flash': task_field('bool', shape=()), 'shutter_press_count': task_field('int64', shape=())}
REPLAY_TOLERANCES = {'subject_framed': 0.0, 'axis_aligned': 0.0, 'shutter_contact': 0.0, 'shutter_pressed': 0.0, 'shutter_travel': 1e-6, 'shutter_velocity': 1e-6, 'subject_image_bounds': 1e-6, 'axis_angle_degrees': 1e-6, 'screen_flash': 0.0, 'shutter_press_count': 0.0}
REPLAY_DIFFERENCE_FIELDS = ('task_name', 'mechanism', 'time_limit', 'axis_tolerance_degrees', 'framing_margin', 'minimum_image_height', 'maximum_image_height', 'press_depth_m', 'release_depth_m', 'flash_seconds', 'replay_comparison_fields', 'object_pose_paths', 'subject_support_paths', 'subject_visibility_points', 'subject_path', 'subject_world_corners', 'lens_position', 'optics', 'lens_table_occlusion', 'articulation_joint_names')
