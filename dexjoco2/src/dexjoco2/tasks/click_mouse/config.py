"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
SCENE_PATH = task_scene('click_mouse')
MOUSE = '/World/Objects/mouse'
BODY = MOUSE + '/Bodies/link_3'
LEFT = MOUSE + '/Bodies/link_0'
RIGHT = MOUSE + '/Bodies/link_1'
PAD = '/World/Objects/mousepad'
MONITOR = '/World/Objects/monitor'
CAMERA_PATH = '/World/Cameras/ego'
MECHANISM = 'whole_mouse_pad_contact_left_spring_wallpaper_delay'

@dataclass(frozen=True)
class ClickMouseConfig:
    press_depth_m: float = 0.002
    release_depth_m: float = 0.0006
    success_delay_seconds: float = 1.0
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        if not 0 <= self.release_depth_m < self.press_depth_m <= 0.003:
            raise ValueError('Button hysteresis must fit the 3 mm stroke')
        if not math.isfinite(self.success_delay_seconds) or self.success_delay_seconds <= 0:
            raise ValueError('Screen delay must be positive and finite')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('Time limit must be positive and finite')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('Tactile resolution step must divide 240')


DATA_FIELDS = {
    'mouse_on_pad': task_field('bool', shape=()),
    'pad_contact': task_field('bool', shape=()),
    'left_contact': task_field('bool', shape=()),
    'left_pressed': task_field('bool', shape=()),
    'click_count': task_field('int64', shape=()),
    'screen_on': task_field('bool', shape=()),
    'screen_elapsed': task_field('float64', shape=()),
    'mouse_joint_position': task_field('float64', shape=(2,)),
    'mouse_joint_velocity': task_field('float64', shape=(2,)),
}
REPLAY_FIELDS = tuple(DATA_FIELDS)
REPLAY_TOLERANCES = {name: 1e-6 if field.dtype == 'float64' else 0.0
                     for name, field in DATA_FIELDS.items()}
REPLAY_DIFFERENCE_FIELDS = ('task_name', 'mechanism', 'success_rule', 'replay_comparison_fields', 'object_pose_paths', 'articulation_joint_names', 'mouse_joint_names', 'contact_paths', 'press_depth_m', 'release_depth_m', 'success_delay_seconds', 'time_limit')
