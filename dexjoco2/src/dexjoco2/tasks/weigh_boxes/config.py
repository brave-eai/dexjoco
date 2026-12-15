"""Physical task and recording contract for the workbench sorting task."""
from dataclasses import dataclass
import math

from dexjoco2.data.schema import task_field
from dexjoco2.paths import task_scene
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.tasks import TASK_TIME_LIMIT_S

SCENE_PATH = task_scene('weigh_boxes')
BOXES = ('/World/Objects/BoxA', '/World/Objects/BoxB')
BIN = '/World/Objects/Bin'
MECHANISM = 'weigh_screw_boxes'
DATA_FIELDS = {
    'box_in_bin': task_field('bool', shape=(2,)),
    'box_settled': task_field('bool', shape=(2,)),
    'box_hand_contact': task_field('bool', shape=(2,)),
    'disposal_duration': task_field('float64', shape=(2,)),
    'wrong_box_discarded': task_field('bool', shape=()),
}
REPLAY_FIELDS = tuple(DATA_FIELDS)
REPLAY_TOLERANCES = dict.fromkeys(REPLAY_FIELDS, 0.) | {'disposal_duration': 1e-6}
REPLAY_DIFFERENCE_FIELDS = ('mechanism', 'time_limit', 'success_duration', 'max_linear_speed',
                            'max_angular_speed', 'bin_path', 'bin_pose', 'box_mass_kg', 'object_pose_paths',
                            'physics_hz', 'replay_comparison_fields', 'articulation_joint_names')


@dataclass(frozen=True)
class WeighBoxesConfig:
    success_duration: float = .30
    max_linear_speed: float = .03
    max_angular_speed: float = .35
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for value in (self.success_duration, self.max_linear_speed, self.max_angular_speed):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Disposal thresholds must be finite and positive')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('Time limit must be finite and positive')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('Tactile resolution step must divide 240')
        if type(self.enable_tactile) is not bool:
            raise ValueError('Tactile flag must be boolean')
