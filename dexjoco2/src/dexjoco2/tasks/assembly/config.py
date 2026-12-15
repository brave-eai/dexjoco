"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
SCENE_PATH = task_scene('assembly')
MECHANISM = 'blind_bore_contact'
REPLAY_FIELDS = ('bottom_contact', 'insertion_depth', 'bottom_error', 'lateral_error', 'angle_error_degrees', 'contact_duration')

@dataclass(frozen=True)
class AssemblyConfig:
    workpiece_path: str = '/World/Objects/Workpiece'
    rod_path: str = '/World/Objects/Rod'
    success_duration: float = 1.0
    min_table_clearance_m: float = 0.005
    depth_tolerance: float = 0.0006
    radial_contact_tolerance: float = 0.0001
    angle_tolerance_degrees: float = 3.0
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('success_duration', 'min_table_clearance_m', 'depth_tolerance', 'angle_tolerance_degrees'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.angle_tolerance_degrees >= 90:
            raise ValueError('angle_tolerance_degrees must be less than 90')
        if not math.isfinite(self.radial_contact_tolerance) or not 0 <= self.radial_contact_tolerance <= 0.0002:
            raise ValueError('radial_contact_tolerance must be between 0 and 0.2 mm')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite or None')
        if not isinstance(self.enable_tactile, bool):
            raise ValueError('enable_tactile must be a boolean')
        if isinstance(self.tactile_resolution_step, bool) or not isinstance(self.tactile_resolution_step, int) or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        for path in (self.workpiece_path, self.rod_path):
            if not isinstance(path, str) or not path.startswith('/') or path.endswith('/'):
                raise ValueError(f'Expected an absolute prim path: {path}')
        if self.workpiece_path == self.rod_path or self.workpiece_path.startswith(self.rod_path + '/') or self.rod_path.startswith(self.workpiece_path + '/'):
            raise ValueError('Rod and workpiece must be independent bodies')
DATA_FIELDS = {name: task_field('bool' if name == 'bottom_contact' else 'float64', shape=())
               for name in REPLAY_FIELDS}
REPLAY_TOLERANCES = {name: 0.0 if name == 'bottom_contact' else 1e-6 for name in REPLAY_FIELDS}
REPLAY_DIFFERENCE_FIELDS = ('task_name', 'mechanism', 'replay_comparison_fields', 'object_pose_paths', 'articulation_joint_names', 'geometry', 'contact_pair', 'success_duration', 'time_limit', 'success_rule', 'insertion_tolerances', 'min_table_clearance_m', 'insertion_orientation', 'insertion_assist')
