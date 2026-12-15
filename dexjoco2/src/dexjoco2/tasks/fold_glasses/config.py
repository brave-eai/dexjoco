"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene, resource_root
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
SCENE_PATH = task_scene('fold_glasses')
ASSETS = resource_root() / 'assets/tasks/fold_glasses'
MECHANISM = 'gold_wire_center_of_mass_containment'

@dataclass(frozen=True)
class FoldGlassesConfig:
    frame_path: str = '/World/Objects/Glasses/Frame'
    left_temple_path: str = '/World/Objects/Glasses/LeftTemple'
    right_temple_path: str = '/World/Objects/Glasses/RightTemple'
    case_path: str = '/World/Objects/GlassesCase/Body'
    lid_path: str = '/World/Objects/GlassesCase/Lid'
    lid_closed_tolerance_degrees: float = 0.5
    fold_target_degrees: float = 91.0
    fold_tolerance_degrees: float = 15.0
    containment_tolerance: float = 0.001
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        if not math.isfinite(self.lid_closed_tolerance_degrees) or not 0 < self.lid_closed_tolerance_degrees < 45:
            raise ValueError('Lid closed tolerance must be between 0 and 45 degrees')
        if not math.isfinite(self.fold_tolerance_degrees) or not 0 < self.fold_tolerance_degrees < 45:
            raise ValueError('Fold tolerance must be between 0 and 45 degrees')
        if not math.isfinite(self.fold_target_degrees) or not 75 <= self.fold_target_degrees <= 100:
            raise ValueError('Fold target must be between 75 and 100 degrees')
        if not math.isfinite(self.containment_tolerance) or not 0 <= self.containment_tolerance <= 0.002:
            raise ValueError('Containment tolerance must be between 0 and 2 mm')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite or None')
        if type(self.enable_tactile) is not bool:
            raise ValueError('enable_tactile must be boolean')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('tactile_resolution_step must divide 240')
        paths = (self.frame_path, self.left_temple_path, self.right_temple_path, self.case_path, self.lid_path)
        if len(set(paths)) != 5 or any((not isinstance(p, str) or not p.startswith('/') or p.endswith('/') for p in paths)):
            raise ValueError('Five distinct absolute rigid-body paths are required')
        if any((a.startswith(b + '/') for a in paths for b in paths if a != b)):
            raise ValueError('Rigid bodies must not be nested')
DATA_FIELDS = {
    'temple_angles_degrees': task_field('float64', shape=(2,), units='deg'),
    'lid_angle_degrees': task_field('float64', shape=(), units='deg'),
    'glasses_com_in_case': task_field('float64', shape=(3,), units='m'),
    # Rows are minimum/maximum, columns are case-local x/y/z. Diagnostic only.
    'glasses_bounds_in_case': task_field('float64', shape=(2, 3), units='m'),
}
REPLAY_FIELDS = tuple(DATA_FIELDS)
REPLAY_TOLERANCES = dict.fromkeys(REPLAY_FIELDS, 1e-6)
REPLAY_DIFFERENCE_FIELDS = (
    'task_name', 'mechanism', 'replay_comparison_fields', 'object_pose_paths',
    'articulation_joint_names', 'inner_min', 'inner_max', 'fold_target_degrees',
    'fold_tolerance_degrees', 'containment_tolerance', 'containment_rule',
    'requires_folded_temples', 'lid_closed_tolerance_degrees', 'time_limit', 'object_assist',
)
