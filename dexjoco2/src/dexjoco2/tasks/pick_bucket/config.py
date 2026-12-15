"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene, resource_root
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
SCENE_PATH = task_scene('pick_bucket')
ASSETS = resource_root() / 'assets/tasks/pick_bucket'
MECHANISM = 'basket_clearance_hold'
REPLAY_FIELDS = ('soda_com_inside', 'basket_corner_lift', 'soda_com_side_clearance', 'soda_com_floor_clearance', 'soda_com_rim_clearance', 'success_hold', 'handle_grasped')

@dataclass(frozen=True)
class PickBucketConfig:
    basket_path: str = '/World/Objects/Basket/Body'
    handle_path: str = '/World/Objects/Basket/Handle'
    soda_path: str = '/World/Objects/Soda'
    lift_height: float = 0.03
    success_duration: float = 1.0
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('lift_height',):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if not math.isfinite(self.success_duration) or self.success_duration < 0:
            raise ValueError('success_duration must be nonnegative and finite')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite or None')
        if not isinstance(self.enable_tactile, bool):
            raise ValueError('enable_tactile must be a boolean')
        if isinstance(self.tactile_resolution_step, bool) or not isinstance(self.tactile_resolution_step, int) or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        paths = (self.basket_path, self.handle_path, self.soda_path)
        for path in paths:
            if not isinstance(path, str) or not path.startswith('/') or path.endswith('/'):
                raise ValueError(f'Expected an absolute prim path: {path}')
        for a in paths:
            for b in paths:
                if a != b and a.startswith(b + '/'):
                    raise ValueError('Task paths must be independent rigid bodies')
        if len(set(paths)) != 3:
            raise ValueError('Basket, handle and soda must be distinct bodies')
DATA_FIELDS = {'handle_grasped': task_field('bool', shape=()), 'soda_com_inside': task_field('bool', shape=()), 'basket_corner_lift': task_field('float64', shape=(4,), units='m'), 'soda_com_side_clearance': task_field('float64', shape=()), 'soda_com_floor_clearance': task_field('float64', shape=()), 'soda_com_rim_clearance': task_field('float64', shape=()), 'success_hold': task_field('float64', shape=())}
REPLAY_TOLERANCES = {'handle_grasped': 0.0, 'soda_com_inside': 0.0, 'basket_corner_lift': 1e-6, 'soda_com_side_clearance': 1e-6, 'soda_com_floor_clearance': 1e-6, 'soda_com_rim_clearance': 1e-6, 'success_hold': 1e-6}
REPLAY_DIFFERENCE_FIELDS = ('task_name', 'mechanism', 'replay_comparison_fields', 'object_pose_paths', 'articulation_joint_names', 'geometry', 'lift_height', 'success_duration', 'time_limit', 'grasp_rule', 'object_assist')
