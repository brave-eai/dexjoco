"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene, resource_root
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
SCENE_PATH = task_scene('hanoi')
ASSETS = resource_root() / 'assets/tasks/hanoi'
BLOCK_PATHS = tuple(('/World/Objects/' + name + '/Body' for name in ('small_disk', 'medium_disk', 'large_disk')))
BOARD_PATH = '/World/Objects/hanoi_board'
MECHANISM = 'right_post_flat_disks_collision_stack'
REPLAY_FIELDS = ('blocks_threaded', 'stack_ordered', 'stack_supported', 'stack_stable', 'stack_duration', 'illegal_stack')

@dataclass(frozen=True)
class HanoiConfig:
    block_paths: tuple[str, ...] = BLOCK_PATHS
    board_path: str = BOARD_PATH
    success_duration: float = 1.0
    support_tolerance_m: float = 0.002
    bore_contact_tolerance_m: float = 0.0005
    upright_degrees: float = 5.0
    max_linear_speed: float = 0.03
    max_angular_speed: float = 0.2
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('success_duration', 'support_tolerance_m', 'upright_degrees', 'max_linear_speed', 'max_angular_speed'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.support_tolerance_m > 0.003 or self.upright_degrees > 10:
            raise ValueError('Stack tolerances must retain a close, upright physical stack')
        if not math.isfinite(self.bore_contact_tolerance_m) or not 0 <= self.bore_contact_tolerance_m <= 0.001:
            raise ValueError('bore_contact_tolerance_m must lie in [0, .001]')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite or None')
        if type(self.enable_tactile) is not bool:
            raise ValueError('enable_tactile must be a boolean')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        if len(self.block_paths) != 3 or len(set(self.block_paths)) != 3:
            raise ValueError('Exactly three distinct block paths are required, small to large')
        if any((not isinstance(p, str) or not p.startswith('/') or p.endswith('/') for p in (*self.block_paths, self.board_path))):
            raise ValueError('Task paths must be absolute prim paths')
DATA_FIELDS = {'blocks_threaded': task_field('bool', shape=(3,)), 'stack_ordered': task_field('bool', shape=()), 'stack_supported': task_field('bool', shape=()), 'stack_stable': task_field('bool', shape=()), 'stack_duration': task_field('float64', shape=()), 'illegal_stack': task_field('bool')}
REPLAY_TOLERANCES = {'blocks_threaded': 0.0, 'stack_ordered': 0.0, 'stack_supported': 0.0, 'stack_stable': 0.0, 'stack_duration': 1e-6, 'illegal_stack': 0.0}
REPLAY_DIFFERENCE_FIELDS = ('task_name', 'mechanism', 'replay_comparison_fields', 'object_pose_paths', 'articulation_joint_names', 'board_path', 'right_post', 'post_radius', 'post_top', 'diameters', 'heights', 'holes', 'disk_shape', 'support_method', 'failure_rule', 'bore_profiles', 'collision_hole_sides', 'success_duration', 'support_tolerance_m', 'bore_contact_tolerance_m', 'upright_degrees', 'max_linear_speed', 'max_angular_speed', 'time_limit')
