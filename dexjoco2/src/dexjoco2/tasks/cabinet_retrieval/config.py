"""Task parameters, scene paths and data contract constants."""

import math
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.paths import task_scene

from dexjoco2.data.schema import task_field
from dexjoco2.tasks import TASK_TIME_LIMIT_S


SCENE_PATH = task_scene('cabinet_retrieval')

CABINET = '/World/Objects/task_cabinet/Asset'

DOOR = CABINET + '/Cabinet_40x60x50cm/Door_hinge_pivot___animate_Y'

APPLE = '/World/Objects/task_apple/Asset/Body'

CORN = '/World/Objects/task_corn/Asset/Body'

MECHANISM = 'corn_ego_visibility_apple_or_floor_failure'

DOOR_ANGLE_DEGREES = 90.0

REGION = '/World/Objects/RetrievalRegion'

REPLAY_FIELDS = ('corn_in_region', 'apple_in_region', 'region_duration', 'failed',
                 'cabinet_joint_position', 'cabinet_joint_velocity')

CAMERA_PATH = '/World/Cameras/ego'


@dataclass(frozen=True)
class CabinetRetrievalConfig:
    apple_path: str = APPLE
    corn_path: str = CORN
    floor_collider_path: str = '/World/Environment/Background/Architecture/floor/Asset/Geometry/slab'
    region_path: str = REGION
    cabinet_path: str = CABINET
    door_path: str = DOOR
    door_joint_name: str = 'DoorHinge'
    apple_collider_paths: tuple[str, ...] = (APPLE + '/Collisions/Fruit',)
    success_duration: float = 1.0
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1
    randomize_objects: bool = False
    seed: int = 0

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('success_duration',):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite, or None')
        if (type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0
                or 240 % self.tactile_resolution_step):
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        if type(self.randomize_objects) is not bool:
            raise ValueError('randomize_objects must be a boolean')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        paths = (self.region_path, self.apple_path, self.corn_path, self.cabinet_path, self.door_path,
                 self.floor_collider_path, *self.apple_collider_paths)
        if any(not p.startswith('/') or p.endswith('/') for p in paths):
            raise ValueError('Task paths must be absolute prim paths')
        if not self.apple_collider_paths or any(not p.startswith(self.apple_path + '/') for p in self.apple_collider_paths):
            raise ValueError('Apple colliders must belong to the apple')


DATA_FIELDS = {
    'region_duration': task_field(units='s'),
    'cabinet_joint_position': task_field('float32', (1,), units='rad'),
    'cabinet_joint_velocity': task_field('float32', (1,), units='rad/s'),
    'corn_in_region': task_field('bool'),
    'apple_in_region': task_field('bool'),
    'failed': task_field('bool'),
}

# Behavior parameters only; descriptions and sensor/export settings are informational.
REPLAY_DIFFERENCE_FIELDS = (
    'mechanism', 'time_limit', 'target_object_path', 'failure_object_path', 'retrieval_region',
    'replay_comparison_fields', 'cabinet_joint_names', 'cabinet_joint_units',
    'success_duration', 'object_pose_paths', 'articulation_joint_names', 'floor_collider_path',
)

# Absolute tolerances for essential mechanism state; discrete states must match.
REPLAY_TOLERANCES = {
    'corn_in_region': 0.0,
    'apple_in_region': 0.0,
    'failed': 0.0,
    'region_duration': 1e-6,
    'cabinet_joint_position': 1e-6,
}
