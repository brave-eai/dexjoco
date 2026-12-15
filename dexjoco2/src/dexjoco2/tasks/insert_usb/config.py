"""Task parameters, scene paths and data contract constants."""

import math
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.paths import task_scene

from dexjoco2.data.schema import task_field
from dexjoco2.tasks import TASK_TIME_LIMIT_S


SCENE_PATH = task_scene('insert_usb')

USB_PATH = '/World/Objects/USBDrive'

LAPTOP_PATH = '/World/Objects/TaskLaptop'

CONNECTOR_COLLIDERS = tuple(f'{USB_PATH}/Collisions/{name}' for name in (
    'shell_side_m1', 'shell_side_1', 'shell_m1_front_plate', 'shell_1_front_plate',
    *(f'shell_corner_{x}_{z}_{i}' for x in ('m1', '1') for z in ('m1', '1') for i in range(8)),
))


@dataclass(frozen=True)
class InsertUSBConfig:
    usb_path: str = USB_PATH
    laptop_path: str = LAPTOP_PATH
    connector_collider_paths: tuple[str, ...] = CONNECTOR_COLLIDERS
    success_collider_path: str = LAPTOP_PATH + '/SuccessBottomContact'
    success_duration: float = 1.0
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1
    randomize_objects: bool = False
    seed: int = 0
    depth_tolerance: float = 0.0004
    lateral_tolerance: float = 0.001
    height_tolerance: float = 0.0006
    angle_tolerance_degrees: float = 8.0
    insertion_assist: bool = True

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('success_duration', 'depth_tolerance', 'lateral_tolerance',
                     'height_tolerance', 'angle_tolerance_degrees'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.angle_tolerance_degrees >= 90:
            raise ValueError('angle_tolerance_degrees must be less than 90')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('time_limit must be positive and finite, or None')
        if (isinstance(self.tactile_resolution_step, bool) or not isinstance(self.tactile_resolution_step, int)
                or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step):
            raise ValueError('tactile_resolution_step must be a positive divisor of 240')
        if not isinstance(self.randomize_objects, bool):
            raise ValueError('randomize_objects must be a boolean')
        if not isinstance(self.insertion_assist, bool):
            raise ValueError('insertion_assist must be a boolean')
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        paths = (self.usb_path, self.laptop_path, self.success_collider_path, *self.connector_collider_paths)
        if not self.connector_collider_paths or len(set(self.connector_collider_paths)) != len(self.connector_collider_paths):
            raise ValueError('Connector collider paths must be nonempty and unique')
        for path in paths:
            if not path.startswith('/') or path.endswith('/'):
                raise ValueError(f'Expected an absolute prim path: {path}')
        if any(not p.startswith(self.usb_path + '/') for p in self.connector_collider_paths):
            raise ValueError('Connector colliders must belong to the USB')
        if not self.success_collider_path.startswith(self.laptop_path + '/'):
            raise ValueError('Success collider must belong to the laptop')


@dataclass(frozen=True)
class GuideConfig:
    enabled: bool = True
    capture_depth: float = .0015
    release_depth: float = .001
    capture_width: float = .0006
    capture_height: float = .00035
    capture_angle: float = 8.
    ramp_seconds: float = .3
    settle_seconds: float = .05
    lock_position: float = .00004
    lock_angle: float = .3
    lock_speed: float = .005
    lock_angular_speed: float = .15
    linear_stiffness: float = 12000.
    linear_damping: float = 12.
    linear_force: float = 3.
    angular_stiffness: float = 2.
    angular_damping: float = .04
    angular_force: float = .08
    axial_damping: float = 8.
    axial_force: float = .25
    retention_stiffness: float = 6000.
    retention_force: float = 1.5
    retention_damping: float = 40.
    insertion_force: float = 10.
    insertion_stiffness: float = 80000.
    insertion_damping: float = 80.  # Keep 9.9 N stable with the USB's 64 position iterations.
    insertion_yield_travel: float = .0005
    seated_depth: float = .0109
    snap_distance: float = .0015
    snap_force: float = 1.
    snap_stiffness: float = 1500.
    snap_damping: float = 15.
    seated_force: float = 22.  # Solver margin above the required 20 N holding load.
    seated_stiffness: float = 80000.
    seated_damping: float = 40.
    unseat_travel: float = .00035


DATA_FIELDS = {
    'bottom_contact': task_field('bool'),
    'contact_duration': task_field(units='s'),
    'insertion_guide_state': task_field(shape=(6,)),
}

# Behavior parameters only; descriptions and sensor/export settings are informational.
REPLAY_DIFFERENCE_FIELDS = (
    'time_limit', 'success_duration', 'seated_hold_rule', 'insertion_tolerances', 'object_pose_paths', 'articulation_joint_names',
    'laptop_pose', 'insertion_assist.model', 'insertion_assist.enabled',
    'insertion_assist.capture_depth', 'insertion_assist.release_depth',
    'insertion_assist.capture_width', 'insertion_assist.capture_height',
    'insertion_assist.capture_angle', 'insertion_assist.ramp_seconds',
    'insertion_assist.settle_seconds', 'insertion_assist.lock_position', 'insertion_assist.lock_angle',
    'insertion_assist.lock_speed', 'insertion_assist.lock_angular_speed',
    'insertion_assist.linear_stiffness', 'insertion_assist.linear_damping',
    'insertion_assist.linear_force', 'insertion_assist.angular_stiffness',
    'insertion_assist.angular_damping', 'insertion_assist.angular_force',
    'insertion_assist.axial_damping', 'insertion_assist.axial_force',
    'insertion_assist.retention_stiffness', 'insertion_assist.retention_force',
    'insertion_assist.retention_damping',
    *(f'insertion_assist.{name}' for name in ('seated_depth', 'snap_distance', 'snap_force',
        'snap_stiffness', 'snap_damping', 'seated_force', 'seated_stiffness', 'seated_damping', 'unseat_travel',
        'insertion_force', 'insertion_stiffness', 'insertion_damping', 'insertion_yield_travel')),
    'replay_comparison_fields',
)

# Absolute tolerances for essential mechanism state; discrete states must match.
REPLAY_TOLERANCES = {
    'bottom_contact': 0.0,
    'contact_duration': 1e-6,
    'insertion_guide_state': (0.0, 1e-6, 1e-6, 1e-6, 0.0, 1e-6),
}
