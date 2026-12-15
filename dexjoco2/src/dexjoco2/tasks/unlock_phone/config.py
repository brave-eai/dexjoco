"""Task parameters, scene paths and recorded field contracts."""
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
import math
from dexjoco2.paths import task_scene, resource_root
from dexjoco2.tasks import TASK_TIME_LIMIT_S
from dexjoco2.data.schema import task_field
ROOT = resource_root()
SCENE_PATH = task_scene('unlock_phone')
ASSETS = ROOT / 'assets/tasks/unlock_phone'
IPAD = '/World/Objects/iPad'
STAND = '/World/Objects/iPadStand'
MECHANISM = 'lift_contact123_highlight_fade_desktop'
PASSCODE = '123'
# Covers six 30 fps frames at 120 Hz and three at 240 Hz.
KEY_HIGHLIGHT_STEPS = 24

@dataclass(frozen=True)
class UnlockPhoneConfig:
    lift_height_m: float = 0.025
    release_seconds: float = 0.025
    success_delay_seconds: float = 1.0
    highlight_duration_steps: int = KEY_HIGHLIGHT_STEPS
    wake_transition_seconds: float = 0.2
    transition_seconds: float = 0.2
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        if self.lift_height_m != 0.025 or self.success_delay_seconds != 1.0:
            raise ValueError('Requires 25 mm lift and one-second desktop delay')
        if type(self.highlight_duration_steps) is not int or self.highlight_duration_steps != KEY_HIGHLIGHT_STEPS:
            raise ValueError(f'Requires {KEY_HIGHLIGHT_STEPS} physical steps of key highlighting')
        if self.transition_seconds != 0.2:
            raise ValueError('Requires a 0.2-second display transition')
        for name in ('release_seconds', 'wake_transition_seconds'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('Invalid time limit')
        if not isinstance(self.enable_tactile, bool):
            raise ValueError('Invalid tactile flag')
        if type(self.tactile_resolution_step) is not int or self.tactile_resolution_step <= 0 or 240 % self.tactile_resolution_step:
            raise ValueError('Invalid tactile resolution')

DATA_FIELDS = {
    'screen_on': task_field('bool'),
    'wake_elapsed': task_field(),
    'key_contacts': task_field('bool', (10,)),
    'code_length': task_field('int64'),
    'failed': task_field('bool'),
    'release_elapsed': task_field(),
    'input_armed': task_field('bool'),
    'unlocked': task_field('bool'),
    'unlock_elapsed': task_field(),
    'highlight_steps': task_field('int64', (10,)),
    'screen_brightness': task_field(),
    'desktop_visible': task_field('bool'),
}
REPLAY_FIELDS = tuple(DATA_FIELDS)
REPLAY_TOLERANCES = {name: 1e-6 if field.dtype == 'float64' else 0.0
                     for name, field in DATA_FIELDS.items()}
REPLAY_DIFFERENCE_FIELDS = ('task_name', 'mechanism', 'replay_comparison_fields', 'object_pose_paths', 'articulation_joint_names', 'contact_paths', 'password', 'lift_height_m', 'release_seconds', 'highlight_duration_steps', 'transition_seconds', 'wake_transition_seconds', 'success_delay_seconds', 'screen_up_axis', 'time_limit')
