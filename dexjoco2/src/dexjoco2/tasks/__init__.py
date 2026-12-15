"""Task packages, each with its own USD scene and optional task behavior."""
from importlib import import_module
from pathlib import Path
from dexjoco2.paths import task_scene
from dexjoco2.control import actions
from dexjoco2.simulation.camera_config import TASK_CAMERAS
from dataclasses import dataclass
from typing import Literal
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method


# Physics time since task reset, including the engagement prelude.
TASK_TIME_LIMIT_S = 60.0


@dataclass(frozen=True)
class TaskSpec:
    name: str
    env_class: str
    mode: Literal['single_right', 'bimanual']
    posture: Literal['standing', 'seated']
    # In-scene displays need Replicator at startup even without recording.
    has_camera_display: bool = False

    def __post_init__(self):
        actions.active_sides_for_mode(self.mode)
        if self.posture not in ('seated', 'standing'):
            raise ValueError(f'Unknown posture: {self.posture!r}')

    @property
    def active_sides(self):
        return actions.active_sides_for_mode(self.mode)


# Lazy imports keep task selection and --help independent of the Isaac app.
TASK_MAPPING = {spec.name: spec for spec in (
    TaskSpec('childproof_bottle', 'ChildproofBottleEnv', 'bimanual', 'seated'),
    TaskSpec('insert_usb', 'InsertUSBEnv', 'single_right', 'seated'),
    TaskSpec('safe_unlocking', 'SafeUnlockingEnv', 'single_right', 'standing'),
    TaskSpec('cabinet_retrieval', 'CabinetRetrievalEnv', 'bimanual', 'standing'),
    TaskSpec('card_swiping', 'CardSwipingEnv', 'single_right', 'seated'),
    TaskSpec('pipette_transfer', 'PipetteTransferEnv', 'single_right', 'seated'),
    TaskSpec('power_screwdriving', 'PowerScrewdrivingEnv', 'single_right', 'standing'),
    TaskSpec('assembly', 'AssemblyEnv', 'bimanual', 'seated'),
    TaskSpec('click_mouse', 'ClickMouseEnv', 'single_right', 'seated'),
    TaskSpec('fold_glasses', 'FoldGlassesEnv', 'single_right', 'seated'),
    TaskSpec('hammer_nail', 'HammerNailEnv', 'single_right', 'seated'),
    TaskSpec('hanoi', 'HanoiEnv', 'bimanual', 'seated'),
    TaskSpec('microwave_cook', 'MicrowaveCookEnv', 'bimanual', 'seated'),
    TaskSpec('photograph', 'PhotographEnv', 'bimanual', 'seated', has_camera_display=True),
    TaskSpec('pick_bucket', 'PickBucketEnv', 'single_right', 'seated'),
    TaskSpec('weigh_boxes', 'WeighBoxesEnv', 'single_right', 'seated'),
    TaskSpec('unlock_phone', 'UnlockPhoneEnv', 'bimanual', 'seated'),
    TaskSpec('water_plant', 'WaterPlantEnv', 'single_right', 'seated'),
)}
if TASK_MAPPING.keys() != TASK_CAMERAS.keys():
    raise ValueError(f'Task registry and cameras.toml differ: {sorted(TASK_MAPPING.keys() ^ TASK_CAMERAS.keys())}')


def load_task_config(name):
    """Resolve task declarations at application boundaries without loading its environment."""
    if name not in TASK_MAPPING:
        raise ValueError(f'Unknown task {name!r}; available: {", ".join(TASK_MAPPING)}')
    return import_module(f'{__name__}.{name}.config')


def create_task_config(name, *, enable_tactile, tactile_method=DEFAULT_TACTILE_METHOD):
    """Build task parameters with an explicit sensor choice for collection or policies."""
    if type(enable_tactile) is not bool:
        raise ValueError('enable_tactile must be a boolean')
    module = load_task_config(name)
    config_class = getattr(module, TASK_MAPPING[name].env_class.removesuffix('Env') + 'Config')
    return config_class(enable_tactile=enable_tactile, tactile_method=validate_tactile_method(tactile_method))


def load_task(name):
    """Return the registered task scene and environment class."""
    if name not in TASK_MAPPING:
        raise ValueError(f'Unknown task {name!r}; available: {", ".join(TASK_MAPPING)}')
    module = import_module(f'{__name__}.{name}.env')
    return task_scene(name), getattr(module, TASK_MAPPING[name].env_class)


def task_spec_for_scene(scene):
    """Resolve a conventional task scene at the application boundary."""
    path = Path(scene)
    return TASK_MAPPING.get(path.parent.name) if path.name == 'scene.usda' else None


def scene_layout_factory(scene):
    """Bind task-owned layout configuration before constructing a generic runtime."""
    if task_spec_for_scene(scene) is None:
        return None
    from functools import partial
    from dexjoco2.randomization.layout import SceneLayout
    task = Path(scene).parent.name
    configuration = import_module(f'{__name__}.{task}.randomization')
    layout_class = getattr(configuration, 'LAYOUT_CLASS', SceneLayout)
    return partial(layout_class, task=task, policy=configuration.POLICY,
                   work_surface=configuration.WORK_SURFACE, physics_policy=configuration.PHYSICS)
