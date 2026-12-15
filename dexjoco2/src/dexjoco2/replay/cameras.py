"""One camera policy for every replay view; export cameras never replace task sensors."""
from dataclasses import dataclass

from dexjoco2.simulation.camera_calibration import (
    CAMERA_NAMES, capture_configuration, resize_configuration, validate_configuration,
)
from dexjoco2.simulation import camera_config


@dataclass(frozen=True)
class ReplayCameraPlan:
    source: str
    source_resolution: tuple[int, int]
    resolution: tuple[int, int]
    fit: str
    recorded: dict | None


def camera_plan(episode, args):
    """Validate calibration and output geometry before launching Isaac."""
    source = getattr(args, 'camera_config', 'recorded')
    recorded = None
    if source == 'recorded':
        recorded = validate_configuration(episode.metadata.get('camera_configuration'))
        native = tuple(recorded['resolution'])
    elif source == 'current':
        native = (camera_config.DEFAULT_CAMERA_WIDTH, camera_config.DEFAULT_CAMERA_HEIGHT)
    else:
        raise ValueError(f'Unknown camera configuration source: {source}')
    resolution = camera_config.replay_dimensions(args, native)
    fit = getattr(args, 'camera_fit', None)
    if fit is None:
        fit = 'expand'
    if fit not in ('crop', 'expand'):
        raise ValueError(f'Unknown camera fit policy: {fit}')
    return ReplayCameraPlan(source, native, resolution, fit, recorded)


def export_camera_configuration(runtime, plan):
    """Resolve the current configuration or recorded snapshot and resize all views together."""
    configuration = plan.recorded
    if configuration is None:
        configuration = capture_configuration(runtime.stage, runtime.camera_paths, plan.source_resolution)
    return resize_configuration(configuration, plan.resolution, plan.fit)


def export_camera_paths(runtime):
    # Ego is world-fixed; wrist exports use the same link parents as task cameras.
    # Separate prims keep output optics and mounts out of task visibility rules.
    return {name: (runtime.camera_paths[name].rsplit('/', 1)[0] + '/Replay_' + name)
            for name in CAMERA_NAMES}


def create_replay_camera_rig(task, session, plan, save_depth=False, *, randomization):
    from dexjoco2.simulation.cameras import CameraRig
    configuration = export_camera_configuration(task.runtime, plan)
    configuration = randomization.camera_configuration(task.runtime.stage, configuration, plan.source)
    rig = CameraRig(task, session, *plan.resolution, save_depth,
                    paths=export_camera_paths(task.runtime), camera_configuration=configuration,
                    camera_config_source=plan.source)
    rig.resize_metadata = dict(source_resolution=list(plan.source_resolution),
                               output_resolution=list(plan.resolution), fit=plan.fit)
    return rig
