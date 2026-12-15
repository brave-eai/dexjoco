"""Describe one collection episode without controlling its lifecycle or saving it."""
from dexjoco2.collection.config import CollectionConfig
from dexjoco2.collection.teleop_metadata import teleop_metadata
from dexjoco2.data.samples import dataset_metadata, tactile_metadata
from dexjoco2.sensors.sharpa_tactile import tactile_image_metadata
from dexjoco2.simulation.assets import scene_asset_metadata
from dexjoco2.simulation.state import simulation_configuration
from dexjoco2.tasks.protocol import EpisodeTask


def collection_metadata(task: EpisodeTask, session, cameras, config: CollectionConfig, *, ending, haptics_enabled):
    """Read configuration and initial observations; never mutate the provided sources."""
    defer_rgb = config.defer_rgb
    sensor = task.tactile
    metadata = dict(dataset_metadata(task, session), **cameras.metadata(), scene_file=str(session.runtime.scene_path),
                **scene_asset_metadata(task.task_name, session.runtime.scene_path),
                physics_hz=1 / session.runtime.world.get_physics_dt(), data_fps=config.data_fps,
                render_hz=1 / session.runtime.world.get_rendering_dt(), video_timebase='simulation',
                start_delay=config.start_delay, **ending.metadata(),
                rendering_mode=config.rendering_mode, save_depth=config.save_depth,
                rgb_capture='deferred_to_replay' if defer_rgb else 'online',
                debug_enabled=config.debug,
                simulation_configuration=simulation_configuration(session.runtime),
                teleop=teleop_metadata(),
                **tactile_metadata(sensor, haptics_enabled=haptics_enabled, haptic_address=config.haptic_address),
                tactile_preview=tactile_image_metadata() if sensor is not None else None)
    metadata['preparation'] = dict(clock='simulation', hand_transition_s=session.engage_duration,
        stable_s=session.preparation_stable_duration,
        hand_tolerance_rad=session.preparation_tolerance,
        settle_timeout_s=session.preparation_settle_timeout)
    metadata['teleop_input_filter'] = session.input_filter.metadata()
    metadata['operation_mode'] = 'single_right' if session.active_sides == ('right',) else 'bimanual'
    return metadata
