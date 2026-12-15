"""Orchestrate physical replay, rendered export and reports."""
from contextlib import ExitStack
import json
import sys
import time
import numpy as np

from dexjoco2.simulation.state import simulation_checkpoint
from dexjoco2.simulation.assets import scene_asset_metadata, asset_difference_report
from dexjoco2.tasks import TASK_MAPPING, scene_layout_factory, load_task_config, create_task_config
from dexjoco2.data.episode_writer import EpisodeWriter
from dexjoco2.replay.runner import ReplaySession, ReplayRunner
from dexjoco2.replay.rendering import ReplayRendering
from dexjoco2.replay.randomization import ReplayRandomization
from dexjoco2.replay.cameras import camera_plan, create_replay_camera_rig
from dexjoco2.data.samples import freeze_sample, transition, pack_observation, dataset_metadata, terminal_sample, tactile_metadata
from dexjoco2.data.differences import collect_replay_differences, report_difference, report_robot_frame_differences
from dexjoco2.robots.panda_sharpa import robot_frame_metadata
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD


def replay_tactile_enabled(episode, *, requested, preview=False):
    """Default to the source modality; explicit overrides generate or omit tactile data."""
    enabled = requested if requested is not None else 'tactile' in episode.data
    if preview and not enabled:
        raise ValueError('--tactile-preview requires --tactile or source tactile observations')
    return enabled


def replay_episode(app, scene, environment, episode, args):
    with collect_replay_differences() as replay_differences:
        return _replay_episode(app, scene, environment, episode, args, replay_differences)


def _replay_episode(app, scene, environment, episode, args, replay_differences):
    from dexjoco2.simulation.runtime import SceneRuntime
    config = load_task_config(episode.metadata['task_name'])
    tactile = replay_tactile_enabled(episode, requested=args.tactile, preview=args.tactile_preview)
    state_mode = getattr(args, 'replay_mode', 'action') == 'state'
    if state_mode:
        from dexjoco2.replay.state import validate_state_playback
        validate_state_playback(episode, tactile=args.tactile)
    source_tactile = 'tactile' in episode.data
    if tactile != source_tactile:
        report_difference('tactile.enabled', source_tactile, tactile)
    plan = camera_plan(episode, args)
    started = time.monotonic()
    assets = scene_asset_metadata(episode.metadata['task_name'], scene)
    asset_differences = asset_difference_report(episode.metadata['task_name'], episode.metadata, assets)
    print('REPLAY_ASSET_DIFFERENCES ' + json.dumps(asset_differences), flush=True)
    randomization = ReplayRandomization(args, episode.metadata['task_name'], episode.metadata['episode_id'])
    runtime = SceneRuntime(app, scene, physics_hz=episode.physics_hz, render_hz=episode.fps,
                           layout_factory=scene_layout_factory(scene),
                           stage_setup=randomization.apply,
                           task_spec=TASK_MAPPING[episode.metadata['task_name']],
                           camera_resolution=plan.source_resolution,
                           layout_recipe=(episode.reset_recipe['layout']
                               if episode.reset_recipe.get('type') == 'scene_layout' else None))
    task, cameras, rendering, writer = None, None, None, None
    stages = dict(scene_init=time.monotonic() - started)
    try:
        phase = time.monotonic()
        task = environment(runtime, config=create_task_config(episode.metadata['task_name'],
                            enable_tactile=tactile and not state_mode,
                            tactile_method=getattr(args, 'tactile_method', DEFAULT_TACTILE_METHOD)))
        if hasattr(task, 'restore_replay_camera'):
            task.restore_replay_camera(episode.metadata)
        from dexjoco2.tasks.common.replay_geometry import restore_replay_geometry
        restore_replay_geometry(task, episode.metadata)
        configuration = episode.check_configuration(runtime, task)
        print('REPLAY_CONFIGURATION_DIFFERENCES ' + json.dumps(episode.configuration_differences), flush=True)
        for warning in episode.diagnostic_warnings:
            print('REPLAY_WARNING ' + warning, flush=True)
        source_physics = episode.metadata.get('simulation_configuration', {}).get('settings_sha256')
        asset_differences['physics_settings'] = dict(
            source_sha256=source_physics, replay_sha256=configuration.get('settings_sha256'),
            changed=source_physics != configuration.get('settings_sha256'))
        if state_mode:
            from dexjoco2.replay.state_export import export_state_episode
            return export_state_episode(app, runtime, task, episode, args, plan=plan,
                                        assets=assets, asset_differences=asset_differences,
                                        randomization=randomization,
                                        differences=replay_differences, configuration=configuration)
        session = ReplaySession(runtime, episode.fps, debug=args.debug)
        report_robot_frame_differences(episode.metadata['robot_frames'], robot_frame_metadata(session))
        session.restore_start(episode, task)
        runner = ReplayRunner(episode, session, task, task_tolerances=config.REPLAY_TOLERANCES)
        # Record initial drift; numerical mismatches do not stop export.
        runner.observe()
        stages['state_restore'] = time.monotonic() - phase
        phase = time.monotonic()
        # Build/prime annotators with the launcher's RTX quality renderer.
        # Eight full path-traced warmups add no samples to exported frames.
        cameras = create_replay_camera_rig(task, session, plan, args.save_depth, randomization=randomization)
        print('REPLAY_RANDOMIZATION ' + json.dumps(randomization.metadata), flush=True)
        cameras.set_enabled(True)
        stages['camera_init'] = time.monotonic() - phase
        rendering = ReplayRendering(args.renderer, args.samples_per_pixel, getattr(args, 'render_updates', None),
                                    getattr(args, 'headless', False))
        metadata = dict(dataset_metadata(task, session), **cameras.metadata(), scene_file=str(scene),
                        **assets, asset_differences=asset_differences,
                        source_episode_path=str(episode.path.parent),
                        source_episode_id=episode.metadata['episode_id'],
                        root_episode_id=episode.metadata['root_episode_id'], source_end_reason=episode.metadata['end_reason'],
                        source_scene_sha256=episode.metadata.get('scene_sha256'), replay=True, replay_control=episode.mode,
                        replay_mode='action',
                        replay_randomization=randomization.metadata,
                        initial_state_restore='reset + requested-target prelude',
                        cameras_restored=plan.source == 'recorded' and not randomization.camera_randomized,
                        task_camera_resolution=episode.metadata.get('task_camera_resolution',
                            episode.metadata.get('camera_configuration', {}).get('resolution', list(plan.source_resolution))),
                        physics_hz=episode.physics_hz, data_fps=episode.fps, debug_enabled=args.debug,
                        render_hz=episode.fps, video_timebase='simulation', save_depth=args.save_depth,
                        renderer=args.renderer, samples_per_pixel=args.samples_per_pixel if args.renderer == 'pathtracing' else None,
                        stationary_render_updates=rendering.updates, rendering_mode='quality',
                        headless_viewport_disabled=rendering.viewport_updates is not None,
                        **tactile_metadata(task.tactile),
                        simulation_configuration=configuration,
                        configuration_differences=episode.configuration_differences,
                        source_diagnostic_warnings=episode.diagnostic_warnings,
                        replay_differences=replay_differences)
        timing_fields = ['physics', 'observation', 'sync', 'render', 'readback']
        if args.debug:
            metadata['replay_timing_fields'] = timing_fields
        metadata['scene_matches_source'] = metadata['scene_sha256'] == metadata['source_scene_sha256']
        metadata['operation_mode'] = episode.metadata.get('operation_mode', 'bimanual')
        if 'teleop_input_filter' in episode.metadata:
            metadata['teleop_input_filter'] = episode.metadata['teleop_input_filter']
        metadata['reset_recipe'] = episode.reset_recipe
        if 'preparation' in episode.metadata:
            metadata['preparation'] = episode.metadata['preparation']
        if args.debug:
            metadata['prelude_joint_action'] = session.prelude_joint_action
            metadata['initial_sim_state'] = simulation_checkpoint(runtime, task)
        writer = EpisodeWriter(args.out_dir, metadata, episode.fps, crf=args.crf, preset=args.preset, blocking=True,
                               task_fields=config.DATA_FIELDS, comparison_fields=tuple(config.REPLAY_TOLERANCES),
                               tactile_preview=args.tactile_preview, depth_preview=args.depth_preview)
        writer.set_initialization(session.initialization)
        runtime.world.play()
        timing_totals = np.zeros(6)
        next_progress = 0.
        while True:
            if not app.is_running():
                raise RuntimeError('Replay interrupted before export completed')
            phase = time.perf_counter()
            frame = runner.observe()
            row, obs, comparison = frame.index, frame.observation, frame.errors
            fields = pack_observation(task, session, timestamp=session.tick / session.physics_hz,
                                      observation=obs, debug=args.debug and not frame.final)
            if args.debug:
                fields['source_frame_index'] = np.int64(row)
                for name, difference in comparison.items():
                    fields[name + '_source_error'] = difference
            observation_seconds = time.perf_counter() - phase
            if frame.final:
                final_observation = terminal_sample(fields, writer.schema)
                break
            images, depths = rendering.capture(runtime, cameras)
            sample = freeze_sample(fields, images, depths)
            phase = time.perf_counter()
            runner.advance()
            physics_seconds = time.perf_counter() - phase
            result = transition(sample, session)
            timing = np.array([physics_seconds, observation_seconds, *rendering.timings.values(), 0.])
            if args.debug:
                result[0]['replay_timing_seconds'] = timing[:-1].copy()
                result[0]['replay_render_update_seconds'] = np.asarray(rendering.update_seconds)
                result[0]['replay_capture_retry_renders'] = np.int64(cameras.capture_render_count)
            phase = time.perf_counter()
            if not writer.submit(*result):
                raise RuntimeError(writer.error or 'Replay writer stopped')
            timing[-1] = time.perf_counter() - phase
            timing_totals += timing
            now = time.monotonic()
            if now >= next_progress or row == episode.frames - 1:
                print(f'REPLAY_PROGRESS {row + 1}/{episode.frames} sim={session.tick / episode.physics_hz:.3f}s '
                      f'elapsed={now - started:.1f}s success={task.state.succeed}', flush=True)
                next_progress = now + 15
        stages.update({name: float(total) for name, total in zip(timing_fields, timing_totals)})
        stages['submit'] = float(timing_totals[-1])
        completion = runner.completion()
        for warning in completion['replay_validation']['warnings']:
            print('REPLAY_WARNING ' + json.dumps(warning), flush=True)
        writer.metadata.update(replay_stage_seconds=stages.copy(),
                               replay_wall_seconds=time.monotonic() - started, task_result=task.info(),
                               **completion)
        phase = time.monotonic()
        writer.finish(task.state.succeed, end_reason=completion['end_reason'],
                      keep_failed=True, final_observation=final_observation,
                      source_errors=runner.validation.statistics.summary())
        writer.close()
        if writer.error:
            raise RuntimeError(writer.error)
        stages['writer_finalize'] = time.monotonic() - phase
        stages['total'] = time.monotonic() - started
        diagnostics = writer.metadata['quality']['source_errors']
        result = dict(source=str(episode.path.parent), saved=writer.saved,
                      episode_id=writer.metadata['episode_id'],
                      source_episode_id=writer.metadata['source_episode_id'],
                      root_episode_id=writer.metadata['root_episode_id'], quality=writer.metadata['quality'],
                      **completion,
                      asset_differences=asset_differences,
                      replay_randomization=randomization.metadata,
                      configuration_differences=episode.configuration_differences,
                      tactile=writer.metadata['tactile'], source_tactile=episode.metadata.get('tactile'),
                      source_diagnostic_warnings=episode.diagnostic_warnings,
                      replay_differences=replay_differences,
                      path=str(writer.path) if writer.saved else None, success=task.state.succeed,
                      frames=writer.frames, replay_control=episode.mode, replay_mode='action',
                      source_errors=diagnostics, replay_stage_seconds=stages,
                      writer_stage_seconds=writer.timings.copy(),
                      wrist_source_position_error_mean_m=diagnostics['wrist_position']['mean'],
                      wrist_source_position_error_max_m=diagnostics['wrist_position']['max'])
        print('REPLAY_RESULT ' + json.dumps(result), flush=True)
        return result
    except BaseException:
        # Kit shutdown can mask exceptions in callers; report before cleanup.
        import traceback
        traceback.print_exc()
        raise
    finally:
        # Register in reverse teardown order. Every callback runs even if an
        # earlier close fails. Pass the active exception explicitly so cleanup
        # failures retain the original replay error in their exception chain.
        resources = ExitStack()
        resources.callback(runtime.world.clear_instance)
        resources.callback(runtime.world.stop)
        resources.callback(runtime.close)
        for resource in (task, rendering, cameras, writer):
            if resource is not None:
                resources.callback(resource.close)
        resources.__exit__(*sys.exc_info())
