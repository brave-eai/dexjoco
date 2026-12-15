"""Export recorded-state playback through the shared camera and episode writer."""
from contextlib import ExitStack
import copy
import json
import time

import numpy as np

from dexjoco2.data.episode_writer import EpisodeWriter
from dexjoco2.data.samples import freeze_sample, terminal_sample
from dexjoco2.replay.cameras import create_replay_camera_rig
from dexjoco2.replay.rendering import ReplayRendering
from dexjoco2.replay.state import StatePlayback, recorded_fields
from dexjoco2.tasks import load_task_config


def state_metadata(episode, args, *, tactile):
    """Retain source semantics, remove reports/diagnostics from earlier execution."""
    metadata = copy.deepcopy(episode.metadata)
    for key in list(metadata):
        if ((key.startswith(('replay_', 'source_', 'haptic_')) and key != 'replay_comparison_fields') or key in {
                'features', 'quality', 'image_shapes', 'depth', 'preview_videos', 'video_encoding',
                'writer_stage_seconds', 'initial_sim_state', 'prelude_joint_action', 'teleop',
                'state_playback', 'state_playback_validation', 'task_result'}):
            metadata.pop(key)
    metadata.update(replay=True, replay_mode='state', replay_control='none',
                    source_episode_path=str(episode.path.parent),
                    source_episode_id=episode.metadata['episode_id'],
                    root_episode_id=episode.metadata['root_episode_id'],
                    source_end_reason=episode.metadata['end_reason'],
                    source_scene_sha256=episode.metadata.get('scene_sha256'),
                    rgb_capture='state_replay', save_depth=args.save_depth,
                    rendering_mode='quality',
                    debug_enabled=args.debug, haptics_enabled=False,
                    initial_state_restore='recorded joints and object poses; prelude not executed',
                    state_playback=dict(
                        action='copied from source; not executed',
                        numerical_observations='copied from source',
                        task_outcome='copied from source; not re-evaluated',
                        tactile='copied from source' if tactile else 'omitted',
                        rgb_depth='rendered from recorded geometry',
                        physics_steps=0,
                        scope='geometry playback, not a resumable simulation checkpoint',
                        visual_limits='recorded per-frame appearance only; USB notification and mist release fade are not reconstructed'),
                    renderer=args.renderer,
                    samples_per_pixel=args.samples_per_pixel if args.renderer == 'pathtracing' else None,
                    video_timebase='simulation')
    if not tactile:
        metadata['tactile'] = None
    return metadata


def export_state_episode(app, runtime, task, episode, args, *, plan, assets,
                         asset_differences, randomization, differences, configuration):
    """Runtime/task are owned by the caller; close all resources created here."""
    started = time.monotonic()
    tactile = args.tactile if args.tactile is not None else 'tactile' in episode.data
    config = load_task_config(episode.metadata['task_name'])
    with ExitStack() as resources:
        playback = StatePlayback(runtime, task, episode)
        resources.callback(playback.close)
        playback.apply(0)
        cameras = create_replay_camera_rig(task, None, plan, args.save_depth, randomization=randomization)
        print('REPLAY_RANDOMIZATION ' + json.dumps(randomization.metadata), flush=True)
        resources.callback(cameras.close)
        cameras.set_enabled(True)
        rendering = ReplayRendering(args.renderer, args.samples_per_pixel, getattr(args, 'render_updates', None),
                                    getattr(args, 'headless', False))
        resources.callback(rendering.close)
        metadata = state_metadata(episode, args, tactile=tactile)
        metadata.update(cameras.metadata())
        metadata.update(assets, asset_differences=asset_differences,
                        replay_randomization=randomization.metadata, replay_differences=differences,
                        simulation_configuration=configuration,
                        configuration_differences=episode.configuration_differences,
                        source_diagnostic_warnings=episode.diagnostic_warnings,
                        cameras_restored=plan.source == 'recorded' and not randomization.camera_randomized,
                        stationary_render_updates=rendering.updates)
        metadata['scene_matches_source'] = metadata['scene_sha256'] == metadata['source_scene_sha256']
        if args.debug:
            metadata['replay_timing_fields'] = ['state_restore', 'observation', 'sync', 'render', 'readback']
        writer = EpisodeWriter(args.out_dir, metadata, episode.fps, crf=args.crf, preset=args.preset,
                               blocking=True, task_fields=config.DATA_FIELDS,
                               comparison_fields=tuple(config.REPLAY_TOLERANCES),
                               tactile_preview=args.tactile_preview, depth_preview=args.depth_preview)
        resources.callback(writer.close)
        writer.set_initialization(episode.initialization)
        before = (runtime.world.current_time, runtime.world.current_time_step_index)
        next_progress = 0.
        for row in range(episode.frames + 1):
            if not app.is_running():
                raise RuntimeError('State playback interrupted before export completed')
            phase = time.perf_counter()
            if row:
                playback.apply(row)
            restore_seconds = time.perf_counter() - phase
            phase = time.perf_counter()
            fields = recorded_fields(episode, row, writer.schema)
            observation_seconds = time.perf_counter() - phase
            if args.debug:
                fields['source_frame_index'] = np.int64(row)
            if row == episode.frames:
                final_observation = terminal_sample(fields, writer.schema)
                break
            images, depths = rendering.capture(runtime, cameras)
            if args.debug:
                fields['replay_timing_seconds'] = np.array([restore_seconds, observation_seconds, *rendering.timings.values()])
                fields['replay_render_update_seconds'] = np.asarray(rendering.update_seconds)
                fields['replay_capture_retry_renders'] = np.int64(cameras.capture_render_count)
            if not writer.submit(*freeze_sample(fields, images, depths)):
                raise RuntimeError(writer.error or 'State playback writer stopped')
            now = time.monotonic()
            if now >= next_progress or row == episode.frames - 1:
                print(f'STATE_REPLAY_PROGRESS {row + 1}/{episode.frames} '
                      f'timestamp={float(fields["timestamp"]):.3f}s elapsed={now - started:.1f}s', flush=True)
                next_progress = now + 15
        if before != (runtime.world.current_time, runtime.world.current_time_step_index):
            raise RuntimeError('State playback unexpectedly advanced physics')
        summary = playback.summary()
        writer.metadata.update(state_playback_validation=summary,
                               replay_wall_seconds=time.monotonic() - started)
        writer.finish(episode.success, end_reason=episode.metadata['end_reason'], keep_failed=True,
                      final_observation=final_observation)
        writer.close()
        if writer.error:
            raise RuntimeError(writer.error)
        result = dict(source=str(episode.path.parent), path=str(writer.path), saved=writer.saved,
                      episode_id=writer.metadata['episode_id'], source_episode_id=episode.metadata['episode_id'],
                      root_episode_id=episode.metadata['root_episode_id'], frames=writer.frames,
                      success=episode.success, end_reason=episode.metadata['end_reason'],
                      outcome_origin='source', replay_mode='state', replay_control='none',
                      replay_randomization=randomization.metadata,
                      state_playback_validation=summary, quality=writer.metadata['quality'],
                      asset_differences=asset_differences, replay_differences=differences,
                      configuration_differences=episode.configuration_differences)
        print('REPLAY_RESULT ' + json.dumps(result), flush=True)
        return result
