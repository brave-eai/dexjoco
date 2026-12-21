"""Replay actions with physics, or render recorded states without executing actions."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path

from dexjoco2.simulation.camera_config import REPLAY_RESOLUTIONS, ASPECT_RATIOS
from dexjoco2.paths import output_root


def configure_parser(parser):
    from dexjoco2.sensors.tactile_method import add_tactile_method_argument
    add_tactile_method_argument(parser)
    from dexjoco2.tasks import TASK_MAPPING
    parser.set_defaults(headless=True)
    parser.add_argument('--gui', dest='headless', action='store_false',
                        help='Show the simulation window; replay is headless by default.')
    parser.add_argument('--task', required=True, choices=tuple(TASK_MAPPING))
    parser.add_argument('--replay-mode', choices=('action', 'state'), default='action',
                        help='action: execute requests with physics and recompute tactile (default); '
                             'state: render recorded poses and copy recorded tactile, ignoring --tactile-method.')
    parser.add_argument('--tactile', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable/disable simulated tactile observations; default: match each source episode.')
    parser.add_argument('--input', type=Path,
                        help='Episode directory, episode.zarr, or directory of episodes. '
                             'Default: latest completed episode in outputs/<task>/demos.')
    parser.add_argument('--out-dir', type=Path, help='Default: outputs/<task>/replays.')
    parser.add_argument('--debug', action='store_true', help='Record per-frame diagnostics; state mode records frame indices and timing, without executed commands.')
    parser.add_argument('--renderer', choices=('rtx', 'pathtracing'), default='rtx',
                        help='RTX quality (default) for fast high-resolution export; pathtracing is the slower offline option.')
    parser.add_argument('--samples-per-pixel', type=int, default=128, help='Path-traced samples per stationary frame.')
    parser.add_argument('--render-updates', type=int, default=1,
                        help='Stationary renders per data frame (default: 1, minimum: 1). Zero-delay rendering aligns the first update; more updates can improve visual convergence.')
    parser.add_argument('--resolution', choices=REPLAY_RESOLUTIONS,
                        help='Output height; defaults to the selected camera configuration.')
    parser.add_argument('--aspect-ratio', choices=ASPECT_RATIOS,
                        help='Output aspect ratio; changes expand the field of view by default.')
    parser.add_argument('--camera-width', type=int, help='Custom width; requires --camera-height, without presets.')
    parser.add_argument('--camera-height', type=int, help='Custom height; requires --camera-width, without presets.')
    parser.add_argument('--crf', type=int, default=18, help='H.264 CRF (default: 18); lower means less compression, 0 is lossless.')
    parser.add_argument('--preset', choices=('veryfast', 'fast', 'medium', 'slow', 'slower'), default='veryfast')
    parser.add_argument('--save-depth', action='store_true', help='Save float32 metric camera depth in chunked Zarr arrays.')
    from dexjoco2.data.previews import add_preview_arguments
    add_preview_arguments(parser)
    parser.add_argument('--camera-config', choices=('recorded', 'current'), default='recorded',
                        help='One policy for all three cameras: complete recorded calibration (default), '
                             'or the current camera configuration for regenerating observations.')
    parser.add_argument('--camera-fit', choices=('crop', 'expand'), default='expand',
                        help='Aspect ratio changes: expand field of view (default) or center crop.')
    from dexjoco2.replay.randomization import add_randomization_arguments
    add_randomization_arguments(parser)


def main():
    from isaaclab.app import AppLauncher
    from dexjoco2.tasks import load_task, load_task_config
    from dexjoco2.data.episode_reader import episode_paths, latest_episode_path, ReplayEpisode
    from dexjoco2.replay.export import replay_episode, replay_tactile_enabled
    from dexjoco2.replay.cameras import camera_plan
    from dexjoco2.tasks.common.replay_geometry import decode_replay_geometry
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    configure_parser(parser)
    parser.set_defaults(enable_cameras=True, rendering_mode='quality')
    args = parser.parse_args()
    if (args.samples_per_pixel < 1 or not 0 <= args.crf <= 51
            or args.render_updates < 1):
        parser.error('Invalid rendering, encoding or extension parameters')
    if args.depth_preview and not args.save_depth:
        parser.error('--depth-preview requires --save-depth')
    args.out_dir = (args.out_dir or output_root() / args.task / 'replays').resolve()
    scene, environment = load_task(args.task)
    config = load_task_config(args.task)
    try:
        if args.input is None:
            args.input = latest_episode_path(output_root() / args.task / 'demos')
            print(f'REPLAY_INPUT latest={args.input.parent}', flush=True)
        paths = episode_paths(args.input)
        # Validate every episode before launching Kit; do not start a batch that
        # will fail halfway through due to a malformed input.
        for path in paths:
            episode = ReplayEpisode(path, args.task, task_fields=config.DATA_FIELDS,
                                    comparison_fields=tuple(config.REPLAY_TOLERANCES))
            decode_replay_geometry(environment, episode.metadata)
            replay_tactile_enabled(episode, requested=args.tactile, preview=args.tactile_preview)
            if args.replay_mode == 'state':
                from dexjoco2.replay.state import validate_state_playback
                validate_state_playback(episode, tactile=args.tactile)
            camera_plan(episode, args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    from dexjoco2.simulation.cameras import dataset_app_options
    if not args.headless:
        # AppLauncher otherwise lets HEADLESS=1 override an explicit --gui.
        os.environ['HEADLESS'] = '0'
    app = AppLauncher(dataset_app_options(args)).app
    results = []
    try:
        for index, path in enumerate(paths, 1):
            episode = ReplayEpisode(path, args.task, task_fields=config.DATA_FIELDS,
                                    comparison_fields=tuple(config.REPLAY_TOLERANCES))
            print(f'REPLAY_START {index}/{len(paths)} {path.parent.name} mode={args.replay_mode} control={episode.mode}', flush=True)
            results.append(replay_episode(app, scene, environment, episode, args))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        report = args.out_dir / f'replay_report_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
        report.write_text(json.dumps(results, indent=2) + '\n')
        print(f'REPLAY_COMPLETE saved={sum(r["saved"] for r in results)}/{len(results)} report={report}', flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
