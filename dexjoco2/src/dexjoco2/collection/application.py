"""Assemble collection resources; the workflow owns episode decisions and writers."""
import argparse
import secrets
from contextlib import ExitStack, contextmanager
from collections.abc import Iterator
from functools import partial
from pathlib import Path

from dexjoco2.collection.ui import CollectionKeyboard, CollectionPanel
from dexjoco2.collection.workflow import CollectionWorkflow
from dexjoco2.collection.config import CollectionConfig
from dexjoco2.control.actions import step_ratio
from dexjoco2.control.executor import ActionExecutor
from dexjoco2.control.protocol import Workflow
from dexjoco2.data.episode_writer import EpisodeWriter
from dexjoco2.data.previews import add_preview_arguments
from dexjoco2.randomization.recipes import configure_scene_randomization
from dexjoco2.simulation.camera_config import DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT
from dexjoco2.simulation.cameras import CameraRig
from dexjoco2.tasks import load_task_config
from dexjoco2.teleop.haptic import HapticFeedback, HapticPublisher, add_haptic_arguments


def add_collection_arguments(parser):
    add_haptic_arguments(parser)
    parser.add_argument('--out-dir', type=Path, help='Output directory; default: outputs/<task>/demos.')
    parser.add_argument('--successes-needed', type=int, default=0, help='0 collects until exit; otherwise exit after N saved successes.')
    parser.add_argument('--data-fps', type=float, default=30,
                        help='Target, IK, observation and video rate in simulation time; one IK solve per action.')
    parser.add_argument('--camera-width', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--camera-height', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--save-depth', action='store_true', help='Save float32 metric camera depth in chunked Zarr arrays.')
    add_preview_arguments(parser)
    capture = parser.add_mutually_exclusive_group()
    capture.add_argument('--record-rgb', dest='defer_rgb', action='store_false',
                         help='Record ego and both wrists online at 960x720 by default.')
    capture.add_argument('--defer-rgb', dest='defer_rgb', action='store_true',
                         help='Defer RGB to replay (the default); keep physics, tactile data and camera calibration.')
    parser.add_argument('--post-success-seconds', type=float, default=CollectionConfig.post_success_seconds,
                        help='Continue recording for at least this many simulation seconds after success, '
                             'then finish at an action boundary (default: 1).')
    parser.add_argument('--start-delay', type=float, default=2., help='Preparation time in wall-clock seconds before Vive calibration and following; 0 starts immediately.')
    parser.add_argument('--randomize-objects', action=argparse.BooleanOptionalAction, default=True,
                        help='Randomize task-defined object groups on Reset (default: enabled).')
    parser.add_argument('--randomize-relative-layout', action=argparse.BooleanOptionalAction, default=True,
                        help='Permute core object groups on Reset for tasks declaring relative layouts (default: enabled).')
    parser.add_argument('--layout-id', type=int,
                        help='Use this slot arrangement for every reset (0: authored). Other randomization still applies.')
    parser.add_argument('--randomize-workspace-height', action=argparse.BooleanOptionalAction, default=True,
                        help='Continuously randomize the complete work area height within +/-5 cm on Reset (default: enabled).')
    parser.add_argument('--randomize-physics', action=argparse.BooleanOptionalAction, default=True,
                        help='Randomize task-specific masses, friction and mechanisms on Reset (default: enabled).')
    parser.add_argument('--seed', type=int, help='Fix the scene randomization seed. By default each collection session draws a fresh seed.')
    parser.set_defaults(defer_rgb=True, enable_cameras=True, auto_enable=False, render_hz=30)


def collection_camera_resolution(args):
    """Use 720p for online RGB and the calibrated size for unspecified custom dimensions."""
    if not args.defer_rgb and not hasattr(args, 'camera_width') and not hasattr(args, 'camera_height'):
        return (960, 720)
    size = (getattr(args, 'camera_width', DEFAULT_CAMERA_WIDTH),
            getattr(args, 'camera_height', DEFAULT_CAMERA_HEIGHT))
    if any(v < 16 or v % 2 for v in size):
        raise ValueError('Camera dimensions must be even and at least 16')
    return size


def collection_config(session, task, args) -> CollectionConfig:
    """Snapshot CLI settings and validate them against the selected task/runtime."""
    if args.tactile_preview and task.tactile is None:
        raise ValueError('Tactile preview requires a tactile sensor; enable --tactile or omit --tactile-preview')
    config = CollectionConfig(out_dir=Path(args.out_dir), rendering_mode=args.rendering_mode,
                              haptic_address=args.haptic_address, data_fps=args.data_fps,
                              start_delay=args.start_delay, successes_needed=args.successes_needed,
                              post_success_seconds=args.post_success_seconds, defer_rgb=args.defer_rgb,
                              debug=args.debug, headless=args.headless, save_depth=args.save_depth)
    step_ratio(1 / session.runtime.world.get_physics_dt(), config.data_fps)
    if config.data_fps > 1 / session.runtime.world.get_physics_dt():
        raise ValueError('data-fps must not exceed physics frequency')
    if args.no_mocap_check:
        raise ValueError('Collection requires raw mocap checks')
    if args.auto_enable:
        raise ValueError('Collection requires a manual start (; / Start); --auto-enable is only for --no-record')
    if args.depth_preview and not args.save_depth:
        raise ValueError('--depth-preview requires --save-depth')
    return config


@contextmanager
def create_workflow(session, task, args) -> Iterator[Workflow]:
    """Keep session resources alive until recording and pending saves have closed."""
    if not args.no_record:
        config = collection_config(session, task, args)
        width, height = collection_camera_resolution(args)
        task_config = load_task_config(args.task)
        session.require_provenance = True
    seed = secrets.randbits(53) if args.seed is None else args.seed
    if seed < 0:
        raise ValueError('seed must be nonnegative')
    configure_scene_randomization(task, objects=args.randomize_objects,
                                  relative_layout=args.randomize_relative_layout, layout_id=args.layout_id,
                                  workspace_height=args.randomize_workspace_height, physics=args.randomize_physics, seed=seed)
    with ExitStack() as resources:
        publisher = None
        if not args.no_haptics and task.tactile is not None:
            publisher = HapticPublisher(args.haptic_address)
            resources.callback(publisher.close)
            print(f'HAPTIC_READY direct_sdk={args.haptic_address} hz=50 watchdog=0.08s', flush=True)
        feedback = HapticFeedback(session, task, publisher)
        if args.no_record:
            resources.enter_context(session.runtime.defer_usd_updates())
            print('TELEOP_READY no recording; Enable/Hold; task completion pauses; Scene and view Reset to restart', flush=True)
            yield feedback
            return
        session.sync()
        # Task-owned guides belong to the collection session, including its
        # ready/reset preview, not to standalone teleop or replay rendering.
        visibility = getattr(task, 'set_collection_visibility', None)
        if visibility is not None:
            resources.callback(visibility, False)
            visibility(True)
        cameras = CameraRig(task, session, width, height, config.save_depth,
                            render_products=not config.defer_rgb)
        resources.callback(cameras.close)
        # Numeric-only recording can absorb a bounded one-second startup backlog.
        writer_factory = partial(EpisodeWriter, config.out_dir, fps=config.data_fps,
                                 task_fields=dict(task_config.DATA_FIELDS),
                                 comparison_fields=tuple(task_config.REPLAY_TOLERANCES),
                                 tactile_preview=args.tactile_preview, depth_preview=args.depth_preview,
                                 queue_size=32 if config.defer_rgb else 8)
        def executor_factory():
            # Reset replaces the session's controller maps before every episode.
            return ActionExecutor(session.runtime, config.data_fps,
                                  controllers=session.controllers, arms=session.arms,
                                  active_sides=session.active_sides, debug=config.debug)
        workflow = CollectionWorkflow(session, task, config, cameras=cameras, feedback=feedback,
                                      writer_factory=writer_factory, executor_factory=executor_factory)
        resources.callback(workflow.close)
        if not config.headless:
            keyboard = CollectionKeyboard(workflow.request)
            resources.callback(keyboard.close)
        # Initialization and camera warm-up keep native settings. Runtime owns
        # temporary restoration around every reset; ExitStack also restores on
        # body/cleanup failures, before task/runtime teardown.
        resources.enter_context(session.runtime.defer_usd_updates())
        print('COLLECTION_READY ;=start R=discard/reset success=save/reset '
              f'fps={config.data_fps:g} out={config.out_dir.resolve()}', flush=True)
        yield workflow


def create_panel(workflow, args, *, viewer=None):
    """Return the collection UI; no-record mode uses the application's teleop panel."""
    return None if args.no_record else CollectionPanel(workflow, viewer=viewer)
