"""Parse and validate teleoperation options, then launch the application."""
import argparse
from pathlib import Path
from dexjoco2.teleop.input_filter import add_input_filter_arguments, config_from_args
from dexjoco2.teleop.diagnostics import configure_debug_log, report


def main(default_scene, *, vive=False, task_factory=None, task_label='Task', task_status=None,
         log_name='manus_teleop', description=None, configure_parser=None, workflow_factory=None,
         task_resolver=None, arm_rate_arg='arm_control_hz', panel_factory=None):
    from isaaclab.app import AppLauncher
    from dexjoco2.protocols.manus import load_proto
    from dexjoco2.teleop.manus import DEFAULT_HAND_ADDRESS, DEFAULT_MOCAP_ADDRESS
    parser = argparse.ArgumentParser(description=description or __doc__)
    add_input_filter_arguments(parser)
    parser.add_argument('--scene', type=Path, default=default_scene, help='USD scene to load for teleop.')
    parser.add_argument('--hand-address', default=DEFAULT_HAND_ADDRESS)
    parser.add_argument('--mocap-address', default=DEFAULT_MOCAP_ADDRESS)
    parser.add_argument('--timeout', type=float, default=None,
                        help='Input timeout in wall-clock seconds (Vive + Manus: 1.0; hands only: 0.25).')
    parser.add_argument('--engage-duration', type=float, default=0.3, help='Hand transition seconds: simulation time when recording, wall time otherwise; 0 disables blending.')
    parser.add_argument('--no-mocap-check', action='store_true', help='Debug only: allow HandAction without raw glove input.')
    parser.add_argument('--auto-enable', action='store_true', help='Enable once on the first ready input; does not rearm after loss/reset.')
    parser.add_argument('--debug', action='store_true', help='Print input/target/joint diagnostics; collection also records per-physics-step control logs.')
    parser.add_argument('--steps', type=int, default=0, help='Exit after N physics/paused updates; 0 is unlimited.')
    parser.add_argument('--physics-hz', type=int, choices=(120, 240), default=None,
                        help='Override scene physics frequency for this run.')
    parser.add_argument('--render-hz', type=int, choices=(30, 60), default=60,
                        help='Display/render frequency in simulation time; collection defaults to 30 Hz.')
    if vive:
        parser.add_argument('--vive-host', default='127.0.0.1', help='Local address on which to receive tracker UDP packets.')
        parser.add_argument('--vive-port', type=int, default=5012)
        parser.add_argument('--pose-scale', type=float, default=1.5, help='Tracker translation gain, matching dexjoco2.')
        if arm_rate_arg == 'arm_control_hz':
            parser.add_argument('--arm-control-hz', type=float, default=60, help='IK update frequency in simulation time.')
    AppLauncher.add_app_launcher_args(parser)
    if configure_parser:
        configure_parser(parser)
    parser.set_defaults(rendering_mode='performance')
    args = parser.parse_args()
    try:
        filter_config = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if task_resolver is not None:
        scene, task_factory, task_label = task_resolver(args)
        if args.scene is None:
            args.scene = scene
    from dexjoco2.tasks import TASK_MAPPING, task_spec_for_scene, scene_layout_factory
    from dexjoco2.control.actions import active_sides_for_mode
    active_sides = active_sides_for_mode(getattr(args, 'operation_mode', 'bimanual'))
    if args.timeout is None:
        args.timeout = 1.0 if vive else 0.25
    import math
    arm_hz = getattr(args, arm_rate_arg) if vive else None
    if args.steps < 0 or not math.isfinite(args.timeout) or args.timeout <= 0 or not math.isfinite(args.engage_duration) or args.engage_duration < 0:
        parser.error('steps and engage-duration must be nonnegative; timeout must be positive; durations must be finite')
    if vive and (not 0 <= args.vive_port <= 65535 or any(not math.isfinite(v) or v <= 0 for v in (args.pose_scale, arm_hz))):
        parser.error(f'pose-scale and {arm_rate_arg.replace("_", "-")} must be positive and finite; vive-port must be valid')
    if vive and args.physics_hz is not None and arm_hz > args.physics_hz:
        parser.error(f'{arm_rate_arg.replace("_", "-")} must not exceed physics-hz')
    if not args.scene.is_file():
        parser.error(f'Scene does not exist: {args.scene}')
    if args.debug:
        log_path = configure_debug_log(log_name)
        report(f'MANUS_LOG {log_path}')
        report(f'MANUS_INPUT hand={args.hand_address} mocap={args.mocap_address} timeout={args.timeout}s')
    try:
        import zmq  # noqa: F401
        load_proto()
    except ImportError as exc:
        parser.error(str(exc))
    from dexjoco2.teleop.application import run_application
    return run_application(args, vive=vive, task_factory=task_factory, task_label=task_label,
                           task_status=task_status, workflow_factory=workflow_factory, panel_factory=panel_factory,
                           filter_config=filter_config, active_sides=active_sides, arm_hz=arm_hz,
                           layout_factory=scene_layout_factory(args.scene),
                           task_spec=TASK_MAPPING.get(getattr(args, 'task', None)) or task_spec_for_scene(args.scene))
