"""Collect successful demos for a selected task using Vive + Manus teleoperation.

; starts, R discards and resets, task success saves and resets automatically.
RGB is deferred to replay by default. --record-rgb captures ego and both wrists at 960x720.
--no-record uses Enable/Hold for teleoperation and pauses when the task ends without recording.
Run with the dexjoco2 Python environment and the existing SDK/Vive services.
"""
import argparse
from functools import partial

from dexjoco2.teleop.app import main as run_teleop
from dexjoco2.collection.application import add_collection_arguments, create_workflow, create_panel
from dexjoco2.tasks import TASK_MAPPING, load_task, create_task_config
from dexjoco2.paths import output_root
from dexjoco2.sensors.tactile_method import add_tactile_method_argument


def configure_parser(parser):
    add_tactile_method_argument(parser)
    parser.add_argument('--task', required=True, choices=tuple(TASK_MAPPING), help='Task to operate.')
    parser.add_argument('--tactile', action=argparse.BooleanOptionalAction, default=True,
                        help='Simulate and record tactile observations (default: enabled); disabling also disables haptics.')
    parser.add_argument('--no-record', action='store_true',
                        help='Teleoperate without episode recording or capture cameras; pause when the task ends.')
    add_collection_arguments(parser)


def resolve_task(args):
    if args.tactile_preview and not args.tactile:
        raise ValueError('--tactile-preview requires --tactile')
    scene, environment = load_task(args.task)
    factory = partial(environment, config=create_task_config(args.task, enable_tactile=args.tactile,
                                                            tactile_method=args.tactile_method))
    args.operation_mode = TASK_MAPPING[args.task].mode
    if args.no_record:
        args.enable_cameras = False
    elif args.out_dir is None:
        args.out_dir = output_root() / args.task / 'demos'
    return scene, factory, args.task.replace('_', ' ').title()


def task_status(task, info):
    status = task.collection_status()
    if task.tactile is not None:
        summary = task.tactile.summary()
        status += '\nTacMap ' + ' | '.join(
            f'{side}: {summary["max_depth_mm"][i].max():.2f}mm, '
            f'{summary["normal_force_n"][i].max():.2f}N'
            for i, side in enumerate(('R', 'L')))
        if not summary['contact_report_fresh'].all():
            status += ' (cached load)'
    return status


def main():
    run_teleop(None, vive=True, log_name='collect_data', description=__doc__,
               configure_parser=configure_parser, workflow_factory=create_workflow, panel_factory=create_panel,
               task_status=task_status,
               task_resolver=resolve_task, arm_rate_arg='data_fps')


if __name__ == '__main__':
    main()
