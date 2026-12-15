"""Own the Isaac application, device connections, task and UI lifetimes."""
from contextlib import ExitStack

from dexjoco2.simulation.cameras import RenderingPreset as PreviewRendering
from dexjoco2.teleop.diagnostics import report
from dexjoco2.teleop.ui import TeleopPanel
from dexjoco2.teleop.loop import run_control_loop


def run_application(args, *, vive=False, task_factory=None, task_label='Task', task_status=None,
                    workflow_factory=None, filter_config=None, active_sides=('right', 'left'),
                    arm_hz=None, task_spec=None, layout_factory=None, panel_factory=None):
    """Enter a workflow resource context; create and close its panel separately."""
    from isaaclab.app import AppLauncher
    if workflow_factory and getattr(args, 'enable_cameras', False):
        from dexjoco2.simulation.cameras import dataset_app_options
        app_options = dataset_app_options(args)
    else:
        app_options = dict(vars(args))
        if args.headless and task_spec and task_spec.has_camera_display:
            app_options['enable_cameras'] = True
    app = AppLauncher(app_options).app
    runtime = source = vive_source = viewer = panel = preview = wrist_preview = steady_gc = task = workflow = workspace = None
    workflow_resources = ExitStack()
    try:
        if not args.headless:
            from dexjoco2.viewer.workspace import CollectionWorkspace, hide_simulation_settings
            hide_simulation_settings()
        from dexjoco2.simulation.runtime import SceneRuntime
        from dexjoco2.teleop.manus import ManusSubscriber
        from dexjoco2.teleop.hands_session import HandsTeleopSession
        if not args.headless or (workflow_factory and getattr(args, 'enable_cameras', False)):
            preview = PreviewRendering(args.rendering_mode)
        from dexjoco2.simulation.camera_config import DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT
        runtime = SceneRuntime(app, args.scene, physics_hz=args.physics_hz, render_hz=args.render_hz,
                               task_spec=task_spec, layout_factory=layout_factory,
                               camera_resolution=(getattr(args, 'camera_width', DEFAULT_CAMERA_WIDTH),
                                                  getattr(args, 'camera_height', DEFAULT_CAMERA_HEIGHT)))
        source = ManusSubscriber(args.hand_address, args.mocap_address)
        if vive:
            from dexjoco2.teleop.vive import DualViveTrackerReceiver
            from dexjoco2.teleop.bimanual_session import BimanualTeleopSession
            vive_source = DualViveTrackerReceiver(args.vive_host, args.vive_port, required_sides=active_sides)
            session = BimanualTeleopSession(runtime, source, vive_source, args.timeout, args.engage_duration,
                                           not args.no_mocap_check, args.pose_scale, arm_hz,
                                           filter_config=filter_config, active_sides=active_sides)
            report(f'VIVE_INPUT udp={args.vive_host}:{args.vive_port} order=right,left '
                   f'pose_scale={args.pose_scale} arm_control_hz={arm_hz}')
        else:
            session = HandsTeleopSession(runtime, source, args.timeout, args.engage_duration,
                                        not args.no_mocap_check, filter_config=filter_config, active_sides=active_sides)
        report(f'TELEOP_MODE {session.mode_label} active_sides={session.active_sides}')
        report(f'TELEOP_INPUT_FILTER {session.input_filter.metadata()}')
        if task_factory is not None:
            task = task_factory(runtime)
            if hasattr(task, 'set_rendering_mode'):
                task.set_rendering_mode(args.rendering_mode)
            report(f'{task_label.upper()}_TASK_READY')
        if workflow_factory is not None:
            workflow = workflow_resources.enter_context(workflow_factory(session, task, args))
        # The loop below handles wall-clock pacing, including render time.
        import carb.settings
        carb.settings.get_settings().set_bool('/app/runLoops/main/rateLimitEnabled', False)
        if not args.headless:
            from dexjoco2.viewer.controls import ViewerControls
            viewer = ViewerControls(runtime, standalone=False)
            if workflow is not None and panel_factory is not None:
                panel = panel_factory(workflow, args, viewer=viewer)
            if panel is None:
                panel = TeleopPanel(session, task, task_label, task_status, viewer=viewer)
            if task is not None:
                from dexjoco2.viewer.wrist_preview import WristCameraPreview
                width = getattr(args, 'camera_width', DEFAULT_CAMERA_WIDTH)
                height = getattr(args, 'camera_height', DEFAULT_CAMERA_HEIGHT)
                wrist_preview = WristCameraPreview(runtime, resolution=(320, max(1, round(320 * height / width))),
                                                   task=task)
            workspace = CollectionWorkspace(panel.window,
                                            wrist=wrist_preview.window if wrist_preview else None,
                                            tactile=getattr(panel, 'tactile_window', None))
        from dexjoco2.teleop.garbage_collection import TeleopGarbageCollection
        steady_gc = TeleopGarbageCollection()
        run_control_loop(app, args, runtime=runtime, session=session, task=task,
                         workflow=workflow, panel=panel, viewer=viewer, steady_gc=steady_gc,
                         vive=vive, task_label=task_label, task_status=task_status)
    except BaseException:
        import traceback
        import omni.kit.app
        traceback.print_exc()
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        try:
            # Kit fast shutdown can hide exceptions from finally. Report every
            # cleanup failure and still close the remaining sockets/resources.
            for resource in (workspace, wrist_preview, panel, workflow_resources, source, vive_source, viewer, task, steady_gc, preview, runtime):
                if resource:
                    try:
                        resource.close()
                    except BaseException:
                        import traceback
                        import omni.kit.app
                        traceback.print_exc()
                        omni.kit.app.get_app().post_quit(1)
        finally:
            app.close()
