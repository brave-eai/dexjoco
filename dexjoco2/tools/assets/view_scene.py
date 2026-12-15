"""View any task USD, paused by default, with common simulation and recording controls."""
import argparse
from pathlib import Path

from dexjoco2.paths import task_scene, output_root


def main():
    from isaaclab.app import AppLauncher
    from dexjoco2.tasks import task_spec_for_scene, scene_layout_factory
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--task', help='Registered task name.')
    source.add_argument('--scene', type=Path, help='Explicit USD scene path.')
    parser.add_argument('--play', action='store_true', help='Start physics immediately; default is paused.')
    parser.add_argument('--steps', type=int, default=0, help='Exit after N viewer updates, including paused updates; 0 is unlimited.')
    parser.add_argument('--output', type=Path)
    AppLauncher.add_app_launcher_args(parser)
    source.required = True
    args = parser.parse_args()
    if args.task and (Path(args.task).name != args.task or args.task in ('.', '..')):
        parser.error('--task must be a task directory name')
    try:
        scene = args.scene or task_scene(args.task)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if not scene.is_file():
        parser.error(f'Scene does not exist: {scene}')
    if args.steps < 0:
        parser.error('--steps must be nonnegative')
    spec = task_spec_for_scene(scene)
    if args.headless and spec and spec.has_camera_display:
        args.enable_cameras = True
    app = AppLauncher(args).app
    recorder = None
    panel = None
    runtime = None
    try:
        from dexjoco2.simulation.runtime import SceneRuntime
        runtime = SceneRuntime(app, scene, task_spec=spec, layout_factory=scene_layout_factory(scene))
        if not args.headless:
            from dexjoco2.viewer.controls import ViewerControls
            from dexjoco2.viewer.recording import ViewportRecorder
            panel = ViewerControls(runtime)
            output = args.output or output_root() / (args.task or scene.parent.name)
            recorder = ViewportRecorder(output / 'videos')
        if args.play:
            runtime.world.play()
        count = 0
        while app.is_running() and (args.steps == 0 or count < args.steps):
            if recorder:
                recorder.update()
            runtime.update(render=not args.headless)
            if panel:
                panel.update()
            count += 1
        print('SCENE_VIEWER_COMPLETE', scene, 'updates=', count, flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        try:
            if recorder:
                recorder.close()
            if panel:
                panel.close()
            if runtime:
                runtime.close()
        finally:
            app.close()


if __name__ == '__main__':
    main()
