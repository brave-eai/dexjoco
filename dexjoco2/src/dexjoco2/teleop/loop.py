"""Wall-clock pacing and physics/control ordering, independent of resource creation."""
import time
from dexjoco2.control.protocol import Workflow
from dexjoco2.teleop.diagnostics import LoopDiagnostics, print_diagnostics, report


def run_control_loop(app, args, *, runtime, session, task=None, workflow: Workflow | None = None, panel=None,
                     viewer=None, steady_gc, vive=False, task_label='Task', task_status=None) -> None:
    control = workflow.control if workflow is not None else None
    advance = task.update if task is not None else runtime.update
    auto_enable = args.auto_enable
    count = 0
    dt = runtime.world.get_physics_dt()
    frame_dt = runtime.world.get_rendering_dt()
    substeps = max(1, round(frame_dt / dt))
    previous_state = None
    previous_task_state = None
    previous_joints: dict[str, object] = {}
    steady_gc.sync(runtime.reset_generation, session.enabled)
    if args.debug:
        report(f'MANUS_GC initialized_graph_frozen={steady_gc.frozen} automatic_collection_unchanged=True')
    diagnostics = LoopDiagnostics(runtime.world) if args.debug else None
    timings = diagnostics.timings if diagnostics else None
    report(f'MANUS_LOOP physics_hz={1 / dt:.1f} display_hz={1 / frame_dt:.1f} '
           f'substeps={substeps} engage_duration={args.engage_duration}s kit_rate_limit=False')
    report(f'{"VIVE_MANUS_READY" if vive else "MANUS_HANDS_READY"}; '
           + ('press ; to start collection; R discards/resets.' if workflow and workflow.owns_task_end
              else 'Enable starts physics; Hold stops following; Scene and view resets/pauses.'))
    while app.is_running() and (args.steps == 0 or count < args.steps):
        tick = time.monotonic()
        if panel:
            panel.process_requests()
        if workflow:
            workflow.process_requests()
        session.sync()
        if auto_enable and all(value == 'Ready' for value in session.statuses().values()):
            auto_enable = False
            session.enable()
        playing = runtime.world.is_playing()
        batch_steps = substeps if playing else 1
        if args.steps:
            batch_steps = min(batch_steps, args.steps - count)
        for index in range(batch_steps):
            render = not args.headless and index == batch_steps - 1
            if control is not None:
                render |= control.needs_render()
                control.advance(render=render, timings=timings)
            else:
                advance(render=render, before_step=session.before_step, timings=timings)
            if workflow:
                workflow_started = time.perf_counter() if timings is not None else 0
                workflow.after_step(rendered=render)
                if timings is not None:
                    elapsed = time.perf_counter() - workflow_started
                    timings['collection_s'] += elapsed
                    timings['collection_max_s'] = max(timings.get('collection_max_s', 0), elapsed)
            if (task is not None and task.state.done and runtime.world.is_playing()
                    and not (workflow and workflow.owns_task_end)):
                session.hold(f'{task_label} {task.state.status}; Reset before enabling again')
                runtime.world.pause()
            count += 1
            # Reset/Pause processed by update ends this batch immediately.
            if not runtime.world.is_playing():
                break
        session.sync()
        if workflow:
            workflow.update()
            if workflow.complete:
                break
        if task is not None:
            info = task.info()
            task_state = (info['reset_generation'], info['status'])
            if task_state != previous_task_state:
                detail = task_status(task, info) if task_status else info['status']
                detail = detail.replace('\n', '; ')
                report(f'{task_label.upper()}_STATE {detail}: '
                       f'elapsed={info["elapsed"]:.3f}s steps={info["task_steps"]}')
                previous_task_state = task_state
        gc_refresh = steady_gc.sync(runtime.reset_generation, session.enabled)
        if args.debug and gc_refresh is not None:
            report(f'MANUS_GC refreshed_after_stop_or_reset_ms={1000 * gc_refresh:.2f}')
        ui_started = time.perf_counter() if timings is not None else 0
        if viewer:
            viewer.update()
            panel.update()
        if timings is not None:
            timings['ui_s'] += time.perf_counter() - ui_started
            timings['batches'] += 1
        state = (session.enabled, session.reason)
        if state != previous_state:
            report(f'MANUS_STATE {"Following" if session.enabled else "Holding"}: {session.reason}')
            previous_state = state
        if diagnostics and diagnostics.report():
            print_diagnostics(session, previous_joints)
            if task is not None:
                detail = task_status(task, task.info()) if task_status else task.state.status
                report(f'{task_label.upper()}_OBS ' + detail.replace('\n', '; '))
        # Pay for physics + display together, then sleep only once per frame.
        # An overrun starts a fresh frame; do not replay old input to catch up.
        interval = batch_steps * dt if playing else frame_dt
        sleep_started = time.perf_counter() if timings is not None else 0
        remaining = interval - (time.monotonic() - tick)
        # Even an overrun must yield the GIL to input/haptic and writer
        # threads. Without rendering, back-to-back native physics calls
        # otherwise starve them despite a healthy numeric storage rate.
        time.sleep(max(.001, remaining))
        if timings is not None:
            timings['sleep_s'] += time.perf_counter() - sleep_started
    report(f'MANUS_HANDS_COMPLETE {count}')
