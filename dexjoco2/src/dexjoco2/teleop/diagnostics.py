"""Telemetry for the teleoperation application and paced control loop."""
from collections import defaultdict
from datetime import datetime
import logging
import time
from dexjoco2.paths import output_root

LOG = logging.getLogger('dexjoco2.manus_teleop')


def report(message):
    print(message, flush=True)
    LOG.info(message)


def configure_debug_log(name):
    directory = output_root() / name / 'logs'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{datetime.now():%Y%m%d_%H%M%S_%f}.log'
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    LOG.addHandler(handler)
    return path


def print_diagnostics(session, previous):
    """Compare live input, commanded targets and measured joints at 1 Hz."""
    import numpy as np
    snapshot = session.source.snapshot()
    now = time.monotonic()
    statuses = session.statuses(snapshot, now)
    world = session.runtime.world
    report(f'MANUS_DEBUG following={session.enabled} engaging={session.engaging} playing={world.is_playing()} '
           f'sim_time={world.current_time:.3f} reason={session.reason}')
    for side, controller in session.controllers.items():
        frame = snapshot.hands.get(side) if snapshot.hands else None
        age = f'{now - frame.receive_time:.3f}s' if frame else 'missing'
        raw_age = f'{now - snapshot.mocap.receive_time:.3f}s' if snapshot.mocap else 'missing'
        if world.is_stopped():
            report(f'  {side}: {statuses.get(side, "Inactive; holding")} action_age={age} raw_age={raw_age}; physics stopped')
            continue
        indices = controller.targets.hand_indices
        target = controller.targets.positions[indices].copy()
        actual = controller.robot.get_joint_positions()[indices].copy()
        incoming = (np.array([frame.angles[controller.targets.names[index]] for index in indices])
                    if frame and not frame.error else None)
        values = dict(input=incoming, target=target, actual=actual)
        changes = []
        for name, value in values.items():
            old = previous.get(side, {}).get(name)
            change = f'{np.max(np.abs(value - old)):.4f}' if value is not None and old is not None else 'n/a'
            changes.append(f'{name}_change={change}')
        previous[side] = values
        error = f' error={frame.error}' if frame and frame.error else ''
        input_error = f'{np.max(np.abs(incoming - target)):.4f}' if incoming is not None else 'n/a'
        report(f'  {side}: {statuses.get(side, "Inactive; holding")} action_age={age} raw_age={raw_age} input_target_error={input_error} rad '
               f'{" ".join(changes)} target_actual_error={np.max(np.abs(target - actual)):.4f} rad{error}')
    if hasattr(session, 'arms') and not world.is_stopped():
        vive = session.vive_source.snapshot()
        age = f'{time.monotonic() - vive.receive_time:.3f}s' if vive.poses else 'missing'
        for side, arm in session.arms.items():
            position = arm.wrist_pose_matrix()[:3, 3]
            error = np.linalg.norm(position - arm.target_pose[:3, 3]) if arm.target_pose is not None else float('nan')
            indices = arm.targets.arm_indices
            joint_error = np.max(np.abs(arm.targets.positions[indices] - arm.robot.get_joint_positions()[indices]))
            report(f'VIVE_DEBUG {side}: {arm.status} input_age={age} '
                   f'position_error={error:.4f}m joint_error={joint_error:.4f}rad')


class LoopDiagnostics:
    """Aggregate timings once per second; no per-step logging."""
    def __init__(self, world):
        self.world = world
        self.timings = defaultdict(float)
        self.started = time.monotonic()

    def report(self):
        now = time.monotonic()
        elapsed = now - self.started
        if elapsed < 1.0:
            return False
        values = self.timings
        steps, frames = values['physics_steps'], values['render_frames']
        simulated = steps * self.world.get_physics_dt()
        parts = ' '.join(f'{name}_ms={1000 * values[name + "_s"] / max(count, 1):.2f}'
                         for name, count in (('control', steps), ('physics', steps), ('tactile', steps), ('collection', steps),
                                             ('sync', frames), ('render', frames),
                                             ('ui', values['batches']), ('sleep', values['batches'])))
        peaks = ' '.join(f'{name}_max_ms={1000 * values[name + "_max_s"]:.2f}'
                         for name in ('control', 'physics', 'tactile', 'collection', 'sync', 'render'))
        report(f'MANUS_PERF rtf={simulated / elapsed:.3f} physics_hz={steps / elapsed:.1f} '
               f'display_hz={frames / elapsed:.1f} {parts} {peaks} '
               f'physics_overruns={int(values["physics_overruns"])}')
        self.timings.clear()
        self.started = time.monotonic()
        return True


