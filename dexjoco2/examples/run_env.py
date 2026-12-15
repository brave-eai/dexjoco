"""Lift the active wrists in a task scene without teleoperation hardware."""
import argparse
from contextlib import closing

import numpy as np

from dexjoco2.control.actions import SIDES
from dexjoco2.control.executor import ActionExecutor
from dexjoco2.tasks import TASK_MAPPING, create_task_config, load_task, scene_layout_factory


def initial_targets(observation, wrist_frames):
    # Observations describe Panda link 7. Actions target the mounted wrist.
    state = observation['state']
    links = state['tcp_pose'].reshape(2, 7)
    hands = state['gripper_pose'].reshape(2, 22)
    wrists = [wrist_frames[side].pose_to_wrist(links[i]) for i, side in enumerate(SIDES)]
    return np.column_stack((wrists, hands))  # right, left: xyz + wxyz + 22 joint angles


def run(app, env, args):
    observation, _ = env.reset()
    runtime = env.runtime
    active = TASK_MAPPING[args.task].active_sides
    targets = initial_targets(observation, runtime.wrist_frames)
    controller = ActionExecutor(runtime, action_hz=30, active_sides=active)
    runtime.world.play()

    steps = 0
    while app.is_running() and steps < args.steps and not env.state.done:
        # Replace this motion with your policy. Raise each active wrist by up
        # to 4 cm, then return to the starting height over a three-second cycle.
        action = targets.copy()
        for i, side in enumerate(SIDES):
            if side in active:
                action[i, 2] += 0.02 * (1 - np.cos(2 * np.pi * (steps + 1) / 90))

        # Submit one 58-value action and render only the last physics tick.
        controller.begin(action.ravel())
        for tick in range(controller.cycle_steps):
            controller.advance(env, render=not args.headless and tick == controller.cycle_steps - 1)
            if env.state.done:
                break
        observation = env.observe()
        steps += 1
        if steps == 1 or steps % 30 == 0:
            print(f"step={steps} right_link7_z={observation['state']['tcp_pose'][2]:.4f} m", flush=True)

    print(f'ENV_COMPLETE task={args.task} steps={steps} success={env.state.succeed} '
          f'truncated={env.state.truncated}', flush=True)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(TASK_MAPPING), default='insert_usb')
    parser.add_argument('--steps', type=int, default=180, help='Number of 30 Hz control steps.')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    if args.headless and TASK_MAPPING[args.task].has_camera_display:
        args.enable_cameras = True

    with closing(AppLauncher(args).app) as app:
        from dexjoco2.simulation.runtime import SceneRuntime

        scene, environment = load_task(args.task)
        config = create_task_config(args.task, enable_tactile=False)
        with closing(SceneRuntime(app, scene, task_spec=TASK_MAPPING[args.task],
                                  layout_factory=scene_layout_factory(scene))) as runtime:
            with closing(environment(runtime, config=config)) as env:
                run(app, env, args)


if __name__ == '__main__':
    main()
