"""Dual-robot target executor with task-selected active sides, shared across entry points."""
import numpy as np

from dexjoco2.control.actions import (
    SIDES, joint_command, validate_action, step_ratio, matrix_pose
)
from dexjoco2.control.hand import IsaacHandController, checked_active_sides
from dexjoco2.robots.panda_sharpa import hand_joint_names
from dexjoco2.control.arm import IsaacArmController


class ExecutionInterrupted(RuntimeError):
    """The interactive runtime was paused or reset during a scheduled step."""


class ActionExecutor:
    """Solve IK once per external target and hold joints for the control cycle.

    begin/advance supports interactive physics loops; step uses precisely the
    same advance path for a complete policy cycle. No hardware is read here.
    """
    def __init__(self, runtime, action_hz=30, *, controllers=None, arms=None, active_sides=SIDES, debug=False):
        self.runtime = runtime
        self.debug = bool(debug)
        self.active_sides = checked_active_sides(active_sides)
        self.physics_hz = 1 / runtime.world.get_physics_dt()
        self.cycle_steps = step_ratio(self.physics_hz, action_hz)
        if controllers is None:
            controllers, arms = {}, {}
            for robot in runtime.robots.values():
                for side in SIDES:
                    if set(hand_joint_names(side)).issubset(robot.dof_names):
                        if side in controllers:
                            raise ValueError(f'Duplicate {side} robot')
                        controllers[side] = IsaacHandController(robot, side)
                        arms[side] = IsaacArmController(controllers[side], wrist_frame=runtime.wrist_frames[side])
        if set(controllers) != set(SIDES) or set(arms) != set(SIDES):
            raise ValueError('Executor requires two Panda-Sharpa articulations')
        self.controllers, self.arms = controllers, arms
        self.initialize_inactive_arms()
        self.reset_clock()

    def initialize_inactive_arms(self):
        """Describe the held TCP for logging, without running IK or changing joints."""
        for side, arm in self.arms.items():
            if side not in self.active_sides:
                arm.target_pose = arm.wrist_pose_matrix()
                arm.requested_action = matrix_pose(arm.target_pose)
                arm.status = 'Inactive; holding'

    def reset_clock(self):
        self.tick = 0
        self.action = None
        self.steps_executed = 0
        self.history = []

    def begin(self, action):
        if self.action is not None and self.steps_executed < self.cycle_steps:
            raise RuntimeError('Cannot replace an unfinished action cycle')
        self.action = validate_action(action)
        self.steps_executed = 0
        self.history = []

    def apply_request(self, request):
        """Reconstruct engagement prelude using the same controller primitives."""
        action = np.asarray(request['request_action']).reshape(2, 29)
        for index, side in enumerate(SIDES):
            arm, hand = self.arms[side], self.controllers[side]
            if side not in self.active_sides:
                hand.apply()
                continue
            if request['request_arm_update'][index]:
                joints = arm.solve(action[index, :3], action[index, 3:7])
                if joints is not None:
                    arm.targets.positions[arm.targets.arm_indices] = joints
            hand.apply(dict(zip(hand_joint_names(side), action[index, 7:])), float(request['request_hand_blend'][index]))

    def advance(self, task, *, render=False, timings=None):
        """Advance exactly one physical step of the cached action."""
        if self.action is None or self.steps_executed >= self.cycle_steps:
            raise RuntimeError('No active action cycle')
        before = self.runtime.world.current_time
        generation = getattr(self.runtime, 'reset_generation', None)
        def apply(runtime):
            if runtime is not self.runtime:
                raise ValueError('Unexpected runtime')
            if getattr(runtime, 'reset_generation', None) != generation:
                raise ExecutionInterrupted('Scene reset during action cycle')
            request = dict(request_action=self.action,
                           request_arm_update=np.array([s in self.active_sides and self.steps_executed == 0 for s in SIDES]),
                           request_hand_blend=np.ones(2), request_sim_time=before)
            self.apply_request(request)
            if self.debug:
                self.history.append(joint_command(self))
        result = task.update(render=render, before_step=apply, timings=timings)
        if (getattr(self.runtime, 'reset_generation', None) != generation
                or not getattr(self.runtime.world, 'is_playing', lambda: True)()):
            raise ExecutionInterrupted('Simulation paused/stopped/reset during action cycle')
        if not np.isclose(self.runtime.world.current_time - before, 1 / self.physics_hz, atol=1e-7, rtol=0):
            raise RuntimeError('Executor step did not advance exactly one physics tick')
        self.tick += 1
        self.steps_executed += 1
        return result

    def step(self, task, action, *, steps=None, stop_condition=None):
        """Run a cycle; replay can override task termination to include recorded tails."""
        steps = self.cycle_steps if steps is None else steps
        if not isinstance(steps, (int, np.integer)) or not 1 <= steps <= self.cycle_steps:
            raise ValueError('Invalid action duration in physics steps')
        self.begin(action)
        for _ in range(steps):
            self.advance(task)
            should_stop = stop_condition() if stop_condition is not None else task.state.done
            if should_stop:
                break
        return self.steps_executed
