"""Task environment: lifecycle, component orchestration and episode interface."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS

import math
import numpy as np
import time
from dexjoco2.tasks.common.lifecycle import configure_task_layout
from dexjoco2.control.actions import SIDES
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import (REPLAY_DIFFERENCE_FIELDS, CONSTRAINT_LIMITS, FAILURE_REASONS,
                     LOCKED_ANGLE_TOLERANCE_DEGREES, TRAVEL_ANGLE_TOLERANCE_DEGREES)
from .config import ANGLE_EPSILON_DEGREES, KEYPAD_KEYS, MECHANISM, REPLAY_FIELDS, SafeUnlockingConfig
from .geometry import checked_pose, clockwise_angle, rotation, joint_errors
from .mechanism import read_buttons, set_lock, handle_brake_torque_limit, handle_resistance_profile
from .state import SafeTaskState


class SafeUnlockingEnv:
    task_name = 'safe_unlocking'
    replay_geometry_fields = FIELDS

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import Sdf, UsdPhysics
        self.runtime, self.config = runtime, config or SafeUnlockingConfig()
        from dexjoco2.randomization.physics import bind_physics_config
        bind_physics_config(self, runtime)
        self._visibility_aid = None
        c, stage = self.config, runtime.stage
        self._paths = (c.handle_path, c.fixture_path, *c.button_paths, c.anchor_path)
        for path in self._paths:
            if not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Task object is not a rigid body: {path}')
        self._joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(c.joint_path))
        self._latch = UsdPhysics.FixedJoint(stage.GetPrimAtPath(c.latch_path))
        self._door_joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(c.door_joint_path))
        self._door_latch = UsdPhysics.FixedJoint(stage.GetPrimAtPath(c.door_latch_path))
        for j, a, b in ((self._joint, c.fixture_path, c.handle_path),
                        (self._latch, c.fixture_path, c.handle_path),
                        (self._door_joint, c.anchor_path, c.fixture_path),
                        (self._door_latch, c.anchor_path, c.fixture_path)):
            if (not j or list(j.GetBody0Rel().GetTargets()) != [Sdf.Path(a)]
                    or list(j.GetBody1Rel().GetTargets()) != [Sdf.Path(b)]):
                raise ValueError('Safe joint has incorrect body targets')
        if (self._joint.GetAxisAttr().Get() != 'Y'
                or self._joint.GetLowerLimitAttr().Get() != -45
                or self._joint.GetUpperLimitAttr().Get() != 45):
            raise ValueError('Handle requires centered joint limits for clockwise 0 to 90 degree travel')
        brake = UsdPhysics.DriveAPI(self._joint.GetPrim(), 'angular')
        if (not brake or brake.GetTypeAttr().Get() != 'force'
                or brake.GetStiffnessAttr().Get() != 0 or brake.GetTargetVelocityAttr().Get() != 0
                or not math.isclose(brake.GetDampingAttr().Get(), 34.906585, rel_tol=1e-6)
                or not math.isclose(brake.GetMaxForceAttr().Get(), 2., rel_tol=1e-6)):
            raise ValueError('Handle requires the authored passive angular brake')
        self._brake = brake
        self._brake_limit = None
        if (self._door_joint.GetAxisAttr().Get() != 'Z'
                or self._door_joint.GetLowerLimitAttr().Get() != 0
                or self._door_joint.GetUpperLimitAttr().Get() != 100):
            raise ValueError('Door hinge must open outward from 0 to 100 degrees')
        self._local_rotations = tuple(np.array([q.GetReal(), *q.GetImaginary()]) for q in (
            self._joint.GetLocalRot0Attr().Get(), self._joint.GetLocalRot1Attr().Get()))
        self._button_anchors = []
        for key, body in zip(KEYPAD_KEYS, c.button_paths):
            joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(
                c.button_path_prefix.rsplit('/', 1)[0]+f'/KeypadJoint_{str(key).title()}'))
            if (not joint or list(joint.GetBody0Rel().GetTargets()) != [Sdf.Path(c.fixture_path)]
                    or list(joint.GetBody1Rel().GetTargets()) != [Sdf.Path(body)]
                    or joint.GetAxisAttr().Get() != 'Y' or joint.GetLowerLimitAttr().Get() != 0
                    or not math.isclose(joint.GetUpperLimitAttr().Get(), .003, rel_tol=1e-6)
                    or tuple(joint.GetLocalPos1Attr().Get()) != (0, 0, 0)
                    or any(q.GetReal() != 1 or tuple(q.GetImaginary()) != (0, 0, 0)
                           for q in (joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()))):
                raise ValueError(f'Invalid safe keypad joint: {key}')
            self._button_anchors.append(joint.GetLocalPos0Attr().Get())
        self._button_anchors = np.asarray(self._button_anchors, dtype=float)
        if self._button_anchors.shape != (12, 3) or not np.isfinite(self._button_anchors).all():
            raise ValueError('Safe keypad anchors must be finite')
        self._joint_anchors = [tuple(np.asarray(attr.Get(), dtype=float) for attr in
                              (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr()))
                              for joint in (self._joint, self._door_joint)]
        if any(a.shape != (3,) or not np.isfinite(a).all() for pair in self._joint_anchors for a in pair):
            raise ValueError('Safe hinge anchors must be finite')
        self._physics = get_physx_simulation_interface()
        self._generation, self.reset_index = -1, -1
        self._was_stopped, self._closed = False, False
        self.tactile = None
        from .visuals import SafeUnlockIndicator
        self._indicator = SafeUnlockIndicator(stage, c)
        self._clear()
        if c.enable_tactile:
            import warp as wp
            wp.init()
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=c.tactile_resolution_step, method=c.tactile_method)
        self.sync()
        self.runtime.before_render_callbacks['safe_unlock_indicator'] = self._prepare_indicator

    def _set_unlocked(self, value):
        set_lock(self.runtime.stage, self._latch, value)
        self._update_indicator()

    def _update_indicator(self):
        # Show the actual lock condition, including native reset and diagnostic
        # lock overrides; entering digits alone must never light the indicator.
        self._indicator.set_enabled(not self._latch.GetJointEnabledAttr().Get())

    def _prepare_indicator(self):
        self.sync()
        self._update_indicator()

    def set_rendering_mode(self, mode):
        """Use the same performance-only presentation policy as pipetting."""
        if mode not in ('performance', 'balanced', 'quality'):
            raise ValueError(f'Unsupported rendering mode: {mode}')
        if mode == 'performance':
            if self._visibility_aid is None:
                from .visuals import SafeCollectionVisibility
                self._visibility_aid = SafeCollectionVisibility(self.runtime.stage, self.config)
        elif self._visibility_aid is not None:
            self._visibility_aid.close()
            self._visibility_aid = None

    def _set_door_unlocked(self, value):
        set_lock(self.runtime.stage, self._door_latch, value)

    def _set_brake_limit(self, torque):
        from pxr import Usd
        if self._brake_limit is None or abs(torque-self._brake_limit) > 1e-6:
            with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
                self._brake.GetMaxForceAttr().Set(torque)
            self._brake_limit = torque

    def _update_handle_brake(self):
        door, handle = self._pose(self.config.fixture_path), self._pose(self.config.handle_path)
        angle = (clockwise_angle(door, handle, *self._local_rotations)
                 - self._handle_initial_angle + 180.) % 360. - 180.
        axis = rotation(door).apply([0., 1., 0.])
        relative_velocity = (self.objects[self.config.handle_path].get_velocities()[0, 3:]
                             - self.objects[self.config.fixture_path].get_velocities()[0, 3:])
        self._set_brake_limit(handle_brake_torque_limit(angle, float(relative_velocity @ axis), self.config))

    def door_angle(self, pose=None):
        current = self._pose(self.config.fixture_path) if pose is None else pose
        relative = (rotation(self.initial_poses[self.config.fixture_path]).inv() * rotation(current)).as_matrix()
        return math.degrees(math.atan2(relative[1, 0], relative[0, 0]))

    def _clear(self):
        self._set_brake_limit(handle_brake_torque_limit(0., 0., self.config))
        self.state = SafeTaskState(self.config)
        self._button_pressed = np.zeros(len(KEYPAD_KEYS), dtype=bool)
        self._button_depths = np.zeros(len(KEYPAD_KEYS))
        self._button_errors = dict(button_lateral_m=0., button_overtravel_m=0., button_rotation_degrees=0.)
        self._set_unlocked(False)
        self._set_door_unlocked(False)

    def _pose(self, path):
        positions, quaternions = self.objects[path].get_world_poses()
        return checked_pose(np.concatenate((positions[0], quaternions[0])))

    def _rebuild(self):
        from pxr import Usd
        self.objects = {p: obj for obj in self.runtime.objects for p in obj.prim_paths if p in self._paths}
        if set(self.objects) != set(self._paths) or any(len(o.prim_paths) != 1 for o in self.objects.values()):
            raise ValueError('SceneRuntime must register the handle, buttons and door as individual bodies')
        self._clear()
        self.initial_poses = {}
        for path, obj in self.objects.items():
            default = obj.get_default_state()
            pose = checked_pose(np.concatenate((default.positions[0], default.orientations[0])))
            obj.set_world_poses(pose[None, :3], pose[None, 3:])
            if path != self.config.anchor_path:  # PhysX rejects velocity writes to kinematic bodies.
                obj.set_velocities(np.zeros((1, 6)))
            self.initial_poses[path] = pose
        # Center the physical joint frame at 45 degrees to keep both end stops
        # away from the +/-180 twist singularity. Task angles still start at 0.
        self._handle_initial_angle = clockwise_angle(
            self.initial_poses[self.config.fixture_path], self.initial_poses[self.config.handle_path],
            *self._local_rotations)
        if not math.isclose(self._handle_initial_angle, -45, abs_tol=1e-4):
            raise ValueError('Handle initial pose must coincide with the clockwise-only lower stop')
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.sync_render_pose()
        self._robots = bind_robots(self.runtime.robots.values())
        # A task-only physics fixture may omit both robots, but never half a pair.
        if self._robots and set(self._robots) != set(SIDES):
            raise ValueError('Open-safe observations require both Panda-Sharpa robots')
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('Open-safe environment is closed')
        stopped = self.runtime.world.is_stopped()
        if stopped:
            if not self._was_stopped:
                self._clear()
        elif self._generation != self.runtime.reset_generation:
            self._rebuild()
        self._was_stopped = stopped
        if self.tactile is not None:
            self.tactile.sync()

    def _read_buttons(self, door):
        poses = np.stack([self._pose(p) for p in self.config.button_paths])
        self._button_depths, keys, self._button_errors = read_buttons(
            door, poses, self._button_anchors, self._button_pressed, self.config)
        return keys

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None

        def control(runtime):
            nonlocal started
            self.sync()
            self._update_handle_brake()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)

        self.runtime.update(render=render, before_step=control, timings=timings)
        self.sync()
        if started is not None and not self.runtime.world.is_stopped():
            dt = self.runtime.world.current_time - started
            if dt > 0:
                sensor_started = time.perf_counter()
                handle, door = self._pose(self.config.handle_path), self._pose(self.config.fixture_path)
                angle = (clockwise_angle(door, handle, *self._local_rotations)
                         - self._handle_initial_angle + 180.) % 360. - 180.
                was_unlocked, was_door_unlocked = self.state.unlocked, self.state.door_unlocked
                keys = self._read_buttons(door)
                handle_gap, handle_tilt = joint_errors(door, handle, *self._joint_anchors[0], [0., 1., 0.])
                door_gap, door_tilt = joint_errors(self._pose(self.config.anchor_path), door,
                                                 *self._joint_anchors[1], [0., 0., 1.])
                self.state.advance(dt, angle, self.door_angle(door), constraint_errors=dict(
                    self._button_errors, handle_anchor_m=handle_gap, handle_axis_degrees=handle_tilt,
                    door_anchor_m=door_gap, door_axis_degrees=door_tilt))
                for key in keys:
                    self.state.press_key(key)
                if self.state.unlocked != was_unlocked:
                    self._set_unlocked(self.state.unlocked)
                if self.state.door_unlocked != was_door_unlocked:
                    self._set_door_unlocked(self.state.door_unlocked)
                if self.tactile is not None:
                    self.tactile.update(self._physics.get_full_contact_report())
                    if timings is not None:
                        elapsed = time.perf_counter() - sensor_started
                        timings['tactile_s'] = timings.get('tactile_s', 0) + elapsed
                        timings['tactile_max_s'] = max(timings.get('tactile_max_s', 0), elapsed)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        if set(self._robots) != set(SIDES):
            raise RuntimeError('observe() requires both Panda-Sharpa robots; use update() for a task-only fixture')
        robot = read_robot_observation(self._robots)
        paths = self._paths[:2]
        obs = dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                              handle_ori_pose=self.initial_poses[paths[0]].copy(),
                              door_ori_pose=self.initial_poses[paths[1]].copy()),
                   robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
                   object_pose=np.stack([self._pose(p) for p in self._paths[:-1]]),
                   object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self._paths[:-1]]),
                   keypad_depths=self._button_depths.copy(),
                   keypad_pressed=self._button_pressed.copy(),
                   keypad_code_length=np.int64(len(self.state.entered_code)),
                   keypad_code_matches=np.bool_(self.state.entered_code == self.config.password),
                   rejected_codes=np.int64(self.state.rejected_codes),
                   keypad_event_count=np.int64(len(self.state.keypad_events)),
                   failed=np.bool_(self.state.failed), failure_code=np.int64(self.state.failure_code),
                   first_violation_step=np.int64(self.state.first_violation_step),
                   unlocked=np.bool_(self.state.unlocked),
                   angle_degrees=np.float64(self.state.angle_degrees),
                   door_unlocked=np.bool_(self.state.door_unlocked),
                   door_angle_degrees=np.float64(self.state.door_angle_degrees))
        if self.tactile is not None:
            obs.update(self.tactile.read())
        return obs

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, failure_reason=s.failure_reason,
                    failure_code=s.failure_code, first_violation_step=s.first_violation_step,
                    first_violation_time_s=s.first_violation_time_s,
                    violation_measurements=dict(s.violation_measurements), peak_errors=dict(s.peak_errors),
                    keypad_events=[dict(event) for event in s.keypad_events],
                    status=s.status, entered_code=s.entered_code,
                    rejected_codes=s.rejected_codes, unlocked=s.unlocked, angle_degrees=s.angle_degrees,
                    door_unlocked=s.door_unlocked, door_angle_degrees=s.door_angle_degrees,
                    button_pressed=self._button_pressed.tolist(), elapsed=s.elapsed, task_steps=s.steps,
                    reset_generation=self.runtime.reset_generation,
                    end_reason=s.failure_reason if s.failed else 'success' if s.succeed else 'time_limit' if s.truncated else '')

    def step(self, *, before_step=None, render=False, timings=None):
        previous, was_done = self.state, self.state.done
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not was_done))
        return self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info

    def reset(self):
        self._clear()
        self.runtime.reset()
        self.sync()
        return self.observe(), self.info()

    def collection_camera_target(self):
        return self.initial_poses[self.config.handle_path][:3].copy()

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_status(self):
        return (f'{self.state.status} | Code {self.state.entered_code or "---"}'
                f' | Handle {self.state.angle_degrees:.1f}/90 deg'
                f' | Door {self.state.door_angle_degrees:.1f}/30 deg')

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, angle_epsilon_degrees=ANGLE_EPSILON_DEGREES,
                    visual_profile='collection_visibility' if self._visibility_aid is not None else 'physical',
                    indicator_profile='handle_unlock_green',
                    mechanism=MECHANISM,
                    handle_resistance_profile=handle_resistance_profile(self.config),
                    integrity_limits=dict(CONSTRAINT_LIMITS, locked_angle_degrees=LOCKED_ANGLE_TOLERANCE_DEGREES,
                                          travel_angle_degrees=TRAVEL_ANGLE_TOLERANCE_DEGREES),
                    failure_reasons=list(FAILURE_REASONS),
                    keypad_event_history='task_result.keypad_events; accepted keys with task step and elapsed seconds; '
                                         'keypad_event_count indexes this history, including any pre-recording input',
                    time_limit=self.config.time_limit, replay_comparison_fields=list(REPLAY_FIELDS),
                    object_pose_paths=list(self._paths[:-1]),
                    articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in self._robots},
                    password=self.config.password, password_submission='confirm', success_angle_degrees=self.config.success_angle_degrees,
                    door_success_angle_degrees=self.config.door_success_angle_degrees,
                    button_press_depth_m=self.config.button_press_depth_m,
                    button_release_depth_m=self.config.button_release_depth_m,
                    success_condition='keypad_then_clockwise_quarter_turn_then_door_at_least',
                    clockwise_view='looking at the front of the safe', reset_index=self.reset_index)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(fixed_initial_poses={p: self.initial_poses[p].tolist() for p in self._paths})

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Invalid safe-unlocking reset recipe')
        fixed = recipe['fixed_initial_poses']
        if not isinstance(fixed, dict) or set(fixed) != set(expected['fixed_initial_poses']):
            raise ValueError('Reset recipe must preserve all authored safe frames')
        for path, initial in expected['fixed_initial_poses'].items():
            if not np.allclose(checked_pose(fixed[path]), initial, rtol=0, atol=1e-7):
                raise ValueError(f'Reset recipe changes the authored frame: {path}')
        return self.reset()

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed,
                                     unsupported='Open-safe uses a fixed cabinet; randomization is not supported')

    def update_playback_visuals(self, fields):
        self._indicator.set_enabled(bool(fields['unlocked']))

    def close(self):
        self.runtime.before_render_callbacks.pop('safe_unlock_indicator', None)
        self._indicator.close()
        if self._visibility_aid is not None:
            self._visibility_aid.close()
            self._visibility_aid = None
        if self.tactile is not None:
            self.tactile.close()
        self._closed = True
