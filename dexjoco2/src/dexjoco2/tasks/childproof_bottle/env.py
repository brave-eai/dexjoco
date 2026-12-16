"""Task environment: lifecycle, component orchestration and episode interface."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS

import math
import numpy as np
import time
from dataclasses import replace
from dexjoco2.tasks.common.lifecycle import close_task
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, configure_layout, layout_for
from dexjoco2.control.actions import SIDES
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from scipy.spatial.transform import Rotation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS, DATA_FIELDS, FAILURE_REASONS
from .config import ChildproofBottleConfig, MECHANISM
from .geometry import angle_increment, checked_pose, relative_twist, rotation
from .mechanism import (GuideProjection, RotationBrake, collider_points, measure_opening,
                        read_pressure, read_cap_contacts, release_guide, set_latch, turn_resistance_limit)
from .state import BottleTaskState


class ChildproofBottleEnv:
    task_name = 'childproof_bottle'
    replay_geometry_fields = FIELDS

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, Sdf, Usd, UsdPhysics, PhysxSchema
        self.runtime, self.config = runtime, config or ChildproofBottleConfig()
        from dexjoco2.randomization.physics import bind_physics_config
        bind_physics_config(self, runtime)
        self.rng = np.random.default_rng(self.config.seed)
        self.reset_index = -1
        self._generation, self._was_stopped, self._closed = -1, False, False
        self._reset_object_poses = None
        self._paths = (self.config.bottle_path, self.config.cap_path)
        stage = runtime.stage
        for path in self._paths:
            if not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Task object is not a rigid body: {path}')
        self._joint = UsdPhysics.Joint(stage.GetPrimAtPath(self.config.joint_path))
        if (not self._joint or list(self._joint.GetBody0Rel().GetTargets()) != [Sdf.Path(self.config.bottle_path)]
                or list(self._joint.GetBody1Rel().GetTargets()) != [Sdf.Path(self.config.cap_path)]):
            raise ValueError('Bottle latch must connect bottle body0 to cap body1')
        if self._joint.GetPrim().GetAttribute('dexjoco2:resetJointEnabled').Get() is not True:
            raise ValueError('Bottle scene must declare the locked joint reset state')
        self._guide = UsdPhysics.Joint(stage.GetPrimAtPath(self.config.guide_path))
        if (not self._guide or self._guide.GetPrim().GetAttribute('dexjoco2:resetJointEnabled').Get() is not True
                or self._guide.GetBody0Rel().GetTargets() != self._joint.GetBody0Rel().GetTargets()
                or self._guide.GetBody1Rel().GetTargets() != self._joint.GetBody1Rel().GetTargets()):
            raise ValueError('Bottle neck guide must connect the same bodies and declare its reset state')
        self._cap_anchor = np.asarray(self._joint.GetLocalPos1Attr().Get(), dtype=float)
        self._rotation_brake = RotationBrake(stage, self._guide,
                                             stage.GetPrimAtPath(self.config.cap_path), self.config)
        if not stage.GetPrimAtPath(self.config.cap_path).HasAPI(PhysxSchema.PhysxContactReportAPI):
            raise ValueError('Cap requires PhysxContactReportAPI before physics initialization')
        self._physics = get_physx_simulation_interface()
        self._press_ids = set()
        press_paths = set(self.config.press_collider_paths)
        for robot in runtime.robots.values():
            for path in robot._articulation_view._physics_view.link_paths[0]:
                if path.rsplit('/', 1)[-1].startswith(('right_', 'left_')):
                    press_paths.update(str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(path))
                                       if p.HasAPI(UsdPhysics.CollisionAPI))
        for path in press_paths:
            if not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f'Pressure source is not a collider: {path}')
            self._press_ids.add(PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path)))
        self._pressure_paths = tuple(sorted(press_paths))
        def collider_ids(path):
            return {PhysicsSchemaTools.sdfPathToInt(p.GetPath())
                    for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.CollisionAPI)}
        self._cap_ids, self._bottle_ids = collider_ids(self.config.cap_path), collider_ids(self.config.bottle_path)
        cap_colliders = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(self.config.cap_path))
                         if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetName().startswith('SmoothSkirt_')]
        neck_colliders = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(self.config.bottle_path))
                          if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetName().startswith('SmoothNeck_')]
        self._skirt_points = collider_points(stage, cap_colliders, self.config.cap_path)
        self._rim_z = float(collider_points(stage, neck_colliders, self.config.bottle_path)[:, 2].max())
        self._set_unlocked(False)
        self.state = BottleTaskState(self.config)
        self.tactile = None
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
        self.sync()

    def _set_unlocked(self, unlocked):
        set_latch(self.runtime.stage, self._joint, self._guide, unlocked)

    def _release_guide(self):
        release_guide(self.runtime.stage, self._guide)

    def _pose(self, path):
        return read_object_pose(self.objects[path], path)

    def _rebuild(self):
        self.reset_index += 1
        self.objects = {path: obj for obj in self.runtime.objects for path in obj.prim_paths if path in self._paths}
        if set(self.objects) != set(self._paths) or any(len(o.prim_paths) != 1 for o in self.objects.values()):
            raise ValueError('SceneRuntime must register the two independent bottle bodies')
        self._set_unlocked(False)
        poses = {}
        for path, obj in self.objects.items():
            default = obj.get_default_state()
            poses[path] = np.concatenate((default.positions[0], default.orientations[0])).copy()
        if self._reset_object_poses is not None:
            poses = {p: checked_pose(self._reset_object_poses[p]) for p in self._paths}
        elif self.config.randomize_objects and layout_for(self) is None:
            pivot = poses[self.config.bottle_path][:3].copy()
            shift = np.r_[self.rng.uniform(-.025, .025, 2), 0.]
            yaw = Rotation.from_euler('z', self.rng.uniform(-10, 10), degrees=True)
            for pose in poses.values():
                q = (yaw * rotation(pose)).as_quat()
                pose[:3] = pivot + shift + yaw.apply(pose[:3] - pivot)
                pose[3:] = q[[3, 0, 1, 2]]
        self.initial_poses = {p: v.copy() for p, v in poses.items()}
        for path, pose in poses.items():
            self.objects[path].set_world_poses(pose[None, :3], pose[None, 3:])
            self.objects[path].set_velocities(np.zeros((1, 6)))
        self._robots = bind_robots(self.runtime.robots.values())
        self._clear()
        self._guide_projection = GuideProjection(
            self.objects[self.config.bottle_path], self.objects[self.config.cap_path],
            self._cap_anchor, self._closed_offset, self._reference)
        self._rotation_brake.set_limit(self.config.free_turn_torque_nm)
        self._rotation_brake.set_guided(True)
        self._generation = self.runtime.reset_generation
        self.runtime.sync_render_pose()
        # Request friction-anchor reporting before the first physics step,
        # including runs with tactile sensors disabled.
        self._physics.get_full_contact_report()

    def _clear(self):
        self.state = BottleTaskState(self.config)
        if hasattr(self, 'initial_poses'):
            body, cap = (self.initial_poses[p] for p in self._paths)
            self._reference = rotation(body).inv() * rotation(cap)
            self._closed_offset = rotation(body).inv().apply(
                cap[:3] + rotation(cap).apply(self._cap_anchor) - body[:3])
        self._previous_angle = 0.

    def sync(self):
        if self._closed:
            raise RuntimeError('Bottle environment is closed')
        stopped = self.runtime.world.is_stopped()
        if stopped:
            if not self._was_stopped:
                self._set_unlocked(False)
                self._clear()
        elif self._generation != self.runtime.reset_generation:
            self._rebuild()
        self._was_stopped = stopped
        if self.tactile is not None:
            self.tactile.sync()

    def _read_pressure(self, report, body, dt):
        return read_pressure(report, body, dt, self._cap_ids, self._press_ids)

    def _measure_geometry(self, body, cap):
        return measure_opening(body, cap, self._cap_anchor, self._closed_offset, self._skirt_points, self._rim_z)

    def _update_rotation_resistance(self):
        body = self._pose(self.config.bottle_path)
        axis = rotation(body).apply([0., 0., 1.])
        wb = self.objects[self.config.bottle_path].get_velocities()[0, 3:]
        wc = self.objects[self.config.cap_path].get_velocities()[0, 3:]
        limit = turn_resistance_limit(self.config, guided=self.state.guide_enabled,
                                     unlocked=self.state.unlocked, engaged=self.state.clutch_engaged,
                                     speed_rad_s=float(axis @ (wc - wb)))
        self._rotation_brake.set_limit(limit)
        self._rotation_brake.set_guided(self.state.guide_enabled)
        self.state.turn_resistance_limit_nm = limit

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None

        def control(runtime):
            nonlocal started
            self.sync()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)
            self._update_rotation_resistance()

        def stabilize(runtime):
            if self.state.guide_enabled:
                position, angle = self._guide_projection.apply(self.state.unlocked)
                self.state.guide_position_correction_max_m = max(self.state.guide_position_correction_max_m, position)
                self.state.guide_angle_correction_max_rad = max(self.state.guide_angle_correction_max_rad, angle)

        self.runtime.update(render=render, before_step=control, after_step=stabilize, timings=timings)
        self.sync()
        if started is not None:
            sensor_start = time.perf_counter()
            dt = self.runtime.world.current_time - started
            body, cap = (self._pose(p) for p in self._paths)
            angle = relative_twist(body, cap, self._reference)
            change = angle_increment(self._previous_angle, angle)
            self._previous_angle = angle  # Even when unloaded: no retroactive credit.
            report = self._physics.get_full_contact_report()
            force = self._read_pressure(report, body, dt)
            lift, clearance = self._measure_geometry(body, cap)
            was_unlocked = self.state.unlocked
            was_guided = self.state.guide_enabled
            held, environment_contact = read_cap_contacts(report, self._cap_ids, self._press_ids, self._bottle_ids)
            center = cap[:3] + rotation(cap).apply(self._guide_projection.cap_com)
            self.state.advance(dt, force, change, lift, clearance, cap_held=held,
                               cap_height_m=float(center[2]), cap_environment_contact=environment_contact)
            if self.state.unlocked and not was_unlocked:
                self._set_unlocked(True)
            if was_guided and not self.state.guide_enabled:
                self._release_guide()
            if timings is not None:
                timings['task_s'] = timings.get('task_s', 0.) + time.perf_counter() - sensor_start
            sensor_start = time.perf_counter()
            if self.tactile is not None:
                self.tactile.update(report)
            if timings is not None:
                elapsed = time.perf_counter() - sensor_start
                timings['tactile_s'] = timings.get('tactile_s', 0.) + elapsed
                timings['tactile_max_s'] = max(timings.get('tactile_max_s', 0.), elapsed)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        if set(self._robots) != set(SIDES):
            raise ValueError('Collection observations require both Panda-Sharpa robots')
        robot = read_robot_observation(self._robots)
        obs = dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                   bottle_ori_pose=self.initial_poses[self.config.bottle_path].copy(),
                   cap_ori_pose=self.initial_poses[self.config.cap_path].copy()),
                   robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
                   object_pose=np.stack([self._pose(p) for p in self._paths]),
                   object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self._paths]))
        obs.update({name: np.asarray(getattr(self.state, name), dtype=field.dtype)[()]
                    for name, field in DATA_FIELDS.items()})
        if self.tactile is not None:
            obs.update(self.tactile.read())
        return obs

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, failure_reason=s.failure_reason, status=s.status,
                    **{name: getattr(s, name) for name in DATA_FIELDS},
                    pressing=s.pressing, angle_delta_rad=s.angle_delta_rad,
                    joint_enabled=bool(self._joint.GetJointEnabledAttr().Get()),
                    accumulated_angle_degrees=math.degrees(s.accumulated_angle_rad),
                    elapsed=s.elapsed, task_steps=s.steps, reset_generation=self.runtime.reset_generation,
                    end_reason=s.failure_reason if s.failed else 'success' if s.succeed else 'time_limit' if s.truncated else '')

    def step(self, *, before_step=None, render=False, timings=None):
        previous, was_done = self.state, self.state.done
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not was_done))
        return self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info

    def reset(self, *, object_poses=None):
        if object_poses is not None:
            if set(object_poses) != set(self._paths):
                raise ValueError('Reset object paths differ from task')
            object_poses = {p: checked_pose(v) for p, v in object_poses.items()}
            # Joint anchor positions and axes must coincide at a closed reset.
            body, cap = (object_poses[p] for p in self._paths)
            a = body[:3] + rotation(body).apply(self._joint.GetLocalPos0Attr().Get())
            b = cap[:3] + rotation(cap).apply(self._joint.GetLocalPos1Attr().Get())
            if np.linalg.norm(a - b) > 1e-5 or np.dot(rotation(body).apply([0, 0, 1]), rotation(cap).apply([0, 0, 1])) < 1 - 1e-6:
                raise ValueError('Reset poses must align the closed bottle latch')
        self._set_unlocked(False)
        self._reset_object_poses = object_poses
        try:
            self.runtime.reset()
            self.sync()
        finally:
            self._reset_object_poses = None
        return self.observe(), self.info()

    def set_object_randomization(self, enabled, seed=0):
        if configure_layout(self, enabled, seed):
            return
        self.config = replace(self.config, randomize_objects=enabled, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.reset_index = -1
        return self.reset()

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        body = self.initial_poses[self.config.bottle_path]
        return body[:3] + rotation(body).apply([0, 0, self._rim_z])

    def collection_status(self):
        s, c = self.state, self.config
        angle = math.degrees(s.accumulated_angle_rad)
        progress = np.clip(angle / c.unlock_angle_degrees, 0, 1) * 100
        clutch = 'ENGAGED' if s.clutch_engaged else 'FREE'
        if not s.clutch_engaged and c.engagement_duration_s > 0:
            clutch += f' ({s.engagement_elapsed_s:.2f}/{c.engagement_duration_s:g}s)'
        return (f'Press: {"OK" if s.pressing else "LOW"}  {s.press_force_n:.1f}/{c.press_force_n:g} N | Clutch: {clutch}\n'
                f'Valid CCW turn: {angle:.1f}/{c.unlock_angle_degrees:g} deg ({progress:.0f}%) | dRel {math.degrees(s.angle_delta_rad):+.2f} deg/step | {s.status}\n'
                f'Lift {s.lift_m * 1000:.1f}/{c.open_lift_m * 1000:g} mm | '
                f'Clearance {s.clearance_m * 1000:.1f} mm | Hold {s.open_duration:.2f}/{c.success_duration:g} s')

    @with_replay_geometry
    def collection_metadata(self):
        c = self.config
        return dict(task_name=self.task_name,
                    mechanism=MECHANISM,
                    guide_stabilization='cylindrical_pose_and_com_velocity',
                    turn_resistance=dict(model='bounded_zero_velocity_drive',
                        free_torque_nm=c.free_turn_torque_nm, breakaway_torque_nm=c.breakaway_torque_nm,
                        running_torque_nm=c.running_torque_nm, unlocked_torque_nm=c.unlocked_turn_torque_nm,
                        damping_nms=c.turn_brake_damping_nms, slip_speed_rad_s=c.turn_slip_speed_rad_s,
                        detached_angular_damping_per_s=c.detached_angular_damping_per_s),
                    replay_comparison_fields=list(DATA_FIELDS),
                    object_pose_paths=list(self._paths),
                    articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES},
                    press_force_n=c.press_force_n, release_force_n=c.release_force_n,
                    engagement_duration_s=c.engagement_duration_s, unlock_angle_degrees=c.unlock_angle_degrees,
                    drop_grace_s=c.drop_grace_s, drop_distance_m=c.drop_distance_m,
                    failure_reasons=list(FAILURE_REASONS),
                    rotation_gate='qualified clutch and current pressure >= release threshold; unload releases immediately',
                    open_lift_m=c.open_lift_m, success_duration=c.success_duration, time_limit=c.time_limit,
                    guide_clearance_m=c.guide_clearance_m,
                    lift_reference='cap latch anchor relative to bottle, along bottle +Z from reset',
                    clockwise_rule='signed turn only while clutch engaged; free rotation preserves progress; bounded to zero and unlock angle',
                    pressure_sources=list(self._pressure_paths),
                    pressure_measurement='net_hand_normal_and_friction_impulses_on_entire_cap_along_bottle_axis',
                    randomize_objects=c.randomize_objects, seed=c.seed, reset_index=self.reset_index)

    @with_layout_recipe
    def capture_reset_recipe(self):
        initial = BottleTaskState(self.config)
        return dict(object_poses={p: v.tolist() for p, v in self.initial_poses.items()},
                    object_velocities={p: [0.] * 6 for p in self._paths},
                    latch={name: getattr(initial, name) for name in DATA_FIELDS})

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        baseline = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(baseline):
            raise ValueError('Invalid bottle reset recipe')
        if recipe.get('latch') != baseline['latch'] or recipe.get('object_velocities') != baseline['object_velocities']:
            raise ValueError('Bottle recipe must start locked, stationary and without task history')
        return self.reset(object_poses=recipe['object_poses'])

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)
