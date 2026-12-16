"""Task environment: lifecycle, component orchestration and episode interface."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS

import math
import numpy as np
import time
from dataclasses import asdict
from dexjoco2.tasks.common.lifecycle import configure_task_layout
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, layout_for
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS
from .config import BOARD, DRILL, MECHANISM, PowerScrewdrivingConfig, DATA_FIELDS, REPLAY_FIELDS
from .geometry import rotation
from .mechanism import drill_joint_state, read_contacts, socket_geometry_from_stage, write_screw_pose
from .state import PowerScrewdrivingState


class PowerScrewdrivingEnv:
    task_name = 'power_screwdriving'
    replay_geometry_fields = FIELDS
    paths = (BOARD + '/Board', BOARD + '/Screw',
             DRILL + '/Body', DRILL + '/Spindle', DRILL + '/Trigger')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, Sdf, Usd, UsdPhysics
        self.runtime, self.config = runtime, config or PowerScrewdrivingConfig()
        self._physics = get_physx_simulation_interface()
        self._lost = ContactEventType.CONTACT_LOST
        self._id = lambda path: PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
        self._tip_ids = {self._id(DRILL + '/Spindle/' + n) for n in
                         ('SocketBase', *(f'SocketWall_{i}' for i in range(6)), *(f'SocketLead_{i}' for i in range(6)))}
        self._head_id = self._id(BOARD + '/Screw/HeadCollision')
        stage = runtime.stage
        self.geometry = socket_geometry_from_stage(stage, DRILL)
        self._trigger_rest_x = float(UsdPhysics.PrismaticJoint(
            stage.GetPrimAtPath(DRILL + '/TriggerJoint')).GetLocalPos0Attr().Get()[0])
        self.pitch = float(stage.GetPrimAtPath(BOARD).GetAttribute('thread_pitch_m_per_rev').Get())
        self.travel = float(stage.GetPrimAtPath(BOARD).GetAttribute('max_additional_insertion_m').Get())
        self.initial_tip_height = float(stage.GetPrimAtPath(BOARD).GetAttribute('initial_tip_height_m').Get())
        self._spindle = UsdPhysics.DriveAPI(stage.GetPrimAtPath(DRILL + '/SpindleJoint'), 'angular')
        for path in self.paths[:2]:
            if not UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path)).GetKinematicEnabledAttr().Get():
                raise ValueError(f'Board and screw must be kinematic: {path}')
        if any(p.IsA(UsdPhysics.Joint) for p in Usd.PrimRange(stage.GetPrimAtPath(BOARD))):
            raise ValueError('Kinematic screw must not have dynamic joints or brakes')
        for path in self.paths:
            if not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Missing task rigid body: {path}')
        self._generation, self.reset_index = -1, -1
        self._closed, self._stopped = False, False
        self.tactile = None
        self.sync()
        if self.config.enable_tactile:
            import warp as wp
            wp.init()  # Headless Kit may not have initialized Warp before torch interop.
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
            self.sync()  # Tactile initialization rebuilds physics once.
        from .visuals import ScrewVisuals
        self.visuals = ScrewVisuals(self.runtime.stage)
        self.runtime.before_render_callbacks[self.task_name] = self._prepare_visuals

    def _prepare_visuals(self):
        if self._closed:
            return
        if self.runtime.world.is_stopped():
            self.visuals.update()
        else:
            self.sync()
            self.visuals.update(self.objects)

    def _pose(self, path):
        return read_object_pose(self.objects[path], path)

    def _clear(self):
        self.state = PowerScrewdrivingState()
        self._contacts = set()
        self._target_angle = 0.
        self._last_pose_command = None
        self.measurements = dict(alignment_degrees=90., trigger_travel_m=0., insertion_m=0.,
                                 bit_lateral_error_m=0., spindle_speed_rad_s=0.,
                                 socket_depth_m=0., hex_phase_error_degrees=30., hex_fit_margin_m=0.,
                                 socket_engaged=False, socket_axis_error_degrees=90., commanded_rpm=0.)
        self._write_drives(0., 0., 0.)

    def _write_drives(self, rpm, angle, feed, *, kinematic_target=False):
        # SceneRuntime keeps the session edit target stable throughout Play/Stop.
        self._spindle.GetTargetVelocityAttr().Set(rpm * 6.)
        self._write_screw_pose(angle, feed, kinematic_target=kinematic_target)
        self.measurements['commanded_rpm'] = float(rpm)

    def _write_screw_pose(self, angle, feed, *, kinematic_target=False):
        self._last_pose_command = write_screw_pose(
            self.runtime, self.objects, self.initial_poses, angle, feed, self._last_pose_command,
            kinematic_target=kinematic_target)

    def sync(self):
        if self._closed:
            raise RuntimeError('Power screwdriving environment is closed')
        stopped = self.runtime.world.is_stopped()
        if stopped and not self._stopped:
            self._clear()
            self.runtime._stopped = True
        if not stopped and self._generation != self.runtime.reset_generation:
            from dexjoco2.control.actions import SIDES
            from dexjoco2.robots.panda_sharpa import hand_joint_names
            self.objects = {p: obj for obj in self.runtime.objects for p in obj.prim_paths if p in self.paths}
            if set(self.objects) != set(self.paths):
                raise ValueError('Missing drill or board rigid-body views')
            self.drill = self.runtime.mechanisms.get(DRILL)
            if self.drill is None:
                raise ValueError('Drill must be a floating object articulation')
            self._drill_joint_indices = np.array([list(self.drill.dof_names).index(name)
                                                 for name in ('SpindleJoint', 'TriggerJoint')])
            if not hasattr(self, 'initial_poses') or layout_for(self) is not None:
                self.initial_poses = {p: np.r_[self.objects[p].get_default_state().positions[0],
                                             self.objects[p].get_default_state().orientations[0]]
                                      for p in self.paths[:2]}
                default = self.drill.get_default_state()
                self.initial_poses[DRILL + '/Body'] = np.r_[default.position, default.orientation]
            # World.reset may settle the assembly. Restore the floating root;
            # SceneRuntime has already restored its joint positions/velocities.
            # Articulation child links must never receive independent pose writes.
            pose = self.initial_poses[DRILL + '/Body']
            self.drill.set_world_pose(position=pose[:3], orientation=pose[3:])
            self.drill.set_linear_velocity(np.zeros(3))
            self.drill.set_angular_velocity(np.zeros(3))
            for path in self.paths[:2]:
                pose = self.initial_poses[path]
                self.objects[path].set_world_poses(pose[None, :3], pose[None, 3:])
            self.runtime.sync_render_pose()
            # Child links have no independent default state. Read their FK
            # after restoring the root and the articulation's default DOFs.
            self.initial_poses.update({p: self._pose(p) for p in self.paths[3:]})
            self._robots = {}
            for side in SIDES:
                names = hand_joint_names(side)
                candidates = [r for r in self.runtime.robots.values() if set(names).issubset(r.dof_names)]
                if len(candidates) == 1:
                    r = candidates[0]
                    self._robots[side] = (r, [list(r.dof_names).index(n) for n in names],
                                          r._articulation_view.get_body_index('panda_link7'))
            self._clear()
            self._generation = self.runtime.reset_generation
            self.reset_index += 1
            self.runtime.sync_render_pose()
        self._stopped = stopped
        if self.tactile is not None:
            self.tactile.sync()

    def _measure(self):
        board, screw, body, spindle, trigger = [self._pose(p) for p in self.paths]
        rb, rd = rotation(board), rotation(body)
        axis = rd.apply([1., 0, 0])
        alignment = math.degrees(math.acos(float(np.clip(-axis @ rb.apply([0., 0., 1.]), -1, 1))))
        trigger_travel = float(self._trigger_rest_x - rd.inv().apply(trigger[:3] - body[:3])[0])
        relative = rb.inv().apply(screw[:3] - board[:3])
        velocity = self.objects[DRILL + '/Spindle'].get_velocities()[0, 3:].copy()
        velocity -= self.objects[DRILL + '/Body'].get_velocities()[0, 3:]
        self.measurements = dict(alignment_degrees=alignment, trigger_travel_m=trigger_travel,
            insertion_m=float(self.initial_tip_height - relative[2]),
            spindle_speed_rad_s=float(velocity @ axis), commanded_rpm=self.measurements.get('commanded_rpm', 0.),
            **self.geometry.measure(screw, spindle, self.state.socket_engaged))
        return bool(body[2] - self.initial_poses[DRILL + '/Body'][2] >= self.config.pickup_height_m)

    def _sense(self):
        s, c = self.state, self.config
        lifted = self._measure()
        s.picked_up |= lifted
        s.trigger_pressed = self.measurements['trigger_travel_m'] >= c.trigger_threshold_m
        s.bit_contact = bool(self._contacts)
        s.socket_engaged = bool(self.measurements['socket_engaged'])
        s.valid_operation = bool(self.ready_to_drive and s.trigger_pressed)

    @property
    def ready_to_drive(self):
        # Geometric seating is independent of trigger state and contact events.
        # A correctly seated socket can have clearance before its walls touch.
        return bool(not self.state.truncated and self.state.socket_engaged
                    and self.measurements['alignment_degrees'] <= self.config.alignment_tolerance_degrees)

    def operation_hint(self):
        s, m, g = self.state, self.measurements, self.geometry
        if s.succeed:
            return 'Success'
        if s.truncated:
            return 'Task ended'
        if self.ready_to_drive:
            return 'Driving screw' if s.trigger_pressed else 'Ready - press trigger'
        if (m['alignment_degrees'] > self.config.alignment_tolerance_degrees
                or m['socket_axis_error_degrees'] > g.max_axis_angle_degrees):
            return 'Reduce tilt'
        minimum = g.release_depth if s.socket_engaged else g.engage_depth
        tolerance = g.retained_fit_tolerance if s.socket_engaged else g.fit_tolerance
        if m['socket_depth_m'] < minimum:
            return 'Seat socket deeper'
        if m['socket_depth_m'] > g.cavity_depth + tolerance:
            return 'Withdraw socket slightly'
        if m['bit_lateral_error_m'] > (g.socket_across_flats-g.head_across_flats)/2 + tolerance:
            return 'Center socket on screw'
        return 'Align hex socket'

    def _control(self):
        self._sense()
        rpm, self._target_angle = self.state.drive(
            self.config, self.pitch, self.travel, self.runtime.world.get_physics_dt(), self._target_angle)
        self._write_drives(rpm, self._target_angle, self.state.feed_m, kinematic_target=True)

    def _read_contact(self, headers):
        read_contacts(headers, self._contacts, self._head_id, self._tip_ids, self._lost)

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None
        def control(runtime):
            nonlocal started
            self.sync()
            started = runtime.world.current_time
            if before_step:
                before_step(runtime)
            self._control()
        self.runtime.update(render=render, before_step=control, timings=timings)
        self.sync()
        if started is not None:
            dt = self.runtime.world.current_time - started
            if dt > 0:
                report = self._physics.get_full_contact_report() if self.tactile else self._physics.get_contact_report()
                self._read_contact(report[0])
                self._sense()
                s = self.state
                if not s.truncated:
                    s.advance(dt, insertion_m=self.measurements['insertion_m'], success_depth_m=self.success_depth_m, time_limit=self.config.time_limit)
                    if s.truncated:
                        self._write_drives(0., self._target_angle, s.feed_m)
                if self.tactile:
                    tick = time.perf_counter()
                    self.tactile.update(report)
                    if timings is not None:
                        timings['tactile_s'] = timings.get('tactile_s', 0.) + time.perf_counter() - tick
        return self.info()

    def info(self):
        from dataclasses import asdict
        return dict(asdict(self.state), **self.measurements, status=self.operation_hint(),
                    ready_to_drive=self.ready_to_drive,
                    screw_target_angle_rad=self._target_angle,
                    task_steps=self.state.steps, reset_generation=self.runtime.reset_generation,
                    end_reason='success' if self.state.succeed else ('time_limit' if self.state.truncated else ''))

    def observe(self):
        self.sync()
        from dexjoco2.control.actions import SIDES
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        if set(self._robots) != set(SIDES):
            raise RuntimeError('observe requires both Panda-Sharpa robots; use update for a task-only fixture')
        robot = read_robot_observation(self._robots)
        values = dict(asdict(self.state), **self.measurements)
        obs = dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                              board_ori_pose=self.initial_poses[BOARD + '/Board'].copy(),
                              drill_ori_pose=self.initial_poses[DRILL + '/Body'].copy()),
                   object_pose=np.stack([self._pose(p) for p in self.paths]),
                   object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.paths]),
                   robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
                   **{key: np.asarray(values[key], dtype=spec.dtype)[()] for key, spec in DATA_FIELDS.items()})
        if self.tactile:
            obs.update(self.tactile.read())
        return obs

    def step(self, *, before_step=None, render=False, timings=None):
        previous = self.state
        done = previous.done
        info = self.update(render=render, before_step=before_step, timings=timings)
        return self.observe(), float(self.state.succeed and (self.state is not previous or not done)), self.state.succeed, self.state.truncated, info

    def reset_physics(self):
        """Reset also works in the demo fixture, which has no robot observations."""
        self._clear()
        self.runtime.reset()
        self.sync()

    def reset(self):
        self.reset_physics()
        return self.observe(), self.info()

    def collection_camera_target(self):
        screw = self._pose(BOARD + '/Screw')
        return screw[:3] + rotation(screw).apply([0., 0., self.geometry.head_top])

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def teleop_camera_view(self):
        """Initial free detail view above/left/behind the screw, relative to ego."""
        from pxr import UsdGeom

        target = self.collection_camera_target()
        ego = UsdGeom.Camera(self.runtime.stage.GetPrimAtPath(self.collection_camera_path()))
        matrix = np.asarray(ego.ComputeLocalToWorldTransform(0))
        right, back = matrix[0, :3].copy(), matrix[2, :3].copy()
        right[2] = back[2] = 0
        right /= np.linalg.norm(right)
        back /= np.linalg.norm(back)
        eye = target - .16 * right + .18 * back + np.array([0., 0., .10])
        return dict(label='Screw detail', eye=eye, target=target)

    @property
    def success_depth_m(self):
        return self.travel - .001

    def collection_status(self):
        s, m, c = self.state, self.measurements, self.config
        aligned = (m['alignment_degrees'] <= c.alignment_tolerance_degrees
                   and m['socket_axis_error_degrees'] <= self.geometry.max_axis_angle_degrees)
        return (f'{self.operation_hint()} | Insertion {max(0., m["insertion_m"])*1000:.1f}/{self.success_depth_m*1000:.1f} mm\n'
                f'Axis {"OK" if aligned else "Adjust"} {m["alignment_degrees"]:.1f}/{c.alignment_tolerance_degrees:g} deg | '
                f'Socket {m["socket_depth_m"]*1000:.1f} mm {"Engaged" if s.socket_engaged else "Not seated"}\n'
                f'Trigger {"Pressed" if s.trigger_pressed else "Released"} '
                f'{max(0., m["trigger_travel_m"])*1000:.1f}/{c.trigger_threshold_m*1000:.1f} mm | '
                f'{m["commanded_rpm"]:g} rpm')

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, mechanism=MECHANISM,
                    task_config=asdict(self.config), time_limit=self.config.time_limit,
                    replay_comparison_fields=list(REPLAY_FIELDS),
                    object_pose_paths=list(self.paths),
                    thread_pitch_m_per_rev=self.pitch, spindle_rpm=self.config.spindle_rpm,
                    search_rpm=self.config.search_rpm, driver_type='hex_socket',
                    screw_motion='kinematic_mechanism_only', feed_source='engaged_motor_command',
                    drill_motion='floating_articulation',
                    contact_required_for_feed=False,
                    alignment_tolerance_degrees=self.config.alignment_tolerance_degrees,
                    reset_index=self.reset_index,
                    articulation_joint_names={s: list(r[0].dof_names) for s, r in self._robots.items()},
                    success_condition='measured_insertion_depth', success_depth_m=self.success_depth_m)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(task_name=self.task_name, object_poses={p: v.tolist() for p, v in self.initial_poses.items()})

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported power screwdriving reset recipe')
        for key in ('task_name',):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported power screwdriving reset recipe: {key}')
        poses = recipe['object_poses']
        if not isinstance(poses, dict) or set(poses) != set(self.paths):
            raise ValueError('Reset recipe must include all five task bodies')
        for path in self.paths:
            pose = np.asarray(poses[path], dtype=float)
            if (pose.shape != (7,) or not np.isfinite(pose).all()
                    or not np.allclose(pose, self.initial_poses[path], rtol=0, atol=1e-7)):
                raise ValueError('Power screwdriving uses fixed assembly reset poses')
        return self.reset()

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed,
                                     unsupported='Power screwdriving uses a clamped workpiece and fixed assembly reset poses')

    def update_playback_visuals(self, fields):
        self.visuals.update()  # Read recorded USD poses, not live PhysX bodies.

    def restore_playback_state(self, fields, object_pose_paths):
        """Restore root and DOFs from the current recorded body-state fields.

        StatePlayback subsequently publishes the exact recorded link geometry;
        that includes any recorded constraint error, without running dynamics.
        """
        indices = [object_pose_paths.index(DRILL + '/' + name)
                   for name in ('Body', 'Spindle', 'Trigger')]
        poses = np.asarray(fields['object_pose'])[indices]
        velocities = np.asarray(fields['object_velocity'])[indices]
        q, qd = drill_joint_state(poses, velocities, self._trigger_rest_x)
        self.drill.set_world_pose(position=poses[0, :3], orientation=poses[0, 3:])
        self.drill.set_linear_velocity(velocities[0, :3])
        self.drill.set_angular_velocity(velocities[0, 3:])
        self.drill.set_joint_positions(q, joint_indices=self._drill_joint_indices)
        self.drill.set_joint_velocities(qd, joint_indices=self._drill_joint_indices)

    def close(self):
        if self._closed:
            return
        self.runtime.before_render_callbacks.pop(self.task_name, None)
        self.visuals.close()
        if self.tactile:
            self.tactile.close()
        self._write_drives(0., self._target_angle, self.state.feed_m)
        self._closed = True
