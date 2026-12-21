"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS, validate
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.tasks.common.poses import initial_poses
import hashlib
import math
from dexjoco2.paths import resource_root
import time
import numpy as np
from dexjoco2.control.actions import SIDES
from .config import ASSET_PATH, CAMERA_PATH, MECHANISM, MicrowaveCookConfig, REPLAY_FIELDS, SCENE_PATH, BOOL_FIELDS
from .geometry import TransferGeometry, box_corners, checked_pose, has_plate_support, rotation_wxyz
from .state import MicrowaveTaskState
from .contacts import FoodContacts, DropContacts
from .mechanism import door_detent_torque
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, layout_for
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class MicrowaveCookEnv:
    task_name = 'microwave_cook'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)
    state_fields = ('tcp_pose', 'gripper_pose', 'plate_ori_pose', 'bun_ori_pose', 'target_plate_ori_pose', 'tongs_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import Usd, UsdGeom, UsdPhysics
        self.runtime, self.config = (runtime, config or MicrowaveCookConfig())
        c, stage = (self.config, runtime.stage)
        self.food_paths = (c.plate_path, c.bun_path, c.target_plate_path)
        self.tongs_bodies = tuple(c.tongs_path + '/' + arm for arm in ('LeftArm', 'RightArm'))
        self._paths = (*self.food_paths, c.microwave_path + '/Body', c.microwave_path + '/Door', c.microwave_path + '/Button', *self.tongs_bodies)
        source = Usd.Stage.Open(runtime.stage.GetRootLayer())
        self._authored_poses = {}
        for path in self._paths:
            matrix = UsdGeom.Xformable(source.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
            q = matrix.ExtractRotationQuat().GetNormalized()
            self._authored_poses[path] = np.r_[matrix.ExtractTranslation(), q.GetReal(), q.GetImaginary()]
        microwave = stage.GetPrimAtPath(c.microwave_path)
        if not microwave or not microwave.HasAPI(UsdPhysics.ArticulationRootAPI):
            raise ValueError('Microwave must be an articulation')
        for path in self._paths:
            body = stage.GetPrimAtPath(path)
            if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Missing task rigid body: {path}')
        cavity = stage.GetPrimAtPath(c.microwave_path + '/Interior')
        self.cavity_lower = np.asarray(cavity.GetAttribute('task:lower').Get(), dtype=float)
        self.cavity_upper = np.asarray(cavity.GetAttribute('task:upper').Get(), dtype=float)
        if self.cavity_lower.shape != (3,) or self.cavity_upper.shape != (3,) or (not np.isfinite([self.cavity_lower, self.cavity_upper]).all()) or (not np.all(self.cavity_lower < self.cavity_upper)):
            raise ValueError('Microwave must define finite local cavity bounds')
        from scipy.spatial import ConvexHull
        cache = UsdGeom.XformCache()
        hulls = {}
        for path in (*self.food_paths, *self.tongs_bodies):
            prim = source.GetPrimAtPath(path)
            inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
            chunks = []
            for child in Usd.PrimRange(prim):
                if child.IsA(UsdGeom.Mesh):
                    points = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get(), dtype=float)
                    matrix = np.asarray(cache.GetLocalToWorldTransform(child) * inverse)
                    chunks.append((np.c_[points, np.ones(len(points))] @ matrix)[:, :3])
            if not chunks:
                raise ValueError(f'Missing containment geometry: {path}')
            points = np.unique(np.concatenate(chunks), axis=0)
            hulls[path] = points[ConvexHull(points).vertices]
        self.containment_points = hulls
        files = [SCENE_PATH, *sorted((p for name in ('microwave', 'plate', 'bun', 'target_plate', 'food_tongs') for p in (ASSET_PATH / name).rglob('*') if p.is_file()))]
        root = resource_root()
        self._asset_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        target_plate = stage.GetPrimAtPath(c.target_plate_path)
        # Placement may use the sloped rim as well as the flat central well.
        self.target_plate_radius = float(np.linalg.norm(
            self.containment_points[c.target_plate_path][:, :2], axis=1).max())
        self.target_plate_height = float(target_plate.GetAttribute('task:supportHeight').Get())
        if not np.isfinite([self.target_plate_radius, self.target_plate_height]).all() or self.target_plate_radius <= 0 or self.target_plate_height < 0:
            raise ValueError('Target plate requires valid support geometry')
        self.plate_support_geometry = {
            path: np.array([np.linalg.norm(self.containment_points[path][:, :2], axis=1).max(), .006])
            for path in (c.plate_path, c.target_plate_path)
        }
        for path in (c.bun_path, c.target_plate_path, *self.tongs_bodies):
            if not stage.GetPrimAtPath(path).HasAPI('PhysxContactReportAPI'):
                raise ValueError(f'Missing native food contact report: {path}')
        self.contacts = FoodContacts.from_stage(stage, c)
        self.drop_contacts = DropContacts.from_stage(stage, c)
        self._physics = get_physx_simulation_interface()
        self._generation, self._was_stopped, self._closed = (-1, False, False)
        self.reset_index = -1
        self.tactile = None
        self._clear()
        if c.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=c.tactile_resolution_step, method=c.tactile_method)
        self.sync()

    def _clear(self):
        self.state = MicrowaveTaskState(self.config)
        self.contacts.clear()
        self._jaw_forces = np.zeros(2)

    def _rebuild(self):
        if layout_for(self) is not None:
            from pxr import UsdGeom
            self._authored_poses = initial_poses(self.runtime, self._authored_poses)
        from isaacsim.core.prims import RigidPrim
        self.runtime.sync_render_pose()
        self.microwave = self.runtime.mechanisms[self.config.microwave_path]
        self.tongs = self.runtime.mechanisms[self.config.tongs_path]
        self._tongs_index = list(self.tongs.dof_names).index('OpeningHinge')
        names = list(self.microwave.dof_names)
        self._joint_indices = np.array([names.index(self.config.door_joint_name), names.index(self.config.button_joint_name)])
        self.objects = {p: o for o in self.runtime.objects for p in o.prim_paths if p in self.food_paths}
        if set(self.objects) != set(self.food_paths) or any((len(o.prim_paths) != 1 for o in self.objects.values())):
            raise ValueError('SceneRuntime must register both plates and the bun as individual bodies')
        for index, path in enumerate(self._paths[len(self.food_paths):]):
            body = RigidPrim(prim_paths_expr=path, name=f'microwave_observation_{index}', reset_xform_properties=False)
            body.initialize()
            self.objects[path] = body
        self._robots = bind_robots(self.runtime.robots.values())
        if self._robots and set(self._robots) != set(SIDES):
            raise ValueError('Microwave cooking requires both Panda-Sharpa robots')
        for path in self.food_paths:
            obj = self.objects[path]
            pose = self._authored_poses[path]
            obj.set_world_poses(pose[None, :3].copy(), pose[None, 3:].copy())
            obj.set_velocities(np.zeros((1, 6)))
        self.initial_poses = {p: v.copy() for p, v in self._authored_poses.items()}
        self.initial_joints = self._joints()[0].copy()
        self.initial_tongs_joints = self._tongs_joints()[0].copy()
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def _pose(self, path):
        return read_object_pose(self.objects[path], path)

    def _joints(self):
        return (self.microwave.get_joint_positions()[self._joint_indices].astype(np.float64), self.microwave.get_joint_velocities()[self._joint_indices].astype(np.float64))

    def _tongs_joints(self):
        indices = [self._tongs_index]
        return (self.tongs.get_joint_positions()[indices].astype(np.float64),
                self.tongs.get_joint_velocities()[indices].astype(np.float64))

    @property
    def containment_points(self):
        return self._containment_points

    @containment_points.setter
    def containment_points(self, hulls):
        # Replay can replace the authored hulls with the geometry of the recording.
        self._containment_boxes = {path: box_corners(points) for path, points in hulls.items()}
        self._containment_points = hulls

    def _step_geometry(self):
        return TransferGeometry(self._pose, self.containment_points, self._containment_boxes)

    def food_inside(self, geometry=None):
        c = self.config
        if geometry is None:
            geometry = self._step_geometry()
        lower = self.cavity_lower - c.containment_tolerance_m
        upper = self.cavity_upper + c.containment_tolerance_m
        body = c.microwave_path + '/Body'
        return dict(target_plate_inside=geometry.fully_inside(c.target_plate_path, body, lower, upper),
                    bun_inside=geometry.fully_inside(c.bun_path, body, lower, upper))

    def _transfer_measurements(self, report, dt):
        c = self.config
        geometry = self._step_geometry()
        self._jaw_forces, support_force = self.contacts.update(report, dt)
        bad_bun_force, plate_force, floor_force = self.drop_contacts.update(report, dt)
        bun_velocity = self.objects[c.bun_path].get_velocities()[0]
        on_target = (has_plate_support(support_force, c.grasp_min_force_n)
                     and geometry.over_plate(c.bun_path, c.target_plate_path,
                                             self.target_plate_radius, self.target_plate_height))
        on_any_plate = (plate_force >= c.grasp_min_force_n
                        and any(geometry.over_plate(c.bun_path, path, *limits)
                                for path, limits in self.plate_support_geometry.items()))
        bun_position, _ = geometry.transform(c.bun_path)
        return dict(**self.food_inside(geometry), bun_grasped=bool(np.all(self._jaw_forces >= c.grasp_min_force_n)),
                    bun_on_plate=bool(on_any_plate),
                    bun_bad_contact=bad_bun_force >= c.grasp_min_force_n,
                    tongs_floor_contact=floor_force > 0.,
                    bun_lift_m=float(bun_position[2] - self.initial_poses[c.bun_path][2]),
                    bun_on_target_plate=bool(on_target),
                    bun_speed_m_s=float(np.linalg.norm(bun_velocity[:3])),
                    bun_angular_speed_rad_s=float(np.linalg.norm(bun_velocity[3:])),
                    tongs_outside=all(geometry.outside_cavity(path, c.microwave_path + '/Body',
                                                             self.cavity_lower, self.cavity_upper)
                                      for path in self.tongs_bodies))

    def sync(self):
        if self._closed:
            raise RuntimeError('Microwave environment is closed')
        stopped = self.runtime.world.is_stopped()
        if stopped:
            if not self._was_stopped:
                self._clear()
        elif self._generation != self.runtime.reset_generation:
            self._rebuild()
        self._was_stopped = stopped
        if self.tactile is not None:
            self.tactile.sync()

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None

        def control(runtime):
            nonlocal started
            self.sync()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)
            q, _ = self._joints()
            # Isaac's indexed setter zeroes every other DOF's applied effort.
            # Preserve any button force supplied by a controller/test fixture.
            efforts = self.microwave.get_applied_joint_efforts().copy()
            efforts[self._joint_indices[0]] = door_detent_torque(q[0], self.config)
            self.microwave.set_joint_efforts(efforts)

        def after_step(runtime):
            self.sync()
            if started is not None and (not self.runtime.world.is_stopped()):
                dt = self.runtime.world.current_time - started
                if dt > 0:
                    q, _ = self._joints()
                    report = self._physics.get_full_contact_report()
                    self.state.advance(dt, **self._transfer_measurements(report, dt),
                                       door_angle_degrees=math.degrees(q[0]), button_travel_m=q[1])
                    if self.tactile is not None:
                        begin = time.perf_counter()
                        self.tactile.update(report)
                        if timings is not None:
                            elapsed = time.perf_counter() - begin
                            timings['tactile_s'] = timings.get('tactile_s', 0) + elapsed
                            timings['tactile_max_s'] = max(timings.get('tactile_max_s', 0), elapsed)
        self.runtime.update(render=render, before_step=control, timings=timings, after_step=after_step)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        robot = read_robot_observation(self._robots, allow_missing=True)
        q, qd = self._joints()
        s = self.state
        tq, tqd = self._tongs_joints()
        state = dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                     plate_ori_pose=self.initial_poses[self.config.plate_path].copy(),
                     bun_ori_pose=self.initial_poses[self.config.bun_path].copy(),
                     target_plate_ori_pose=self.initial_poses[self.config.target_plate_path].copy(),
                     tongs_ori_pose=self.initial_poses[self.tongs_bodies[0]].copy())
        observation = dict(state=state, door_angle_degrees=np.array([math.degrees(q[0])]),
                           button_travel=q[1:2], button_press_count=np.int64(s.button_press_count),
                           bun_lift_m=np.float64(s.bun_lift_m), placement_hold=np.float64(s.placement_hold),
                           jaw_forces=self._jaw_forces.copy(),
                           failure_code=np.int64(s.failure_code),
                           bun_off_plate_rest_s=np.float64(s.bun_off_plate_rest_s),
                           bun_bad_contact_s=np.float64(s.bun_bad_contact_s),
                           microwave_joint_position=q, microwave_joint_velocity=qd,
                           tongs_joint_position=tq, tongs_joint_velocity=tqd,
                           object_pose=np.stack([self._pose(p) for p in self._paths]),
                           object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self._paths]),
                           robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
                           **{name: np.bool_(getattr(s, name)) for name in BOOL_FIELDS})
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failure_code=s.failure_code, door_angle_degrees=s.door_angle_degrees,
                    button_travel_m=s.button_travel_m, button_press_count=s.button_press_count,
                    bun_lift_m=s.bun_lift_m, placement_hold=s.placement_hold,
                    jaw_forces=self._jaw_forces.tolist(), elapsed=s.elapsed, task_steps=s.steps,
                    status=s.status, end_reason={1: 'bun_rested_outside_plates', 2: 'tongs_on_floor', 3: 'bun_forbidden_contact'}[s.failure_code] if s.failed else 'success' if s.succeed else 'time_limit' if s.truncated else '',
                    reset_generation=self.runtime.reset_generation,
                    **{name: bool(getattr(s, name)) for name in BOOL_FIELDS})

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = (self.state, self.state.done)
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not done))
        return (self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info)

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(layout='authored', initial_poses={p: v.tolist() for p, v in self.initial_poses.items()}, initial_joint_positions=self.initial_joints.tolist(), initial_tongs_joint_positions=self.initial_tongs_joints.tolist())

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported microwave reset recipe')
        for key in ('layout',):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported reset recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(self.initial_poses):
            raise ValueError('Reset recipe must preserve the authored object frames')
        for path, pose in poses.items():
            if not np.allclose(checked_pose(pose), self.initial_poses[path], rtol=0, atol=1e-07):
                raise ValueError(f'Reset recipe changes the authored pose: {path}: {pose} vs {self.initial_poses[path].tolist()}')
        q = np.asarray(recipe['initial_joint_positions'], dtype=float)
        if q.shape != (2,) or not np.isfinite(q).all() or (not np.allclose(q, self.initial_joints, rtol=0, atol=1e-07)):
            raise ValueError('Reset recipe changes the authored joint state')
        tq = np.asarray(recipe['initial_tongs_joint_positions'], dtype=float)
        if tq.shape != (1,) or not np.isfinite(tq).all() or not np.allclose(tq, self.initial_tongs_joints, rtol=0, atol=1e-7):
            raise ValueError('Reset recipe changes the authored tongs state')
        return self.reset()

    def collection_camera_path(self):
        return CAMERA_PATH

    def collection_camera_target(self):
        body = self.initial_poses[self.config.microwave_path + '/Body']
        return body[:3] + rotation_wxyz(body[3:]) @ ((self.cavity_lower + self.cavity_upper) / 2)

    def collection_status(self):
        s = self.state
        return f'{s.status}; gripped={s.bun_lifted_with_tongs}, on_plate={s.bun_on_target_plate}, door={s.door_angle_degrees:.1f}deg, presses={s.button_press_count}'

    @with_replay_geometry
    def collection_metadata(self):
        c = self.config
        parameters = ('door_closed_degrees', 'door_detent_torque_nm', 'door_detent_release_degrees',
                      'button_press_depth_m', 'button_release_depth_m', 'containment_tolerance_m',
                      'grasp_min_force_n', 'lift_height_m', 'placement_hold_s', 'placement_max_speed_m_s',
                      'bun_pickup_height_m', 'bun_rest_hold_s', 'bun_bad_contact_hold_s',
                      'bun_rest_max_speed_m_s', 'bun_rest_max_angular_speed_rad_s')
        return dict(task_name=self.task_name, mechanism=MECHANISM, mechanism_asset_sha256=dict(self._asset_hashes),
                    time_limit=c.time_limit, replay_comparison_fields=list(REPLAY_FIELDS), reset_index=self.reset_index,
                    target_object_paths=[c.target_plate_path, c.bun_path], microwave_path=c.microwave_path,
                    target_plate_path=c.target_plate_path, tongs_path=c.tongs_path, floor_path=c.floor_path,
                    door_angle_unit='degrees', button_travel_unit='metres',
                    microwave_joint_names=[c.door_joint_name, c.button_joint_name], microwave_joint_units=['rad', 'm'],
                    tongs_joint_names=['OpeningHinge'], object_pose_paths=list(self._paths),
                    success_condition='two_loaded_jaws_lift_bun_THEN_release_on_inner_plate_THEN_tongs_outside_AND_door_closed_AND_new_start_press',
                    failure_code_values={'0': 'none', '1': 'bun_rested_outside_plates', '2': 'tongs_on_floor',
                                         '3': 'bun_forbidden_contact'},
                    articulation_joint_names={side: list(v[0].dof_names) for side, v in self._robots.items()},
                    **{name: getattr(c, name) for name in parameters})



    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)
