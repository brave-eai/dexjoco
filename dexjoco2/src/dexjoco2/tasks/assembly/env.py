"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS
import time
import numpy as np
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.control.actions import SIDES
from .config import AssemblyConfig, MECHANISM, REPLAY_DIFFERENCE_FIELDS, REPLAY_FIELDS
from .geometry import InsertionGeometry, checked_pose, rotation_wxyz
from .state import AssemblyTaskState
from .randomization import WORK_SURFACE
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_difference, report_replay_fields

class AssemblyEnv:
    task_name = 'assembly'
    replay_geometry_fields = FIELDS
    state_fields = ('tcp_pose', 'gripper_pose', 'workpiece_ori_pose', 'rod_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics
        self.runtime, self.config = (runtime, config or AssemblyConfig())
        c, stage = (self.config, runtime.stage)
        self.paths = (c.workpiece_path, c.rod_path)
        self.contact_paths = (c.rod_path, c.workpiece_path + '/BottomContact')
        cache = UsdGeom.XformCache()
        for path in self.paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.GetAttribute('physics:kinematicEnabled').Get() or (prim.GetAttribute('physics:rigidBodyEnabled').Get() is False):
                raise ValueError(f'Task object must be a dynamic rigid body: {path}')
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))[:3, :3]
            if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-07, rtol=0) or np.linalg.det(matrix) < 0:
                raise ValueError(f'Task object must have unit scale: {path}')
            if not prim.HasAPI('PhysxContactReportAPI'):
                raise ValueError(f'Contact reports must be authored before physics initialization: {path}')
        # Only the convex hull vertices can be lowest, including when an object is tilted.
        from scipy.spatial import ConvexHull
        self._clearance_vertices = {}
        for path in self.paths:
            mesh = UsdGeom.Mesh.Get(stage, path + '/Visuals/Body')
            if not mesh:
                raise ValueError(f'Missing assembly body geometry: {path}')
            vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError(f'Invalid assembly body vertices: {path}')
            relative, _ = cache.ComputeRelativeTransform(mesh.GetPrim(), stage.GetPrimAtPath(path))
            transform = np.asarray(relative)
            self._clearance_vertices[path] = vertices[ConvexHull(vertices).vertices] @ transform[:3, :3] + transform[3, :3]
        rod, floor = (stage.GetPrimAtPath(path) for path in self.contact_paths)

        def collider_enabled(prim):
            return (prim and prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())

        if not collider_enabled(floor) or not any(collider_enabled(p) for p in Usd.PrimRange(rod)):
            raise ValueError(f'Missing active rod or bore floor collision: {self.contact_paths}')

        def dimension(path, name):
            value = stage.GetPrimAtPath(path).GetAttribute('assembly:' + name).Get()
            if value is None:
                raise ValueError(f'Missing asset dimension: {path} assembly:{name}')
            return float(value)
        self.geometry = InsertionGeometry(dimension(c.rod_path, 'radius'), dimension(c.rod_path, 'length'), dimension(c.workpiece_path, 'boreRadius'), dimension(c.workpiece_path, 'boreEntrance'), dimension(c.workpiece_path, 'boreBottom'))
        if c.depth_tolerance >= (self.geometry.bore_entrance - self.geometry.bore_bottom) / 2:
            raise ValueError('Depth tolerance is too large to distinguish a seated rod')
        self._rod_actor, self._floor_collider = (PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
                                                 for path in self.contact_paths)
        self._lost_event = ContactEventType.CONTACT_LOST
        self._physics = get_physx_simulation_interface()
        self._reset_poses = None
        self.reset_index = -1
        self._closed, self._was_stopped, self._generation = (False, False, -1)
        self._clear()
        self.tactile = None
        if c.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=c.tactile_resolution_step, method=c.tactile_method)
        self.sync()

    def _clear(self):
        self.state = AssemblyTaskState(self.config)
        self._loaded_rod_colliders = set()
        self._clearances = dict.fromkeys(self.paths, 0.)
        self._measurement = dict(aligned=False, insertion_depth=0.0, bottom_error=0.0, lateral_error=0.0, angle_error_degrees=0.0)

    def _rebuild(self):
        from pxr import Usd, UsdGeom
        surface, = WORK_SURFACE.surfaces
        worktop = self.runtime.stage.GetPrimAtPath(surface.surface)
        if not worktop:
            raise ValueError(f'Missing assembly worktop: {surface.surface}')
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(worktop).ComputeAlignedRange()
        self._table_height = float(bounds.GetMax()[2])
        if bounds.IsEmpty() or not np.isfinite(self._table_height):
            raise ValueError('Invalid assembly worktop bounds')
        self.objects = {}
        for obj in self.runtime.objects:
            for path in obj.prim_paths:
                if path in self.paths:
                    if len(obj.prim_paths) != 1:
                        raise ValueError('Task views must contain one body')
                    self.objects[path] = obj
        if set(self.objects) != set(self.paths):
            raise ValueError('SceneRuntime must register the workpiece and rod')
        self.initial_poses = {}
        for path in self.paths:
            obj = self.objects[path]
            default = obj.get_default_state()
            positions, orientations = (np.asarray(default.positions).copy(), np.asarray(default.orientations).copy())
            if self._reset_poses is not None:
                pose = self._reset_poses[path]
                positions, orientations = pose[None, :3], pose[None, 3:]
            obj.set_world_poses(positions, orientations)
            obj.set_velocities(np.zeros((1, 6)))
            self.initial_poses[path] = np.r_[positions[0], orientations[0]]
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.sync_render_pose()
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('Assembly requires both Panda-Sharpa robots')
        self._clear()
        self._measure()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('Assembly environment is closed')
        stopped = self.runtime.world.is_stopped()
        if stopped:
            if not self._was_stopped:
                self._clear()
        elif self._generation != self.runtime.reset_generation:
            self._rebuild()
        self._was_stopped = stopped
        if self.tactile is not None:
            self.tactile.sync()

    def _pose(self, path):
        return read_object_pose(self.objects[path], path)

    def _measure(self):
        poses = {path: self._pose(path) for path in self.paths}
        self._measurement = self.geometry.sample(poses[self.config.rod_path], poses[self.config.workpiece_path], self.config)
        for path, pose in poses.items():
            world_z = rotation_wxyz(pose[3:])[2]
            self._clearances[path] = float(pose[2] - self._table_height + np.min(self._clearance_vertices[path] @ world_z))

    def _read_contact(self, headers, contacts):
        for header in headers:
            if header.actor0 == self._rod_actor and header.collider1 == self._floor_collider:
                rod_collider = header.collider0
            elif header.actor1 == self._rod_actor and header.collider0 == self._floor_collider:
                rod_collider = header.collider1
            else:
                continue
            start = header.contact_data_offset
            samples = contacts[start:start + header.num_contact_data]
            if header.type != self._lost_event and any(np.dot(p.impulse, p.normal) > 0 for p in samples):
                self._loaded_rod_colliders.add(rod_collider)
            else:
                self._loaded_rod_colliders.discard(rod_collider)
        # Sleeping pairs may produce no header. Each active sector lasts until
        # its own zero-load or lost report; one sector cannot clear another.
        return bool(self._loaded_rod_colliders)

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None

        def control(runtime):
            nonlocal started
            self.sync()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)

        def after_step(runtime):
            self.sync()
            if started is not None and (not self.runtime.world.is_stopped()):
                dt = self.runtime.world.current_time - started
                if dt > 0:
                    report = self._physics.get_full_contact_report() if self.tactile is not None else self._physics.get_contact_report()
                    supported = self._read_contact(report[0], report[1])
                    self._measure()
                    self.state.advance(dt, bottom_contact=supported, aligned=self._measurement['aligned'],
                                       both_lifted=min(self._clearances.values()) >= self.config.min_table_clearance_m,
                                       insertion_depth=self._measurement['insertion_depth'])
                    if self.tactile is not None:
                        sensor_started = time.perf_counter() if timings is not None else 0
                        self.tactile.update(report)
                        if timings is not None:
                            elapsed = time.perf_counter() - sensor_started
                            timings['tactile_s'] = timings.get('tactile_s', 0) + elapsed
                            timings['tactile_max_s'] = max(timings.get('tactile_max_s', 0), elapsed)
        self.runtime.update(render=render, before_step=control, timings=timings, after_step=after_step)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        robot = read_robot_observation(self._robots, allow_missing=True)
        observation = dict(
            state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                       workpiece_ori_pose=self.initial_poses[self.config.workpiece_path].copy(),
                       rod_ori_pose=self.initial_poses[self.config.rod_path].copy()),
            robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
            object_pose=np.stack([self._pose(p) for p in self.paths]),
            object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.paths]),
            bottom_contact=np.bool_(self.state.bottom_contact),
            contact_duration=np.float64(self.state.contact_duration),
            **{k: np.float64(v) for k, v in self._measurement.items() if k != 'aligned'})
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, elapsed=s.elapsed, task_steps=s.steps, status=s.status, bottom_contact=s.bottom_contact, contact_duration=s.contact_duration, end_reason='success' if s.succeed else 'time_limit' if s.truncated else '', reset_generation=self.runtime.reset_generation, airborne_insertion_ready=s.airborne_insertion_ready,
                    workpiece_clearance_m=self._clearances[self.config.workpiece_path],
                    rod_clearance_m=self._clearances[self.config.rod_path], **self._measurement)

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = (self.state, self.state.done)
        info = self.update(before_step=before_step, render=render, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not done))
        return (self.observe(), reward, self.state.succeed, self.state.truncated, info)

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(task=self.task_name, layout='authored', initial_poses={p: v.tolist() for p, v in self.initial_poses.items()})

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported assembly reset recipe')
        if recipe['task'] != self.task_name or not isinstance(recipe['layout'], str) or not recipe['layout']:
            raise ValueError('Invalid assembly reset task or layout')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(self.paths):
            raise ValueError('Reset recipe must preserve both object frames')
        checked = {path: checked_pose(pose) for path, pose in poses.items()}
        if recipe['layout'] != expected['layout']:
            report_difference('reset.task.layout', recipe['layout'], expected['layout'])
        for path, pose in checked.items():
            authored = expected['initial_poses'][path]
            if not np.allclose(pose, authored, atol=1e-7, rtol=0):
                report_difference('reset.task.initial_poses.' + path, pose.tolist(), authored)
        self._reset_poses = checked
        try:
            return self.reset()
        finally:
            self._reset_poses = None

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        pose = self.initial_poses[self.config.workpiece_path]
        return pose[:3] + rotation_wxyz(pose[3:]) @ np.array([0.0, 0.0, self.geometry.bore_entrance])

    def collection_status(self):
        c = self.config
        return (f"{self.state.status}; table clearance (rod/socket) "
                f"{self._clearances[c.rod_path] * 1000:.1f}/{self._clearances[c.workpiece_path] * 1000:.1f} mm; "
                f"depth {self._measurement['insertion_depth'] * 1000:.1f} mm; "
                f"airborne hold {self.state.contact_duration:.2f}/{c.success_duration:.2f}s")

    @with_replay_geometry
    def collection_metadata(self):
        return dict(
            task_name=self.task_name, mechanism=MECHANISM, reset_index=self.reset_index,
            replay_comparison_fields=list(REPLAY_FIELDS), object_pose_paths=list(self.paths),
            articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES},
            contact_pair=list(self.contact_paths), success_duration=self.config.success_duration,
            time_limit=self.config.time_limit,
            insertion_tolerances=dict(depth=self.config.depth_tolerance,
                lateral=self.geometry.bore_radius - self.geometry.rod_radius,
                radial_contact=self.config.radial_contact_tolerance, angle_degrees=self.config.angle_tolerance_degrees),
            min_table_clearance_m=self.config.min_table_clearance_m,
            success_rule='lift both separated parts above the worktop, insert while both remain raised, then hold positive rod/bore-floor normal impulse and seated relative pose continuously for success_duration',
            insertion_orientation='either end of symmetric rod', insertion_assist=False)

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)
