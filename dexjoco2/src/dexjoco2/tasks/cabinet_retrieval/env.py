"""Task environment: lifecycle, component orchestration and episode interface."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS, validate

import math
import numpy as np
import time
from dataclasses import replace
from copy import deepcopy
from dexjoco2.tasks.common.lifecycle import close_task, reset_task
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, configure_layout, layout_for
from dexjoco2.control.actions import SIDES
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_difference, report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS
from .config import CAMERA_PATH, CabinetRetrievalConfig, DOOR_ANGLE_DEGREES, MECHANISM, REPLAY_FIELDS
from .geometry import checked_pose, visibility_samples
from .mechanism import corn_touches_floor, visible_in_camera
from .state import CabinetTaskState


class CabinetRetrievalEnv:
    task_name = 'cabinet_retrieval'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface, get_physx_scene_query_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics
        self.runtime, self.config = runtime, config or CabinetRetrievalConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self._reset_recipe = None
        c, stage = self.config, runtime.stage
        self._paths = (c.apple_path, c.corn_path, c.door_path)
        if not stage.GetPrimAtPath(c.cabinet_path).HasAPI(UsdPhysics.ArticulationRootAPI):
            raise ValueError('Cabinet must be an articulation')
        apple = stage.GetPrimAtPath(c.apple_path)
        if not apple or not apple.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Task apple must be a dynamic rigid body')
        corn = stage.GetPrimAtPath(c.corn_path)
        if not corn or not corn.HasAPI(UsdPhysics.RigidBodyAPI) or not corn.HasAPI(PhysxSchema.PhysxContactReportAPI):
            raise ValueError('Task corn must be a rigid body with contact reporting enabled')
        for path in (*c.apple_collider_paths, c.floor_collider_path):
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f'Missing task collider: {path}')
        self._corn_actor = PhysicsSchemaTools.sdfPathToInt(corn.GetPath())
        self._floor_collider = PhysicsSchemaTools.sdfPathToInt(stage.GetPrimAtPath(c.floor_collider_path).GetPath())
        self._lost_event = ContactEventType.CONTACT_LOST
        self._physics = get_physx_simulation_interface()
        region = stage.GetPrimAtPath(c.region_path)
        if not region or region.GetTypeName() != 'Xform' or region.GetChildren():
            raise ValueError('Retrieval region must be a geometry-free Xform')
        targets = region.GetRelationship('task:camera').GetTargets()
        if targets != [stage.GetPrimAtPath(CAMERA_PATH).GetPath()]:
            raise ValueError('Visibility region must use the collection ego camera')
        camera = UsdGeom.Camera(stage.GetPrimAtPath(targets[0]))
        if camera.GetProjectionAttr().Get() != 'perspective':
            raise ValueError('Ego visibility requires a perspective camera')
        camera_matrix = np.array(UsdGeom.Xformable(camera.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        self.world_to_camera = np.linalg.inv(camera_matrix)
        self.camera_position = camera_matrix[3, :3].copy()
        self.camera_tangents = np.array([camera.GetHorizontalApertureAttr().Get(),
            camera.GetVerticalApertureAttr().Get()]) / (2*camera.GetFocalLengthAttr().Get())
        self.camera_clip = np.array(camera.GetClippingRangeAttr().Get())
        cache = UsdGeom.XformCache()
        self.visibility_points = {}
        for path in self._paths[:2]:
            body = stage.GetPrimAtPath(path)
            inverse = cache.GetLocalToWorldTransform(body).GetInverse()
            vertices = []
            for prim in Usd.PrimRange(body):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                imageable = UsdGeom.Imageable(prim)
                if (imageable.ComputeVisibility() == 'invisible'
                        or imageable.ComputePurpose() not in ('default', 'render')):
                    continue
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get())
                transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
                vertices.append(points @ transform[:3, :3] + transform[3, :3])
            if not vertices:
                raise ValueError(f'Missing fruit visibility surfaces: {path}')
            self.visibility_points[path] = visibility_samples(np.concatenate(vertices))
        self._scene_query = get_physx_scene_query_interface()
        self.preview_point = np.array(UsdGeom.Xformable(region).ComputeLocalToWorldTransform(0).ExtractTranslation())
        self.region_metadata = dict(path=c.region_path, camera_path=str(targets[0]),
            camera_local_to_world=camera_matrix.tolist(), camera_tangents=self.camera_tangents.tolist(),
            camera_clip=self.camera_clip.tolist(),
            inclusion='sampled_visual_surface_in_ego_frustum_with_first_physx_hit_on_target',
            object_local_samples={p: points.tolist() for p, points in self.visibility_points.items()})
        self._generation, self._was_stopped, self._closed = -1, False, False
        self.reset_index = -1
        self.tactile = None
        self._clear()
        if c.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=c.tactile_resolution_step, method=c.tactile_method)
        self.sync()

    def _clear(self):
        self.state = CabinetTaskState(self.config)

    def _rebuild(self):
        from isaacsim.core.prims import RigidPrim
        self.objects = {p: obj for obj in self.runtime.objects for p in obj.prim_paths
                        if p in self._paths[:2]}
        if set(self.objects) != set(self._paths[:2]) or any(len(o.prim_paths) != 1 for o in self.objects.values()):
            raise ValueError('SceneRuntime must register the apple and corn as individual bodies')
        self._authored_poses = {}
        for path, obj in self.objects.items():
            default = obj.get_default_state()
            self._authored_poses[path] = np.r_[default.positions[0], default.orientations[0]].copy()
        if self._reset_recipe is not None:
            self.layout_id = self._reset_recipe['layout_id']
            self.initial_poses = {p: checked_pose(v) for p, v in self._reset_recipe['initial_poses'].items()}
        elif layout_for(self) is not None:
            self.layout_id = self.runtime.layout.current['layout_id']
            self.initial_poses = {p: pose.copy() for p, pose in self._authored_poses.items()}
        else:
            self.layout_id = int(self.rng.integers(2)) if self.config.randomize_objects else 0
            self.initial_poses = self._layout_poses(self.layout_id)
        for path, obj in self.objects.items():
            pose = self.initial_poses[path]
            obj.set_world_poses(pose[None, :3].copy(), pose[None, 3:].copy())
            obj.set_velocities(np.zeros((1, 6)))
        self.corn = self.objects[self.config.corn_path]
        self.cabinet = self.runtime.robots[self.config.cabinet_path]
        self.door_index = list(self.cabinet.dof_names).index(self.config.door_joint_name)
        self.cabinet.set_joint_positions(np.array([math.radians(DOOR_ANGLE_DEGREES)]),
                                         joint_indices=np.array([self.door_index]))
        self.cabinet.set_joint_velocities(np.array([0.]), joint_indices=np.array([self.door_index]))
        self.cabinet.set_joint_efforts(np.array([0.]), joint_indices=np.array([self.door_index]))
        self._robots = bind_robots(self.runtime.robots.values())
        if self._robots and set(self._robots) != set(SIDES):
            raise ValueError('Cabinet retrieval requires both Panda-Sharpa robots')
        self.runtime.sync_render_pose()
        door = RigidPrim(prim_paths_expr=self.config.door_path, name='cabinet_door_observation',
                         reset_xform_properties=False)
        door.initialize()
        self.objects[self.config.door_path] = door
        self.initial_poses[self.config.door_path] = self._pose(self.config.door_path)
        self._authored_poses[self.config.door_path] = self.initial_poses[self.config.door_path].copy()
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def _pose(self, path):
        positions, quaternions = self.objects[path].get_world_poses()
        return np.r_[positions[0], quaternions[0]]

    def sync(self):
        if self._closed:
            raise RuntimeError('Cabinet environment is closed')
        stopped = self.runtime.world.is_stopped()
        if stopped:
            if not self._was_stopped:
                self._clear()
        elif self._generation != self.runtime.reset_generation:
            self._rebuild()
        self._was_stopped = stopped
        if self.tactile is not None:
            self.tactile.sync()

    def in_region(self, path):
        return visible_in_camera(path, self._pose(path), self.visibility_points[path], self.world_to_camera,
                                 self.camera_clip, self.camera_tangents, self.camera_position, self._scene_query)

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None

        def control(runtime):
            nonlocal started
            self.sync()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)

        self.runtime.update(render=render, before_step=control, timings=timings)
        self.sync()
        if started is not None and not self.runtime.world.is_stopped():
            dt = self.runtime.world.current_time - started
            if dt > 0:
                report = (self._physics.get_full_contact_report() if self.tactile is not None
                          else self._physics.get_contact_report())
                self.state.advance(dt, self.in_region(self.config.corn_path),
                                   self.in_region(self.config.apple_path),
                                   corn_on_floor=corn_touches_floor(report, self._corn_actor, self._floor_collider, self._lost_event))
                if self.tactile is not None:
                    sensor_started = time.perf_counter()
                    self.tactile.update(report)
                    if timings is not None:
                        elapsed = time.perf_counter() - sensor_started
                        timings['tactile_s'] = timings.get('tactile_s', 0) + elapsed
                        timings['tactile_max_s'] = max(timings.get('tactile_max_s', 0), elapsed)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        robot = read_robot_observation(self._robots, allow_missing=True)
        return dict(state=dict(tcp_pose=robot.tcp_pose,
                               gripper_pose=robot.gripper_pose,
                               apple_ori_pose=self.initial_poses[self.config.apple_path].copy()),
                    corn_in_region=np.bool_(self.state.corn_in_region),
                    apple_in_region=np.bool_(self.state.apple_in_region),
                    region_duration=np.float64(self.state.region_duration),
                    failed=np.bool_(self.state.failed),
                    cabinet_joint_position=self.cabinet.get_joint_positions()[[self.door_index]].astype(np.float32),
                    cabinet_joint_velocity=self.cabinet.get_joint_velocities()[[self.door_index]].astype(np.float32),
                    object_pose=np.stack([self._pose(p) for p in self._paths]),
                    object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self._paths]),
                    robot_joint_position=robot.joint_position,
                    robot_joint_velocity=robot.joint_velocity,
                    **(self.tactile.read() if self.tactile is not None else {}))

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, corn_in_region=s.corn_in_region,
                    apple_in_region=s.apple_in_region, region_duration=s.region_duration,
                    elapsed=s.elapsed, task_steps=s.steps, status=s.status,
                    end_reason=s.failure_reason or ('success' if s.succeed else 'time_limit' if s.truncated else ''),
                    reset_generation=self.runtime.reset_generation)

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = self.state, self.state.done
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not done))
        return self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(layout='left_right_slots', layout_id=self.layout_id,
                    door_angle_degrees=DOOR_ANGLE_DEGREES,
                    initial_poses={p: v.tolist() for p, v in self.initial_poses.items()})

    def _layout_poses(self, layout_id):
        """Swap world X and turn the corn from its right-slot to left-slot yaw."""
        if type(layout_id) is not int or layout_id not in (0, 1):
            raise ValueError('Cabinet layout_id must be 0 or 1')
        poses = {p: v.copy() for p, v in self._authored_poses.items()}
        if layout_id:
            apple, corn = poses[self.config.apple_path], poses[self.config.corn_path]
            apple[0], corn[0] = corn[0], apple[0]
            from scipy.spatial.transform import Rotation
            rotation = Rotation.from_euler('z', 90., degrees=True) * Rotation.from_quat(corn[[4, 5, 6, 3]])
            corn[3:] = rotation.as_quat()[[3, 0, 1, 2]]
        return poses

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported cabinet reset recipe')
        if not isinstance(recipe['layout'], str) or not recipe['layout']:
            raise ValueError('Invalid cabinet reset layout description')
        angle = recipe['door_angle_degrees']
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
            raise ValueError('Invalid cabinet reset door angle')
        layout_poses = self._layout_poses(recipe['layout_id'])
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(layout_poses):
            raise ValueError('Reset recipe must preserve all authored object frames')
        checked = {path: checked_pose(pose) for path, pose in poses.items()}
        for key in ('layout', 'door_angle_degrees'):
            if recipe[key] != expected[key]:
                report_difference('reset.task.' + key, recipe[key], expected[key])
        for path, pose in checked.items():
            if not np.allclose(pose, layout_poses[path], rtol=0, atol=1e-7):
                report_difference('reset.task.initial_poses.' + path, pose.tolist(), layout_poses[path].tolist())
        # Restore source loose-body poses. The fixed door follows the current
        # mechanism and its actual pose is captured again by _rebuild.
        self._reset_recipe = deepcopy(recipe)
        try:
            return self.reset()
        finally:
            self._reset_recipe = None

    def collection_camera_target(self):
        return self.preview_point.copy()

    def collection_camera_path(self):
        return CAMERA_PATH

    def collection_status(self):
        return f'{self.state.status}; corn visible {self.state.region_duration:.2f}/{self.config.success_duration:.2f}s'

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, mechanism=MECHANISM,
                    time_limit=self.config.time_limit,
                    target_object_path=self.config.corn_path, failure_object_path=self.config.apple_path,
                    retrieval_region=dict(self.region_metadata, object_local_samples={p: v.tolist() for p, v in self.visibility_points.items()}),
                    replay_comparison_fields=list(REPLAY_FIELDS), reset_index=self.reset_index,
                    randomize_objects=self.config.randomize_objects, seed=self.config.seed,
                    layout_id=self.layout_id,
                    cabinet_joint_names=[self.config.door_joint_name],
                    cabinet_joint_units=['rad', 'rad/s'], success_duration=self.config.success_duration,
                    success_condition='corn_visible_in_ego_camera_continuously',
                    failure_condition='apple_visible_or_corn_touches_floor_immediately_failure_priority',
                    floor_collider_path=self.config.floor_collider_path,
                    object_pose_paths=list(self._paths),
                    articulation_joint_names={side: list(value[0].dof_names) for side, value in self._robots.items()})

    def restore_replay_camera(self, metadata):
        """Restore the logical visibility sensor independently of export camera prims."""
        from dexjoco2.simulation.camera_calibration import checked_matrix
        saved = metadata.get('retrieval_region', {})
        required = ('camera_local_to_world', 'camera_tangents', 'camera_clip')
        if not isinstance(saved, dict) or any(key not in saved for key in (*required, 'object_local_samples')):
            raise ValueError('Cabinet replay requires the recorded visibility camera and surface samples')
        matrix = checked_matrix(np.asarray(saved['camera_local_to_world']).T, 'visibility camera').T
        tangents = np.asarray(saved['camera_tangents'], dtype=float)
        clip = np.asarray(saved['camera_clip'], dtype=float)
        if (tangents.shape != (2,) or not np.isfinite(tangents).all() or np.any(tangents <= 0)
                or clip.shape != (2,) or not np.isfinite(clip).all() or not 0 < clip[0] < clip[1]):
            raise ValueError('Invalid recorded visibility camera frustum')
        # Body-local surface samples are part of the recorded
        # visibility sensor, just like its camera calibration.
        samples = saved['object_local_samples']
        if not isinstance(samples, dict) or set(samples) != set(self.visibility_points):
            raise ValueError('Invalid recorded visibility objects')
        checked = {p: np.asarray(v, dtype=float) for p, v in samples.items()}
        if any(v.ndim != 2 or v.shape[1] != 3 or not 4 <= len(v) <= 8192
               or not np.isfinite(v).all() for v in checked.values()):
            raise ValueError('Invalid recorded visibility samples')
        self.world_to_camera = np.linalg.inv(matrix)
        self.camera_position = matrix[3, :3].copy()
        self.camera_tangents, self.camera_clip = tangents.copy(), clip.copy()
        # Keep the current inclusion rule for difference reports.
        self.region_metadata.update({key: deepcopy(saved[key]) for key in required})

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def set_object_randomization(self, enabled, seed=0):
        if configure_layout(self, enabled, seed):
            return
        self.config = replace(self.config, randomize_objects=enabled, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.reset_index = -1
        return self.reset()

    def close(self):
        close_task(self)
