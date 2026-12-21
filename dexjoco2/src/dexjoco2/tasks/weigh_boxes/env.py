"""Workbench heft-and-discard task using two physically distinct, identical-looking boxes."""
import time

import numpy as np
from scipy.spatial import ConvexHull

from dexjoco2.control.actions import SIDES
from dexjoco2.data.differences import report_difference, report_replay_fields
from dexjoco2.paths import resource_root
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, layout_for
from dexjoco2.simulation.assets import file_sha256
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.tasks.common.poses import initial_poses
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from .config import BIN, BOXES, MECHANISM, WeighBoxesConfig, REPLAY_DIFFERENCE_FIELDS, REPLAY_FIELDS, SCENE_PATH
from .geometry import box_in_bin, checked_pose
from .mechanism import update_hand_contacts
from .replay_geometry import FIELDS, validate
from .state import WeighBoxesTaskState


class WeighBoxesEnv:
    task_name = 'weigh_boxes'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)
    state_fields = ('tcp_pose', 'gripper_pose', 'box_0_ori_pose', 'box_1_ori_pose', 'bin_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics

        self.runtime = runtime
        self.config = config or WeighBoxesConfig()
        self._physics = get_physx_simulation_interface()
        self._lost_event = ContactEventType.CONTACT_LOST
        source = Usd.Stage.Open(runtime.stage.GetRootLayer())
        bin_prim = source.GetPrimAtPath(BIN)
        bin_body = UsdPhysics.RigidBodyAPI(bin_prim)
        if not bin_body or not bin_body.GetRigidBodyEnabledAttr().Get() or bin_body.GetKinematicEnabledAttr().Get():
            raise ValueError('Expected a freely movable desktop bin')
        self.floor_and_rim = np.asarray(bin_prim.GetAttribute('bin:floorAndRim').Get(), dtype=float)
        self.outline = np.asarray(bin_prim.GetAttribute('bin:innerOutline').Get(), dtype=float)
        # Both boxes reference the same case meshes. Use their actual convex extremes,
        # including the latch and lid ribs, for orientation-independent containment.
        box = source.GetPrimAtPath(BOXES[0])
        cache = UsdGeom.XformCache()
        points = []
        for prim in Usd.PrimRange(box):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                transform = cache.ComputeRelativeTransform(prim, box)[0]
                points.append((np.c_[local, np.ones(len(local))] @ np.asarray(transform))[:, :3])
        if not points:
            raise ValueError('Missing screw box collision geometry')
        points = np.concatenate(points)
        self.box_vertices = points[ConvexHull(points).vertices]
        validate({f.target: f.decode(getattr(self, f.target)) for f in FIELDS})
        self.box_actors = {PhysicsSchemaTools.sdfPathToInt(source.GetPrimAtPath(p).GetPath()): p for p in BOXES}
        self.hand_colliders = {PhysicsSchemaTools.sdfPathToInt(prim.GetPath())
                               for prim in Usd.PrimRange(source.GetPrimAtPath('/World/Robot'))
                               if '/hand/' in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI)}
        if not self.hand_colliders:
            raise ValueError('Missing hand colliders for box release detection')
        root = resource_root()
        core = root / 'assets/tasks/weigh_boxes/core'
        files = [SCENE_PATH, *(p for name in ('screw_box', 'desktop_bin') for p in (core/name).rglob('*') if p.is_file())]
        self._asset_hashes = {str(p.relative_to(root)): file_sha256(p) for p in files}
        self._generation, self._was_stopped, self._closed = -1, False, False
        self.reset_index = -1
        self._empty_index = 0
        self._clear()
        self.tactile = None
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step,
                                         method=self.config.tactile_method)
        self.sync()

    def _clear(self):
        self.hand_pairs = set()
        self.state = WeighBoxesTaskState(self.config, self._empty_index)

    def _rebuild(self):
        self.initial_poses = initial_poses(self.runtime, (*BOXES, BIN))
        # Observation slots follow the initial positions, so their order cannot reveal the answer.
        self.box_paths = tuple(sorted(BOXES, key=lambda path: self.initial_poses[path][0]))
        self.object_paths = (*self.box_paths, BIN)
        self.objects = {p: obj for obj in self.runtime.objects for p in obj.prim_paths if p in self.object_paths}
        if set(self.objects) != set(self.object_paths):
            raise ValueError('Scene must register both screw boxes and the bin as free bodies')
        for path in self.object_paths:
            pose = self.initial_poses[path]
            self.objects[path].set_world_poses(pose[None, :3].copy(), pose[None, 3:].copy())
            self.objects[path].set_velocities(np.zeros((1, 6)))
        self.masses = [float(self.objects[path].get_masses().item()) for path in self.box_paths]
        if not np.isfinite(self.masses).all() or min(self.masses) <= 0 or self.masses[0] == self.masses[1]:
            raise ValueError('Screw boxes must have distinct, positive finite masses')
        self._empty_index = int(np.argmin(self.masses))
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('Workbench scene requires both Panda-Sharpa robots')
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1
        self.runtime.sync_render_pose()

    def _pose(self, path):
        return read_object_pose(self.objects[path], path)

    def _measure(self, dt, report):
        touched = update_hand_contacts(report, self.box_actors, self.hand_colliders, self._lost_event, self.hand_pairs)
        bin_pose = checked_pose(self._pose(BIN))
        inside, settled = [], []
        for path in self.box_paths:
            inside.append(box_in_bin(self._pose(path), self.box_vertices, bin_pose, self.outline, self.floor_and_rim))
            velocity = self.objects[path].get_velocities()[0]
            if velocity.shape != (6,) or not np.isfinite(velocity).all():
                raise ValueError('Expected finite box velocity')
            settled.append(np.linalg.norm(velocity[:3]) <= self.config.max_linear_speed and
                           np.linalg.norm(velocity[3:]) <= self.config.max_angular_speed)
        self.state.advance(dt, box_in_bin=inside, box_settled=settled,
                           box_hand_contact=[p in touched for p in self.box_paths])

    def sync(self):
        if self._closed:
            raise RuntimeError('Screw box environment is closed')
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

        def after_step(runtime):
            self.sync()
            if started is not None and (not self.runtime.world.is_stopped()):
                dt = self.runtime.world.current_time - started
                if dt > 0:
                    report = self._physics.get_full_contact_report()
                    self._measure(dt, report)
                    if self.tactile is not None:
                        tick = time.perf_counter()
                        self.tactile.update(report)
                        if timings is not None:
                            timings['tactile_s'] = timings.get('tactile_s', 0) + time.perf_counter() - tick
        self.runtime.update(render=render, before_step=control, timings=timings, after_step=after_step)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics')
        robot = read_robot_observation(self._robots, allow_missing=True)
        s = self.state
        return dict(
            state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                       box_0_ori_pose=self.initial_poses[self.box_paths[0]].copy(),
                       box_1_ori_pose=self.initial_poses[self.box_paths[1]].copy(),
                       bin_ori_pose=self.initial_poses[BIN].copy()),
            robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
            object_pose=np.stack([self._pose(p) for p in self.object_paths]),
            object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.object_paths]),
            box_in_bin=np.asarray(s.box_in_bin), box_settled=np.asarray(s.box_settled),
            box_hand_contact=np.asarray(s.box_hand_contact), disposal_duration=np.asarray(s.disposal_duration),
            wrong_box_discarded=np.bool_(s.failed),
            **(self.tactile.read() if self.tactile is not None else {}))

    def info(self):
        self.sync()
        s = self.state
        reason = 'wrong_box_discarded' if s.failed else ''
        return dict(succeed=s.succeed, failed=s.failed, failure_reason=reason, elapsed=s.elapsed,
                    task_steps=s.steps, status=s.status, box_in_bin=list(s.box_in_bin),
                    disposal_duration=list(s.disposal_duration),
                    end_reason=reason or ('success' if s.succeed else 'time_limit' if s.truncated else ''),
                    reset_generation=self.runtime.reset_generation)

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = self.state, self.state.done
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not done))
        return self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(initial_poses={p: pose.tolist() for p, pose in self.initial_poses.items()})

    def reset_from_recipe(self, recipe):
        task = recipe.get('task') if layout_for(self) is not None and isinstance(recipe, dict) else recipe
        if not isinstance(task, dict) or not isinstance(task.get('initial_poses'), dict):
            raise ValueError('Missing initial screw box and bin poses')
        if set(task['initial_poses']) != {*BOXES, BIN}:
            raise ValueError('Reset recipe must describe both boxes and the bin')
        for pose in task['initial_poses'].values():
            checked_pose(pose)
        return self._restore(recipe)

    @restore_layout_recipe
    def _restore(self, recipe):
        result = self.reset()
        for path, pose in recipe['initial_poses'].items():
            current = self.initial_poses[path]
            if not np.allclose(pose, current, rtol=0., atol=1e-7):
                report_difference('reset.task.initial_poses.' + path, pose, current.tolist())
        return result

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        return np.mean([self.initial_poses[p][:3] for p in (*BOXES, BIN)], axis=0) + [0, 0, .04]

    def collection_status(self):
        return self.state.status

    @with_replay_geometry
    def collection_metadata(self):
        c = self.config
        return dict(task_name=self.task_name, mechanism=MECHANISM, mechanism_asset_sha256=self._asset_hashes,
                    time_limit=c.time_limit, success_duration=c.success_duration, max_linear_speed=c.max_linear_speed,
                    max_angular_speed=c.max_angular_speed, physics_hz=1 / self.runtime.world.get_physics_dt(),
                    reset_index=self.reset_index, replay_comparison_fields=list(REPLAY_FIELDS),
                    object_pose_paths=list(self.object_paths), box_mass_kg=self.masses, bin_path=BIN,
                    bin_pose=self.initial_poses[BIN].tolist(), success_condition='empty box released and settled inside bin',
                    failure_rule='loaded box released and settled inside bin',
                    articulation_joint_names={side: list(v[0].dof_names) for side, v in self._robots.items()})

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)
