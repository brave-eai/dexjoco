"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry, reapply_replay_geometry
from .replay_geometry import FIELDS, validate
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.tasks.common.poses import initial_poses
import hashlib
from dexjoco2.paths import resource_root
import time
import numpy as np
from dexjoco2.control.actions import SIDES
from .config import ASSETS, HanoiConfig, MECHANISM, REPLAY_FIELDS, SCENE_PATH
from .geometry import checked_pose, measure_stack, outer_profile, rotation_wxyz
from .state import HanoiTaskState
from .contacts import larger_on_smaller
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, layout_for
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_difference, report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class HanoiEnv:
    task_name = 'hanoi'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)
    state_fields = ('tcp_pose', 'gripper_pose', 'small_ori_pose', 'medium_ori_pose', 'large_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics
        self.runtime, self.config = (runtime, config or HanoiConfig())
        c = self.config
        self.paths = c.block_paths
        self.object_paths = (*self.paths, c.board_path)
        source = Usd.Stage.Open(runtime.stage.GetRootLayer())

        def source_pose(path):
            matrix = UsdGeom.Xformable(source.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
            q = matrix.ExtractRotationQuat().GetNormalized()
            return np.r_[matrix.ExtractTranslation(), q.GetReal(), q.GetImaginary()]
        self._authored_poses = {p: source_pose(p) for p in self.object_paths}
        board = source.GetPrimAtPath(c.board_path)
        if not board or not board.HasAPI(UsdPhysics.RigidBodyAPI) or board.GetAttribute('physics:kinematicEnabled').Get():
            raise ValueError('Hanoi board must be a dynamic rigid body')
        self.post = np.asarray(board.GetAttribute('hanoi:postCenters').Get(), dtype=float)[2]
        self.post_radius = float(board.GetAttribute('hanoi:postRadius').Get())
        self.post_top = float(board.GetAttribute('hanoi:postTopZ').Get())
        self.diameters, self.heights, self.holes = ([], [], [])
        self.outer_profiles, self.outer_sides = [], []
        self.bore_profiles, self.hole_sides = [], []
        self.disk_ids = {PhysicsSchemaTools.sdfPathToInt(path): i for i, path in enumerate(self.paths)}
        cache = UsdGeom.XformCache()
        for path in self.paths:
            prim = source.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.GetAttribute('physics:kinematicEnabled').Get():
                raise ValueError(f'Expected a dynamic disk: {path}')
            self.diameters.append(float(prim.GetAttribute('hanoi:outerDiameter').Get()))
            self.heights.append(float(prim.GetAttribute('hanoi:height').Get()))
            self.holes.append(float(prim.GetAttribute('hanoi:holeDiameter').Get()))
            self.bore_profiles.append(np.asarray(prim.GetAttribute('hanoi:boreProfile').Get(), dtype=float))
            self.hole_sides.append(int(prim.GetAttribute('hanoi:collisionHoleSides').Get()))
            points = []
            inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
            for child in Usd.PrimRange(prim):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    if not child.IsA(UsdGeom.Mesh):
                        raise ValueError(f'Expected a mesh collider: {child.GetPath()}')
                    local = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get(), dtype=float)
                    matrix = np.asarray(cache.GetLocalToWorldTransform(child) * inverse)
                    points.append((np.c_[local, np.ones(len(local))] @ matrix)[:, :3])
            if not points:
                raise ValueError(f'Disk has no collision geometry: {path}')
            if prim.GetAttribute('hanoi:shape').Get() != 'chamfered_annular_disk':
                raise ValueError(f'Unexpected disk shape: {path}')
            profile, sides = outer_profile(np.concatenate(points))
            self.outer_profiles.append(profile)
            self.outer_sides.append(sides)
        self.diameters, self.heights, self.holes = map(np.asarray, (self.diameters, self.heights, self.holes))
        validate({field.target: field.decode(getattr(self, field.target)) for field in FIELDS})
        root = resource_root()
        files = [SCENE_PATH, *ASSETS.joinpath('core').rglob('*')]
        self._asset_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files) if p.is_file()}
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
        self.state = HanoiTaskState(self.config)

    def _rebuild(self):
        reapply_replay_geometry(self)
        if layout_for(self) is not None:
            self._authored_poses = initial_poses(self.runtime, self._authored_poses)
        self.objects = {p: obj for obj in self.runtime.objects for p in obj.prim_paths if p in self.object_paths}
        if set(self.objects) != set(self.object_paths) or any((len(o.prim_paths) != 1 for o in self.objects.values())):
            raise ValueError('SceneRuntime must register the three disks and board individually')
        self.initial_poses = {p: v.copy() for p, v in self._authored_poses.items()}
        for path, obj in self.objects.items():
            pose = self.initial_poses[path]
            obj.set_world_poses(pose[None, :3].copy(), pose[None, 3:].copy())
            obj.set_velocities(np.zeros((1, 6)))
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('Hanoi requires both Panda-Sharpa robots')
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('Hanoi environment is closed')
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

    @property
    def board_pose(self):
        return self._pose(self.config.board_path)

    def stack_measurements(self, report):
        poses = [self._pose(p) for p in self.paths]
        velocities = [self.objects[p].get_velocities()[0] for p in self.paths]
        flags = measure_stack(poses, velocities, self.board_pose, self.outer_profiles,
                              self.outer_sides, self.bore_profiles, self.hole_sides,
                              self.post, self.post_radius, self.post_top, self.config)
        flags['illegal_stack'] = larger_on_smaller(report, self.disk_ids, poses)
        return flags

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
                    self.state.advance(dt, **self.stack_measurements(report))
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
            raise RuntimeError('Press Play after native Stop')
        robot = read_robot_observation(self._robots, allow_missing=True)
        return dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose, **{field: self.initial_poses[p].copy() for field, p in zip(self.state_fields[2:], self.paths)}), robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity, object_pose=np.stack([self._pose(p) for p in self.object_paths]), object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.object_paths]), blocks_threaded=np.asarray(self.state.blocks_threaded, dtype=bool), stack_ordered=np.bool_(self.state.stack_ordered), stack_supported=np.bool_(self.state.stack_supported), stack_stable=np.bool_(self.state.stack_stable), stack_duration=np.float64(self.state.stack_duration), illegal_stack=np.bool_(self.state.failed), **self.tactile.read() if self.tactile is not None else {})

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, failure_reason=s.failure_reason, elapsed=s.elapsed, task_steps=s.steps, status=s.status, blocks_threaded=list(s.blocks_threaded), stack_ordered=s.stack_ordered, stack_supported=s.stack_supported, stack_stable=s.stack_stable, stack_duration=s.stack_duration, end_reason=s.failure_reason if s.failed else 'success' if s.succeed else 'time_limit' if s.truncated else '', reset_generation=self.runtime.reset_generation)

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = (self.state, self.state.done)
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not done))
        return (self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info)

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(task=self.task_name, layout='authored', initial_poses={p: v.tolist() for p, v in self.initial_poses.items()})

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported Hanoi recipe')
        for key in ('task', 'layout'):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported Hanoi recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(self.initial_poses):
            raise ValueError('Reset recipe must preserve the authored disk and board frames')
        for path, pose in poses.items():
            saved = checked_pose(pose)
            current = self.initial_poses[path]
            if not np.allclose(saved, current, atol=1e-7, rtol=0):
                report_difference(f'reset.task.initial_poses.{path}', saved.tolist(), current.tolist())
        return self.reset()

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        return self.board_pose[:3] + rotation_wxyz(self.board_pose[3:]) @ (self.post + [0, 0, self.heights.sum() / 2])

    def collection_status(self):
        s = self.state
        return f'{s.status}; on right post={sum(s.blocks_threaded)}/3; stable stack={s.stack_duration:.2f}/{self.config.success_duration:g}s'

    @with_replay_geometry
    def collection_metadata(self):
        c = self.config
        return dict(task_name=self.task_name, mechanism=MECHANISM, mechanism_asset_sha256=dict(self._asset_hashes), reset_index=self.reset_index, replay_comparison_fields=list(REPLAY_FIELDS), object_pose_paths=list(self.object_paths), articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES}, board_path=c.board_path, right_post=self.post.tolist(), post_radius=self.post_radius, post_top=self.post_top, diameters=self.diameters.tolist(), heights=self.heights.tolist(), holes=self.holes.tolist(), disk_shape='chamfered_annular_disk', failure_rule='larger disk supported by a smaller disk anywhere', support_method='projected_outer_rings', bore_profiles=[p.tolist() for p in self.bore_profiles], collision_hole_sides=list(self.hole_sides), success_duration=c.success_duration, support_tolerance_m=c.support_tolerance_m, bore_contact_tolerance_m=c.bore_contact_tolerance_m, upright_degrees=c.upright_degrees, max_linear_speed=c.max_linear_speed, max_angular_speed=c.max_angular_speed, time_limit=c.time_limit, success_rule='right post through all holes; small above medium above large; supported upright stack stable continuously')


    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)
