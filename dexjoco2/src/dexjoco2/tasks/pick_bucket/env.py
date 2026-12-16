"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS
import hashlib
import time
import numpy as np
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.control.actions import SIDES
from .config import ASSETS, MECHANISM, PickBucketConfig, REPLAY_FIELDS, SCENE_PATH
from .geometry import BasketGeometry, checked_pose, rotation_wxyz
from .state import PickBucketTaskState
from .grasp import HandleGrasp
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class PickBucketEnv:
    task_name = 'pick_bucket'
    replay_geometry_fields = FIELDS
    state_fields = ('tcp_pose', 'gripper_pose', 'basket_ori_pose', 'handle_ori_pose', 'soda_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdGeom, UsdPhysics
        self.runtime, self.config = (runtime, config or PickBucketConfig())
        c, stage = (self.config, runtime.stage)
        self.paths = (c.basket_path, c.handle_path, c.soda_path)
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

        def dimension(path, name):
            value = stage.GetPrimAtPath(path).GetAttribute('pickBucket:' + name).Get()
            if value is None:
                raise ValueError(f'Missing asset dimension: {path} pickBucket:{name}')
            return float(value)
        com = stage.GetPrimAtPath(c.soda_path).GetAttribute('physics:centerOfMass').Get()
        if com is None:
            raise ValueError('Soda must declare its center of mass')
        self.geometry = BasketGeometry(*[dimension(c.basket_path, name) for name in ('width', 'depth', 'height', 'floor', 'innerWidthBottom', 'innerDepthBottom', 'innerWidthTop', 'innerDepthTop', 'innerCornerRadius')], dimension(c.soda_path, 'radius'), dimension(c.soda_path, 'height'), tuple(com))
        self.grasp = HandleGrasp(runtime.stage, runtime.robots.values(), c.handle_path)
        self._physics = get_physx_simulation_interface()
        files = [SCENE_PATH, *sorted((ASSETS / 'core').rglob('*'))]
        self._asset_hashes = {'scene.usda' if p == SCENE_PATH else str(p.relative_to(ASSETS)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
        self.reset_index = -1
        self._closed, self._was_stopped, self._generation = (False, False, -1)
        self._clear()
        self.tactile = None
        if c.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=c.tactile_resolution_step, method=c.tactile_method)
        self.sync()

    def _clear(self):
        self.state = PickBucketTaskState(self.config)
        self.grasp.clear()
        self._measurement = dict(soda_com_inside=False, basket_corner_lift=np.zeros(4), handle_grasped=False, soda_com_side_clearance=0.0, soda_com_floor_clearance=0.0, soda_com_rim_clearance=0.0)

    def _rebuild(self):
        from pxr import Usd
        self.objects = {}
        for obj in self.runtime.objects:
            for path in obj.prim_paths:
                if path in self.paths:
                    if len(obj.prim_paths) != 1:
                        raise ValueError('Task views must contain one body')
                    self.objects[path] = obj
        if set(self.objects) != set(self.paths):
            raise ValueError('SceneRuntime must register the basket, handle and soda')
        self.initial_poses = {}
        for path in self.paths:
            obj = self.objects[path]
            default = obj.get_default_state()
            positions, orientations = (np.asarray(default.positions).copy(), np.asarray(default.orientations).copy())
            obj.set_world_poses(positions, orientations)
            obj.set_velocities(np.zeros((1, 6)))
            self.initial_poses[path] = np.r_[positions[0], orientations[0]]
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.sync_render_pose()
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('Pick bucket requires both Panda-Sharpa robots')
        self._clear()
        self._initial_corners = self.geometry.corner_heights(self.initial_poses[self.config.basket_path])
        self._measure()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('Pick bucket environment is closed')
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
        held = self._measurement['handle_grasped']
        self._measurement = self.geometry.sample(self._pose(self.config.soda_path), self._pose(self.config.basket_path), self._initial_corners)
        self._measurement['handle_grasped'] = held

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
                    sensor_started = time.perf_counter()
                    self._measure()
                    report = self._physics.get_full_contact_report()
                    self._measurement['handle_grasped'] = self.grasp.update(report)
                    self.state.advance(dt, handle_grasped=self._measurement['handle_grasped'], soda_com_inside=self._measurement['soda_com_inside'], basket_corner_lift=self._measurement['basket_corner_lift'])
                    if self.tactile is not None:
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
        observation = dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose, basket_ori_pose=self.initial_poses[self.config.basket_path].copy(), handle_ori_pose=self.initial_poses[self.config.handle_path].copy(), soda_ori_pose=self.initial_poses[self.config.soda_path].copy()), robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity, object_pose=np.stack([self._pose(p) for p in self.paths]), object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.paths]), success_hold=np.float64(self.state.success_hold), **{k: np.bool_(v) if k in ('soda_com_inside', 'handle_grasped') else np.asarray(v, dtype=np.float64) for k, v in self._measurement.items()})
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def info(self):
        self.sync()
        s = self.state
        # The collection workflow embeds this snapshot in JSON task_result.
        # Numeric observations retain their ndarray representation in observe().
        measurement = dict(self._measurement, basket_corner_lift=self._measurement['basket_corner_lift'].tolist())
        return dict(succeed=s.succeed, elapsed=s.elapsed, task_steps=s.steps, status=s.status, success_hold=s.success_hold, end_reason='success' if s.succeed else 'time_limit' if s.truncated else '', reset_generation=self.runtime.reset_generation, **measurement)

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
            raise ValueError('Unsupported pick_bucket reset recipe')
        for key in ('task', 'layout'):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported pick_bucket reset recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(expected['initial_poses']):
            raise ValueError('Reset recipe must preserve all three object frames')
        for path, pose in poses.items():
            if not np.allclose(checked_pose(pose), expected['initial_poses'][path], atol=1e-07, rtol=0):
                raise ValueError(f'Reset recipe changes the authored pose: {path}')
        return self.reset()

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        pose = self.initial_poses[self.config.basket_path]
        return pose[:3] + rotation_wxyz(pose[3:]) @ np.array([0.09, 0.0, self.geometry.height / 2])

    def collection_status(self):
        return f"{self.state.status}; lift {min(self._measurement['basket_corner_lift']) * 100:.1f}/{self.config.lift_height * 100:.1f} cm; hold {self.state.success_hold:.2f}/{self.config.success_duration:.2f}s"

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, mechanism=MECHANISM, mechanism_asset_sha256=dict(self._asset_hashes), reset_index=self.reset_index, replay_comparison_fields=list(REPLAY_FIELDS), object_pose_paths=list(self.paths), articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES}, geometry={k: np.asarray(getattr(self.geometry, k)).tolist() for k in self.geometry.__dataclass_fields__}, lift_height=self.config.lift_height, success_duration=self.config.success_duration, time_limit=self.config.time_limit, grasp_rule='loaded handle contact on at least two distinct fingers of the same hand', success_rule='all four base references raised by lift_height, soda COM inside, and handle grasped continuously for success_duration', object_assist=False)


    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)
