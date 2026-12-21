"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry, reapply_replay_geometry
from .replay_geometry import FIELDS, validate
import hashlib
from pathlib import Path
import time
import numpy as np
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.control.actions import SIDES
from .config import ASSETS, DATA_FIELDS, FoldGlassesConfig, MECHANISM, REPLAY_FIELDS, SCENE_PATH
from .geometry import checked_pose, load_surface_hulls, measure_geometry
from .state import FoldGlassesTaskState
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class FoldGlassesEnv:
    task_name = 'fold_glasses'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)
    state_fields = ('tcp_pose', 'gripper_pose', 'frame_ori_pose', 'left_temple_ori_pose', 'right_temple_ori_pose', 'case_ori_pose', 'lid_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdGeom, UsdPhysics
        self.runtime, self.config = (runtime, config or FoldGlassesConfig())
        c, stage = (self.config, runtime.stage)
        self.paths = (c.frame_path, c.left_temple_path, c.right_temple_path, c.case_path, c.lid_path)
        for path, sign in ((c.left_temple_path, -1), (c.right_temple_path, 1)):
            joint = stage.GetPrimAtPath(str(Path(c.frame_path).parent) + '/Joints/' + Path(path).name)
            target = joint.GetAttribute('foldGlasses:foldedAngle').Get() if joint else None
            if target is None or not np.isclose(sign * target, c.fold_target_degrees):
                raise ValueError(f'Fold target differs from the authored hinge: {path}')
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
        case = stage.GetPrimAtPath(c.case_path)
        self.inner_min = np.asarray(case.GetAttribute('foldGlasses:innerMin').Get(), dtype=float)
        self.inner_max = np.asarray(case.GetAttribute('foldGlasses:innerMax').Get(), dtype=float)
        if self.inner_min.shape != (3,) or self.inner_max.shape != (3,) or (not np.isfinite([self.inner_min, self.inner_max]).all()) or np.any(self.inner_min >= self.inner_max):
            raise ValueError('Case asset must declare a finite positive interior')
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
        self.state = FoldGlassesTaskState(self.config)
        self._measurement = dict(
            temple_angles_degrees=np.full(2, 15.0),
            temples_folded=np.zeros(2, dtype=bool), glasses_inside=False,
            glasses_com_in_case=np.zeros(3), glasses_bounds_in_case=np.zeros((2, 3)),
            lid_angle_degrees=-90.0, case_closed=False,
        )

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
            raise ValueError('SceneRuntime must register the frame, both temples, case and lid')
        self.initial_poses = {}
        for path in self.paths:
            obj = self.objects[path]
            if any(path.startswith(root + '/') for root in self.runtime.mechanisms):
                # Reduced-coordinate links are reset together by the articulation.
                # Writing individual link transforms would break its state contract.
                self.initial_poses[path] = self._pose(path)
                continue
            default = obj.get_default_state()
            positions, orientations = (np.asarray(default.positions).copy(), np.asarray(default.orientations).copy())
            obj.set_world_poses(positions, orientations)
            obj.set_velocities(np.zeros((1, 6)))
            self.initial_poses[path] = np.r_[positions[0], orientations[0]]
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.sync_render_pose()
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('Fold glasses requires both Panda-Sharpa robots')
        self.local_coms = np.stack([np.asarray(self.objects[p].get_coms()[0]).reshape(-1, 3)[0]
                                    for p in self.paths[:3]])
        self.body_masses = np.asarray([np.asarray(self.objects[p].get_masses()).reshape(-1)[0]
                                       for p in self.paths[:3]])
        self.surface_hulls = load_surface_hulls(self.runtime.stage, self.paths[:3])
        reapply_replay_geometry(self)
        self._clear()
        self._measure()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('Fold glasses environment is closed')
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
        self._measurement = measure_geometry(
            [self._pose(p) for p in self.paths], self.local_coms, self.body_masses,
            self.surface_hulls, self.inner_min, self.inner_max, self.config,
        )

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
                    measurement_started = time.perf_counter()
                    self._measure()
                    self.state.advance(dt, temples_folded=self._measurement['temples_folded'], glasses_inside=self._measurement['glasses_inside'], case_closed=self._measurement['case_closed'])
                    if timings is not None:
                        timings['task_measurement_s'] = timings.get('task_measurement_s', 0) + time.perf_counter() - measurement_started
                    if self.tactile is not None:
                        sensor_started = time.perf_counter()
                        self.tactile.update(self._physics.get_full_contact_report())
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
                       **{name: self.initial_poses[path].copy()
                          for name, path in zip(self.state_fields[2:], self.paths)}),
            robot_joint_position=robot.joint_position,
            robot_joint_velocity=robot.joint_velocity,
            object_pose=np.stack([self._pose(p) for p in self.paths]),
            object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.paths]),
            **{key: np.asarray(self._measurement[key]).copy() for key in DATA_FIELDS},
        )
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, elapsed=s.elapsed, task_steps=s.steps, status=s.status, end_reason='success' if s.succeed else 'time_limit' if s.truncated else '', reset_generation=self.runtime.reset_generation, **{k: np.asarray(v).tolist() for k, v in self._measurement.items()})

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
            raise ValueError('Unsupported fold_glasses reset recipe')
        for key in ('task', 'layout'):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported fold_glasses reset recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(expected['initial_poses']):
            raise ValueError('Reset recipe must preserve all five object frames')
        for path, pose in poses.items():
            if not np.allclose(checked_pose(pose), expected['initial_poses'][path], atol=1e-07, rtol=0):
                raise ValueError(f'Reset recipe changes the authored pose: {path}')
        return self.reset()

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        return (self.initial_poses[self.config.frame_path][:3] + self.initial_poses[self.config.case_path][:3]) / 2

    def collection_status(self):
        angles = self._measurement['temple_angles_degrees']
        inside = 'inside' if self._measurement['glasses_inside'] else 'outside'
        return f'{self.state.status}; COM {inside}; lid {self._measurement["lid_angle_degrees"]:.1f} deg; temples {angles[0]:.0f}/{angles[1]:.0f} deg'

    @with_replay_geometry
    def collection_metadata(self):
        return dict(
            task_name=self.task_name, mechanism=MECHANISM,
            mechanism_asset_sha256=dict(self._asset_hashes), reset_index=self.reset_index,
            replay_comparison_fields=list(REPLAY_FIELDS), object_pose_paths=list(self.paths),
            articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES},
            inner_min=self.inner_min.tolist(), inner_max=self.inner_max.tolist(),
            fold_target_degrees=self.config.fold_target_degrees,
            fold_tolerance_degrees=self.config.fold_tolerance_degrees,
            containment_tolerance=self.config.containment_tolerance,
            lid_closed_tolerance_degrees=self.config.lid_closed_tolerance_degrees,
            time_limit=self.config.time_limit,
            containment_rule='mass_weighted_center_of_mass',
            requires_folded_temples=True,
            success_rule='both temples folded within fold_tolerance_degrees of fold_target_degrees; '
                         'glasses center of mass inside live case; lid within '
                         'lid_closed_tolerance_degrees of closed; immediate success',
            object_assist=False,
        )


    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)
