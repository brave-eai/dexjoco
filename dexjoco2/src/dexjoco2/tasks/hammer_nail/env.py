"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS
import hashlib
from copy import deepcopy
import math
import time
import numpy as np
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.control.actions import SIDES
from .config import (ASSETS, HammerNailConfig, MECHANISM, REPLAY_FIELDS, SCENE_PATH,
                     NORMAL_ALIGNMENT_MIN, NAIL_TOP_TOLERANCE_M, NAIL_RADIUS_TOLERANCE_M,
                     INWARD_FORCE_EPSILON_N, FAILURE_REASONS)
from .geometry import checked_pose, rotation_wxyz
from .state import HammerNailTaskState
from .mechanism import measure_nail_contacts
from .scene import read_nail_guide
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class HammerNailEnv:
    task_name = 'hammer_nail'
    replay_geometry_fields = FIELDS
    state_fields = ('tcp_pose', 'gripper_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics
        self.runtime, self.config = (runtime, config or HammerNailConfig())
        c, stage = (self.config, runtime.stage)
        self.paths = (c.hammer_path, c.nail_path)
        self.contact_paths = (c.hammer_path + '/StrikingFace', c.nail_path + '/Head')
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
        for path in self.contact_paths:
            prim = stage.GetPrimAtPath(path)
            if (not prim or not prim.HasAPI(UsdPhysics.CollisionAPI)
                    or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                raise ValueError(f'Task contact collider is missing: {path}')
        self._contact_pair = tuple((PhysicsSchemaTools.sdfPathToInt(Sdf.Path(p)) for p in self.contact_paths))
        self._collider_paths = {
            PhysicsSchemaTools.sdfPathToInt(p.GetPath()): str(p.GetPath())
            for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.CollisionAPI)
        }
        self._nail_ids, self._hammer_ids = (
            {key for key, path in self._collider_paths.items() if path.startswith(root + '/')}
            for root in (c.nail_path, c.hammer_path))
        self._guide = read_nail_guide(stage, c)

        def vector(path, name):
            value = np.asarray(stage.GetPrimAtPath(path).GetAttribute('hammer_nail:' + name).Get(), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f'Missing contact geometry: {path} {name}')
            return value
        self._hammer_normal = vector(c.hammer_path, 'strikingNormal')
        self._nail_normal = vector(c.nail_path, 'topNormal')
        self._nail_top = vector(c.nail_path, 'topCentre')
        self._head_radius = stage.GetPrimAtPath(c.nail_path).GetAttribute('hammer_nail:headRadius').Get()
        if self._head_radius is None or not math.isfinite(self._head_radius) or self._head_radius <= 0:
            raise ValueError('Missing nail head radius')
        for normal in (self._hammer_normal, self._nail_normal):
            if not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-08):
                raise ValueError('Contact normals must be unit length')
        self._lost_event = ContactEventType.CONTACT_LOST
        self._physics = get_physx_simulation_interface()
        props = ASSETS / 'environment/background/props'
        files = [SCENE_PATH, *sorted((ASSETS / 'core').rglob('*')),
                 *(p for name in ('phillips_screwdriver', 'slotted_screwdriver', 'panel_handsaw')
                   for p in sorted((props / name).rglob('*')))]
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
        self.state = HammerNailTaskState(self.config)

    def _rebuild(self):
        from pxr import Usd
        self._guide = read_nail_guide(self.runtime.stage, self.config)
        self.objects = {}
        for obj in self.runtime.objects:
            for path in obj.prim_paths:
                if path in self.paths:
                    if len(obj.prim_paths) != 1:
                        raise ValueError('Task views must contain one body')
                    self.objects[path] = obj
        if set(self.objects) != set(self.paths):
            raise ValueError('SceneRuntime must register the hammer and nail')
        self.initial_poses = {}
        for path in self.paths:
            obj = self.objects[path]
            default = obj.get_default_state()
            positions, orientations = (np.asarray(default.positions).copy(), np.asarray(default.orientations).copy())
            obj.set_world_poses(positions, orientations)
            obj.set_velocities(np.zeros((1, 6)))
            self.initial_poses[path] = checked_pose(np.r_[positions[0], orientations[0]])
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.sync_render_pose()
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('HammerNail requires both Panda-Sharpa robots')
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('HammerNail environment is closed')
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
        return read_object_pose(self.objects[path], path, dtype=np.float64)

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None
        nail_top_start = None

        def control(runtime):
            nonlocal started, nail_top_start
            self.sync()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)
            pose = self._pose(self.config.nail_path)
            nail_top_start = pose[:3] + rotation_wxyz(pose[3:]) @ self._nail_top

        def after_step(runtime):
            self.sync()
            if started is not None and (not self.runtime.world.is_stopped()):
                dt = self.runtime.world.current_time - started
                if dt > 0:
                    sensor_started = time.perf_counter()
                    report = self._physics.get_full_contact_report()
                    nail_pose = self._pose(self.config.nail_path)
                    nail_rotation = rotation_wxyz(nail_pose[3:])
                    nail_normal = nail_rotation @ self._nail_normal
                    hammer_normal = rotation_wxyz(self._pose(self.config.hammer_path)[3:]) @ self._hammer_normal
                    contact = measure_nail_contacts(report,
                        nail_ids=self._nail_ids, hammer_ids=self._hammer_ids,
                        face_pair=self._contact_pair, collider_paths=self._collider_paths,
                        lost_event=self._lost_event, dt=dt, nail_normal=nail_normal,
                        hammer_normal=hammer_normal, nail_top=nail_top_start,
                        head_radius=self._head_radius,
                        nail_top_end=nail_pose[:3] + nail_rotation @ self._nail_top)
                    self.state.advance(dt, face_contact=contact.face_contact,
                        normal_force=contact.normal_force, insertion_depth=self.insertion_depth,
                        hammer_force=contact.hammer_force, hammer_colliders=contact.hammer_colliders,
                        foreign_contacts=contact.foreign_contacts)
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
        observation = dict(
            state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose),
            robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
            object_pose=np.stack([self._pose(p) for p in self.paths]),
            object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.paths]),
            face_contact=np.bool_(self.state.face_contact), normal_force=np.float64(self.state.normal_force),
            peak_force=np.float64(self.state.peak_force), insertion_depth=np.float64(self.insertion_depth),
            hammer_impulse=np.float64(self.state.hammer_impulse),
            hammer_contact_count=np.int64(self.state.hammer_contact_count),
            failure_code=np.int64(self.state.failure_code), failure_time_s=np.float64(self.state.failure_time_s))
        if not np.isfinite(observation['object_velocity']).all():
            raise ValueError('Nonfinite task object velocity')
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, failure_reason=s.failure_reason,
                    failure_code=s.failure_code, failure_time_s=s.failure_time_s,
                    elapsed=s.elapsed, task_steps=s.steps, status=s.status,
                    face_contact=s.face_contact, normal_force=s.normal_force, peak_force=s.peak_force,
                    hammer_impulse=s.hammer_impulse, hammer_contact_count=s.hammer_contact_count,
                    nail_events=deepcopy(s.nail_events),
                    insertion_depth=self.insertion_depth if hasattr(self, 'objects') else 0.,
                    end_reason=s.failure_reason if s.failed else 'success' if s.succeed else 'time_limit' if s.truncated else '',
                    reset_generation=self.runtime.reset_generation)

    @property
    def insertion_depth(self):
        initial = checked_pose(self.initial_poses[self.config.nail_path])
        normal = rotation_wxyz(initial[3:]) @ self._nail_normal
        depth = float((initial[:3] - checked_pose(self._pose(self.config.nail_path))[:3]) @ normal)
        if not math.isfinite(depth):
            raise ValueError('Nonfinite nail insertion depth')
        return max(0., depth)

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = (self.state, self.state.done)
        info = self.update(before_step=before_step, render=render, timings=timings)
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
            raise ValueError('Unsupported hammer_nail reset recipe')
        for key in ('task', 'layout'):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported hammer_nail reset recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(expected['initial_poses']):
            raise ValueError('Reset recipe must preserve both object frames')
        for path, pose in poses.items():
            if not np.allclose(checked_pose(pose), expected['initial_poses'][path], atol=1e-07, rtol=0):
                raise ValueError(f'Reset recipe changes the authored pose: {path}')
        return self.reset()

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        pose = self.initial_poses[self.config.nail_path]
        return pose[:3] + rotation_wxyz(pose[3:]) @ self._nail_top

    def collection_status(self):
        return f'{self.state.status}; face force {self.state.normal_force:.2f} N; peak {self.state.peak_force:.2f} N; inserted {self.insertion_depth * 1000:.2f} mm; required >= {self.config.insertion_depth_threshold * 1000:g} mm'

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, mechanism=MECHANISM,
                    mechanism_asset_sha256=dict(self._asset_hashes), reset_index=self.reset_index,
                    replay_comparison_fields=list(REPLAY_FIELDS), object_pose_paths=list(self.paths),
                    articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES},
                    contact_pair=list(self.contact_paths), insertion_depth_threshold=self.config.insertion_depth_threshold,
                    time_limit=self.config.time_limit, normal_alignment_min=NORMAL_ALIGNMENT_MIN,
                    success_rule='insertion reaches threshold after hammer inward contact, with no non-hammer inward load',
                    nail_top_tolerance=NAIL_TOP_TOLERANCE_M, nail_radius_tolerance=NAIL_RADIUS_TOLERANCE_M,
                    inward_force_epsilon_n=INWARD_FORCE_EPSILON_N, failure_reasons=list(FAILURE_REASONS),
                    nail_guide=dict(self._guide), force_units='N',
                    force_sampling='fresh impulse divided by physics timestep; face normal force excludes friction',
                    nail_event_history='task_result.nail_events: continuous hammer inward-load intervals with '
                                       'steps, times, colliders, integrated impulse and peak force; first foreign inward load',
                    hammer_impulse_sampling='cumulative inward normal plus friction impulse at physics rate; '
                                            'no cached sleeping loads')


    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def close(self):
        close_task(self)
