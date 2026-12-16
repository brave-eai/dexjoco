"""Task environment: lifecycle, component orchestration and episode interface."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry, reapply_replay_geometry
from .replay_geometry import FIELDS, validate

import numpy as np
import time
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.control.actions import SIDES
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS, FAILURE_REASONS, WORKTOP_PATH
from .config import ASSETS, CardSwipingConfig, MECHANISM, REPLAY_FIELDS, SwipeGuideConfig
from .geometry import SwipeGeometry, checked_pose, card_below_worktop
from .mechanism import SwipeGuide
from .state import CardSwipingTaskState


class CardSwipingEnv:
    task_name = 'card_swiping'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdGeom, UsdPhysics

        self.runtime, self.config = runtime, config or CardSwipingConfig()
        c, stage = self.config, runtime.stage
        self.reset_index = -1
        for path in (c.card_path, c.pos_path):
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Task object must be a rigid body: {path}')
            if (prim.GetAttribute('physics:kinematicEnabled').Get()
                    or prim.GetAttribute('physics:rigidBodyEnabled').Get() is False):
                raise ValueError(f'Task object must be dynamic: {path}')
        collider = stage.GetPrimAtPath(c.card_path+'/Collision')
        if not collider or not collider.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError('Card collision mesh is missing')
        cache = UsdGeom.XformCache()

        def boxes(root, names):
            centres, halves = [], []
            frame = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root))
            for name in names:
                p = stage.GetPrimAtPath(root+'/SwipeDetectors/'+name)
                if not p or not p.IsA(UsdGeom.Cube) or p.HasAPI(UsdPhysics.CollisionAPI):
                    raise ValueError(f'Detector must be a nonblocking Cube: {root}/{name}')
                t = cache.GetLocalToWorldTransform(p)*frame.GetInverse()
                centres.append(t.ExtractTranslation())
                halves.append(np.linalg.norm(np.asarray(t)[:3, :3], axis=1)*UsdGeom.Cube(p).GetSizeAttr().Get()/2)
            return np.array(centres), np.array(halves)

        gates, gh = boxes(c.pos_path, ('A', 'B'))
        markers, mh = boxes(c.card_path, ('C', 'D'))
        self.geometry = SwipeGeometry(gates, gh, markers, mh)
        self.guide = SwipeGuide(stage, '/World/Objects/SwipeGuide', SwipeGuideConfig(enabled=c.swipe_assist),
                                c.card_path, c.pos_path)
        from dexjoco2.randomization.physics import bind_physics_config
        bind_physics_config(self.guide, runtime, "guide")
        self._physics = get_physx_simulation_interface()
        self._closed, self._was_stopped, self._generation = False, False, -1
        self.state = CardSwipingTaskState(c)
        self._sample = None
        self._screen_success = None
        self._set_screen(False)
        self.tactile = None
        if c.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=c.tactile_resolution_step, method=c.tactile_method)
        self.sync()

    def _set_screen(self, success):
        """Swap the whole LCD in the session layer, preserving source assets."""
        if self._screen_success == success:
            return
        from pxr import Sdf, Usd

        filename = 'pos_screen_success.png' if success else 'pos_screen_english.png'
        texture = ASSETS/'core/pos/textures'/filename
        stage = self.runtime.stage
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            # Both channels use the screen image; leaving emission unchanged
            # would keep the payment UI visible beneath the success message.
            for shader in ('Texture', 'EmissionTexture'):
                path = self.config.pos_path+'/Looks/LCD/'+shader
                attribute = stage.GetPrimAtPath(path).GetAttribute('inputs:file')
                if not attribute:
                    raise ValueError(f'POS screen texture is missing: {path}')
                attribute.Set(Sdf.AssetPath(str(texture.resolve())))
        self._screen_success = success

    def _clear(self):
        self.guide.reset()
        self.state = CardSwipingTaskState(self.config)
        self._sample = None
        self._screen_success = None  # Reset may have restored session-layer material opinions.
        self._set_screen(False)

    def _rebuild(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        worktop = self.runtime.stage.GetPrimAtPath(WORKTOP_PATH)
        if not worktop or not worktop.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError('Card task requires the worktop collision surface')
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(worktop).ComputeAlignedRange()
        self.worktop_height = float(bounds.GetMax()[2])
        if bounds.IsEmpty() or not np.isfinite(self.worktop_height):
            raise ValueError('Invalid worktop bounds')
        reapply_replay_geometry(self)
        paths = (self.config.card_path, self.config.pos_path)
        self.objects = {}
        for obj in self.runtime.objects:
            for path in obj.prim_paths:
                if path in paths:
                    if len(obj.prim_paths) != 1:
                        raise ValueError('Task views must contain one body')
                    self.objects[path] = obj
        if len(self.objects) != 2:
            raise ValueError('SceneRuntime must register card and POS')
        self.initial_poses = {}
        for path, obj in self.objects.items():
            default = obj.get_default_state()
            positions, orientations = np.asarray(default.positions).copy(), np.asarray(default.orientations).copy()
            obj.set_world_poses(positions, orientations)
            obj.set_velocities(np.zeros((1, 6)))
            self.initial_poses[path] = np.r_[positions[0], orientations[0]]
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.sync_render_pose()
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('Swipe task requires both Panda-Sharpa robots')
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('Swipe environment is closed')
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

    def update(self, *, render=False, before_step=None, timings=None):
        self.sync()
        started = None

        def control(runtime):
            nonlocal started
            self.sync()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)
            self.guide.update(self._pose(self.config.card_path), self._pose(self.config.pos_path),
                              self.objects[self.config.card_path], self.objects[self.config.pos_path],
                              runtime.world.get_physics_dt())

        self.runtime.update(render=render, before_step=control, timings=timings)
        self.sync()
        if started is not None and not self.runtime.world.is_stopped():
            dt = self.runtime.world.current_time-started
            if dt > 0:
                sensor_started = time.perf_counter()
                card, pos = self._pose(self.config.card_path), self._pose(self.config.pos_path)
                self._sample = self.geometry.sample(card, pos)
                in_slot = self.guide.geometry.sample(card, pos)['fits']
                dropped = card_below_worktop(card, self.guide.geometry.half_size,
                                             self.worktop_height, self.config.drop_margin_m)
                self.state.advance(dt, sample=self._sample, geometry=self.geometry,
                                   in_slot=in_slot, dropped_off_table=dropped)
                self._set_screen(self.state.succeed)
                if self.tactile is not None:
                    self.tactile.update(self._physics.get_full_contact_report())
                if timings is not None:
                    elapsed = time.perf_counter()-sensor_started
                    timings['tactile_s'] = timings.get('tactile_s', 0)+elapsed
                    timings['tactile_max_s'] = max(timings.get('tactile_max_s', 0), elapsed)
        return self.info()

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, failure_reason=s.failure_reason,
                    elapsed=s.elapsed, task_steps=s.steps, status=s.status,
                    swipe_guide_phase=('free', 'aligning', 'sliding')[self.guide.state.phase],
                    swipe_in_slot=s.in_slot, swipe_attempt=s.attempt,
                    detector_contact_times=[[None if np.isnan(t) else float(t) for t in row] for row in s.contacts],
                    end_reason=s.failure_reason if s.failed else 'success' if s.succeed else ('time_limit' if s.truncated else ''),
                    reset_generation=self.runtime.reset_generation)

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        robot = read_robot_observation(self._robots)
        paths = (self.config.pos_path, self.config.card_path)
        observation = dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                                     pos_ori_pose=self.initial_poses[paths[0]].copy(),
                                     card_ori_pose=self.initial_poses[paths[1]].copy()),
                           robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
                           object_pose=np.stack([self._pose(p) for p in paths]),
                           object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in paths]),
                           detector_contact_times=np.nan_to_num(self.state.contacts, nan=-1.),
                           swipe_completed=np.bool_(self.state.swipe_completed),
                           swipe_in_slot=np.bool_(self.state.in_slot),
                           swipe_attempt=np.int32(self.state.attempt),
                           failure_code=np.int64(self.state.failure_code),
                           failure_time_s=np.float64(self.state.failure_time_s),
                           swipe_guide_state=self.guide.observation())
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = self.state, self.state.done
        info = self.update(before_step=before_step, render=render, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not done))
        return self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(task=self.task_name, layout='authored', initial_poses={p: v.tolist() for p, v in self.initial_poses.items()})

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported card-swiping reset recipe')
        for key in ('task', 'layout'):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported card-swiping reset recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(expected['initial_poses']):
            raise ValueError('Reset recipe must preserve the card and POS frames')
        for path, pose in poses.items():
            if not np.allclose(checked_pose(pose), expected['initial_poses'][path], rtol=0, atol=1e-7):
                raise ValueError(f'Reset recipe changes the authored pose: {path}')
        return self.reset()

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed,
                                     unsupported='Card swiping currently uses the authored card/POS layout')

    def collection_camera_target(self):
        return self._pose(self.config.pos_path)[:3] + np.array([0., 0., .06])

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_status(self):
        return (f'{self.state.status}; A {np.isfinite(self.state.contacts[0]).sum()}/2, '
                f'B {np.isfinite(self.state.contacts[1]).sum()}/2; '
                f'{self.state.swipe_duration:.2f}/{self.config.swipe_time_limit:.2f}s; '
                f'slot: {("free", "aligning", "locked")[self.guide.state.phase]}')

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, mechanism=MECHANISM, pos_mounting='free',
                    swipe_assist=self.guide.metadata(),
                    time_limit=self.config.time_limit,
                    replay_comparison_fields=list(REPLAY_FIELDS), reset_index=self.reset_index,
                    detector_contact_times_missing=-1.,
                    object_pose_paths=[self.config.pos_path, self.config.card_path],
                    articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES},
                    swipe_time_limit=self.config.swipe_time_limit, detector_order='A_then_B_per_marker',
                    reverse_tolerance_m=self.config.reverse_tolerance_m,
                    success_rule='each marker crosses A then B in the A-to-B slot direction within swipe_time_limit in one continuous slot visit; retreat of either marker beyond reverse_tolerance_m from its furthest position or exit clears progress',
                    detector_gates=['A', 'B'], detector_markers=['C', 'D'],
                    detector_geometry=self.geometry.metadata(),
                    drop_geometry=dict(worktop_path=WORKTOP_PATH, worktop_height_m=self.worktop_height,
                                       card_half_size_m=self.guide.geometry.half_size.tolist(),
                                       margin_m=self.config.drop_margin_m),
                    failure_rule='entire oriented card below worktop height minus margin; irreversible until reset, including after swipe completion',
                    failure_reasons=list(FAILURE_REASONS),
                    swipe_attempt_semantics='0 before entry; increments on each entry before success; all progress clears on exit',
                    swipe_in_slot_semantics='actual card mid-plane has a finite-area patch inside the thickness-eroded slot at this physics step',
                    detector_contact_type='nonblocking swept geometric overlap')

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def update_playback_visuals(self, fields):
        self._set_screen(bool(fields['swipe_completed']) and int(fields['failure_code']) == 0)

    def close(self):
        close_task(self)
