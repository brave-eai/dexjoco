"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry, reapply_replay_geometry
from .replay_geometry import FIELDS, validate
import math
import numpy as np
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.control.actions import SIDES
from .config import BODY, CAMERA_PATH, ClickMouseConfig, LEFT, MECHANISM, MONITOR, MOUSE, PAD, REPLAY_FIELDS, RIGHT
from .geometry import checked_pose, footprint_inside, rotation_wxyz
from .state import ClickMouseTaskState
from .mechanism import read_contacts
from .visuals import update_display
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.tasks.common.poses import initial_poses
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class ClickMouseEnv:
    task_name = 'click_mouse'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)
    state_fields = ('tcp_pose', 'gripper_pose', 'mouse_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysicsSchemaTools, PhysxSchema
        self.runtime = runtime
        self.config = config or ClickMouseConfig()
        self.paths = (BODY, LEFT, RIGHT)
        self.object_paths = (*self.paths, PAD)
        stage = runtime.stage
        self._physics = get_physx_simulation_interface()
        self._lost_event = int(ContactEventType.CONTACT_LOST)

        def collider_paths(path):
            return [p.GetPath() for p in Usd.PrimRange(stage.GetPrimAtPath(path))
                    if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]

        to_id = PhysicsSchemaTools.sdfPathToInt
        left_paths = collider_paths(LEFT)
        self._own_ids = {to_id(p) for p in collider_paths(MOUSE)}
        self._left_ids = {to_id(p) for p in left_paths}
        self._pad_ids = {to_id(p) for p in collider_paths(PAD)}
        self.contact_paths = list(map(str, left_paths))
        if not self._left_ids or not self._pad_ids:
            raise ValueError('Mouse and pad need authored colliders')
        self.local_corners = {}
        for path in self.paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError('Missing mouse rigid body: ' + path)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            inv = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).GetInverse()
            points = []
            for p in Usd.PrimRange(prim):
                if p.IsA(UsdGeom.Mesh):
                    mat = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) * inv
                    points.extend((mat.Transform(Gf.Vec3d(v)) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()))
            points = np.asarray(points)
            lo, hi = (points.min(0), points.max(0))
            self.local_corners[path] = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        pad = stage.GetPrimAtPath(PAD)
        self.pad_corner_radius = float(pad.GetAttribute('task:cornerRadius').Get() or 0.0)
        box = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeUntransformedBound(pad).ComputeAlignedRange()
        self.pad_lower, self.pad_upper = (np.array(box.GetMin()), np.array(box.GetMax()))
        self._backlight = UsdShade.Shader(stage.GetPrimAtPath(MONITOR + '/Looks/m_72/Wallpaper')).GetInput('scale')
        self._generation = -1
        self._was_stopped = self._closed = False
        self.reset_index = -1
        self.tactile = None
        self._clear()
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
        self.sync()

    def _clear(self):
        self.state = ClickMouseTaskState(self.config)
        self._display_brightness = None
        update_display(self, screen_on=self.state.screen_on, screen_elapsed=self.state.screen_elapsed)

    def _rebuild(self):
        reapply_replay_geometry(self)
        self.mouse = self.runtime.mechanisms[MOUSE]
        self._joint_indices = np.array([list(self.mouse.dof_names).index('mouse_joint_' + str(i)) for i in (0, 1)])
        self.initial_poses = initial_poses(self.runtime, self.object_paths)
        self.objects = {p: obj for obj in self.runtime.objects for p in obj.prim_paths if p in self.object_paths}
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('click_mouse requires both Panda-Sharpa robots')
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def _pose(self, path):
        return read_object_pose(self.objects[path], path)

    def mouse_on_pad(self, pad_contact):
        points = []
        for path in self.paths:
            pose = self._pose(path)
            points.extend(self.local_corners[path] @ rotation_wxyz(pose[3:]).T + pose[:3])
        pad_pose = self._pose(PAD)
        local = (np.asarray(points) - pad_pose[:3]) @ rotation_wxyz(pad_pose[3:])
        base = self._pose(BODY)
        upright = rotation_wxyz(base[3:])[2, 1] > math.cos(math.radians(20))
        return bool(pad_contact and upright and footprint_inside(local[:, :3], self.pad_lower, self.pad_upper, corner_radius=self.pad_corner_radius))

    def sync(self):
        if self._closed:
            raise RuntimeError('ClickMouse environment is closed')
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
                    left, supported = read_contacts(report[0], self._left_ids, self._own_ids, self._pad_ids, self._lost_event)
                    q = self.mouse.get_joint_positions()[self._joint_indices]
                    self.state.advance(dt, mouse_on_pad=self.mouse_on_pad(supported), pad_contact=supported, left_contact=left, left_travel_m=float(q[0]))
                    if self.tactile is not None:
                        self.tactile.update(report)
                    update_display(self, screen_on=self.state.screen_on, screen_elapsed=self.state.screen_elapsed)
        self.runtime.update(render=render, before_step=control, timings=timings, after_step=after_step)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics')
        robot = read_robot_observation(self._robots, allow_missing=True)
        s = self.state
        extra = {name: np.asarray(getattr(s, name)) for name in REPLAY_FIELDS if not name.startswith('mouse_joint_')}
        return dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose, mouse_ori_pose=self.initial_poses[BODY].copy()), robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity, object_pose=np.stack([self._pose(p) for p in self.object_paths]), object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.object_paths]), mouse_joint_position=self.mouse.get_joint_positions()[self._joint_indices].astype(np.float64), mouse_joint_velocity=self.mouse.get_joint_velocities()[self._joint_indices].astype(np.float64), **extra, **self.tactile.read() if self.tactile is not None else {})

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, elapsed=s.elapsed, task_steps=s.steps, status=s.status, mouse_on_pad=s.mouse_on_pad, pad_contact=s.pad_contact, left_contact=s.left_contact, left_pressed=s.left_pressed, click_count=s.click_count, screen_on=s.screen_on, screen_elapsed=s.screen_elapsed, end_reason='off_pad_click' if s.failed else 'success' if s.succeed else 'time_limit' if s.truncated else '', reset_generation=self.runtime.reset_generation)

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = (self.state, self.state.done)
        info = self.update(before_step=before_step, render=render, timings=timings)
        return (self.observe(), float(self.state.succeed and (self.state is not previous or not done)), self.state.succeed or self.state.failed, self.state.truncated, info)

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(task=self.task_name, layout='authored', initial_poses={p: v.tolist() for p, v in self.initial_poses.items()})

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported click_mouse reset recipe')
        for key in ('task', 'layout'):
            if recipe[key] != expected[key]:
                raise ValueError('Unsupported click_mouse reset recipe: ' + key)
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(expected['initial_poses']):
            raise ValueError('Reset recipe must preserve mouse and pad body frames')
        for path, pose in poses.items():
            if not np.allclose(checked_pose(pose), expected['initial_poses'][path], atol=1e-06, rtol=0):
                raise ValueError('Reset recipe changes authored pose: ' + path)
        return self.reset()

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def collection_camera_path(self):
        return CAMERA_PATH

    def collection_camera_target(self):
        return self.initial_poses[BODY][:3].copy()

    def collection_status(self):
        return self.state.status

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, mechanism=MECHANISM, reset_index=self.reset_index, replay_comparison_fields=list(REPLAY_FIELDS), object_pose_paths=list(self.object_paths), articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES}, mouse_joint_names=['mouse_joint_0', 'mouse_joint_1'], contact_paths=self.contact_paths, press_depth_m=self.config.press_depth_m, release_depth_m=self.config.release_depth_m, success_delay_seconds=self.config.success_delay_seconds, time_limit=self.config.time_limit, success_rule='fresh physical left press off pad fails the episode; on pad wakes screen; success after configured wake delay')


    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def update_playback_visuals(self, fields):
        update_display(self, screen_on=bool(fields['screen_on']), screen_elapsed=float(fields['screen_elapsed']))

    def close(self):
        close_task(self)
