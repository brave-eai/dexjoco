"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS
import numpy as np
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.control.actions import SIDES
from .config import IPAD, MECHANISM, PASSCODE, REPLAY_FIELDS, SCENE_PATH, STAND, UnlockPhoneConfig
from .geometry import checked_pose, rotation_wxyz
from .state import UnlockPhoneTaskState
from .mechanism import read_key_contacts
from .visuals import update_display
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class UnlockPhoneEnv:
    task_name = 'unlock_phone'
    replay_geometry_fields = FIELDS
    state_fields = ('tcp_pose', 'gripper_pose', 'ipad_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import Usd, UsdPhysics, PhysicsSchemaTools, PhysxSchema, UsdShade
        self.runtime = runtime
        self.config = config or UnlockPhoneConfig()
        self.paths = (IPAD, STAND)
        self._physics = get_physx_simulation_interface()
        self._lost_event = int(ContactEventType.CONTACT_LOST)
        stage = runtime.stage
        body = stage.GetPrimAtPath(IPAD)
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Missing dynamic phone')
        stand = stage.GetPrimAtPath(STAND)
        if not stand or not stand.HasAPI(UsdPhysics.RigidBodyAPI) or stand.GetAttribute('physics:kinematicEnabled').Get():
            raise ValueError('Phone stand must be a dynamic rigid body')

        def collider_ids(path):
            return {PhysicsSchemaTools.sdfPathToInt(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.CollisionAPI)}
        self._own_ids = collider_ids(IPAD)
        self._stand_ids = collider_ids(STAND)
        self._digit_ids = {}
        self.contact_paths = []
        for digit in range(10):
            path = IPAD + '/KeyContacts/Key_' + str(digit)
            p = stage.GetPrimAtPath(path)
            if not p or not p.HasAPI(UsdPhysics.CollisionAPI) or p.GetAttribute('task:digit').Get() != digit:
                raise ValueError('Missing authored digit contact block: ' + path)
            self.contact_paths.append(path)
            self._digit_ids[PhysicsSchemaTools.sdfPathToInt(p.GetPath())] = digit
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
        self._surface = UsdShade.Shader(stage.GetPrimAtPath(IPAD + '/Materials/Screen/Surface'))
        self._texture = UsdShade.Shader(stage.GetPrimAtPath(IPAD + '/Materials/Screen/Texture'))
        self._highlights = [stage.GetPrimAtPath(IPAD + '/KeyHighlights/Key_' + str(k)).GetAttribute('visibility') for k in range(10)]
        self._generation = -1
        self._was_stopped = False
        self._closed = False
        self.reset_index = -1
        self.tactile = None
        self._display_key = None
        self._clear()
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
        self.sync()

    def _clear(self):
        self.state = UnlockPhoneTaskState(self.config)
        self._display_key = None
        self._update_display()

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
            raise ValueError('SceneRuntime must register the phone and stand')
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
            raise ValueError('UnlockPhone requires both Panda-Sharpa robots')
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1

    def sync(self):
        if self._closed:
            raise RuntimeError('UnlockPhone environment is closed')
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

        def after_step(runtime):
            self.sync()
            if started is not None and (not self.runtime.world.is_stopped()):
                dt = self.runtime.world.current_time - started
                if dt > 0:
                    report = self._physics.get_full_contact_report()
                    digits, supported = read_key_contacts(report[0], self._digit_ids, self._own_ids, self._stand_ids, self._lost_event)
                    pose = self._pose(IPAD)
                    self.state.advance(dt, lift_height=pose[2] - self.initial_poses[IPAD][2], upright_cosine=rotation_wxyz(pose[3:])[2, 0], contacts=digits, stand_contact=supported)
                    if self.tactile is not None:
                        self.tactile.update(report)
                    self._update_display()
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
                       ipad_ori_pose=self.initial_poses[IPAD].copy()),
            robot_joint_position=robot.joint_position,
            robot_joint_velocity=robot.joint_velocity,
            object_pose=np.stack([self._pose(p) for p in self.paths]),
            object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self.paths]),
            screen_on=np.bool_(s.screen_on), wake_elapsed=np.float64(s.wake_elapsed),
            key_contacts=np.array([i in s.key_contacts for i in range(10)], dtype=bool),
            code_length=np.int64(len(s.entered_code)), failed=np.bool_(s.failed),
            release_elapsed=np.float64(s.release_elapsed), input_armed=np.bool_(s.input_armed),
            unlocked=np.bool_(s.unlocked), unlock_elapsed=np.float64(s.unlock_elapsed),
            highlight_steps=np.array(s.highlight_steps, dtype=np.int64),
            screen_brightness=np.float64(s.screen_brightness), desktop_visible=np.bool_(s.desktop_visible),
            **(self.tactile.read() if self.tactile is not None else {}),
        )

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, failed=s.failed, elapsed=s.elapsed, task_steps=s.steps, status=s.status, screen_on=s.screen_on, wake_elapsed=s.wake_elapsed, unlocked=s.unlocked, unlock_elapsed=s.unlock_elapsed, entered_code=s.entered_code, key_contacts=list(s.key_contacts), highlight_steps=list(s.highlight_steps), screen_brightness=s.screen_brightness, desktop_visible=s.desktop_visible, desktop_elapsed=s.desktop_elapsed, end_reason='success' if s.succeed else s.failure_reason if s.failed else 'time_limit' if s.truncated else '', reset_generation=self.runtime.reset_generation)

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
            raise ValueError('Unsupported unlock_phone reset recipe')
        for key in ('task', 'layout'):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported unlock_phone reset recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(expected['initial_poses']):
            raise ValueError('Reset recipe must preserve the phone and stand frames')
        for path, pose in poses.items():
            if not np.allclose(checked_pose(pose), expected['initial_poses'][path], atol=1e-07, rtol=0):
                raise ValueError(f'Reset recipe changes the authored pose: {path}')
        return self.reset()

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        return self.initial_poses[IPAD][:3].copy()

    def collection_status(self):
        return self.state.status

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name, mechanism=MECHANISM, reset_index=self.reset_index, replay_comparison_fields=list(REPLAY_FIELDS), object_pose_paths=list(self.paths), articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES}, contact_paths=list(self.contact_paths), password=PASSCODE, lift_height_m=self.config.lift_height_m, release_seconds=self.config.release_seconds, highlight_duration_steps=self.config.highlight_duration_steps, transition_seconds=self.config.transition_seconds, wake_transition_seconds=self.config.wake_transition_seconds, success_delay_seconds=self.config.success_delay_seconds, screen_up_axis=[1, 0, 0], time_limit=self.config.time_limit, success_rule=f'lift off stand to fade in passcode screen; exclusive contacts {PASSCODE} with release; fade to desktop in 0.2 simulation seconds, then hold for one simulation second; wrong or overlapping digits fail until reset')


    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def _update_display(self):
        s = self.state
        update_display(self, screen_on=s.screen_on, failed=s.failed, desktop_visible=s.desktop_visible,
                       code_length=len(s.entered_code), highlight_steps=s.highlight_steps,
                       screen_brightness=s.screen_brightness, unlocked=s.unlocked)

    def update_playback_visuals(self, fields):
        update_display(self, screen_on=bool(fields['screen_on']), failed=bool(fields['failed']),
                       desktop_visible=bool(fields['desktop_visible']), code_length=int(fields['code_length']),
                       highlight_steps=tuple(fields['highlight_steps']),
                       screen_brightness=float(fields['screen_brightness']), unlocked=bool(fields['unlocked']))

    def close(self):
        close_task(self)
