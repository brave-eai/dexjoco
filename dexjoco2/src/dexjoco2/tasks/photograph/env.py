"""Task lifecycle, component orchestration, collection and replay."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from .replay_geometry import FIELDS
from dexjoco2.tasks.common.lifecycle import close_task, configure_task_layout, reset_task
from dexjoco2.tasks.common.poses import initial_poses
import hashlib
import numpy as np
from dexjoco2.control.actions import SIDES
from .config import BODY, CAMERA, LENS, MECHANISM, PhotographConfig, REPLAY_FIELDS, ROOT, SCENE_PATH, SHUTTER
from .geometry import checked_pose, evaluate_framing, rotation_wxyz
from .state import PhotographTaskState
from .mechanism import external_shutter_contact
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, layout_for
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS

class PhotographEnv:
    task_name = 'photograph'
    replay_geometry_fields = FIELDS
    state_fields = ('tcp_pose', 'gripper_pose', 'camera_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface, get_physx_scene_query_interface
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
        self.runtime = runtime
        self.config = config or PhotographConfig()
        self._scene_query = get_physx_scene_query_interface()
        self._paths = (BODY, SHUTTER)
        self._physics = get_physx_simulation_interface()
        stage = runtime.stage
        source = Usd.Stage.Open(stage.GetRootLayer())
        self._authored_poses = {}
        for path in self._paths:
            prim = source.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Missing body: {path}')
            m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            q = m.ExtractRotationQuat().GetNormalized()
            self._authored_poses[path] = np.r_[m.ExtractTranslation(), q.GetReal(), q.GetImaginary()]
        subject = source.GetPrimAtPath(CAMERA).GetRelationship('task:subject').GetTargets()
        if len(subject) != 1:
            raise ValueError('Camera must reference one subject')
        self.subject_path = str(subject[0])
        self.subject_support = tuple((str(p) for p in source.GetPrimAtPath(CAMERA).GetRelationship('task:subjectSupport').GetTargets()))
        points = []
        for prim in Usd.PrimRange(source.GetPrimAtPath(subject[0])):
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != 'invisible':
                matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
                points.extend((matrix.Transform(tuple(map(float, p))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()))
        points = np.asarray(points)
        lo, hi = (points.min(0), points.max(0))
        self.subject_corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.visibility_points = []
        for fraction in (0.0, 0.5, 1.0):
            z = lo[2] + fraction * (hi[2] - lo[2])
            difference = np.abs(points[:, 2] - z)
            band = points[difference <= difference.min() + 0.025 * (hi[2] - lo[2])]
            mid = (band[:, 1].min() + band[:, 1].max()) / 2
            central = band[np.abs(band[:, 1] - mid) < 0.12 * (hi[1] - lo[1])]
            if not len(central):
                central = band[np.argsort(np.abs(band[:, 1] - mid))[:8]]
            self.visibility_points.append(central[np.argmin(central[:, 0])])
        lens = UsdGeom.Camera(source.GetPrimAtPath(LENS))
        body_inv = UsdGeom.Xformable(source.GetPrimAtPath(BODY)).ComputeLocalToWorldTransform(0).GetInverse()
        self.lens_position = np.array((lens.ComputeLocalToWorldTransform(0) * body_inv).ExtractTranslation())
        self._lens_occlusion = runtime.camera_displays[LENS].occlusion
        self._rim_position = np.array((lens.ComputeLocalToWorldTransform(0) * body_inv).Transform(Gf.Vec3d(*self._lens_occlusion.center)))
        self._optics = (lens.GetHorizontalApertureAttr().Get(), lens.GetVerticalApertureAttr().Get(), lens.GetFocalLengthAttr().Get())
        self._camera_ids = {PhysicsSchemaTools.sdfPathToInt(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(CAMERA)) if p.HasAPI(UsdPhysics.CollisionAPI)}
        self._shutter_ids = {PhysicsSchemaTools.sdfPathToInt(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(SHUTTER)) if p.HasAPI(UsdPhysics.CollisionAPI)}
        from omni.physx.bindings._physx import ContactEventType
        self._lost = int(ContactEventType.CONTACT_LOST)
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(SHUTTER)).CreateThresholdAttr(0)
        self._asset_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [SCENE_PATH, *sorted((p for p in (ROOT / 'assets/tasks/photograph').rglob('*') if p.is_file()))]}
        self._generation = -1
        self._was_stopped = False
        self._closed = False
        self.reset_index = -1
        self.tactile = None
        self.display = None
        self._visibility_aid = None
        self._clear()
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
        self.sync()
        if self.config.enable_live_view:
            self.display = runtime.camera_displays[LENS]

    def set_collection_visibility(self, enabled):
        """Show the shutter outline only while a collection session owns it."""
        if enabled:
            if self._visibility_aid is None:
                from .visuals import ShutterCollectionOutline
                self._visibility_aid = ShutterCollectionOutline(self.runtime.stage)
        elif self._visibility_aid is not None:
            self._visibility_aid.close()
            self._visibility_aid = None

    def _clear(self):
        self.state = PhotographTaskState(self.config)
        self.image_bounds = np.zeros(4)
        if self.display is not None:
            self.display.update(False)

    def _rebuild(self):
        if layout_for(self) is not None:
            from pxr import UsdGeom
            self._authored_poses = initial_poses(self.runtime, self._authored_poses)
        from isaacsim.core.prims import RigidPrim
        self.camera = self.runtime.robots[CAMERA]
        self._joint_index = list(self.camera.dof_names).index('ShutterSlide')
        self.objects = {}
        for i, path in enumerate(self._paths):
            body = RigidPrim(prim_paths_expr=path, name=f'photograph_body_{i}', reset_xform_properties=False)
            body.initialize()
            self.objects[path] = body
        self._robots = bind_robots(self.runtime.robots.values())
        if self._robots and set(self._robots) != set(SIDES):
            raise ValueError('Both Panda-Sharpa robots required')
        pose = self._authored_poses[BODY]
        self.camera.set_world_pose(position=pose[:3].copy(), orientation=pose[3:].copy())
        self.camera.set_linear_velocity(np.zeros(3))
        self.camera.set_angular_velocity(np.zeros(3))
        self.camera.set_joint_positions(np.zeros(1))
        self.camera.set_joint_velocities(np.zeros(1))
        self.initial_poses = {p: v.copy() for p, v in self._authored_poses.items()}
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1
        self.runtime.sync_render_pose()

    def _pose(self, path=BODY):
        return read_object_pose(self.objects[path], path)

    def _joints(self):
        return (float(self.camera.get_joint_positions()[self._joint_index]), float(self.camera.get_joint_velocities()[self._joint_index]))

    def _subject_visible(self, pose):
        rotation = rotation_wxyz(pose[3:])
        if self._lens_occlusion.gain(pose[:3] + rotation @ self._rim_position, rotation[:, 2]) == 0:
            return False
        eye = pose[:3] + rotation @ self.lens_position
        for point in self.visibility_points:
            delta = point - eye
            distance = float(np.linalg.norm(delta))
            blocked = False

            def check(hit):
                nonlocal blocked
                path = str(hit.collision)
                if any((path.startswith(p + '/') for p in (self.subject_path, *self.subject_support))):
                    return True
                blocked = True
                return False
            self._scene_query.raycast_all(eye.tolist(), (delta / distance).tolist(), max(0.0, distance - 0.01), check, True)
            if blocked:
                return False
        return True

    def sync(self):
        if self._closed:
            raise RuntimeError('Photograph environment is closed')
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
                    pose = self._pose()
                    c = self.config
                    framed, self.image_bounds = evaluate_framing(pose, self.subject_corners, self.lens_position, *self._optics, c.framing_margin, c.minimum_image_height, c.maximum_image_height)
                    framed = framed and self._subject_visible(pose)
                    report = self._physics.get_full_contact_report()
                    contact = external_shutter_contact(report[0], self._shutter_ids, self._camera_ids, self._lost)
                    self.state.advance(dt, framed=framed, axis_cosine=rotation_wxyz(pose[3:])[0, 2], contact=contact, travel=self._joints()[0])
                    if self.tactile is not None:
                        self.tactile.update(report)
            if self.display is not None:
                self.display.update(self.state.flash_remaining > 0)
        self.runtime.update(render=render, before_step=control, timings=timings, after_step=after_step)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics')
        robot = read_robot_observation(self._robots, allow_missing=True)
        q, qd = self._joints()
        s = self.state
        return dict(state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose, camera_ori_pose=self.initial_poses[BODY].copy()), shutter_travel=np.array([q]), object_pose=np.stack([self._pose(p) for p in self._paths]), object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in self._paths]), robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity, subject_framed=np.bool_(s.subject_framed), axis_aligned=np.bool_(s.axis_aligned), shutter_contact=np.bool_(s.shutter_contact), shutter_pressed=np.bool_(s.shutter_pressed), shutter_velocity=np.array([qd]), subject_image_bounds=self.image_bounds.copy(), axis_angle_degrees=np.float64(s.axis_angle_degrees), screen_flash=np.bool_(s.flash_remaining > 0), shutter_press_count=np.int64(s.shutter_press_count), **self.tactile.read() if self.tactile is not None else {})

    def info(self):
        self.sync()
        s = self.state
        return dict(succeed=s.succeed, subject_framed=s.subject_framed, axis_aligned=s.axis_aligned, shutter_contact=s.shutter_contact, shutter_pressed=s.shutter_pressed, shutter_press_count=s.shutter_press_count, screen_flash=s.flash_remaining > 0, axis_angle_degrees=s.axis_angle_degrees, elapsed=s.elapsed, task_steps=s.steps, status=s.status, end_reason='success' if s.succeed else 'time_limit' if s.truncated else '', reset_generation=self.runtime.reset_generation)

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = (self.state, self.state.done)
        info = self.update(render=render, before_step=before_step, timings=timings)
        return (self.observe(), float(self.state.succeed and (self.state is not previous or not done)), self.state.succeed, self.state.truncated, info)

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(layout='authored', initial_poses={p: v.tolist() for p, v in self.initial_poses.items()}, initial_joint_positions=[0.0])

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported photograph reset recipe')
        for key in ('layout',):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported reset recipe: {key}')
        if not isinstance(recipe['initial_poses'], dict) or set(recipe['initial_poses']) != set(self.initial_poses):
            raise ValueError('Invalid initial poses')
        for path, value in recipe['initial_poses'].items():
            if not np.allclose(checked_pose(value), self.initial_poses[path], rtol=0, atol=1e-07):
                raise ValueError('Recipe changes the authored pose')
        q = np.asarray(recipe['initial_joint_positions'], dtype=float)
        if q.shape != (1,) or not np.isfinite(q).all() or (not np.allclose(q, 0, rtol=0, atol=1e-07)):
            raise ValueError('Recipe changes the shutter state')
        return self.reset()

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        return self.initial_poses[BODY][:3].copy()

    def collection_status(self):
        return self.state.status

    @with_replay_geometry
    def collection_metadata(self):
        c = self.config
        return dict(task_name=self.task_name, lens_table_occlusion=self._lens_occlusion.metadata(), visual_profile='collection_shutter_outline' if self._visibility_aid is not None else 'physical', mechanism=MECHANISM, mechanism_asset_sha256=self._asset_hashes, time_limit=c.time_limit, axis_tolerance_degrees=c.axis_tolerance_degrees, framing_margin=c.framing_margin, minimum_image_height=c.minimum_image_height, maximum_image_height=c.maximum_image_height, press_depth_m=c.press_depth_m, release_depth_m=c.release_depth_m, flash_seconds=c.flash_seconds, replay_comparison_fields=list(REPLAY_FIELDS), reset_index=self.reset_index, object_pose_paths=list(self._paths), subject_support_paths=list(self.subject_support), subject_visibility_points=np.asarray(self.visibility_points).tolist(), subject_path=self.subject_path, subject_world_corners=self.subject_corners.tolist(), lens_position=self.lens_position.tolist(), optics=list(self._optics), success_condition='full_subject_visible_in_camera_image_AND_external_contact_press_threshold_crossing_same_physics_step', articulation_joint_names={side: list(v[0].dof_names) for side, v in self._robots.items()})


    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def update_playback_visuals(self, fields):
        if self.display is not None:
            self.display.update(bool(fields['screen_flash']))

    def close(self):
        self.set_collection_visibility(False)
        close_task(self)

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)
