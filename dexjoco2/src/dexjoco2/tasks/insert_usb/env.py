"""Task environment: lifecycle, component orchestration and episode interface."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry, reapply_replay_geometry
from .replay_geometry import FIELDS

import numpy as np
import time
from dataclasses import replace
from dexjoco2.tasks.common.lifecycle import close_task
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe, configure_layout, layout_for
from dexjoco2.control.actions import SIDES, pose_matrix
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS, REPLAY_TOLERANCES
from .config import GuideConfig, InsertUSBConfig
from .geometry import insertion_geometry
from .mechanism import ConnectorContacts, InsertionGuide
from .state import InsertUSBTaskState
from .visuals import LaptopScreen


class InsertUSBEnv:
    task_name = 'insert_usb'
    replay_geometry_fields = FIELDS

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, Sdf, UsdGeom, UsdPhysics, PhysxSchema

        self.runtime = runtime
        self.config = config or InsertUSBConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.reset_index = -1
        self._reset_poses = {}
        stage = runtime.stage
        usb = stage.GetPrimAtPath(self.config.usb_path)
        laptop = stage.GetPrimAtPath(self.config.laptop_path)
        for prim in (usb, laptop):
            body = UsdPhysics.RigidBodyAPI(prim)
            if (not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get()
                    or PhysxSchema.PhysxRigidBodyAPI(prim).GetDisableGravityAttr().Get()):
                raise ValueError('The USB and laptop must be dynamic rigid bodies with gravity enabled')
        for path in (*self.config.connector_collider_paths, self.config.success_collider_path):
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetAttribute('physics:collisionEnabled').Get() is False:
                raise ValueError(f'Task collider is missing or disabled: {path}')
        detector = stage.GetPrimAtPath(self.config.success_collider_path)
        if not detector.IsA(UsdGeom.Cube) or detector.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Success detector must be a Cube collider attached to the laptop')
        if UsdGeom.Imageable(detector).ComputeVisibility() != UsdGeom.Tokens.invisible:
            raise ValueError('Success collider must be invisible')
        if not usb.HasAPI(PhysxSchema.PhysxContactReportAPI):
            raise ValueError('USB requires PhysxContactReportAPI before physics initialization')

        # Derive the target from the authored collider rather than world coordinates.
        cache = UsdGeom.XformCache()
        laptop_matrix = cache.GetLocalToWorldTransform(laptop)
        relative = cache.GetLocalToWorldTransform(detector) * laptop_matrix.GetInverse()
        for prim in (laptop, usb):
            linear = np.asarray(cache.GetLocalToWorldTransform(prim))[:3, :3]
            if (not np.allclose(linear.T @ linear, np.eye(3), atol=1e-6)
                    or not np.isclose(np.linalg.det(linear), 1, atol=1e-6)):
                raise ValueError('USB insertion requires unscaled, rigid object transforms')
        self._target_tip = np.asarray(relative.Transform((0, -float(UsdGeom.Cube(detector).GetSizeAttr().Get()) / 2, 0)))
        self._tip_local = np.asarray(detector.GetAttribute('dexjoco2:usbTipLocal').Get(), dtype=float)
        self._entrance = np.asarray(detector.GetAttribute('dexjoco2:portEntrance').Get(), dtype=float)
        if (self._tip_local.shape != (3,) or self._entrance.shape != (3,)
                or not np.isfinite(self._tip_local).all() or not np.isfinite(self._entrance).all()):
            raise ValueError('Detector must define finite usbTipLocal and portEntrance vectors')

        self._physics = get_physx_simulation_interface()
        collider_id = lambda path: PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
        self._contacts = ConnectorContacts(map(collider_id, self.config.connector_collider_paths),
                                           collider_id(self.config.success_collider_path), ContactEventType.CONTACT_LOST)
        self._decode_contact_path = lambda value: str(PhysicsSchemaTools.intToSdfPath(value))
        self._generation = -1
        self._was_stopped = False
        self._closed = False
        self.guide = InsertionGuide(stage, '/World/Objects/InsertionGuide',
                                    GuideConfig(enabled=self.config.insertion_assist,
                                                seated_depth=round(float(self._target_tip[1]-self._entrance[1]), 9)))
        from dexjoco2.randomization.physics import bind_physics_config
        bind_physics_config(self.guide, runtime, "guide")
        joint = self.guide.joint
        if (list(map(str, joint.GetBody0Rel().GetTargets())) != [self.config.laptop_path]
                or list(map(str, joint.GetBody1Rel().GetTargets())) != [self.config.usb_path]
                or not np.allclose(joint.GetLocalPos1Attr().Get(), self._tip_local, atol=1e-8, rtol=0)
                or not np.allclose(joint.GetLocalPos0Attr().Get(), self._entrance, atol=1e-8, rtol=0)):
            raise ValueError('USB guide reference must match the authored entrance and plug tip')
        self.screen = LaptopScreen(stage, self.config.laptop_path)
        self._clear()
        self.tactile = None
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
        self.sync()

    def _clear(self):
        if hasattr(self, 'screen'):
            self.screen.reset()
        if hasattr(self, 'guide'):
            self.guide.reset()
        self.state = InsertUSBTaskState(self.config)
        self._contacts.active.clear()
        self._usb_contacts = {}
        self._contact_paths = {}
        self._geometry = {}

    def _rebuild(self):
        from pxr import Usd
        from scipy.spatial.transform import Rotation

        reapply_replay_geometry(self)
        self.reset_index += 1
        paths = (self.config.usb_path, self.config.laptop_path)
        views = {p: obj for obj in self.runtime.objects for p in obj.prim_paths if p in paths}
        if set(views) != set(paths) or any(len(obj.prim_paths) != 1 for obj in views.values()):
            raise ValueError('SceneRuntime must register individual USB and laptop rigid bodies')
        self.objects = {p: views[p] for p in paths}
        self.initial_poses = {}
        for path, obj in self.objects.items():
            default = obj.get_default_state()
            pose = np.r_[default.positions[0], default.orientations[0]]
            if path in self._reset_poses:
                pose = self._reset_poses[path]
            elif path == self.config.usb_path and self.config.randomize_objects and layout_for(self) is None:
                pose[:2] += self.rng.uniform(-.015, .015, 2)
                yaw = Rotation.from_euler('z', self.rng.uniform(-5, 5), degrees=True)
                pose[3:] = (yaw * Rotation.from_quat(pose[[4, 5, 6, 3]])).as_quat()[[3, 0, 1, 2]]
            obj.set_world_poses(pose[None, :3], pose[None, 3:])
            obj.set_velocities(np.zeros((1, 6)))
            self.initial_poses[path] = pose.copy()
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.sync_render_pose()
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('USB task requires both Panda-Sharpa robots')
        self._clear()
        self._generation = self.runtime.reset_generation

    def sync(self):
        if self._closed:
            raise RuntimeError('USB environment is closed')
        stopped = self.runtime.world.is_stopped()
        if stopped:
            if not self._was_stopped:
                self._clear()
        elif self._generation != self.runtime.reset_generation:
            self._rebuild()
        self._was_stopped = stopped
        if self.tactile is not None:
            self.tactile.sync()

    def _read_contact(self, headers):
        self._contacts.update(headers)
        # Report every USB collision separately from the exact success pairs.
        # contact_count=0 only means the plug has not touched the socket end stop.
        for header in headers:
            paths = []
            for value in (header.collider0, header.collider1):
                if value not in self._contact_paths:
                    self._contact_paths[value] = self._decode_contact_path(value)
                paths.append(self._contact_paths[value])
            if not any(path.startswith(self.config.usb_path + '/') for path in paths):
                continue
            pair = tuple(sorted(paths))
            if header.type == self._contacts.lost_event:
                self._usb_contacts.pop(pair, None)
            else:
                self._usb_contacts[pair] = int(header.num_contact_data)

    def _pose(self, path):
        positions, orientations = self.objects[path].get_world_poses()
        return np.r_[positions[0], orientations[0]]

    def _sample_insertion(self):
        usb = self._pose(self.config.usb_path)
        laptop = pose_matrix(self._pose(self.config.laptop_path))
        return insertion_geometry(usb[:3], usb[3:], laptop, self._target_tip,
                                  self._tip_local, self._entrance, self.config)

    def update(self, *, render=False, before_step=None, timings=None):
        """Advance at most once; paused/stopped updates do not accumulate time."""
        self.sync()
        started = None

        def control(runtime):
            nonlocal started
            self.sync()
            started = runtime.world.current_time
            if before_step is not None:
                before_step(runtime)
            geometry, relative_rotation = self._sample_insertion()
            self.guide.update(geometry, relative_rotation, runtime.world.get_physics_dt(),
                              bottom_contact=self._contacts.touching)

        self.runtime.update(render=render, before_step=control, timings=timings)
        self.sync()
        if started is not None:
            sensor_started = time.perf_counter() if timings is not None else 0
            report = (self._physics.get_full_contact_report() if self.tactile is not None
                      else self._physics.get_contact_report())
            self._read_contact(report[0])
            self._geometry, _ = self._sample_insertion()
            self.state.advance(dt=self.runtime.world.current_time - started,
                               bottom_contact=self._contacts.touching,
                               aligned=self._geometry['aligned'])
            self.screen.update(self.state)
            if self.tactile is not None:
                self.tactile.update(report)
            if timings is not None:
                elapsed = time.perf_counter() - sensor_started
                timings['tactile_s'] = timings.get('tactile_s', 0) + elapsed
                timings['tactile_max_s'] = max(timings.get('tactile_max_s', 0), elapsed)
        return self.info()

    def observe(self):
        """Bimanual robot state and episode-initial task poses.

        Object *_ori_pose fields are episode INITIAL poses, matching the task
        collection path; they are deliberately separate from live PhysX state.
        """
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics after native Stop')
        robot = read_robot_observation(self._robots)
        observation = {'bottom_contact': np.bool_(self.state.bottom_contact), 'state': {
            'tcp_pose': robot.tcp_pose,
            'gripper_pose': robot.gripper_pose,
            'laptop_ori_pose': self.initial_poses[self.config.laptop_path].copy(),
            'usb_ori_pose': self.initial_poses[self.config.usb_path].copy(),
        }}
        paths = tuple(self.objects)
        observation.update(
            contact_duration=np.float64(self.state.contact_duration),
            insertion_guide_state=self.guide.state.observation(),
            robot_joint_position=robot.joint_position, robot_joint_velocity=robot.joint_velocity,
            object_pose=np.stack([self._pose(p) for p in paths]),
            object_velocity=np.stack([self.objects[p].get_velocities()[0] for p in paths]))
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def collection_camera_target(self):
        return (pose_matrix(self._pose(self.config.laptop_path)) @ np.r_[self._entrance, 1])[:3]

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def teleop_camera_view(self):
        """Look at the port from the keyboard user's side of the laptop."""
        from pxr import UsdGeom

        path = self.config.laptop_path + '/PortVisual/OpeningChamfer'
        chamfer = UsdGeom.Mesh.Get(self.runtime.stage, path)
        points = np.asarray(chamfer.GetPointsAttr().Get(), dtype=float)
        # The outer ring is flush with the case at the chamfer's minimum Y.
        rim = points[points[:, 1] == points[:, 1].min()]
        center = (rim.min(axis=0) + rim.max(axis=0)) / 2
        laptop = self.runtime.stage.GetPrimAtPath(self.config.laptop_path)
        local = UsdGeom.XformCache().ComputeRelativeTransform(chamfer.GetPrim(), laptop)[0]
        world = pose_matrix(self._pose(self.config.laptop_path))
        target = (world @ np.r_[local.Transform(tuple(center)), 1])[:3]
        # In laptop coordinates the seated user is on -X, with -Y to their right.
        eye = target + world[:3, :3] @ np.array([-.040, -.015, .025])
        return dict(label='USB port detail', eye=eye, target=target, recenter_on_reset=True,
                    highlight_mesh=path)

    def collection_status(self):
        depth = self._geometry.get('insertion_depth', 0) * 1000
        lines = [f'{self.state.status}; depth {depth:.1f} mm; aligned {self.state.aligned}; '
                 f'guide {("free", "aligning", "sliding")[self.guide.state.phase]}; '
                 f'contact {self.state.contact_duration:.2f}/{self.config.success_duration:.2f}s',
                 f'Seating: {("manual", "pulling to seat", "seated", "withdrawing")[self.guide.state.axial_mode]}',
                 'Capture alignment (current / limit):']
        guide = self.guide.config
        for label, key, limit, scale, unit in (
                ('Lateral', 'lateral_error', guide.capture_width, 1000, 'mm'),
                ('Height', 'height_error', guide.capture_height, 1000, 'mm'),
                ('Angle', 'angle_error_degrees', guide.capture_angle, 1, 'deg')):
            value = self._geometry.get(key)
            reading, status = '--', '--'
            if value is not None and np.isfinite(value):
                reading = f'{value * scale:+.3f}' if unit == 'mm' else f'{value:.2f}'
                status = 'OK' if abs(value) <= limit else 'OUT'
            bound = '+/-' if unit == 'mm' else '<='
            lines.append(f'{label}: {reading} {unit} / {bound}{limit * scale:g} {unit} [{status}]')
        return '\n'.join(lines)

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name,
                    insertion_assist=self.guide.metadata(),
                    replay_comparison_fields=list(REPLAY_TOLERANCES),
                    object_pose_paths=list(self.objects),
                    articulation_joint_names={s: list(self._robots[s][0].dof_names) for s in SIDES},
                    success_duration=self.config.success_duration,
                    seated_hold_rule='physical_contact_then_pose_tolerance',
                    time_limit=self.config.time_limit,
                    insertion_tolerances=dict(depth=self.config.depth_tolerance,
                        lateral=self.config.lateral_tolerance, height=self.config.height_tolerance,
                        angle_degrees=self.config.angle_tolerance_degrees),
                    insertion_orientation='authored orientation only; flipped plug rejected',
                    laptop_pose=self.initial_poses[self.config.laptop_path].tolist(),
                    randomize_objects=self.config.randomize_objects, seed=self.config.seed,
                    reset_index=self.reset_index)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(usb_pose=self.initial_poses[self.config.usb_path].tolist(),
                    laptop_pose=self.initial_poses[self.config.laptop_path].tolist())

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        if (not isinstance(recipe, dict) or set(recipe) != {'usb_pose', 'laptop_pose'}
                or any(value is None for value in recipe.values())):
            raise ValueError('Unsupported USB reset recipe')
        return self.reset(usb_pose=recipe['usb_pose'], laptop_pose=recipe['laptop_pose'])

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def info(self):
        self.sync()
        return dict(succeed=self.state.succeed, bottom_contact=self.state.bottom_contact,
                    insertion_guide_phase=("free", "aligning", "sliding")[self.guide.state.phase],
                    insertion_seating_mode=("manual", "pulling", "seated", "withdrawing")[self.guide.state.axial_mode],
                    inserted=self.state.inserted, aligned=self.state.aligned,
                    contact_count=self._contacts.count, contact_duration=self.state.contact_duration,
                    elapsed=self.state.elapsed, task_steps=self.state.steps, status=self.state.status,
                    end_reason='success' if self.state.succeed else ('time_limit' if self.state.truncated else ''),
                    reset_generation=self.runtime.reset_generation,
                    usb_contact_pair_count=len(self._usb_contacts),
                    usb_contacts=[dict(colliders=list(pair), count=count)
                                  for pair, count in sorted(self._usb_contacts.items())[:12]],
                    **{k: v for k, v in self._geometry.items() if k != 'aligned'})

    def step(self, *, before_step=None, render=False, timings=None):
        previous_state = self.state
        was_done = previous_state.done
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous_state or not was_done))
        return self.observe(), reward, self.state.succeed, self.state.truncated, info

    def reset(self, *, usb_pose=None, laptop_pose=None):
        poses = {}
        for path, value in ((self.config.usb_path, usb_pose), (self.config.laptop_path, laptop_pose)):
            if value is not None:
                pose = np.asarray(value, dtype=float)
                if (pose.shape != (7,) or not np.isfinite(pose).all()
                        or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-6, rtol=0)):
                    raise ValueError(f'Invalid reset pose for {path}')
                poses[path] = pose
        self._reset_poses = poses
        try:
            self.runtime.reset()
            self.sync()
        finally:
            self._reset_poses = {}
        return self.observe(), self.info()

    def set_object_randomization(self, enabled, seed=0):
        if configure_layout(self, enabled, seed):
            return
        self.config = replace(self.config, randomize_objects=enabled, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.reset_index = -1
        return self.reset()

    def close(self):
        close_task(self)
