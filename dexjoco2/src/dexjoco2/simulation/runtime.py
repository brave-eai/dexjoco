"""Load a USD scene without external layout configuration or asset regeneration.

Import after starting Isaac Sim. Runtime anchor corrections are session-layer
opinions; referenced assets and task scene files are never saved by the loader.
"""
import math
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema
from isaacsim.core.api import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.prims import RigidPrim
from isaacsim.core.utils.types import ArticulationAction


def sync_world_fixed_joints(stage):
    """Align world anchors with each fixed body's authored pose, including rotation."""
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.FixedJoint):
                continue
            joint = UsdPhysics.FixedJoint(prim)
            if joint.GetJointEnabledAttr().Get() is False or joint.GetBody0Rel().GetTargets():
                continue
            targets = joint.GetBody1Rel().GetTargets()
            if not targets:
                continue
            body = stage.GetPrimAtPath(targets[0])
            transform = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pos = joint.GetLocalPos1Attr().Get() or Gf.Vec3f(0)
            rot = joint.GetLocalRot1Attr().Get() or Gf.Quatf(1)
            local = Gf.Matrix4d(1).SetRotate(Gf.Quatd(rot))
            orientation = (local * transform).ExtractRotationQuat()
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(transform.Transform(Gf.Vec3d(pos))))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(orientation))


def robot_state_spec(stage, path):
    """Read initial state separately from drive targets. Angular states use radians."""
    spec = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        angular = prim.IsA(UsdPhysics.RevoluteJoint)
        if not angular and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        if prim.GetAttribute('physics:jointEnabled').Get() is False:
            continue
        drive = UsdPhysics.DriveAPI(prim, 'angular' if angular else 'linear')
        target = drive.GetTargetPositionAttr().Get() if drive else None
        velocity_target = drive.GetTargetVelocityAttr().Get() if drive else None
        spec[prim.GetName()] = dict(
            position=prim.GetAttribute('dexjoco2:initialPosition').Get(),
            velocity=prim.GetAttribute('dexjoco2:initialVelocity').Get(),
            target=math.radians(target) if angular and target is not None else target,
            velocity_target=math.radians(velocity_target) if angular and velocity_target is not None else velocity_target,
        )
    return spec


def initialize_robot(robot, spec):
    # A foreign USD without our initial-state attributes uses its parsed physical
    # joint state, never a guessed zero pose or a position drive as initial state.
    positions = robot.get_joint_positions().copy()
    velocities = robot.get_joint_velocities().copy()
    targets = positions.copy()
    velocity_targets = np.zeros_like(velocities)
    for index, name in enumerate(robot.dof_names):
        state = spec.get(name, {})
        if state.get('position') is not None:
            positions[index] = state['position']
        if state.get('velocity') is not None:
            velocities[index] = state['velocity']
        targets[index] = positions[index] if state.get('target') is None else state['target']
        if state.get('velocity_target') is not None:
            velocity_targets[index] = state['velocity_target']
    robot.set_joints_default_state(positions=positions, velocities=velocities)
    robot.set_joint_positions(positions)
    robot.set_joint_velocities(velocities)
    robot.apply_action(ArticulationAction(joint_positions=targets, joint_velocities=velocity_targets))
    return targets


def _motion_attribute(name):
    return (name.startswith(('xformOp:', 'state:')) or name == 'xformOpOrder'
            or name in ('physics:velocity', 'physics:angularVelocity')
            or name.endswith((':targetPosition', ':targetVelocity')))


class SceneRuntime:
    def __init__(self, app, scene_path, *, physics_hz=None, render_hz=60,
                 task_spec=None, camera_resolution=None, ego_world_matrix=None, layout_recipe=None,
                 stage_setup=None, layout_factory=None, tactile_device="cuda:0", tactile_depth_enabled=True):
        if physics_hz is not None and (not math.isfinite(physics_hz) or physics_hz <= 0):
            raise ValueError('physics_hz must be positive and finite')
        if not math.isfinite(render_hz) or render_hz <= 0:
            raise ValueError('render_hz must be positive and finite')
        self.app = app
        self.tactile_device = tactile_device
        self.tactile_depth_enabled = tactile_depth_enabled
        self._usd_write_scope = None
        self.scene_path = Path(scene_path).resolve()
        if not self.scene_path.is_file():
            raise FileNotFoundError(self.scene_path)
        if not omni.usd.get_context().open_stage(str(self.scene_path)):
            raise RuntimeError(f'Could not open {self.scene_path}')
        for _ in range(15):
            app.update()
        self.stage = omni.usd.get_context().get_stage()
        # PhysX restores USD transforms on Stop in the current edit target.
        # Keep that target stable from physics creation through teardown: a
        # switch back to the task root lets Stop erase authored root transforms.
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        # Optional replay appearance edits must compose before PhysX creates
        # bodies and before reset baselines are captured.
        if stage_setup is not None:
            stage_setup(self.stage)
        from dexjoco2.simulation.camera_config import initialize_scene_cameras
        self.camera_paths = {}
        self.camera_task_spec = task_spec
        if task_spec is not None:
            self.camera_paths = initialize_scene_cameras(
                self.stage, task_spec, resolution=camera_resolution, ego_world_matrix=ego_world_matrix)
        # USD declares the reset state of releasable joints independently of
        # their live state. Restore it before World.reset() can step physics.
        self.joint_defaults = {str(p.GetPath()): p.GetAttribute('dexjoco2:resetJointEnabled').Get()
                               for p in self.stage.Traverse()
                               if p.IsA(UsdPhysics.Joint)
                               and p.GetAttribute('dexjoco2:resetJointEnabled').HasAuthoredValueOpinion()}
        sync_world_fixed_joints(self.stage)
        physics = next((p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)), None)
        self.rebuild_physics_on_reset = bool(physics and
            PhysxSchema.PhysxSceneAPI(physics).GetEnableEnhancedDeterminismAttr().Get())
        frequency = 120
        if physics:
            frequency = PhysxSchema.PhysxSceneAPI(physics).GetTimeStepsPerSecondAttr().Get() or frequency
        if physics_hz is not None:
            frequency = physics_hz
        # Core API initialization may author physics defaults. Keep those changes
        # out of shared asset layers, including when opening a bare robot USD.
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.world = World(
                stage_units_in_meters=UsdGeom.GetStageMetersPerUnit(self.stage),
                physics_dt=1 / frequency, rendering_dt=1 / render_hz,
                physics_prim_path=str(physics.GetPath()) if physics else '/World/PhysicsScene')
            self.robots = {}
            self.mechanisms = {}
            self.mechanism_root_bodies = {}
            self.specs = {}
            for prim in self.stage.Traverse():
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    path = str(prim.GetPath())
                    self.specs[path] = robot_state_spec(self.stage, path)
                    registry = self.mechanisms if prim.GetAttribute('dexjoco2:objectArticulation').Get() else self.robots
                    name = f'mechanism_{len(self.mechanisms)}' if registry is self.mechanisms else f'robot_{len(self.robots)}'
                    registry[path] = self.world.scene.add(Robot(prim_path=path, name=name))
                    if registry is self.mechanisms:
                        children = {str(target) for joint in Usd.PrimRange(prim)
                                    if joint.IsA(UsdPhysics.Joint)
                                    and not UsdPhysics.Joint(joint).GetExcludeFromArticulationAttr().Get()
                                    for target in UsdPhysics.Joint(joint).GetBody1Rel().GetTargets()}
                        roots = [str(p.GetPath()) for p in Usd.PrimRange(prim)
                                 if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) not in children]
                        if len(roots) != 1:
                            raise ValueError(f'Expected one floating mechanism root: {path}')
                        self.mechanism_root_bodies[path] = roots[0]
            # Register loose rigid bodies so Reset restores objects as well as robots.
            self.objects = []
            for prim in self.stage.Traverse():
                path = str(prim.GetPath())
                if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not any(
                    prim.GetPath().HasPrefix(root) for root in self.robots
                ):
                    self.objects.append(self.world.scene.add(RigidPrim(
                        prim_paths_expr=path, name=f'object_{len(self.objects)}', reset_xform_properties=False)))
        self.reset_requested = False
        self._requested_playing = None
        self._stopped = False
        self.reset_generation = 0
        self.before_render_callbacks = {}
        self.camera_displays = {}
        self._display_subscription = None
        # Preserve the USD inputs to native scene creation, before any warm-up
        # or display publication. Resetting tensor poses afterwards does not
        # undo contacts created by World.reset()'s internal warm-up step.
        self._initial_motion = None
        if self.rebuild_physics_on_reset:
            self._initial_motion = Sdf.Layer.CreateAnonymous('reset_motion')
            self._initial_motion.TransferContent(self.stage.GetSessionLayer())
            self._motion_paths = tuple(p.GetPath() for p in self.stage.Traverse())
        self.layout = None
        if layout_factory is not None:
            self.layout = layout_factory(self.stage)
            if layout_recipe is not None:
                self.layout.pending = self.layout.validate(layout_recipe)
            if self._initial_motion is None:
                self.rebuild_physics_on_reset = True
                self._initial_motion = Sdf.Layer.CreateAnonymous('reset_motion')
                self._initial_motion.TransferContent(self.stage.GetSessionLayer())
                self._motion_paths = tuple(p.GetPath() for p in self.stage.Traverse())
        elif layout_recipe is not None:
            raise ValueError('A layout recipe requires a layout factory')
        self.reset()
        from dexjoco2.robots.kinematics import capture_wrist_frames
        self.wrist_frames = capture_wrist_frames(self.robots.values())
        if self.layout is not None:
            self.layout.pending = None
        # USD camera screens also work in the viewer, before a task is created.
        from .camera_displays import create_camera_displays
        self.camera_displays = create_camera_displays(self)
        if self.camera_displays:
            self._display_subscription = omni.kit.app.get_app().get_post_update_event_stream().create_subscription_to_pop(
                lambda event: self._update_camera_displays(), name='dexjoco2 camera screens')
            self._prime_camera_displays()

    def _update_camera_displays(self):
        for display in self.camera_displays.values():
            display.update(display.flash)

    def _prime_camera_displays(self):
        if not self.camera_displays:
            return
        for display in self.camera_displays.values():
            display.flash = False
        for _ in range(8):
            self.world.render()
            self._update_camera_displays()
        if any(display.frames == 0 for display in self.camera_displays.values()):
            raise RuntimeError('Camera screen did not produce an initial frame')

    def close(self):
        """Release runtime-owned rendering resources before closing the stage."""
        if self._usd_write_scope is not None:
            self._usd_write_scope.close()
        self._display_subscription = None
        for display in self.camera_displays.values():
            display.close()
        self.camera_displays.clear()

    @contextmanager
    def defer_usd_updates(self):
        """Scope deferred publication to a workflow; nested users share ownership."""
        if self._usd_write_scope is not None:
            yield
            return
        from .usd_sync import DeferredUsdUpdates
        scope = self._usd_write_scope = DeferredUsdUpdates()
        try:
            yield
        finally:
            try:
                scope.close()
            finally:
                self._usd_write_scope = None

    def reset(self):
        """Restore the loaded scene's initial state and leave simulation paused."""
        # Restore native writeback for scene rebuild/World.reset warm-up, then
        # resume deferred publication even if resetting raises an exception.
        with self._usd_write_scope.suspended() if self._usd_write_scope is not None else nullcontext():
            self._reset()

    def _reset(self):
        if self.rebuild_physics_on_reset:
            # Complete Stop/release before switching to the session edit target.
            # Moving this inside EditContext reintroduces contact-history drift
            # (covered by the native repeated/cross-process replay check).
            from omni.physx import get_physx_interface
            self.world.stop()
            get_physx_interface().release_physics_objects()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if self._initial_motion is not None:
                for path in self._motion_paths:
                    prim = self.stage.GetPrimAtPath(path)
                    # Viewport navigation is user state, not physics state.
                    # Mounted cameras still follow their reset robot links.
                    if prim.IsA(UsdGeom.Camera):
                        continue
                    for attribute in prim.GetAttributes():
                        if not _motion_attribute(attribute.GetName()):
                            continue
                        attribute_path = attribute.GetPath()
                        # Remove the transient opinion, including its type:
                        # PhysX display writes can change quatd to quatf.
                        prim.RemoveProperty(attribute.GetName())
                        if self._initial_motion.GetAttributeAtPath(attribute_path):
                            Sdf.CopySpec(self._initial_motion, attribute_path,
                                         self.stage.GetSessionLayer(), attribute_path)
            for path, enabled in self.joint_defaults.items():
                self.stage.GetPrimAtPath(path).GetAttribute('physics:jointEnabled').Set(enabled)
            if self.layout is not None:
                self.layout.apply(self)
            sync_world_fixed_joints(self.stage)
            # Layout transforms can move articulated props between resets.
            # Refresh both root views before World performs its warm-up step.
            cache = UsdGeom.XformCache()
            for path, mechanism in self.mechanisms.items():
                body_path = self.mechanism_root_bodies[path]
                matrix = cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(body_path))
                position = np.asarray(matrix.ExtractTranslation())
                q = matrix.ExtractRotationQuat()
                orientation = np.r_[q.GetReal(), np.asarray(q.GetImaginary())]
                mechanism.set_default_state(position=position, orientation=orientation)
                for obj in self.objects:
                    if obj.prim_paths == [body_path]:
                        obj.set_default_state(positions=position[None], orientations=orientation[None],
                                              linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
            if self.layout is not None and self.layout.physics is not None:
                self.layout.physics.prepare_articulations(self)
            self.world.reset()
            for path, robot in {**self.robots, **self.mechanisms}.items():
                initialize_robot(robot, self.specs[path])
            if self.layout is not None and self.layout.physics is not None:
                self.layout.physics.verify(self)
            self.sync_render_pose()
        self.world.pause()
        self._stopped = False
        self.reset_requested = False
        self._requested_playing = None
        self.reset_generation += 1
        self._prime_camera_displays()

    def sync_render_pose(self):
        """Publish current joint/body states for display, without a physics step.

        The GUI experience may render PhysX's fast cache/USD rather than using
        omni.physx.fabric. Joint tensor values alone do not refresh that display.
        """
        self.world.physics_sim_view.update_articulations_kinematic()
        # The Core CPU world needs USD/fast-cache publication even when the
        # Fabric extension is installed. Using extension availability alone
        # left headless cameras at the authored poses. GPU physics uses Fabric.
        extensions = omni.kit.app.get_app().get_extension_manager()
        if (self.world.device is not None and 'cuda' in self.world.device
                and extensions.is_extension_enabled('omni.physx.fabric')):
            from omni.physxfabric import get_physx_fabric_interface
            get_physx_fabric_interface().force_update(0.0, self.world.current_time)
        else:
            from omni.physx import get_physx_interface
            # The standard GUI also consumes USD transforms. Updating only its
            # fast cache leaves that view stale. reset() keeps writes in session.
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                get_physx_interface().update_transformations(True, True, False, False)

    def prepare_render(self):
        """Publish live poses and task visuals before viewport/camera rendering."""
        if not self.world.is_stopped():
            self.sync_render_pose()
        for callback in tuple(self.before_render_callbacks.values()):
            callback()

    def request_reset(self):
        self.reset_requested = True

    def request_toggle(self):
        """Queue Play/Pause so UI callbacks cannot nest Kit app updates."""
        playing = self.world.is_playing() if self._requested_playing is None else self._requested_playing
        self._requested_playing = not playing

    def update(self, render=True, before_step=None, timings=None, after_step=None):
        """Run control, one physics step, task state, then optional rendering.

        before_step and after_step run only when physics advances. Render
        callbacks also cover paused viewport updates and standalone captures.
        """
        if self.reset_requested:
            self.reset()
        if self.world.is_stopped():
            self._stopped = True
        requested_playing, self._requested_playing = self._requested_playing, None
        if requested_playing is not None:
            if requested_playing:
                self.world.play()
            else:
                self.world.pause()
        if self.world.is_playing():
            # The native Stop button invalidates PhysX views. Reinitialize on Play.
            if self._stopped:
                self.reset()
                self.world.play()
            if before_step is not None:
                started = time.perf_counter() if timings is not None else 0
                before_step(self)
                if timings is not None:
                    elapsed = time.perf_counter() - started
                    timings['control_s'] += elapsed
                    timings['control_max_s'] = max(timings.get('control_max_s', 0), elapsed)
            # Kit's GUI experience disables automatic PhysX -> USD/Fabric writes.
            # Step physics once, publish its pose, then render without another step.
            started = time.perf_counter() if timings is not None else 0
            self.world.step(render=False)
            if timings is not None:
                elapsed = time.perf_counter() - started
                timings['physics_s'] += elapsed
                timings['physics_max_s'] = max(timings.get('physics_max_s', 0), elapsed)
                timings['physics_overruns'] += int(elapsed > self.world.get_physics_dt())
                timings['physics_steps'] += 1
            if after_step is not None:
                after_step(self)
            if render:
                started = time.perf_counter() if timings is not None else 0
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    self.prepare_render()
                if timings is not None:
                    elapsed = time.perf_counter() - started
                    timings['sync_s'] += elapsed
                    timings['sync_max_s'] = max(timings.get('sync_max_s', 0), elapsed)
                    started = time.perf_counter()
                self.world.render()
                if timings is not None:
                    elapsed = time.perf_counter() - started
                    timings['render_s'] += elapsed
                    timings['render_max_s'] = max(timings.get('render_max_s', 0), elapsed)
                    timings['render_frames'] += 1
        else:
            started = time.perf_counter() if timings is not None else 0
            self.prepare_render()
            self.app.update()
            if timings is not None:
                elapsed = time.perf_counter() - started
                timings['render_s'] += elapsed
                timings['render_max_s'] = max(timings.get('render_max_s', 0), elapsed)
                timings['render_frames'] += 1
