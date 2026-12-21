"""Task lifecycle, component orchestration, collection and replay."""
import time

import numpy as np

from dexjoco2.control.actions import SIDES
from dexjoco2.data.differences import report_replay_fields
from dexjoco2.randomization.recipes import layout_for, restore_layout_recipe, with_layout_recipe
from dexjoco2.tasks.common.lifecycle import configure_task_layout, reset_task
from dexjoco2.tasks.common.poses import initial_poses
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry
from dexjoco2.simulation.poses import read_object_pose
from dexjoco2.tasks.common.robots import bind_robots, read_robot_observation

from .config import (BODY, BOTTLE, JOINT, MECHANISM, MIST, REPLAY_DIFFERENCE_FIELDS,
                     REPLAY_FIELDS, TRIGGER, WaterPlantConfig)
from .geometry import SprayTarget, checked_pose, plant_support, rotation_wxyz, triangulate
from .mechanism import PumpDrive
from .replay_geometry import FIELDS, validate
from .state import WaterPlantTaskState
from .visuals import MistSpray
from .randomization import WORK_SURFACE


class WaterPlantEnv:
    task_name = 'water_plant'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)
    state_fields = ('tcp_pose', 'gripper_pose', 'bottle_ori_pose')

    def __init__(self, runtime, config=None):
        from omni.physx import get_physx_simulation_interface
        from pxr import Usd, UsdGeom, UsdPhysics
        self.runtime = runtime
        self.config = config or WaterPlantConfig()
        self._physics = get_physx_simulation_interface()
        self.rng = np.random.default_rng(self.config.seed)
        self._pending_recipe = None
        source = Usd.Stage.Open(runtime.stage.GetRootLayer())
        targets = source.GetPrimAtPath(BOTTLE).GetRelationship('task:target').GetTargets()
        if len(targets) != 1:
            raise ValueError('Sprayer requires one target plant body')
        self.target_path = str(targets[0])
        self._paths = (BODY, TRIGGER, self.target_path)
        self._authored_poses = {}
        for path in self._paths:
            prim = source.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Missing rigid body: {path}')
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            q = matrix.ExtractRotationQuat().GetNormalized()
            self._authored_poses[path] = np.r_[matrix.ExtractTranslation(), q.GetReal(), q.GetImaginary()]
        self._initial_joint = float(source.GetPrimAtPath(JOINT).GetAttribute('dexjoco2:initialPosition').Get())
        lower = source.GetPrimAtPath(JOINT).GetAttribute('physics:lowerLimit').Get()
        upper = source.GetPrimAtPath(JOINT).GetAttribute('physics:upperLimit').Get()
        if not lower <= self.config.release_angle_degrees < self.config.press_angle_degrees <= upper:
            raise ValueError('Trigger thresholds exceed authored hinge limits')
        if UsdGeom.Imageable(source.GetPrimAtPath(MIST)).ComputeVisibility() != 'invisible':
            raise ValueError('Mist must be hidden in the initial asset')
        self._mist_visual = MistSpray(runtime.stage, BOTTLE)

        xforms = UsdGeom.XformCache()

        def local_mesh(path, body_path):
            prim = source.GetPrimAtPath(path)
            body_inverse = xforms.GetLocalToWorldTransform(source.GetPrimAtPath(body_path)).GetInverse()
            transform = np.asarray(xforms.GetLocalToWorldTransform(prim) * body_inverse)
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            points = points @ transform[:3, :3] + transform[3, :3]
            faces = triangulate(mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get())
            return points, faces

        meshes = []
        for prim in Usd.PrimRange(source.GetPrimAtPath(self.target_path)):
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != 'invisible':
                path = str(prim.GetPath())
                meshes.append((path[len(self.target_path) + 1:], *local_mesh(path, self.target_path)))
        self._target = SprayTarget(meshes)
        self._generation, self._was_stopped, self._closed = (-1, False, False)
        self.reset_index = -1
        self.tactile = None
        self._clear()
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile = SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
        self.sync()

    def _clear(self):
        self.state = WaterPlantTaskState(self.config)
        self._mist_visual.reset()

    def _rebuild(self):
        from dexjoco2.simulation.runtime import initialize_robot
        if layout_for(self) is not None:
            self._authored_poses = initial_poses(self.runtime, self._authored_poses)
        from pxr import Usd, UsdGeom
        worktop = self.runtime.stage.GetPrimAtPath(WORK_SURFACE.surfaces[0].surface)
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'guide']).ComputeWorldBound(worktop).ComputeAlignedRange()
        self.tabletop_bounds = np.array([bounds.GetMin(), bounds.GetMax()])
        if bounds.IsEmpty() or not np.isfinite(self.tabletop_bounds).all():
            raise ValueError('Invalid tabletop collider bounds')
        from isaacsim.core.prims import RigidPrim
        self.bottle = self.runtime.robots[BOTTLE]
        self._pump_drive = PumpDrive(self.bottle)
        self._joint_index = list(self.bottle.dof_names).index('TriggerHinge')
        self.objects = {}
        for i, path in enumerate(self._paths):
            view = RigidPrim(prim_paths_expr=path, name=f'water_plant_body_{i}', reset_xform_properties=False)
            view.initialize()
            self.objects[path] = view
        self._robots = bind_robots(self.runtime.robots.values())
        if set(self._robots) != set(SIDES):
            raise ValueError('Water plant requires both Panda-Sharpa robots')
        self.initial_poses = {p: v.copy() for p, v in self._authored_poses.items()}
        if self._pending_recipe is not None:
            self.initial_poses = {p: checked_pose(v) for p, v in self._pending_recipe['initial_poses'].items()}
        elif self.config.randomize_objects and layout_for(self) is None:
            delta = self.rng.uniform(-0.02, 0.02, size=2)
            for path in (BODY, TRIGGER):
                self.initial_poses[path][:2] += delta
        pose = self.initial_poses[BODY]
        self.bottle.set_world_pose(position=pose[:3].copy(), orientation=pose[3:].copy())
        self.bottle.set_linear_velocity(np.zeros(3))
        self.bottle.set_angular_velocity(np.zeros(3))
        # Reset the trigger to the open stop and restore the spring's unloaded target.
        initialize_robot(self.bottle, self.runtime.specs[BOTTLE])
        self.bottle.set_joint_efforts(np.zeros(1))
        plant = self.objects[self.target_path]
        pose = self.initial_poses[self.target_path]
        plant.set_world_poses(pose[None, :3].copy(), pose[None, 3:].copy())
        plant.set_velocities(np.zeros((1, 6)))
        self._clear()
        self._generation = self.runtime.reset_generation
        self.reset_index += 1
        self.runtime.sync_render_pose()

    def _pose(self, path=BODY):
        return read_object_pose(self.objects[path], path)

    def _joints(self):
        return (float(self.bottle.get_joint_positions()[self._joint_index]), float(self.bottle.get_joint_velocities()[self._joint_index]))

    def _aim(self, bottle, plant):
        """World-space nozzle segment and its intersection with the live target."""
        rotation = rotation_wxyz(bottle[3:])
        spray = self._mist_visual
        start = bottle[:3] + rotation @ spray.nozzle
        end = start + rotation[:, 1] * spray.length
        segment = np.stack((start, end))
        local = (segment - plant[:3]) @ rotation_wxyz(plant[3:])
        return segment, self._target.cylinder.intersects(*local)

    def _hit_target(self, bottle, pose):
        return self._aim(bottle, pose)[1]

    def create_collection_guide(self):
        from .collection_guide import WateringGuide
        return WateringGuide(self)

    def sync(self):
        if self._closed:
            raise RuntimeError('Water plant environment is closed')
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
                    angle, _ = self._joints()
                    travel = self.state.pump_travel(dt, angle)
                    self._pump_drive.update(travel, angle, self.config)
                    plant = self._pose(self.target_path)
                    failure, on_table = plant_support(plant, self._target.pot_base, self.tabletop_bounds, self.config)
                    bottle = self._pose() if travel else None
                    hit = self._hit_target(bottle, plant) if travel else False
                    self.state.advance(dt, angle, hit, plant_failure=failure, on_table=on_table)
                    self._mist_visual.update(dt, travel, bottle)
                    if self.tactile is not None:
                        tick = time.perf_counter()
                        self.tactile.update(self._physics.get_full_contact_report())
                        if timings is not None:
                            timings['tactile_s'] += time.perf_counter() - tick
                    if render:
                        tick = time.perf_counter()
                        self.runtime.sync_render_pose()
                        if timings is not None:
                            elapsed = time.perf_counter() - tick
                            timings['sync_s'] += elapsed
                            timings['sync_max_s'] = max(timings.get('sync_max_s', 0), elapsed)
                        tick = time.perf_counter()
                        self.runtime.world.render()
                        if timings is not None:
                            elapsed = time.perf_counter() - tick
                            timings['render_s'] += elapsed
                            timings['render_max_s'] = max(timings.get('render_max_s', 0), elapsed)
                            timings['render_frames'] += 1
        self.runtime.update(render=False, before_step=control, timings=timings, after_step=after_step)
        return self.info()

    def observe(self):
        self.sync()
        if self.runtime.world.is_stopped():
            raise RuntimeError('Press Play to rebuild physics')
        robot = read_robot_observation(self._robots, allow_missing=True)
        q, qd = self._joints()
        s = self.state
        observation = dict(
            state=dict(tcp_pose=robot.tcp_pose, gripper_pose=robot.gripper_pose,
                       bottle_ori_pose=self.initial_poses[BODY].copy()),
            object_pose=np.stack([self._pose(path) for path in self._paths]),
            object_velocity=np.stack([self.objects[path].get_velocities()[0] for path in self._paths]),
            robot_joint_position=robot.joint_position,
            robot_joint_velocity=robot.joint_velocity,
            trigger_angle=np.array([q]),
            trigger_angular_velocity=np.array([qd]),
            spray_active=np.bool_(s.spray_active),
            spray_count=np.int64(s.spray_count),
            plant_hit=np.bool_(s.plant_hit), mist_packets=self._mist_visual.packets.copy(),
        )
        if self.tactile is not None:
            observation.update(self.tactile.read())
        return observation

    def info(self):
        self.sync()
        s = self.state
        return dict(
            succeed=s.succeed, spray_active=s.spray_active, spray_count=s.spray_count,
            plant_hit=s.plant_hit,
            longest_hit_seconds=s.longest_hit_seconds, failed=s.failed, failure_reason=s.failure_reason,
            failure_time=s.failure_time, elapsed=s.elapsed, task_steps=s.steps, status=s.status,
            end_reason='success' if s.succeed else 'task_failure' if s.failed else 'time_limit' if s.truncated else '',
            reset_generation=self.runtime.reset_generation,
        )

    def step(self, *, before_step=None, render=False, timings=None):
        previous, done = (self.state, self.state.done)
        info = self.update(render=render, before_step=before_step, timings=timings)
        reward = float(self.state.succeed and (self.state is not previous or not done))
        return (self.observe(), reward, self.state.succeed or self.state.failed, self.state.truncated, info)

    def set_object_randomization(self, enabled, seed=0):
        return configure_task_layout(self, enabled, seed)

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(initial_poses={p: v.tolist() for p, v in self.initial_poses.items()}, initial_joint_positions=[self._initial_joint])

    @restore_layout_recipe
    def reset_from_recipe(self, recipe):
        expected = self.capture_reset_recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported water plant reset recipe')
        for key in ('initial_joint_positions',):
            if recipe[key] != expected[key]:
                raise ValueError(f'Unsupported reset recipe: {key}')
        poses = recipe['initial_poses']
        if not isinstance(poses, dict) or set(poses) != set(self._paths):
            raise ValueError('Reset recipe has different bodies')
        poses = {p: checked_pose(v) for p, v in poses.items()}
        delta = poses[BODY] - self._authored_poses[BODY]
        if np.any(np.abs(delta[:2]) > 0.020001) or not np.allclose(delta[2:], 0, rtol=0, atol=1e-07):
            raise ValueError('Bottle recipe is outside the supported tabletop layout')
        for path in self._paths[1:]:
            target = self._authored_poses[path] + (delta if path == TRIGGER else 0)
            if not np.allclose(poses[path], target, rtol=0, atol=1e-07):
                raise ValueError('Recipe changes a plant or the trigger assembly')
        self._pending_recipe = dict(recipe, initial_poses={p: v.tolist() for p, v in poses.items()})
        return self.reset()

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_camera_target(self):
        return (self.initial_poses[BODY][:3] + self.initial_poses[self.target_path][:3]) / 2 + [0, 0, 0.15]

    def collection_status(self):
        return self.state.status

    @with_replay_geometry
    def collection_metadata(self):
        c = self.config
        return dict(
            task_name=self.task_name, mechanism=MECHANISM, time_limit=c.time_limit,
            press_angle_degrees=c.press_angle_degrees, release_angle_degrees=c.release_angle_degrees,
            physics_hz=1 / self.runtime.world.get_physics_dt(), spray_mode='new_inward_travel',
            pump_damping_nm_s_rad=c.pump_damping_nm_s_rad, pump_drive_limit_nm=c.pump_drive_limit_nm,
            pump_ramp_degrees=c.pump_ramp_degrees,
            min_press_speed_deg_s=c.min_press_speed_deg_s, required_hit_seconds=c.required_hit_seconds,
            tip_angle_degrees=c.tip_angle_degrees, fall_depth_m=c.fall_depth_m,
            support_tolerance_m=c.support_tolerance_m, tabletop_bounds=self.tabletop_bounds.tolist(),
            replay_comparison_fields=list(REPLAY_FIELDS), reset_index=self.reset_index,
            object_pose_paths=list(self._paths), target_path=self.target_path,
            success_condition='continuous_nozzle_axis_hit_soil_canopy_cylinder_then_release_on_table',
            articulation_joint_names={side: list(v[0].dof_names) for side, v in self._robots.items()},
        )

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def update_playback_visuals(self, fields):
        if 'mist_packets' not in fields:
            raise ValueError('State playback requires mist_packets to reconstruct airborne spray')
        self._mist_visual.display(fields['mist_packets'])

    def close(self):
        if self.tactile is not None:
            self.tactile.close()
        self.runtime.close()
        self._closed = True
