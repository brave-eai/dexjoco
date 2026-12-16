"""Task environment: lifecycle, component orchestration and episode interface."""
from dexjoco2.tasks.common.replay_geometry import with_replay_geometry, reapply_replay_geometry
from .replay_geometry import FIELDS, validate

import math
import numpy as np
import time
from dataclasses import asdict
from types import SimpleNamespace
from dexjoco2.tasks.common.lifecycle import configure_task_layout, reset_task
from dexjoco2.randomization.recipes import with_layout_recipe, restore_layout_recipe
from dexjoco2.simulation.poses import OBJECT_QUATERNION_TOLERANCE, InvalidMeasuredPose, measured_pose, read_object_pose
from dexjoco2.tasks.common.robots import read_robot_observation
from dexjoco2.data.differences import report_replay_fields
from .config import REPLAY_DIFFERENCE_FIELDS
from .config import MECHANISM, PipetteTransferConfig, REPLAY_FIELDS, FAILURE_REASONS
from .geometry import rotation, sample_geometry
from .mechanism import ButtonPressForce, set_button_drive
from .state import PipetteTransferState
from .visuals import PipetteLiquidVisuals


class PipetteTransferEnv:
    task_name='pipette_transfer'
    replay_geometry_fields = FIELDS
    replay_geometry_validator = staticmethod(validate)

    def __init__(self,runtime,config=None):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, PhysxSchema, Sdf, Usd
        self.runtime=runtime;self.config=config or PipetteTransferConfig()
        from dexjoco2.randomization.physics import bind_physics_config
        bind_physics_config(self, runtime)
        button_path=Sdf.Path(self.config.pipettor_path+'/TopButton')
        with Usd.EditContext(runtime.stage, runtime.stage.GetSessionLayer()):
            PhysxSchema.PhysxContactReportAPI.Apply(runtime.stage.GetPrimAtPath(button_path)).CreateThresholdAttr(0.)
        self._physics=get_physx_simulation_interface()
        self._button_force=ButtonPressForce(PhysicsSchemaTools.sdfPathToInt(button_path), ContactEventType.CONTACT_LOST)
        self._generation=-1;self._closed=False;self._was_stopped=False
        self._visibility_aid=False
        self.state=PipetteTransferState(self.config)
        self.tactile=None
        self.visuals=None
        if self.config.enable_tactile:
            from dexjoco2.sensors.sharpa_tactile import SharpaTactile
            self.tactile=SharpaTactile(runtime, resolution_step=self.config.tactile_resolution_step, method=self.config.tactile_method)
        else:
            # Tactile initialization normally rebuilds physics after enabling
            # reports. Keep the cap sensor available without fingertip sensors.
            from dexjoco2.randomization.recipes import preserve_layout
            with preserve_layout(runtime):
                runtime.reset()
        self.sync()
        self.runtime.before_render_callbacks[self.task_name] = self._prepare_visuals

    @property
    def object_paths(self):
        return (self.config.pipettor_path,self.config.beaker_path,self.config.beaker_b_path)

    def set_rendering_mode(self, mode):
        """Collection-only presentation; excluded from physical replay checks."""
        if mode not in ('performance','balanced','quality'):
            raise ValueError(f'Unsupported rendering mode: {mode}')
        enabled=mode=='performance'
        if enabled==self._visibility_aid:return
        self._visibility_aid=enabled
        if self.visuals is not None and not self.runtime.world.is_stopped():
            self.visuals=PipetteLiquidVisuals(self.runtime.stage,self.config,visibility_aid=enabled)
            self._visual_update()

    def _rebuild(self):
        from dexjoco2.control.actions import SIDES
        from dexjoco2.robots.panda_sharpa import hand_joint_names
        self._objects={}
        for path in self.object_paths:
            if path in self.runtime.robots:self._objects[path]=(self.runtime.robots[path],True)
            else:
                found=[o for o in self.runtime.objects if path in o.prim_paths]
                if len(found)!=1:raise ValueError(f'Missing task body {path}')
                self._objects[path]=(found[0],False)
        self.pipettor=self._objects[self.config.pipettor_path][0]
        names=list(self.pipettor.dof_names)
        if 'ButtonJoint' not in names:raise ValueError('Pipettor ButtonJoint missing')
        self._button_index=names.index('ButtonJoint')
        self._body_index=self.pipettor._articulation_view.get_body_index('Body')
        self._button_body_index=self.pipettor._articulation_view.get_body_index('TopButton')
        joint=self.runtime.stage.GetPrimAtPath(self.config.pipettor_path+'/ButtonJoint')
        self._button_rest_offset=(np.asarray(joint.GetAttribute('physics:localPos0').Get(),dtype=float)
                                  -np.asarray(joint.GetAttribute('physics:localPos1').Get(),dtype=float))
        reapply_replay_geometry(self)
        self._robots={}
        for robot in self.runtime.robots.values():
            names=tuple(robot.dof_names)
            for side in SIDES:
                hand=hand_joint_names(side)
                if set(hand).issubset(names):
                    self._robots[side]=(robot,np.array([names.index(n) for n in hand]),robot._articulation_view.get_body_index('panda_link7'))
        self.initial_poses={p:self._pose(p) for p in self.object_paths}
        if set(self._robots) != set(SIDES):
            raise ValueError('Pipette transfer requires both Panda/Sharpa robots')
        if not self.runtime.stage.GetPrimAtPath(self.collection_camera_path()):
            raise ValueError('Task scene must define /World/Cameras/ego')
        self.state=PipetteTransferState(self.config)
        self._generation=self.runtime.reset_generation
        self._button_force.clear()
        self._physics.get_full_contact_report()
        self._set_drive(0.)
        self.visuals=PipetteLiquidVisuals(self.runtime.stage,self.config,visibility_aid=self._visibility_aid)
        self._visual_update()

    def _pose(self,path):
        obj,articulated=self._objects[path]
        if path==self.config.pipettor_path:
            p=np.asarray(obj._articulation_view._physics_view.get_link_transforms()[0][self._body_index])
            return measured_pose(p[[0,1,2,6,3,4,5]], path)
        if articulated:
            return measured_pose(np.concatenate(obj.get_world_pose()), path)
        return read_object_pose(obj, path)

    def _set_drive(self, q):
        set_button_drive(self.pipettor, self._button_index, self.config, q)

    def sync(self):
        if self._closed:raise RuntimeError('Pipetting environment is closed')
        stopped=self.runtime.world.is_stopped()
        if stopped and not self._was_stopped:
            self.state=PipetteTransferState(self.config)
            self._button_force.clear()
            if self.visuals is not None:
                self.visuals.clear()
            # Let SceneRuntime rebuild invalid PhysX views on the next Play,
            # including Stop/Play observed through sync() without update().
            self.runtime._stopped=True
        elif not stopped and self._generation!=self.runtime.reset_generation:
            self._rebuild()
        self._was_stopped=stopped
        if self.tactile is not None:self.tactile.sync()

    def _visual_update(self):
        poses=[self._pose(p) for p in self.object_paths]
        self.visuals.update(self.state,*poses)

    def _prepare_visuals(self):
        self.sync()
        if not self.runtime.world.is_stopped() and not self.state.physics_error:
            self._visual_update()

    def restore_playback_state(self, fields, object_pose_paths):
        """Restore the recorded root and button DOF before articulation FK."""
        pose = fields['object_pose'][object_pose_paths.index(self.config.pipettor_path)]
        self.pipettor.set_world_pose(position=pose[:3], orientation=pose[3:])
        q, qd = fields['button_joint_state']
        indices = np.array([self._button_index])
        self.pipettor.set_joint_positions(np.array([q]), joint_indices=indices)
        self.pipettor.set_joint_velocities(np.array([qd]), joint_indices=indices)

    def update_playback_visuals(self, fields):
        """Show recorded liquid/reaction values without running their timers."""
        volumes, flow, reaction = (fields[k] for k in
                                   ('liquid_volumes_ul', 'liquid_flow_state', 'reaction_state'))
        visual = SimpleNamespace(tip_ul=volumes[0], aspirated_ul=volumes[3],
                                 stream_length_m=flow[0], stream_tail_m=flow[1], stream_distance_m=flow[2],
                                 reaction_progress=reaction[2], stirrer_angle=reaction[5])
        self.visuals.update(visual, *fields['object_pose'])

    def _physics_failure(self, reason):
        # Stop before scene queries, material transforms, tactile, or recording
        # consume corrupt physics. Collection aborts on the paused world and
        # discards this episode; native Reset rebuilds the invalid PhysX views.
        self.state.physics_error=reason
        self._button_force.clear()
        self.state.succeed=False
        self.state.truncated=True
        self.runtime.world.pause()
        print('PIPETTE_PHYSICS_ERROR '+reason+'; Reset required',flush=True)

    def _physics_sample_error(self, q, dt):
        if not math.isfinite(dt) or dt<=0:return 'invalid physics timestep'
        if not math.isfinite(q):return 'non-finite ButtonJoint position'
        if not -self.config.second_stop_m-.002<=q<=.002:
            return 'ButtonJoint exceeded its travel limits'
        # Check both links, including the cap, before task visuals and queries.
        view=self.pipettor._articulation_view._physics_view
        links=np.asarray(view.get_link_transforms())[0]
        if not all(np.isfinite(a).all() for a in (
                links,view.get_link_velocities(),
                self.pipettor.get_joint_velocities())):
            return 'non-finite pipettor link or joint state'
        body,cap=links[self._body_index],links[self._button_body_index]
        if not all(np.isclose(np.linalg.norm(link[3:].astype(float)), 1.,
                              atol=OBJECT_QUATERNION_TOLERANCE, rtol=0) for link in (body, cap)):
            return 'invalid pipettor link orientation'
        expected=body[:3]+rotation(body[[6,3,4,5]])@(self._button_rest_offset+np.array([0.,0.,q]))
        offset=float(np.linalg.norm(cap[:3]-expected))
        cosine=abs(float(np.dot(body[3:],cap[3:])/(np.linalg.norm(body[3:])*np.linalg.norm(cap[3:]))))
        angle=math.degrees(2*math.acos(min(1.,cosine)))
        if offset>.002 or angle>2.:
            return (f'TopButton separated from its prismatic guide '
                    f'(offset={offset*1000:.3f} mm, angle={angle:.2f} deg, travel={-q*1000:.3f} mm)')
        return ''

    def update(self,*,render=False,before_step=None,timings=None):
        self.sync();started=None
        if self.state.physics_error and not self.runtime.reset_requested:
            self.runtime.world.pause()
            if render:self.runtime.world.render()
            return self.info()
        def control(runtime):
            nonlocal started
            self.sync();started=runtime.world.current_time
            if before_step is not None:before_step(runtime)
            q=float(self.pipettor.get_joint_positions()[self._button_index])
            if math.isfinite(q):self._set_drive(q)
        def after_step(runtime):
            self.sync()
            dt=self.runtime.world.current_time-started
            if dt>0 or not math.isfinite(dt):
                try:
                    poses = [self._pose(p) for p in self.object_paths]
                except InvalidMeasuredPose as exc:
                    self._physics_failure(str(exc))
                    return
                q=float(self.pipettor.get_joint_positions()[self._button_index])
                error=self._physics_sample_error(q,dt)
                if error:
                    self._physics_failure(error)
                    return
                sample=sample_geometry(self.config,*poses)
                self.state.advance(dt,travel=-q,**sample)
                report=self._physics.get_full_contact_report()
                self._button_force.update(report,dt,-rotation(poses[0][3:])[:,2])
                if self.tactile is not None:
                    tick=time.perf_counter()
                    self.tactile.update(report)
                    if timings is not None:timings['tactile_s']=timings.get('tactile_s',0)+time.perf_counter()-tick
        self.runtime.update(render=render,before_step=control,timings=timings,after_step=after_step)
        return self.info()

    def info(self):
        self.sync();s=self.state
        return dict(succeed=s.succeed,failed=s.failed,failure_reason=s.failure_reason,failure_code=s.failure_code,status=s.status,phase=s.phase,elapsed=s.elapsed,task_steps=s.steps,
            has_liquid=s.has_liquid,tip_volume_ul=s.tip_ul,received_volume_ul=s.received_ul,spilled_volume_ul=s.spilled_ul,
            color_changed=s.color_changed,color_change_duration=s.color_change_duration,
            reaction_started=s.reaction_started,reaction_progress=s.reaction_progress,
            reaction_elapsed=s.reaction_elapsed,stirrer_angle_deg=s.stirrer_angle,
            stream_length_m=s.stream_length_m,stream_distance_m=s.stream_distance_m,
            button_travel_m=s.button_travel_m,
            button_press_force_n=self._button_force.force_n,button_force_fresh=self._button_force.fresh,
            aspiration_valid=s.aspiration_valid,dispense_valid=s.dispense_valid,
            end_reason='physics_error' if s.physics_error else ('success' if s.succeed else s.failure_reason if s.failed else 'time_limit' if s.truncated else ''),
            physics_error=s.physics_error,
            reset_generation=self.runtime.reset_generation)

    def observe(self):
        self.sync()
        if self.state.physics_error:raise RuntimeError(self.state.status)
        if self.runtime.world.is_stopped():raise RuntimeError('Press Play to initialize physics')
        from dexjoco2.control.actions import SIDES
        robot = read_robot_observation(self._robots, allow_missing=True)
        state=dict(tcp_pose=robot.tcp_pose,gripper_pose=robot.gripper_pose,
            **{k:self.initial_poses[p].copy() for k,p in zip(('pipettor_ori_pose','beaker_ori_pose','beaker_b_ori_pose'),self.object_paths)})
        objvel=[]
        for p in self.object_paths:
            o,a=self._objects[p]
            objvel.append(np.r_[o.get_linear_velocity(),o.get_angular_velocity()] if a else o.get_velocities()[0])
        obs=dict(state=state,object_pose=np.stack([self._pose(p) for p in self.object_paths]),object_velocity=np.stack(objvel),
            robot_joint_position=robot.joint_position,
            robot_joint_velocity=robot.joint_velocity,
            failed=np.bool_(self.state.failed),failure_code=np.int64(self.state.failure_code),
            button_travel_m=np.float64(self.state.button_travel_m),
            button_joint_state=np.array([
                self.pipettor.get_joint_positions()[self._button_index],
                self.pipettor.get_joint_velocities()[self._button_index]], dtype=np.float32),
            liquid_volumes_ul=np.array([self.state.tip_ul,self.state.received_ul,
                                       self.state.spilled_ul,self.state.aspirated_ul]),
            liquid_flow_state=np.array([self.state.stream_length_m,self.state.stream_tail_m,
                                       self.state.stream_distance_m,self.state.color_change_duration]),
            reaction_state=np.array([self.state.reaction_started,self.state.reaction_elapsed,
                                     self.state.reaction_progress,self.state.has_liquid,
                                     self.state._blowout_completed,self.state.stirrer_angle],dtype=float),
            liquid_task_flags=np.array([self.state.aspiration_valid,
                                        self.state.dispense_valid,self.state.color_changed],dtype=bool))
        if self.tactile is not None:obs.update(self.tactile.read())
        return obs

    def step(self,*,before_step=None,render=False,timings=None):
        old=self.state;done=old.done
        info=self.update(before_step=before_step,render=render,timings=timings)
        reward=float(self.state.succeed and (self.state is not old or not done))
        return self.observe(),reward,self.state.succeed or self.state.failed,self.state.truncated,info

    def reset(self):
        return reset_task(self)

    @with_layout_recipe
    def capture_reset_recipe(self):
        return dict(task_name=self.task_name,initial_poses={p: value.tolist() for p,value in self.initial_poses.items()})

    @restore_layout_recipe
    def reset_from_recipe(self,recipe):
        expected=self.capture_reset_recipe()
        if not isinstance(recipe,dict) or set(recipe)!=set(expected):
            raise ValueError('Unsupported pipetting reset recipe')
        for key in ('task_name',):
            if recipe[key]!=expected[key]:
                raise ValueError(f'Unsupported pipetting reset recipe: {key}')
        poses=recipe['initial_poses']
        if not isinstance(poses,dict) or set(poses)!=set(self.initial_poses):
            raise ValueError('Reset recipe must contain all three task objects')
        for path,initial in self.initial_poses.items():
            value=np.asarray(poses[path],dtype=float)
            if value.shape!=(7,) or not np.isfinite(value).all() or not np.allclose(value,initial,rtol=0,atol=1e-7):
                raise ValueError(f'Reset recipe changes authored initial pose: {path}')
        return self.reset()

    def report_replay_metadata(self, metadata):
        report_replay_fields(metadata, self.collection_metadata(), REPLAY_DIFFERENCE_FIELDS)

    def set_object_randomization(self,enabled,seed=0):
        return configure_task_layout(self, enabled, seed,
                                     unsupported='Pipette transfer uses the fixed authored rack and vessels')

    def collection_camera_target(self):
        return np.mean([p[:3] for p in self.initial_poses.values()],axis=0)+np.array([0,0,.12])

    def collection_camera_path(self):
        return '/World/Cameras/ego'

    def collection_status(self):
        s=self.state
        angle = f'{self.config.maximum_tilt_degrees:g}'
        aspirate_range = f'YES (tip immersed, tool within {angle} deg)' if s.aspiration_valid else 'NO (source position/depth/tool tilt)'
        dispense_range = f'YES (inside B, above liquid, tool within {angle} deg)' if s.dispense_valid else 'NO (outside B/below liquid/above rim/tool tilt)'
        if s.physics_error:
            aspirate_range = dispense_range = 'UNAVAILABLE (Reset required)'
        return (f'{s.status}; tip '+('loaded' if s.has_liquid else 'empty')+f'; button {s.button_travel_m*1000:.2f} mm; '+
                f'reaction {100*s.reaction_progress:.0f}%'+
                f'; reaction {s.reaction_elapsed:.2f}/{self.config.reaction_duration:.2f} s'+
                f'\nAspirate range: {aspirate_range}'+
                f'\nDispense range: {dispense_range}'+
                f'\nButton press force: {self._button_force.force_n:.2f} N'+
                ('' if self._button_force.fresh else ' (cached contact load)'))

    @with_replay_geometry
    def collection_metadata(self):
        return dict(task_name=self.task_name,mechanism=MECHANISM,
            visual_profile='collection_visibility' if self._visibility_aid else 'physical',
            task_config=asdict(self.config),
            replay_comparison_fields=list(REPLAY_FIELDS),
            reaction_state_fields=['started','elapsed_s','progress','has_liquid','second_stage_completed','stirrer_angle_deg'],
            liquid_task_flag_fields=['aspiration_valid','dispense_valid','color_changed'],
            liquid_flow_state_fields=['stream_length_m','stream_tail_m','stream_distance_m','color_change_duration_s'],
            failure_code_values=list(FAILURE_REASONS),
            object_pose_paths=list(self.object_paths),
            articulation_joint_names={s:list(r[0].dof_names) for s,r in self._robots.items()},
            time_limit=self.config.time_limit,dose_ul=self.config.dose_ul,liquid_simulation='action-driven loaded/empty tip; nominal visual volumes; uniform fade and display-only stirring',
            first_stop_m=self.config.first_stop_m,second_stop_m=self.config.second_stop_m,
            success_condition='tool within maximum_tilt_degrees of world vertical; prepress first stop, release in A with upper tip reference above liquid; deliver one dose and blowout with tip inside B below rim and above liquid; no spill, second stop in source, complete tip immersion or receiver liquid contact; color change after reaction_duration')

    def close(self):
        self.runtime.before_render_callbacks.pop(self.task_name,None)
        if self.tactile is not None:self.tactile.close()
        self._closed=True
