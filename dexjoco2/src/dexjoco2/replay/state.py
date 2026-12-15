"""Recorded-state playback for rendering, without IK or advancing dynamics.

Robot links use articulation forward kinematics. Recorded object bodies are
published directly to USD after PhysX synchronization, including articulated
links: this restores their visible geometry, not a resumable physics checkpoint.
"""
import numpy as np

from dexjoco2.control.actions import SIDES
from dexjoco2.robots.panda_sharpa import matrix_to_pose7, pose7_to_matrix
from dexjoco2.tasks.protocol import PlaybackStateTask, PlaybackVisualTask


def validate_state_playback(episode, *, tactile=None):
    """Check required playback inputs before launching the simulator."""
    paths = episode.metadata.get('object_pose_paths')
    if (not isinstance(paths, list) or not paths
            or any(not isinstance(p, str) or not p.startswith('/') for p in paths)
            or len(paths) != len(set(paths))):
        raise ValueError('State playback requires unique absolute object_pose_paths')
    for fields, final in ((episode.data, False), (episode.final, True)):
        for name, shape in (('robot_joint_position', (2, 29)), ('robot_joint_velocity', (2, 29)),
                            ('object_pose', (len(paths), 7))):
            if name not in fields:
                raise ValueError(f'State playback requires {name}, including final_observation')
            array = fields[name]
            expected = shape if final else (episode.frames, *shape)
            if array.shape != expected:
                raise ValueError(f'State playback: invalid {name} shape')
            # Read bounded chunks; a long episode need not fit in memory.
            for start in range(0, 1 if final else episode.frames, 128):
                value = np.asarray(array[()] if final else array[start:start + 128])
                if not np.isfinite(value).all():
                    raise ValueError(f'State playback: nonfinite {name}')
                if name == 'object_pose':
                    pose7_to_matrix(value)
    if tactile and 'tactile' not in episode.data:
        raise ValueError('State playback cannot generate tactile; source has no tactile observations')


def recorded_fields(episode, row, schema):
    """Copy original numerical samples, excluding execution/device diagnostics."""
    final = row == episode.frames
    source = episode.final if final else episode.data
    return {name: np.array(value[()] if final else value[row], copy=True)
            for name, value in source.items()
            if name in schema and not schema[name].group.startswith('diagnostics/')}


class StatePlayback:
    """Apply sampled geometry; no task.update(), prelude execution, or IK calls."""
    def __init__(self, runtime, task, episode):
        from pxr import UsdGeom
        from dexjoco2.tasks.common.robots import bind_robots
        self.runtime, self.task, self.episode = runtime, task, episode
        self.paths = episode.metadata['object_pose_paths']
        self.bindings = bind_robots(runtime.robots.values())
        self.indices = {}
        for side in SIDES:
            if side not in self.bindings:
                raise ValueError(f'State playback: missing {side} articulation')
            robot = self.bindings[side][0]
            names = episode.metadata['robot_joint_names'][side]
            if len(names) != len(set(names)) or set(names) != set(robot.dof_names):
                raise ValueError(f'State playback: joint names differ for {side}')
            self.indices[side] = np.array([robot.dof_names.index(n) for n in names])
        self.objects, self.scales = {}, {}
        for path in self.paths:
            prim = runtime.stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Xformable):
                raise ValueError(f'State playback: missing object transform {path}')
            xform = UsdGeom.Xformable(prim)
            self.objects[path] = xform
            matrix = np.asarray(xform.ComputeLocalToWorldTransform(0))
            self.scales[path] = np.linalg.norm(matrix[:3, :3], axis=1)
        self.callbacks = dict(runtime.before_render_callbacks)
        runtime.before_render_callbacks.clear()
        runtime.before_render_callbacks['state_playback'] = self.publish
        self.fields = None
        self.max_joint_error = 0.
        self.max_object_error = 0.
        self.applied_frames = 0

    def apply(self, row):
        if not 0 <= row <= self.episode.frames:
            raise IndexError('State playback frame outside episode')
        # Geometry/presentation only need low-dimensional state. Do not read
        # large tactile or raw-device arrays a second time just to set poses.
        self.fields = recorded_fields(self.episode, row,
                                      {name: spec for name, spec in self.episode.schema.items() if spec.final})
        if isinstance(self.task, PlaybackStateTask):
            self.task.restore_playback_state(self.fields, self.paths)
        # Both sides are restored even in single-arm episodes, to preserve
        # scene geometry, occlusions and the inactive wrist camera.
        for i, side in enumerate(SIDES):
            robot = self.bindings[side][0]
            base = matrix_to_pose7(self.episode.metadata['robot_frames']['sides'][side]['world_from_base'])
            robot.set_world_pose(position=base[:3], orientation=base[3:])
            robot.set_joint_positions(self.fields['robot_joint_position'][i], joint_indices=self.indices[side])
            robot.set_joint_velocities(self.fields['robot_joint_velocity'][i], joint_indices=self.indices[side])
            error = np.max(np.abs(robot.get_joint_positions()[self.indices[side]] - self.fields['robot_joint_position'][i]))
            self.max_joint_error = max(self.max_joint_error, float(error))
        self.runtime.prepare_render()
        self.applied_frames += 1

    def publish(self):
        """Publish after normal robot FK synchronization, before any camera render."""
        if self.fields is None:
            return
        from pxr import Gf, Usd
        poses = pose7_to_matrix(self.fields['object_pose'])
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            # Parents must be set before recorded children (e.g. screw carrier).
            for i in sorted(range(len(self.paths)), key=lambda i: self.paths[i].count('/')):
                path = self.paths[i]
                xform = self.objects[path]
                world = poses[i].T.copy()  # USD uses row vectors.
                world[:3, :3] *= self.scales[path][:, None]
                parent = xform.ComputeParentToWorldTransform(Usd.TimeCode.Default())
                local = Gf.Matrix4d(world.tolist()) * parent.GetInverse()
                # Respect existing reset-xform-stack semantics.
                if xform.GetResetXformStack():
                    local = Gf.Matrix4d(world.tolist())
                xform.MakeMatrixXform().Set(local)
                actual = np.asarray(xform.ComputeLocalToWorldTransform(0))
                self.max_object_error = max(self.max_object_error, float(np.max(np.abs(actual - world))))
            if isinstance(self.task, PlaybackVisualTask):
                self.task.update_playback_visuals(self.fields)

    def summary(self):
        return dict(scope='recorded geometry restoration; not action or physical outcome validation',
                    frames_restored=self.applied_frames,
                    robot_joint_position_max_error_rad=self.max_joint_error,
                    object_world_matrix_max_error=self.max_object_error)

    def close(self):
        self.runtime.before_render_callbacks.clear()
        self.runtime.before_render_callbacks.update(self.callbacks)
