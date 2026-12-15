"""Physical task mechanisms and contact handling."""

import numpy as np
from dataclasses import asdict
from .geometry import SlotGeometry, rotation
from .state import SwipeGuideState


def upward_resistance(speed, mass, dt, weight, config):
    # Implicit damping equivalent: cannot reverse upward velocity in one step.
    damping = weight*config.upward_damping
    return min(weight*config.upward_force, damping*max(0., speed)/(1+damping*dt/mass))


class SwipeGuide:
    axes = ('transX', 'rotX', 'rotY', 'rotZ')

    def __init__(self, stage, path, config, card_path, pos_path):
        from pxr import UsdGeom, UsdPhysics
        self.config, self.state = config, SwipeGuideState(config)
        self.joint = UsdPhysics.Joint(stage.GetPrimAtPath(path))
        if not self.joint:
            raise ValueError('Swipe scene requires the authored planar guide joint')
        prim = self.joint.GetPrim()
        read = lambda name: prim.GetAttribute('dexjoco2:'+name).Get()
        collider = UsdGeom.Mesh(stage.GetPrimAtPath(card_path+'/Collision'))
        if not collider:
            raise ValueError('Swipe guide requires the actual card collision mesh')
        points = np.asarray(collider.GetPointsAttr().Get(), dtype=float)
        cache = UsdGeom.XformCache()
        transform = np.asarray(cache.GetLocalToWorldTransform(collider.GetPrim())
                               * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(card_path)).GetInverse())
        if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
            raise ValueError('Invalid card collision vertices')
        points = (np.c_[points, np.ones(len(points))] @ transform)[:, :3]
        lower, upper = points.min(axis=0), points.max(axis=0)
        if not np.isfinite(points).all() or np.any(upper <= lower) or not np.allclose(lower, -upper, atol=1e-7, rtol=0):
            raise ValueError('Swipe guide requires a finite, centered card collision mesh')
        self.geometry = SlotGeometry([read('slotLower'), read('slotUpper')],
                                     read('captureHalfLength'), (upper-lower)/2, read('cardOrientation'),
                                     read('slotOpening'), config.capture_slop)
        if (list(map(str, self.joint.GetBody0Rel().GetTargets())) != [pos_path]
                or list(map(str, self.joint.GetBody1Rel().GetTargets())) != [card_path]):
            raise ValueError('Swipe guide must connect the configured POS and card')
        self.drives = {axis: UsdPhysics.DriveAPI(prim, axis) for axis in self.axes}
        self.lock = UsdPhysics.Joint(stage.GetPrimAtPath(path+'Lock'))
        if (not self.lock or list(map(str, self.lock.GetBody0Rel().GetTargets())) != [pos_path]
                or list(map(str, self.lock.GetBody1Rel().GetTargets())) != [card_path]):
            raise ValueError('Swipe scene requires the fixed-height lock joint')
        self.lock_limits = {axis: UsdPhysics.LimitAPI(self.lock.GetPrim(), axis)
                            for axis in (*self.axes, 'transZ')}
        self.slide_drive = UsdPhysics.DriveAPI(self.lock.GetPrim(), 'transY')
        if not self.slide_drive:
            raise ValueError('Swipe lock requires an authored longitudinal damping drive')
        self.reset()

    def metadata(self):
        return dict(model='ramped_d6_fixed_height_swipe', **asdict(self.config),
                    geometry=dict(slot_bounds_m=self.geometry.bounds.tolist(),
                                  card_half_size_m=self.geometry.half_size.tolist(),
                                  capture_half_length_m=self.geometry.capture_half_length,
                                  opening_m=self.geometry.opening.tolist(),
                                  orientations_xyzw=[r.as_quat().tolist() for r in self.geometry.orientations]),
                    observation_fields=['phase:0=free,1=aligning,2=sliding', 'ramp_elapsed_s',
                                        'settled_s', 'orientation_index', 'locked_height_pos_m:0=unlocked'])

    def reset(self):
        self.state.config = self.config
        self.state.reset()
        self._previous = self._last = None
        self.locked_height = 0.
        self._write()

    def observation(self):
        s = self.state
        return np.array([s.phase, s.elapsed, s.settled, s.orientation_index, self.locked_height], dtype=np.float64)

    def update(self, card_pose, pos_pose, card, pos, dt):
        index = self.state.orientation_index if self.state.phase else None
        sample = self.geometry.sample(card_pose, pos_pose, index)
        relative = rotation(pos_pose[3:]).inv()*rotation(card_pose[3:])
        x = sample['lateral_error']
        up = rotation(pos_pose[3:]).apply([0., 0., 1.])
        height = float(np.dot(np.asarray(card_pose[:3])-pos_pose[:3], up))
        velocity = np.ones(6)
        upward_speed = 0.
        if self._previous is not None:
            previous_x, previous_rotation, previous_height = self._previous
            upward_speed = (height - previous_height) / dt
            velocity = np.r_[(x-previous_x)/dt, 0., 0.,
                             (previous_rotation.inv()*relative).as_rotvec()/dt]
        self.state.advance(sample, velocity, dt)
        self._previous = (x, relative, height)
        self._write()
        if self.state.phase == 1:
            resistance = upward_resistance(upward_speed, float(card.get_masses()[0]), dt,
                                           self.state.weight, self.config)
            if resistance > 0:
                force = (resistance * up)[None]
                card.apply_forces(-force, is_global=True)
                pos.apply_forces_and_torques_at_pos(forces=force, positions=card_pose[None, :3],
                                                    is_global=True)

    def _write(self):
        from pxr import Gf
        c, s = self.config, self.state
        signature = (s.phase, s.weight, s.orientation_index)
        if signature == self._last:
            return
        self.lock.GetJointEnabledAttr().Set(False)
        # Runtime D6 motion changes do not reliably reach PhysX. The separate
        # lock has its five locked axes authored before simulation starts.
        if s.phase == 2:
            self.locked_height = self._previous[2]
        else:
            self.locked_height = 0.
        anchor = self.joint.GetLocalPos0Attr().Get()
        self.lock.GetLocalPos0Attr().Set(Gf.Vec3f(anchor[0], anchor[1], self.locked_height))
        if s.phase and (self._last is None or s.orientation_index != self._last[2]):
            q = self.geometry.orientations[s.orientation_index].inv().as_quat()
            orientation = Gf.Quatf(float(q[3]), *map(float, q[:3]))
            self.joint.GetLocalRot1Attr().Set(orientation)
            self.lock.GetLocalRot1Attr().Set(orientation)
        for axis in self.axes:
            linear = axis == 'transX'
            drive = self.drives[axis]
            drive.GetStiffnessAttr().Set(s.weight*(c.linear_stiffness if linear else c.angular_stiffness))
            drive.GetDampingAttr().Set(s.weight*(c.linear_damping if linear else c.angular_damping))
            drive.GetMaxForceAttr().Set(c.linear_force if linear else c.angular_force)
        self.slide_drive.GetStiffnessAttr().Set(0.)
        self.slide_drive.GetTargetVelocityAttr().Set(0.)
        self.slide_drive.GetDampingAttr().Set(c.slide_damping if s.phase == 2 else 0.)
        self.slide_drive.GetMaxForceAttr().Set(c.slide_force if s.phase == 2 else 0.)
        self.joint.GetJointEnabledAttr().Set(s.phase == 1)
        self.lock.GetJointEnabledAttr().Set(s.phase == 2)
        self._last = signature
