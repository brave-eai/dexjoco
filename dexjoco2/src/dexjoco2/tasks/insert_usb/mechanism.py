"""Physical task mechanisms and contact handling."""

import numpy as np
from dataclasses import asdict
from .state import GuideState


class ConnectorContacts:
    """Track exact connector/end-stop pairs; one LOST must not clear other pairs."""
    def __init__(self, connector_ids, detector_id, lost_event):
        self.pairs = {frozenset((collider, detector_id)) for collider in connector_ids}
        self.lost_event = lost_event
        self.active = {}

    def update(self, headers):
        for header in headers:
            pair = frozenset((header.collider0, header.collider1))
            if pair not in self.pairs:
                continue
            if header.type == self.lost_event:
                self.active.pop(pair, None)
            else:
                self.active[pair] = int(header.num_contact_data)
        # Sleeping bodies may produce no report; only LOST clears an active pair.

    @property
    def touching(self):
        return bool(self.active)

    @property
    def count(self):
        return sum(self.active.values())


class InsertionGuide:
    axes = ('transX', 'transZ', 'rotX', 'rotY', 'rotZ')

    def __init__(self, stage, path, config):
        from pxr import UsdPhysics
        self.config, self.state = config, GuideState(config)
        self.joint = UsdPhysics.Joint(stage.GetPrimAtPath(path))
        if not self.joint:
            raise ValueError('USB scene requires the authored insertion guide joint')
        prim = self.joint.GetPrim()
        self.drives = {axis: UsdPhysics.DriveAPI(prim, axis) for axis in (*self.axes, 'transY')}
        self.lock = UsdPhysics.Joint(stage.GetPrimAtPath(path+'Lock'))
        if not self.lock:
            raise ValueError('USB scene requires the authored insertion lock joint')
        for joint in (self.joint, self.lock):
            if joint.GetPrim().GetAttribute('dexjoco2:resetJointEnabled').Get() is not False:
                raise ValueError('USB guide joints must be disabled during reset warm-up')
        for name in ('GetBody0Rel', 'GetBody1Rel'):
            if getattr(self.lock, name)().GetTargets() != getattr(self.joint, name)().GetTargets():
                raise ValueError('USB guide and lock must connect the same bodies')
        for name in ('GetLocalPos0Attr', 'GetLocalPos1Attr', 'GetLocalRot0Attr', 'GetLocalRot1Attr'):
            if getattr(self.lock, name)().Get() != getattr(self.joint, name)().Get():
                raise ValueError('USB guide and lock must share the insertion frame')
        for axis in self.axes:
            limit = UsdPhysics.LimitAPI(self.lock.GetPrim(), axis)
            if not limit or not limit.GetLowAttr().Get() > limit.GetHighAttr().Get():
                raise ValueError(f'USB insertion lock must lock {axis} before simulation starts')
        axial_limit = UsdPhysics.LimitAPI(self.lock.GetPrim(), 'transY')
        if (not axial_limit or axial_limit.GetLowAttr().Get() != -float('inf')
                or axial_limit.GetHighAttr().Get() != float('inf')):
            raise ValueError('USB insertion lock must leave the insertion axis free')
        self.lock_axial_drive = UsdPhysics.DriveAPI(self.lock.GetPrim(), 'transY')
        self._last = None
        self.reset()

    def metadata(self):
        return dict(model='ramped_d6_depth_snap_seat_retention', **asdict(self.config),
                    observation_fields=['phase:0=free,1=aligning,2=sliding', 'ramp_elapsed_s',
                                        'settled_s', 'retention_depth_m:0=unlocked',
                                        'axial_mode:0=sliding,1=pulling,2=seated,3=withdrawing',
                                        'peak_depth_m'])

    def reset(self):
        self.state.config = self.config
        self.state.reset()
        self._previous = None
        self._last = None
        self._write()

    def update(self, geometry, relative_rotation, dt, *, bottom_contact=False):
        from scipy.spatial.transform import Rotation
        # PhysX contact solver velocities can be nonzero at a stationary pose.
        # Gate the hard lock on actual frame-to-frame tip/orientation motion.
        tip = np.array([geometry[k] for k in ('lateral_error', 'insertion_depth', 'height_error')])
        orientation = Rotation.from_matrix(relative_rotation)
        if self._previous is not None:
            previous_tip, previous_orientation = self._previous
            velocity = np.r_[(tip-previous_tip)/dt,
                             (previous_orientation.inv()*orientation).as_rotvec()/dt]
        else:
            # Permit capture immediately, but never count the first sample as
            # settled: there is no motion history yet.
            velocity = np.ones(6)
        self.state.advance(geometry, velocity, dt, bottom_contact=bottom_contact)
        self._previous = (tip, orientation)
        self._write()

    def _write(self):
        c, state = self.config, self.state
        t = state.elapsed / c.ramp_seconds
        weight = t*t*(3-2*t) if state.phase else 0.
        # The axial drive is a yielding hold, not a locked axis. Update its
        # anchor every step without toggling the guide's five locked axes.
        for axial in (self.drives['transY'], self.lock_axial_drive):
            axial.GetTargetPositionAttr().Set(state.retention_depth)
        signature = (state.phase, weight, state.axial_mode)
        if signature == self._last:
            return
        prefix = {0: 'insertion', 1: 'snap', 2: 'seated', 3: 'retention'}[state.axial_mode]
        if self._last is None or signature[:2] != self._last[:2]:
            # PhysX does not reliably apply live D6 motion-mode changes. Switch
            # to the authored hard lock only after alignment has settled.
            self.joint.GetJointEnabledAttr().Set(False)
            self.lock.GetJointEnabledAttr().Set(False)
            for axis in self.axes:
                linear = axis.startswith('trans')
                drive = self.drives[axis]
                drive.GetStiffnessAttr().Set(weight * (c.linear_stiffness if linear else c.angular_stiffness))
                drive.GetDampingAttr().Set(weight * (c.linear_damping if linear else c.angular_damping))
                drive.GetMaxForceAttr().Set(c.linear_force if linear else c.angular_force)
        active_axial = state.phase == 2 or state.axial_mode != 0
        for axial in (self.drives['transY'], self.lock_axial_drive):
            axial.GetStiffnessAttr().Set(getattr(c, prefix+'_stiffness') if active_axial else 0.)
            axial.GetDampingAttr().Set(getattr(c, prefix+'_damping') if active_axial else weight*c.axial_damping)
            axial.GetMaxForceAttr().Set(getattr(c, prefix+'_force') if active_axial else c.axial_force)
        # The soft joint can pull along Y before capture/settling. It does not
        # impose a premature lateral/rotational hard lock. Mode changes update
        # drives without briefly disabling an already active hard lock.
        for joint, enabled in ((self.joint, state.phase != 2 and (state.phase == 1 or active_axial)),
                               (self.lock, state.phase == 2)):
            if joint.GetJointEnabledAttr().Get() != enabled:
                joint.GetJointEnabledAttr().Set(enabled)
        self._last = signature
