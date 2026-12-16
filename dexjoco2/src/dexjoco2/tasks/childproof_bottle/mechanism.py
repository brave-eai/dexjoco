"""Physical task mechanisms and contact handling."""

import numpy as np
from itertools import product
from scipy.spatial.transform import Rotation
from dexjoco2.simulation.poses import read_object_pose
from .geometry import relative_twist, rotation


def turn_resistance_limit(config, *, guided, unlocked, engaged, speed_rad_s):
    """Regularized static/sliding brake; always opposes relative rotation."""
    if not np.isfinite(speed_rad_s):
        raise ValueError('Cap relative angular speed must be finite')
    if not guided:
        return 0.
    if unlocked:
        return config.unlocked_turn_torque_nm
    if not engaged:
        return config.free_turn_torque_nm
    return (config.running_torque_nm if abs(speed_rad_s) > config.turn_slip_speed_rad_s
            else config.breakaway_torque_nm)


class RotationBrake:
    """Implicit zero-speed D6 brake with equal/opposite body reactions.

    A bounded velocity drive approximates Coulomb friction without explicit
    sign(torque) impulses or injected rotation. Below breakaway there is small
    creep (torque / damping), rather than a rigid angular lock. The joint drive's
    USD damping is per degree/s; its configuration is per radian/s. Detached
    body angular damping is a separate native decay rate in inverse seconds.
    """
    def __init__(self, stage, guide, cap, config):
        from pxr import Usd, UsdPhysics, PhysxSchema
        self.stage = stage
        self.limit = None
        self._guided = None
        self._cap = PhysxSchema.PhysxRigidBodyAPI(cap)
        self._guided_damping = float(self._cap.GetAngularDampingAttr().Get())
        self._detached_damping = config.detached_angular_damping_per_s
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            self.drive = UsdPhysics.DriveAPI.Apply(guide.GetPrim(), 'rotZ')
            self.drive.CreateTypeAttr('force')
            self.drive.CreateStiffnessAttr(0.)
            self.drive.CreateDampingAttr(config.turn_brake_damping_nms * np.pi / 180.)
            self.drive.CreateTargetVelocityAttr(0.)
        self.set_limit(config.free_turn_torque_nm)
        self.set_guided(True)

    def set_guided(self, guided):
        """Dissipate free-cap spin without reconnecting it to the bottle.

        Native body damping acts on all angular axes; no pose/velocity snapping
        or linear damping is added. Restore authored damping on task reset.
        """
        from pxr import Usd
        if guided != self._guided:
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self._cap.CreateAngularDampingAttr(
                    self._guided_damping if guided else self._detached_damping)
            self._guided = guided

    def set_limit(self, limit):
        from pxr import Usd
        if limit != self.limit:
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.drive.CreateMaxForceAttr(float(limit))
            self.limit = limit


def project_guided_cap(body, cap, body_velocity, cap_velocity, body_com, cap_com,
                       cap_anchor, closed_offset, reference, unlocked):
    """Remove cylindrical-guide drift without removing axial travel or twist.

    PhysX velocities refer to centers of mass, while this asset's cap origin is
    near the bottle bottom. Constrain the latch anchor and transport velocities
    through both COMs; copying body-origin velocities would create false motion
    whenever the bottle rotates. This is positional constraint stabilization,
    not an additional contact impulse or an axial lifting drive.
    """
    rb, rc = rotation(body), rotation(cap)
    axis = rb.apply([0., 0., 1.])
    anchor = cap[:3] + rc.apply(cap_anchor)
    offset = rb.inv().apply(anchor - body[:3])
    lift = max(0., offset[2] - closed_offset[2]) if unlocked else 0.
    aligned = rb * Rotation.from_rotvec([0., 0., relative_twist(body, cap, reference)]) * reference
    new_anchor = body[:3] + rb.apply(closed_offset) + axis * lift
    position = new_anchor - aligned.apply(cap_anchor)
    q = aligned.as_quat()
    corrected = np.r_[position, q[3], q[:3]]

    vb, wb = body_velocity[:3], body_velocity[3:]
    vc, wc = cap_velocity[:3], cap_velocity[3:]
    body_center = body[:3] + rb.apply(body_com)
    cap_center = cap[:3] + rc.apply(cap_com)
    anchor_velocity = vc + np.cross(wc, anchor - cap_center)
    axial_speed = float(axis @ (anchor_velocity - vb - np.cross(wb, anchor - body_center))) if unlocked else 0.
    if lift == 0.:
        axial_speed = max(0., axial_speed)
    angular = wb + axis * float(axis @ (wc - wb))
    new_center = position + aligned.apply(cap_com)
    linear = (vb + np.cross(wb, new_anchor - body_center) + axis * axial_speed
              + np.cross(angular, new_center - new_anchor))
    velocity = np.r_[linear, angular]
    if not np.isfinite(np.r_[corrected, velocity]).all():
        raise ValueError('Bottle guide pose and velocity must remain finite')
    return corrected, velocity


class GuideProjection:
    """Post-solver stabilization, called only while the neck guide is active."""

    def __init__(self, body, cap, cap_anchor, closed_offset, reference):
        self.body, self.cap = body, cap
        self.cap_anchor, self.closed_offset, self.reference = cap_anchor, closed_offset, reference
        self.body_com = np.asarray(body.get_coms()[0][0, 0], dtype=float)
        self.cap_com = np.asarray(cap.get_coms()[0][0, 0], dtype=float)

    def apply(self, unlocked):
        previous = read_object_pose(self.cap, self.cap.prim_paths[0])
        body = read_object_pose(self.body, self.body.prim_paths[0])
        corrected, velocity = project_guided_cap(
            body, previous, self.body.get_velocities()[0], self.cap.get_velocities()[0],
            self.body_com, self.cap_com, self.cap_anchor, self.closed_offset, self.reference, unlocked)
        self.cap.set_world_poses(corrected[None, :3], corrected[None, 3:])
        self.cap.set_velocities(velocity[None])
        before_anchor = previous[:3] + rotation(previous).apply(self.cap_anchor)
        after_anchor = corrected[:3] + rotation(corrected).apply(self.cap_anchor)
        return (float(np.linalg.norm(after_anchor - before_anchor)),
                float((rotation(previous).inv() * rotation(corrected)).magnitude()))


def collider_points(stage, paths, body_path):
    """Geometry expressed in a rigid body's local frame, including hidden meshes."""
    from pxr import Gf, Usd, UsdGeom
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body_path)).GetInverse()
    result = []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        else:
            extent = UsdGeom.Boundable(prim).ComputeExtent(Usd.TimeCode.Default())
            points = list(product(*zip(*extent)))
        transform = cache.GetLocalToWorldTransform(prim) * inverse
        result.extend(tuple(transform.Transform(Gf.Vec3d(*point))) for point in points)
    if not result:
        raise ValueError(f'Missing task collision geometry below {body_path}')
    return np.asarray(result, dtype=float)


def read_pressure(report, body, dt, cap_ids, press_ids):
    """Net axial hand load over the whole cap, including tangential friction.

    Both normal and friction-anchor impulses act on collider0. Sum signed
    vectors before clamping so upward loads cancel downward loads. Never
    carry a cached load across a gap or count bottle/environment reactions.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('Cap pressure timestep must be positive and finite')
    axis = rotation(body).apply([0., 0., 1.])
    samples, signs = [], []
    headers, contacts, friction = report
    for header in headers:
        collider0, collider1 = header.collider0, header.collider1
        if collider0 in cap_ids and collider1 in press_ids:
            sign = 1
        elif collider1 in cap_ids and collider0 in press_ids:
            sign = -1
        else:
            continue
        for data, offset, count in (
                (contacts, header.contact_data_offset, header.num_contact_data),
                (friction, header.friction_anchors_offset, header.num_friction_anchors_data)):
            if count < 0 or (count and (offset < 0 or offset + count > len(data))):
                raise ValueError('Cap pressure contact report contains invalid sample bounds')
            for sample in data[offset:offset + count]:
                value = sample.impulse
                # Native carb.Float3 sequence conversion is costly; its named
                # scalar accessors avoid NumPy probing the foreign iterator.
                samples.append((value.x, value.y, value.z))
                signs.append(sign)
    if not samples:
        return 0.
    # Validate and reduce once per step, rather than allocating/checking a
    # NumPy array for every individual contact and friction anchor.
    values = np.asarray(samples, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError('Cap pressure contacts must contain finite 3D impulses')
    impulse = np.einsum('i,ij->j', signs, values)
    return max(0., -float(impulse @ axis) / dt)


def read_cap_contacts(report, cap_ids, hand_ids, bottle_ids):
    """Classify loaded cap contacts; speculative proximity is not support/impact."""
    held = environment = False
    headers, contacts, _ = report
    for header in headers:
        if header.collider0 in cap_ids:
            other = header.collider1
        elif header.collider1 in cap_ids:
            other = header.collider0
        else:
            continue
        if other in cap_ids or other in bottle_ids:
            continue
        samples = contacts[header.contact_data_offset:header.contact_data_offset + header.num_contact_data]
        impulses = np.asarray([(c.impulse.x, c.impulse.y, c.impulse.z) for c in samples], dtype=float)
        if not np.isfinite(impulses).all():
            raise ValueError('Cap contacts must contain finite impulses')
        loaded = bool(len(impulses) and np.any(np.linalg.norm(impulses, axis=1) > 1e-8))
        if loaded:
            if other in hand_ids:
                held = True
            else:
                environment = True
    return held, environment


def measure_opening(body, cap, cap_anchor, closed_offset, skirt_points, rim_z):
    inverse = rotation(body).inv()
    # The source cap's rigid-body origin sits near the bottle bottom.
    # Measure its physical latch anchor, so tilting the cap in place cannot
    # masquerade as lifting that distant origin by two centimeters.
    cap_anchor = cap[:3] + rotation(cap).apply(cap_anchor)
    lift = inverse.apply(cap_anchor - body[:3])[2] - closed_offset[2]
    skirt_world = rotation(cap).apply(skirt_points) + cap[:3]
    clearance = inverse.apply(skirt_world - body[:3])[:, 2].min() - rim_z
    return float(lift), float(clearance)


def set_latch(stage, joint, guide, unlocked):
    from pxr import Usd
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        joint.GetJointEnabledAttr().Set(not unlocked)
        if not unlocked:
            guide.GetJointEnabledAttr().Set(True)


def release_guide(stage, guide):
    from pxr import Usd
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        guide.GetJointEnabledAttr().Set(False)
