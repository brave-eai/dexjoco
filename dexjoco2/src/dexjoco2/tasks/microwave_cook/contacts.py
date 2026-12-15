"""Native, loaded jaw/bun and receiving-plate contacts, also without TacMap."""
import math
import numpy as np


def _xyz(vector):
    # carb.Float3's Python sequence conversion is expensive. Read its scalar
    # fields directly; plain numeric triples are also used by offline fixtures.
    return (vector.x, vector.y, vector.z) if hasattr(vector, 'x') else vector


class FoodContacts:
    def __init__(self, bun_ids, jaw_ids, plate_ids, lost_event):
        self.bun_ids, self.jaw_ids, self.plate_ids = bun_ids, jaw_ids, plate_ids
        self.lost_event = lost_event
        if not bun_ids or not plate_ids or len(jaw_ids) != 2 or not all(jaw_ids):
            raise ValueError('Food transfer requires bun, two jaw and target plate colliders')
        self.clear()

    @classmethod
    def from_stage(cls, stage, config):
        from pxr import Usd, UsdPhysics, PhysicsSchemaTools
        from omni.physx.bindings._physx import ContactEventType

        def colliders(path):
            prim = stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError(f'Missing food contact structure: {path}')
            return {PhysicsSchemaTools.sdfPathToInt(p.GetPath()) for p in Usd.PrimRange(prim)
                    if p.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()}
        return cls(colliders(config.bun_path),
                   [colliders(config.tongs_path + '/' + arm + '/Collisions/Jaws')
                    for arm in ('LeftArm', 'RightArm')],
                   colliders(config.target_plate_path), ContactEventType.CONTACT_LOST)

    def clear(self):
        self.loads = {}

    def update(self, report, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Contact step duration must be positive and finite')
        # Bun and receiving plate have sleeping disabled. Only this step's
        # impulses may establish a grip/support; departed sub-shape contacts
        # must not accumulate stale loads while another pair is still active.
        self.loads.clear()
        headers, contacts, _ = report
        for h in headers:
            pair = (h.collider0, h.collider1)
            if pair[1] in self.bun_ids:
                pair = pair[::-1]
            if pair[0] not in self.bun_ids:
                continue
            group = next((i for i, ids in enumerate((*self.jaw_ids, self.plate_ids)) if pair[1] in ids), None)
            if group is None:
                continue
            if h.type == self.lost_event:
                self.loads.pop(pair, None)
                continue
            if h.num_contact_data < 0 or (h.num_contact_data and (
                    h.contact_data_offset < 0 or h.contact_data_offset + h.num_contact_data > len(contacts))):
                raise ValueError('Food contact report contains invalid sample bounds')
            if not h.num_contact_data:
                continue
            samples = contacts[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
            impulses = np.asarray([_xyz(c.impulse) for c in samples], dtype=float)
            if impulses.shape != (h.num_contact_data, 3) or not np.isfinite(impulses).all():
                raise ValueError('Food contact impulses must be finite 3D vectors')
            self.loads[pair] = (group, float(np.linalg.norm(impulses, axis=1).sum() / dt))
        forces = np.zeros(3)
        for group, force in self.loads.values():
            forces[group] += force
        return forces[:2], float(forces[2])


class DropContacts:
    """Fresh native loads for tong/floor contact and plate-only food landings."""

    def __init__(self, bun_ids, tongs_ids, plate_ids, floor_ids, lost_event):
        self.bun_ids, self.tongs_ids = set(bun_ids), set(tongs_ids)
        self.plate_ids, self.floor_ids = set(plate_ids), set(floor_ids)
        self._tracked_ids = self.bun_ids | self.tongs_ids
        self._bun_allowed_ids = self.plate_ids | self.tongs_ids | self.bun_ids
        self.lost_event = lost_event
        if not self.bun_ids or not self.tongs_ids or not self.plate_ids or not self.floor_ids:
            raise ValueError('Drop detection requires food, tong, plate and floor colliders')

    @classmethod
    def from_stage(cls, stage, config):
        from pxr import UsdPhysics, PhysicsSchemaTools
        from omni.physx.bindings._physx import ContactEventType
        bun, tongs, plates, floor = (set() for _ in range(4))
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            path = str(prim.GetPath())
            identifier = PhysicsSchemaTools.sdfPathToInt(prim.GetPath())
            if path.startswith(config.bun_path+'/'):
                bun.add(identifier)
            elif path.startswith(config.tongs_path+'/'):
                tongs.add(identifier)
            elif any(path.startswith(p+'/') for p in (config.plate_path, config.target_plate_path)):
                plates.add(identifier)
            elif path == config.floor_path or path.startswith(config.floor_path+'/'):
                floor.add(identifier)
        return cls(bun, tongs, plates, floor, ContactEventType.CONTACT_LOST)

    def update(self, report, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Drop contacts require a positive finite timestep')
        headers, contacts, _ = report
        bad_bun_force, plate_force, floor_force = 0., 0., 0.
        for header in headers:
            pair = (header.collider0, header.collider1)
            if header.type == self.lost_event or not header.num_contact_data:
                continue
            if pair[0] not in self._tracked_ids and pair[1] not in self._tracked_ids:
                continue
            start, count = header.contact_data_offset, header.num_contact_data
            if start < 0 or count < 0 or start+count > len(contacts):
                raise ValueError('Drop contact report contains invalid sample bounds')
            bun_other = (pair[1] if pair[0] in self.bun_ids else pair[0]) if (pair[0] in self.bun_ids or pair[1] in self.bun_ids) else None
            tool_other = (pair[1] if pair[0] in self.tongs_ids else pair[0]) if (pair[0] in self.tongs_ids or pair[1] in self.tongs_ids) else None
            bad_bun = bun_other is not None and bun_other not in self._bun_allowed_ids
            plate = bun_other in self.plate_ids
            floor = tool_other in self.floor_ids
            # These reports contain a few points per pair. Scalar accumulation
            # avoids allocating/reducing two tiny NumPy arrays for every pair.
            for contact in contacts[start:start+count]:
                ix, iy, iz = _xyz(contact.impulse)
                if not (math.isfinite(ix) and math.isfinite(iy) and math.isfinite(iz)):
                    raise ValueError('Drop contact impulses must be finite 3D vectors')
                if bad_bun or floor or plate:
                    force = math.hypot(ix, iy, iz) / dt
                    if bad_bun:
                        bad_bun_force += force
                    if floor:
                        floor_force += force
                    if plate:
                        plate_force += force
        return bad_bun_force, plate_force, floor_force
