"""Handle-only, loaded multi-finger contact tracking (independent of tactile)."""
import numpy as np


class HandleGrasp:
    def __init__(self, stage, robots, handle_path):
        from pxr import Usd, UsdPhysics, PhysicsSchemaTools
        from omni.physx.bindings._physx import ContactEventType
        self.lost = ContactEventType.CONTACT_LOST
        self.hand_colliders = {}
        for robot in robots:
            for path in robot._articulation_view._physics_view.link_paths[0]:
                name = path.rsplit('/', 1)[-1].lower()
                for side in ('left', 'right'):
                    for finger in ('thumb', 'index', 'middle', 'ring', 'pinky'):
                        if name.startswith(side + '_') and finger in name:
                            for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                                if prim.HasAPI(UsdPhysics.CollisionAPI):
                                    self.hand_colliders[PhysicsSchemaTools.sdfPathToInt(prim.GetPath())] = (side, finger)
        self.handle_ids = {PhysicsSchemaTools.sdfPathToInt(p.GetPath())
                           for p in Usd.PrimRange(stage.GetPrimAtPath(handle_path))
                           if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()}
        if not self.handle_ids or not self.hand_colliders:
            raise ValueError('Handle grasp requires handle and finger colliders')
        self.clear()

    def clear(self):
        self.pairs = {}

    def update(self, report):
        headers, contacts, _ = report
        for h in headers:
            pair = (h.collider0, h.collider1)
            if pair[1] in self.handle_ids:
                pair = pair[::-1]
            if pair[0] not in self.handle_ids or pair[1] not in self.hand_colliders:
                continue
            if h.type == self.lost:
                self.pairs.pop(pair, None)
                continue
            if not h.num_contact_data:
                continue  # Sleeping pairs retain load until CONTACT_LOST.
            samples = contacts[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
            impulses = np.asarray([c.impulse for c in samples], dtype=float)
            if impulses.shape != (h.num_contact_data, 3) or not np.isfinite(impulses).all():
                raise ValueError('Handle contact impulses must be finite 3D vectors')
            self.pairs[pair] = bool(np.any(np.linalg.norm(impulses, axis=1) > 1e-8))
        fingers = {self.hand_colliders[other] for (_, other), loaded in self.pairs.items() if loaded}
        return any(sum(s == side for s, _ in fingers) >= 2 for side in ('left', 'right'))
