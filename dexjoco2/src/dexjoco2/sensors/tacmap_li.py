"""Local-Interval TacMap (TacMap-LI) depth queries from the fingertip surface.

Queries authored parts independently when closed; no Boolean union or force gate.
Only the raw float32 millimetre depths are returned, before TacMap quantization.
"""
import numpy as np
import torch
import warp as wp

MAX_DISTANCE_M = wp.constant(.015)
RAY_ADVANCE_M = wp.constant(1.e-7)
NORMAL_EPSILON = wp.constant(1.e-6)
MAX_HITS = wp.constant(32)


def depth_parameters():
    return dict(ray_origin='tactile surface', direction='inward normal',
                max_distance_mm=MAX_DISTANCE_M * 1000.,
                selection='nearest exit whose entry is before the local bound',
                geometry_parts='authored closed parts; group otherwise; no Boolean union',
                ray_advance_mm=RAY_ADVANCE_M * 1000., normal_epsilon=NORMAL_EPSILON,
                max_hits_per_part=MAX_HITS, exhausted='partial result with warning')


@wp.kernel
def _query(starts: wp.array2d(dtype=wp.vec3), directions: wp.array2d(dtype=wp.vec3),
           limits: wp.array2d(dtype=float), ids: wp.array(dtype=wp.uint64),
           groups: wp.array(dtype=int), positions: wp.array(dtype=wp.vec3),
           quats: wp.array(dtype=wp.quat), lower: wp.array(dtype=wp.vec3),
           upper: wp.array(dtype=wp.vec3), depth: wp.array2d(dtype=float),
           exhausted: wp.array2d(dtype=int)):
    i, k = wp.tid()
    length = limits[i, k]
    if length > 0.:
        nearest = float(MAX_DISTANCE_M)
        found = int(0)
        overflow = int(0)
        for j in range(ids.shape[0]):
            group = groups[j]
            rotation = wp.quat_inverse(quats[group])
            p = wp.quat_rotate(rotation, starts[i, k] - positions[group])
            d = wp.quat_rotate(rotation, directions[i, k])
            # Conservative segment/AABB rejection before any mesh traversal.
            tmin = float(0.)
            tmax = nearest
            valid = int(1)
            for axis in range(3):
                if wp.abs(d[axis]) < 1.e-12:
                    if p[axis] < lower[j][axis] or p[axis] > upper[j][axis]:
                        valid = 0
                else:
                    a = (lower[j][axis] - p[axis]) / d[axis]
                    b = (upper[j][axis] - p[axis]) / d[axis]
                    tmin = wp.max(tmin, wp.min(a, b))
                    tmax = wp.min(tmax, wp.max(a, b))
            if valid == 1 and tmax >= tmin:
                offset = float(0.)
                # A first exit means the surface sample starts inside this part.
                entry = float(0.)
                for step in range(MAX_HITS):
                    if offset >= nearest:
                        break
                    hit = wp.mesh_query_ray(ids[j], p + d * offset, d, nearest - offset)
                    if not hit.result:
                        break
                    distance = offset + hit.t
                    facing = wp.dot(hit.normal, d)
                    if facing < -NORMAL_EPSILON:
                        entry = distance
                    elif facing > NORMAL_EPSILON:
                        if entry < length:
                            nearest = distance
                            found = 1
                            break
                        entry = 1.e6
                    offset = distance + RAY_ADVANCE_M
                    if step == MAX_HITS - 1 and offset < nearest:
                        overflow += 1
        if found == 1:
            depth[i, k] = nearest * 1000.
        exhausted[i, k] = overflow


class IntervalQuery:
    """Cache static target arrays once per scene reset; query current rigid poses."""

    def __init__(self, entries, device):
        self.device = device
        # Retain the owning meshes for the lifetime of the device IDs.
        self.entries = tuple(entries)
        self.parts = []
        groups = []
        for group, entry in enumerate(self.entries):
            self.parts.extend(entry['interval_parts'])
            groups.extend([group] * len(entry['interval_parts']))
        if not self.parts:
            return
        self.ids = wp.array([p['mesh'].id for p in self.parts], dtype=wp.uint64, device=device)
        self.groups = wp.array(groups, dtype=int, device=device)
        self.lower = wp.array(np.asarray([p['lower'] for p in self.parts]).reshape(-1, 3), dtype=wp.vec3, device=device)
        self.upper = wp.array(np.asarray([p['upper'] for p in self.parts]).reshape(-1, 3), dtype=wp.vec3, device=device)

    def query(self, starts, directions, limits, positions, orientations):
        """Return depths and a mask of pixels that exhausted a part's hit budget.

        The local bound restricts interval entry, not returned depth. An exit may
        lie past that bound, up to 15 mm. Geometry outside this search range is
        not measured. Budget exhaustion preserves the partial query result and
        must be reported by the caller, rather than silently treated as valid.
        """
        shape = tuple(starts.shape[:-1])
        depth = torch.zeros(shape, dtype=torch.float32, device=starts.device)
        exhausted = torch.zeros(shape, dtype=torch.int32, device=starts.device)
        if self.parts:
            p = torch.as_tensor(positions, dtype=torch.float32, device=starts.device).contiguous()
            q = torch.as_tensor(orientations, dtype=torch.float32, device=starts.device)[:, [1, 2, 3, 0]].contiguous()
            wp.launch(_query, dim=shape, inputs=[
                wp.from_torch(starts.contiguous(), dtype=wp.vec3),
                wp.from_torch(directions.contiguous(), dtype=wp.vec3), wp.from_torch(limits.contiguous()),
                self.ids, self.groups, wp.from_torch(p, dtype=wp.vec3), wp.from_torch(q, dtype=wp.quat),
                self.lower, self.upper, wp.from_torch(depth), wp.from_torch(exhausted)], device=self.device)
        return depth, exhausted.bool()


def query_tacmap_li_depth_mm(starts, directions, limits, entries, positions, orientations):
    """One-shot interval query; live sensors cache IntervalQuery across reads.

    Returns raw millimetres and the surface-hit-budget exhaustion mask.
    """
    return IntervalQuery(entries, str(starts.device)).query(starts, directions, limits, positions, orientations)
