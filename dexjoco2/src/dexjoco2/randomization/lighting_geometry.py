"""Conservative swept emitter checks against visible scene mesh surfaces."""
import numpy as np


def crosses_triangles(start, end, triangles):
    """Two-sided segment/triangle intersections, excluding the original endpoint."""
    direction = np.asarray(end) - start
    if np.linalg.norm(direction) < 1e-10 or not len(triangles):
        return False
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    h = np.cross(direction, e2)
    determinant = np.einsum('ij,ij->i', e1, h)
    valid = np.abs(determinant) > 1e-12
    inv = np.divide(1., determinant, out=np.zeros_like(determinant), where=valid)
    s = np.asarray(start) - a
    u = inv * np.einsum('ij,ij->i', s, h)
    q = np.cross(s, e1)
    v = inv * (q @ direction)
    t = inv * np.einsum('ij,ij->i', e2, q)
    return bool(np.any(valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
                       & (t > 1e-6) & (t <= 1 + 1e-8)))


def transform_probes(matrix, probes):
    return np.asarray(probes) @ matrix[:3, :3].T + matrix[:3, 3]


class SurfaceBarriers:
    """Index nearby visible environment meshes, including referenced/instanced geometry.

    A candidate cannot sweep its centre or emitter boundary probes through a
    surface. This keeps small moves in the original room/cabinet compartment.
    Fixture-local meshes are excluded: the source deliberately moves separately
    from its visible fixture. Transparent meshes are conservatively barriers too.
    This is a surface-crossing check, not a general room-volume reconstruction.
    """
    def __init__(self, stage):
        from pxr import Usd, UsdGeom
        self.stage = stage
        self.bounds = []
        self.triangles = {}
        self.transforms = UsdGeom.XformCache()
        bounds = UsdGeom.BBoxCache(0, ['default', 'render'], False, True)
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if not str(prim.GetPath()).startswith('/World/Environment/') or not prim.IsA(UsdGeom.Mesh):
                continue
            image = UsdGeom.Imageable(prim)
            if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() not in ('default', 'render'):
                continue
            box = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
            if not box.IsEmpty():
                self.bounds.append((prim, np.asarray(box.GetMin()), np.asarray(box.GetMax())))

    def nearby(self, points, margin, fixture=None):
        from pxr import UsdGeom
        low, high = points.min(0) - margin, points.max(0) + margin
        result = []
        for prim, minimum, maximum in self.bounds:
            path = str(prim.GetPath())
            if fixture and (path == fixture or path.startswith(fixture + '/')):
                continue
            if np.any(maximum < low) or np.any(minimum > high):
                continue
            if path not in self.triangles:
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
                if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                        or np.any(counts < 3) or counts.sum() != len(indices)
                        or np.any(indices < 0) or np.any(indices >= len(points))):
                    raise ValueError(f'Invalid light obstacle mesh: {path}')
                world = np.asarray(self.transforms.GetLocalToWorldTransform(prim)).T
                points = transform_probes(world, points)
                faces, offset = [], 0
                for count in counts:
                    face = indices[offset:offset + count]
                    faces.extend((face[0], face[i], face[i + 1]) for i in range(1, count - 1))
                    offset += count
                self.triangles[path] = points[np.asarray(faces, dtype=int)]
            result.append(self.triangles[path])
        return np.concatenate(result) if result else np.empty((0, 3, 3))


def clear_sweep(original, candidate, triangles):
    return not any(crosses_triangles(a, b, triangles) for a, b in zip(original, candidate))
