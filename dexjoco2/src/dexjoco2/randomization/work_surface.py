"""Continuous work-area height deformation, authored only in the USD session layer.

All coefficients are computed once from the loaded baseline. Reset never deforms
an already-deformed mesh. Horizontal slabs and hardware outside the reviewed
straight stretch bands translate rigidly; floors and feet remain in place.
"""
from dataclasses import asdict
import hashlib
import json
import math
import numpy as np

from .geometry import transform_points


class WorkSurfaceLayout:
    def __init__(self, stage, policy, *, enabled=False, seed=0):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        self.stage, self.policy = stage, policy
        self.configure(enabled, seed)
        cache = UsdGeom.XformCache()
        bounds = UsdGeom.BBoxCache(0, ['default', 'render', 'proxy'], False, True)
        self.base = {p: np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))).T.copy()
                     for p in policy.carried_roots}
        self.meshes, self.cubes, self.joints = [], [], []
        self.rigid_tops = []
        digest = hashlib.sha256(json.dumps(asdict(policy), sort_keys=True).encode())

        def hashed(value):
            digest.update(np.asarray(value, dtype='<f8').tobytes())

        for path, matrix in self.base.items():
            if not stage.GetPrimAtPath(path):
                raise ValueError(f'Missing carried root: {path}')
            hashed(matrix)
        for surface in policy.surfaces:
            prim = stage.GetPrimAtPath(surface.root)
            top = stage.GetPrimAtPath(surface.surface)
            if not prim or not top:
                raise ValueError(f'Missing work surface: {surface.root}')
            actual = bounds.ComputeWorldBound(top).ComputeAlignedRange().GetMax()[2]
            if not math.isclose(actual, surface.baseline_m, abs_tol=1e-6):
                raise ValueError(f'Work surface baseline differs: {surface.surface}: {actual}')
            low, high = surface.stretch_band
            for p in Usd.PrimRange(prim):
                if p.IsA(UsdPhysics.Joint):
                    for side in (0, 1):
                        attr = p.GetAttribute(f'physics:localPos{side}')
                        targets = p.GetRelationship(f'physics:body{side}').GetTargets()
                        frame = (cache.GetLocalToWorldTransform(stage.GetPrimAtPath(targets[0]))
                                 if targets else Gf.Matrix4d(1))
                        local = np.asarray(attr.Get() or Gf.Vec3f(0), dtype=float)
                        world = frame.Transform(Gf.Vec3d(*local))
                        weight = np.clip((world[2] - low) / (high - low), 0, 1)
                        motion = np.asarray(frame.GetInverse().TransformDir(Gf.Vec3d(0, 0, weight)))
                        self.joints.append((attr, local, motion))
                        digest.update(str(attr.GetPath()).encode())
                        hashed(local); hashed(motion)
                if not p.IsA(UsdGeom.Boundable):
                    continue
                matrix = np.asarray(cache.GetLocalToWorldTransform(p)).T.copy()
                digest.update(str(p.GetPath()).encode())
                hashed(matrix)
                if p.IsA(UsdGeom.Mesh):
                    mesh = UsdGeom.Mesh(p)
                    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float).copy()
                    hashed(points)
                    world = transform_points(matrix, points)
                    weights = np.clip((world[:, 2] - low) / (high - low), 0, 1)
                    direction = np.linalg.inv(matrix)[:3, :3] @ [0., 0., 1.]
                    motion = weights[:, None] * direction
                    if not np.any(weights):
                        continue
                    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                    hashed(counts); hashed(indices)
                    # Keep the collider's local vertices and pose identical to
                    # those used for contact cooking at collection time. A
                    # translated prim and translated vertices cook differently.
                    if (math.isclose(world[:, 2].max(), surface.baseline_m, rel_tol=0, abs_tol=1e-6)
                            and not p.HasAPI(UsdPhysics.CollisionAPI)
                            and np.all(weights == weights[0])
                            and all(child.IsA(UsdGeom.Subset) for child in p.GetChildren())):
                        # Point edits can make Hydra smooth the slab into its beveled sides.
                        local = np.asarray(mesh.GetLocalTransformation()).T.copy()
                        self.rigid_tops.append((mesh, local, local[:3, :3] @ motion[0]))
                        continue
                    uv = UsdGeom.PrimvarsAPI(p).GetPrimvar('st')
                    uv_base = uv_motion = None
                    if np.ptp(weights) > 1e-7:
                        # A reviewed band must not squash curved hardware or
                        # tilt bevels. Preserve the existing smoothed normals.
                        starts = np.r_[0, np.cumsum(counts)[:-1]]
                        triangles = indices[starts[:, None] + np.arange(3)]
                        a = points[triangles]
                        normals = np.cross(a[:, 1]-a[:, 0], a[:, 2]-a[:, 0])
                        for offset in (-policy.offset_m, policy.offset_m):
                            b = (points + offset * motion)[triangles]
                            nb = np.cross(b[:, 1]-b[:, 0], b[:, 2]-b[:, 0])
                            lengths = np.linalg.norm(normals, axis=1) * np.linalg.norm(nb, axis=1)
                            good = lengths > 1e-15
                            if np.any(np.sum(normals[good] * nb[good], axis=1) / lengths[good] < .99999):
                                raise ValueError(f'Height band distorts face normals: {p.GetPath()}')
                        if uv and uv.HasValue():
                            values = np.asarray(uv.ComputeFlattened(), dtype=float)
                            interpolation = uv.GetInterpolation()
                            if interpolation not in ('vertex', 'faceVarying'):
                                raise ValueError(f'Unsupported work surface UV layout: {p.GetPath()}')
                            uv_base = values[indices].copy() if interpolation == 'vertex' else values.copy()
                            uv_motion = np.zeros_like(uv_base)
                            hashed(uv_base)
                            for start, count in zip(starts, counts):
                                ids = indices[start:start+count]
                                a, d = points[ids], motion[ids]
                                if np.max(np.ptp(d, axis=0)) < 1e-7:
                                    continue
                                texture = uv_base[start:start+count]
                                linear = np.linalg.lstsq(a-a[0], texture-texture[0], rcond=None)[0]
                                uv_motion[start:start+count] = (d-d[0]) @ linear
                    self.meshes.append((mesh, points, motion, uv, uv_base, uv_motion))
                elif p.IsA(UsdGeom.Cube):
                    b = bounds.ComputeWorldBound(p).ComputeAlignedRange()
                    z = np.array([b.GetMin()[2], b.GetMax()[2]])
                    weights = np.clip((z-low)/(high-low), 0, 1)
                    hashed(z); hashed(UsdGeom.Cube(p).GetSizeAttr().Get())
                    if np.any(weights):
                        parent = np.asarray(cache.GetLocalToWorldTransform(p.GetParent())).T.copy()
                        self.cubes.append((p, matrix, np.linalg.inv(parent), z, weights))
                else:
                    raise ValueError(f'Unsupported work surface geometry: {p.GetPath()}')
        self.baseline_sha256 = digest.hexdigest()

    def configure(self, enabled, seed=0):
        if type(enabled) is not bool or type(seed) is not int or seed < 0:
            raise ValueError('Height randomization requires a boolean and nonnegative integer seed')
        self.enabled, self.seed = enabled, seed
        # Keep the existing placement RNG untouched when height is toggled.
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0x48454947]))

    def recipe(self, offset=0., *, enabled=None):
        return dict(enabled=self.enabled if enabled is None else enabled,
                    seed=self.seed, offset_m=float(offset), range_m=self.policy.offset_m,
                    baseline_sha256=self.baseline_sha256,
                    surface_heights_m={s.surface: s.baseline_m + offset for s in self.policy.surfaces})

    def sample(self):
        offset = float(self.rng.uniform(-self.policy.offset_m, self.policy.offset_m)) if self.enabled else 0.
        return self.recipe(offset)

    def validate(self, recipe):
        expected = self.recipe()
        if not isinstance(recipe, dict) or set(recipe) != set(expected):
            raise ValueError('Unsupported work surface height recipe')
        baseline = recipe['baseline_sha256']
        if (not isinstance(baseline, str) or len(baseline) != 64
                or any(c not in '0123456789abcdef' for c in baseline)):
            raise ValueError('Invalid work surface baseline hash')
        limit = recipe['range_m']
        if type(limit) not in (float, int) or not math.isfinite(limit) or limit <= 0:
            raise ValueError('Invalid recorded work surface range')
        offset = recipe['offset_m']
        if (type(recipe['enabled']) is not bool or type(recipe['seed']) is not int or recipe['seed'] < 0
                or type(offset) not in (float, int) or not math.isfinite(offset)
                or abs(offset) > limit or (not recipe['enabled'] and offset != 0)):
            raise ValueError('Invalid work surface height offset/metadata')
        heights = recipe['surface_heights_m']
        if (not isinstance(heights, dict) or set(heights) != set(expected['surface_heights_m'])
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in heights.values())):
            raise ValueError('Invalid recorded work surface heights')
        from dexjoco2.data.differences import report_replay_fields
        report_replay_fields(recipe, self.recipe(offset),
                             ('range_m', 'baseline_sha256', 'surface_heights_m'), prefix='work_surface.')
        return recipe

    def root_transforms(self, offset):
        result = {p: m.copy() for p, m in self.base.items()}
        for matrix in result.values():
            matrix[2, 3] += offset
        return result

    def apply_geometry(self, offset):
        """Called after PhysX release, before collision cooking and warm-up."""
        from pxr import Gf, UsdGeom, Vt
        if self.stage.GetEditTarget().GetLayer() != self.stage.GetSessionLayer():
            raise RuntimeError('Height deformation must use the session layer')
        for attr, local, motion in self.joints:
            attr.Set(Gf.Vec3f(*(local + offset * motion)))
        for mesh, baseline, direction in self.rigid_tops:
            local = baseline.copy()
            local[:3, 3] += offset * direction
            mesh.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
        for mesh, points, motion, uv, uv_base, uv_motion in self.meshes:
            revised = (points + offset * motion).astype(np.float32)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(revised))
            mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([revised.min(0), revised.max(0)])))
            if uv_base is not None:
                uv.Set(Vt.Vec2fArray.FromNumpy((uv_base + offset * uv_motion).astype(np.float32)))
                uv.SetInterpolation('faceVarying')
                uv.BlockIndices()
        for prim, matrix, inverse_parent, z, weights in self.cubes:
            new = z + offset * weights
            scale = (new[1]-new[0])/(z[1]-z[0])
            warp = np.eye(4)
            warp[2, 2] = scale
            warp[2, 3] = new[0] - scale*z[0]
            local = inverse_parent @ warp @ matrix
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
