"""Sample scene layouts before PhysX creation; restore the actual sampled matrices.

Only session-layer geometry and placements change. The sampler never uses the last simulated
pose as its reference, and replay never consumes the sampler's RNG.
"""
from copy import deepcopy
from itertools import product
import numpy as np

from .geometry import around_pivot, inside_polygon, overlap, rigid_matrix, transform_points


def _under(path, root):
    return path == root or path.startswith(root + '/')


class SceneLayout:
    def __init__(self, stage, task, *, policy, work_surface, enabled=False, seed=0,
                 workspace_height=False, relative_layout=False, physics_policy=None):
        from pxr import UsdGeom, UsdPhysics
        from .work_surface import WorkSurfaceLayout
        self.stage, self.task = stage, task
        self.policy = policy
        from .physics import PhysicsRandomization
        self.physics = PhysicsRandomization(stage, task, physics_policy) if physics_policy is not None else None
        self.work_surface = WorkSurfaceLayout(stage, work_surface,
                                              enabled=workspace_height, seed=seed)
        self.configure(enabled, seed)
        self.configure_relative_layout(relative_layout, seed)
        self.current = None
        self.pending = None
        self.roots = tuple(dict.fromkeys(p for g in self.policy.groups for p in g.roots))
        cache = UsdGeom.XformCache()
        self.base = {p: np.asarray(cache.GetLocalToWorldTransform(self._prim(p))).T.copy() for p in self.roots}
        if not set(self.roots) <= set(self.work_surface.base):
            raise ValueError('All placement roots must follow the work surface height')
        self.moved_base = {**self.work_surface.base, **self.base}
        bounds = UsdGeom.BBoxCache(0, ['default', 'render', 'proxy'], False, True)

        def corners(path):
            box = bounds.ComputeWorldBound(self._prim(path)).ComputeAlignedRange()
            if box.IsEmpty():
                raise ValueError(f'Placement geometry is empty: {path}')
            return np.array(list(product(*zip(box.GetMin(), box.GetMax()))))

        self.points = {p: corners(p) for p in self.roots}
        self.supports, self.frames, self.footprints = {}, {}, {}
        for group in self.policy.groups:
            support = corners(group.support)
            frame = np.asarray(cache.GetLocalToWorldTransform(self._prim(group.support)))[:3, :3].T.copy()
            frame /= np.linalg.norm(frame, axis=0)
            if group.surface_aligned:
                support, frame = self._top_surface(group.support, cache)
            elif not np.allclose(frame[:, 2], [0, 0, 1], atol=1e-6):
                # Some imported supports use rotated mesh axes. Horizontal
                # surfaces still sample in world XY, never a vertical plane.
                frame = np.eye(3)
            self.supports[group.name], self.frames[group.name] = support, frame
            if group.footprint:
                self.footprints[group.name] = np.concatenate([corners(p) for p in group.footprint])
        self.obstacles = [corners(p) for p in self.policy.obstacles]
        self.anchors = []
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            for side in (0, 1):
                if getattr(joint, f'GetBody{side}Rel')().GetTargets():
                    continue
                targets = getattr(joint, f'GetBody{1-side}Rel')().GetTargets()
                if not targets:
                    continue
                owner = next((p for p in self.moved_base if _under(str(targets[0]), p)), None)
                if owner:
                    pos = getattr(joint, f'GetLocalPos{side}Attr')()
                    rot = getattr(joint, f'GetLocalRot{side}Attr')()
                    self.anchors.append((owner, pos, pos.Get(), rot, rot.Get()))

    def _prim(self, path):
        prim = self.stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f'Missing placement prim: {path}')
        return prim

    def _top_surface(self, path, cache):
        """Use the largest upward mesh face as the card's support plane."""
        from pxr import UsdGeom
        mesh = UsdGeom.Mesh(self._prim(path))
        if not mesh:
            raise ValueError('Surface-aligned placement requires a mesh support')
        matrix = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim())).T
        points = transform_points(matrix, np.asarray(mesh.GetPointsAttr().Get()))
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        candidates, offset = [], 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = points[indices[offset:offset+count]]
            offset += count
            normal = np.cross(face[1]-face[0], face[2]-face[0])
            area = np.linalg.norm(normal)
            if area > 1e-12 and normal[2] / area > .8:
                candidates.append((area, face[0], normal / area))
        if not candidates:
            raise ValueError('Support has no upward face')
        _, origin, normal = max(candidates, key=lambda v: v[0])
        surface = points[np.abs((points-origin) @ normal) < 1e-5]
        x = matrix[:3, 0] - np.dot(matrix[:3, 0], normal) * normal
        x /= np.linalg.norm(x)
        return surface, np.column_stack((x, np.cross(normal, x), normal))

    def configure(self, enabled, seed=0):
        if type(enabled) is not bool or type(seed) is not int or seed < 0:
            raise ValueError('Randomization requires a boolean and a nonnegative integer seed')
        self.enabled, self.seed = enabled, seed
        self.rng = np.random.default_rng(seed)
        self.reset_index = -1

    def configure_relative_layout(self, enabled, seed=0, *, layout_id=None):
        if type(enabled) is not bool or type(seed) is not int or seed < 0:
            raise ValueError('Relative layout randomization requires a boolean and nonnegative integer seed')
        if layout_id is not None:
            if type(layout_id) is not int or layout_id not in range(self.layout_count):
                raise ValueError(f'{self.task}: --layout-id must be in [0, {self.layout_count - 1}]')
            if not enabled and layout_id != 0:
                raise ValueError('A nonzero --layout-id requires relative layout to be enabled')
        self.fixed_layout_id = layout_id
        self.relative_enabled, self.relative_seed = enabled, seed
        self.relative_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4C41594F]))

    @property
    def layout_count(self):
        relative = self.policy.relative_layout
        return len(relative.permutations) if relative else 1

    def _candidate(self, layout_id=0):
        transforms = {p: np.eye(4) for p in self.roots}
        if layout_id:
            relative = self.policy.relative_layout
            groups = {g.name: g for g in self.policy.groups}
            for source, destination in zip(relative.groups, relative.permutations[layout_id]):
                group, slot = groups[source], groups[destination]
                delta = self.base[slot.roots[0]][:3, 3] - self.base[group.roots[0]][:3, 3]
                for root in group.roots:
                    transforms[root][list(relative.axes), 3] = delta[list(relative.axes)]
        samples, group_transforms = {}, {}
        for group in self.policy.groups:
            xy = self.rng.uniform(-np.array(group.xy), group.xy) if self.enabled else np.zeros(2)
            yaw = float(self.rng.uniform(*group.yaw_range)) if self.enabled else 0.
            # For dependent groups, perturb in the original support frame,
            # then transport the complete placement with its parent group.
            pivot = transform_points(transforms[group.roots[0]], self.base[group.roots[0]][None, :3, 3])[0]
            if group.parent:
                pivot = self.base[group.roots[0]][:3, 3]
            local = around_pivot(pivot, xy, yaw, self.frames[group.name]) if self.enabled else np.eye(4)
            parent = group_transforms[group.parent] if group.parent else np.eye(4)
            for path in group.roots:
                transforms[path] = parent @ local if group.parent else local @ transforms[path]
            group_transforms[group.name] = transforms[group.roots[0]]
            samples[group.name] = [float(xy[0]), float(xy[1]), yaw]
        return transforms, samples, layout_id

    def _valid(self, transforms):
        moved = {p: transform_points(transforms[p], self.points[p]) for p in self.roots}
        for group in self.policy.groups:
            # Check in the support's baseline frame; this also handles the
            # tilted POS printer surface after the POS has rotated.
            if group.footprint:
                points = transform_points(transforms[group.roots[0]], self.footprints[group.name])
            else:
                points = np.concatenate([moved[p] for p in group.roots])
            if group.parent:
                parent_group = next(g for g in self.policy.groups if g.name == group.parent)
                points = transform_points(np.linalg.inv(transforms[parent_group.roots[0]]), points)
            support = self.supports[group.name]
            frame = self.frames[group.name]
            if group.surface_aligned:
                # The authored card deliberately overhangs the printer. Its
                # centre of mass must stay inside the support with a margin.
                points = points.mean(0, keepdims=True)
            if not inside_polygon(points @ frame, support @ frame, group.support_margin):
                return False, group.name + ':support'
        for i, a in enumerate(self.policy.groups):
            if a.parent:
                continue
            pa = np.concatenate([moved[p] for p in a.roots])
            for b in self.policy.groups[i+1:]:
                if b.parent:
                    continue
                pb = np.concatenate([moved[p] for p in b.roots])
                if overlap(pa, pb):
                    return False, a.name + ':' + b.name + ':overlap'
            if any(overlap(pa, obstacle) for obstacle in self.obstacles):
                return False, a.name + ':obstacle'
        return True, ''

    def sample(self):
        reasons = {}
        # Select once per reset. Rejection sampling must neither bias slot
        # probabilities nor consume another sampler's random stream.
        layout_id = self.fixed_layout_id
        if layout_id is None:
            layout_id = int(self.relative_rng.integers(self.layout_count)) if self.relative_enabled else 0
        for attempt in range(self.policy.max_attempts):
            transforms, samples, layout_id = self._candidate(layout_id)
            valid, reason = self._valid(transforms) if self.enabled or self.relative_enabled else (True, '')
            if valid:
                self.reset_index += 1
                height = self.work_surface.sample()
                elevation = np.eye(4)
                elevation[2, 3] = height['offset_m']
                return dict(task=self.task,
                            enabled=self.enabled, seed=self.seed, reset_index=self.reset_index,
                            relative_layout=dict(enabled=self.relative_enabled, seed=self.relative_seed),
                            layout_id=layout_id, samples=samples, rejected=reasons,
                            work_surface=height,
                            root_transforms={p: (elevation @ transforms[p] @ self.base[p]).tolist() for p in self.roots},
                            **({'physics': self.physics.sample(self.reset_index)} if self.physics is not None else {}))
            reasons[reason] = reasons.get(reason, 0) + 1
        raise RuntimeError(f'{self.task}: no valid placement after {self.policy.max_attempts} attempts: {reasons}')

    def nominal_recipe(self):
        """Return the authored layout without consuming any random stream."""
        return dict(task=self.task,
                    enabled=False, seed=self.seed, reset_index=0, layout_id=0,
                    relative_layout=dict(enabled=False, seed=self.relative_seed),
                    samples={g.name: [0., 0., 0.] for g in self.policy.groups}, rejected={},
                    work_surface=self.work_surface.recipe(0., enabled=False),
                    root_transforms={p: m.tolist() for p, m in self.base.items()},
                    **({'physics': self.physics.sample(0, nominal=True)} if self.physics is not None else {}))

    def validate(self, recipe):
        keys = {'task', 'enabled', 'seed', 'reset_index', 'layout_id', 'samples',
                'rejected', 'root_transforms', 'work_surface', 'relative_layout'}
        if self.physics is not None:
            keys.add('physics')
        if not isinstance(recipe, dict) or set(recipe) != keys:
            raise ValueError('Expected the current scene layout recipe')
        if self.physics is not None:
            self.physics.validate(recipe['physics'])
        if recipe['task'] != self.task:
            raise ValueError('Scene layout task differs')
        self.work_surface.validate(recipe['work_surface'])
        relative = recipe['relative_layout']
        if (not isinstance(relative, dict) or set(relative) != {'enabled', 'seed'}
                or type(relative['enabled']) is not bool
                or type(relative['seed']) is not int or relative['seed'] < 0
                or (not relative['enabled'] and recipe['layout_id'] != 0)):
            raise ValueError('Invalid relative layout sampling metadata')
        if (type(recipe['enabled']) is not bool
                or any(type(recipe[k]) is not int or recipe[k] < 0 for k in ('seed', 'reset_index', 'layout_id'))):
            raise ValueError('Invalid scene layout sampling metadata')
        if not isinstance(recipe['samples'], dict) or set(recipe['samples']) != {g.name for g in self.policy.groups}:
            raise ValueError('Scene layout recipe must describe every placement group')
        for value in recipe['samples'].values():
            values = np.asarray(value, dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError('Invalid scene layout sample')
        if (not isinstance(recipe['rejected'], dict)
                or any(not isinstance(k, str) or type(v) is not int or v < 1 for k, v in recipe['rejected'].items())):
            raise ValueError('Invalid scene layout rejection counts')
        if not isinstance(recipe['root_transforms'], dict) or set(recipe['root_transforms']) != set(self.roots):
            raise ValueError('Scene layout recipe must contain every configured root')
        for matrix in recipe['root_transforms'].values():
            rigid_matrix(matrix)
        from dexjoco2.data.differences import report_difference
        # Replay restores the recorded matrices independently of the current sampler.
        if recipe['layout_id'] >= self.layout_count:
            report_difference('layout.layout_id', recipe['layout_id'], None, replay_present=False)
        for path, matrix in recipe['root_transforms'].items():
            if any(g.surface_aligned and path in g.roots for g in self.policy.groups):
                continue
            source_height = matrix[2][3]
            current_height = float(self.base[path][2, 3] + recipe['work_surface']['offset_m'])
            if not np.isclose(source_height, current_height, atol=1e-7, rtol=0):
                report_difference('layout.root_height.' + path, source_height, current_height)
        return deepcopy(recipe)

    def capture(self):
        if self.current is None:
            raise RuntimeError('Scene layout has not been initialized')
        recipe = deepcopy(self.current)
        if self.physics is not None:
            recipe["physics"] = deepcopy(self.physics.current)
        return recipe

    def apply(self, runtime):
        """Called only after Stop/release and motion restoration, before World.reset."""
        from pxr import Gf, UsdGeom
        from scipy.spatial.transform import Rotation
        recipe = self.validate(self.pending) if self.pending is not None else self.sample()
        if self.physics is not None:
            self.physics.apply(recipe['physics'], restoring=self.pending is not None)
        offset = recipe['work_surface']['offset_m']
        self.work_surface.apply_geometry(offset)
        root_transforms = self.work_surface.root_transforms(offset)
        root_transforms.update(recipe['root_transforms'])
        cache = UsdGeom.XformCache()
        for path, value in root_transforms.items():
            prim = self._prim(path)
            parent = np.asarray(cache.GetLocalToWorldTransform(prim.GetParent())).T
            local = np.linalg.inv(parent) @ np.asarray(value)
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
            cache.Clear()
        for owner, pos_attr, pos, rot_attr, rot in self.anchors:
            delta = np.asarray(root_transforms[owner]) @ np.linalg.inv(self.moved_base[owner])
            pos_attr.Set(Gf.Vec3f(*transform_points(delta, np.array([pos]))[0]))
            q = (Rotation.from_matrix(delta[:3, :3]) * Rotation.from_quat([*rot.GetImaginary(), rot.GetReal()])).as_quat()
            rot_attr.Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
        # Core API post_reset restores cached defaults. Update those defaults
        # too, so it cannot put moved bodies back at the previous episode pose.
        def pose(path):
            matrix = cache.GetLocalToWorldTransform(self._prim(path))
            q = matrix.ExtractRotationQuat()
            return np.asarray(matrix.ExtractTranslation()), np.r_[q.GetReal(), q.GetImaginary()]
        for path, robot in runtime.robots.items():
            if any(_under(path, p) for p in self.moved_base):
                position, orientation = pose(path)
                robot.set_default_state(position=position, orientation=orientation)
        for obj in runtime.objects:
            if any(_under(path, root) for path in obj.prim_paths for root in self.moved_base):
                values = [pose(path) for path in obj.prim_paths]
                obj.set_default_state(positions=np.array([v[0] for v in values]),
                                      orientations=np.array([v[1] for v in values]),
                                      linear_velocities=np.zeros((len(values), 3)),
                                      angular_velocities=np.zeros((len(values), 3)))
        self.current = recipe
