"""Cheap near-table lens shading, shared by live screens and task evaluation."""
import numpy as np


def table_lens_gain(center, forward, radius, bounds, black_gap=.002, clear_gap=.015):
    """Approximate the mean rim gap above a horizontal rectangular tabletop.

    For a planar circular rim the mean height is its center height, independent
    of tilt/azimuth. This is an opening proxy, not a light transport model.
    Require the whole projected rim to be on the table; an exposed edge admits
    light. No ray casts, depth image, or additional render is needed.
    """
    center, forward, bounds = map(np.asarray, (center, forward, bounds))
    if forward[2] >= 0:
        return 1.
    reach = radius * np.sqrt(np.maximum(0., 1. - forward[:2] ** 2))
    if np.any(center[:2] - reach < bounds[0, :2]) or np.any(center[:2] + reach > bounds[1, :2]):
        return 1.
    gap = max(0., float(center[2] - bounds[1, 2]))
    t = float(np.clip((gap - black_gap) / (clear_gap - black_gap), 0., 1.))
    return t * t * (3. - 2. * t)


class LensTableOcclusion:
    """Measure the rim once and the tabletop once per scene reset."""

    black_gap = .002
    clear_gap = .015

    def __init__(self, runtime, camera):
        from pxr import UsdGeom

        self.runtime = runtime
        self.camera = UsdGeom.Xformable(camera)
        stage = runtime.stage
        targets = camera.GetRelationship('dexjoco2:occlusionSurface').GetTargets()
        rims = camera.GetRelationship('dexjoco2:lensRim').GetTargets()
        if len(targets) != 1 or len(rims) != 1:
            raise ValueError('Lens shading requires one tabletop and one rim mesh')
        self.surface = stage.GetPrimAtPath(targets[0])
        mesh = UsdGeom.Mesh.Get(stage, rims[0])
        if not self.surface or not mesh:
            raise ValueError('Missing lens rim or tabletop for lens shading')
        transform = mesh.ComputeLocalToWorldTransform(0) * self.camera.ComputeLocalToWorldTransform(0).GetInverse()
        points = np.array([transform.Transform(tuple(map(float, p))) for p in mesh.GetPointsAttr().Get()])
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Invalid lens rim vertices')
        # USD cameras look down local -Z. The actual mesh front is behind the
        # virtual eye, so the eye's height must not be used as the rim gap.
        front = points[np.isclose(points[:, 2], points[:, 2].min(), atol=1e-6, rtol=0)]
        self.center = (front.min(0) + front.max(0)) / 2
        self.radius = float(np.linalg.norm(front[:, :2] - self.center[:2], axis=1).max())
        if self.radius <= 0:
            raise ValueError('Lens rim must have a positive radius')
        self._generation = None
        self._bounds = None

    def gain(self, center=None, forward=None):
        from pxr import Gf, UsdGeom

        if self._generation != self.runtime.reset_generation:
            bounds = UsdGeom.BBoxCache(0, ['default', 'render', 'proxy']).ComputeWorldBound(self.surface).ComputeAlignedRange()
            self._bounds = np.array([bounds.GetMin(), bounds.GetMax()])
            if not np.isfinite(self._bounds).all() or np.any(self._bounds[1] <= self._bounds[0]):
                raise ValueError('Invalid tabletop bounds for lens shading')
            self._generation = self.runtime.reset_generation
        if center is None:
            matrix = self.camera.ComputeLocalToWorldTransform(0)
            center = np.array(matrix.Transform(Gf.Vec3d(*self.center)))
            forward = np.array(matrix.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized())
        return table_lens_gain(center, forward, self.radius, self._bounds, self.black_gap, self.clear_gap)

    def metadata(self):
        return dict(surface_path=str(self.surface.GetPath()), rim_center_camera=self.center.tolist(),
                    rim_radius_m=self.radius, black_gap_m=self.black_gap, clear_gap_m=self.clear_gap,
                    gap_measure='mean_rim_height_above_horizontal_table', transition='smoothstep',
                    edge_rule='whole_projected_rim_inside_table')
