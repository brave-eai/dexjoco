"""Collection-only shutter outline, attached to the actual moving cap."""
import numpy as np

from .config import SHUTTER


class ShutterCollectionOutline:
    """Own a removable session sublayer; no asset, collision or tactile edits."""

    path = SHUTTER + '/Cap/CollectionOutline'

    def __init__(self, stage):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
        from scipy.spatial import ConvexHull

        cap = UsdGeom.Mesh.Get(stage, SHUTTER + '/Cap')
        if not cap:
            raise ValueError('Camera shutter cap mesh is missing')
        points = np.asarray(cap.GetPointsAttr().Get(), dtype=float)
        top_y = points[:, 1].max()
        face = np.unique(points[np.isclose(points[:, 1], top_y, atol=1e-7, rtol=0)][:, [0, 2]], axis=0)
        perimeter = face[ConvexHull(face).vertices]
        perimeter = np.r_[perimeter, perimeter[:1]]
        # Local +Y is the press surface normal. Lift the line slightly to avoid
        # coplanar flicker, keeping the cap surface itself visible.
        line = np.c_[perimeter[:, 0], np.full(len(perimeter), top_y + .00015), perimeter[:, 1]]
        width = .0008
        self.stage = stage
        self.layer = Sdf.Layer.CreateAnonymous('photograph_collection_outline.usda')
        stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        try:
            with Usd.EditContext(stage, self.layer):
                UsdGeom.Xform.Define(stage, self.path)
                material = UsdShade.Material.Define(stage, self.path + '/Material')
                shader = UsdShade.Shader.Define(stage, self.path + '/Material/Surface')
                shader.CreateIdAttr('UsdPreviewSurface')
                shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1., .35, .015))
                shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(2., .5, .01))
                shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.6)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
                curves = UsdGeom.BasisCurves.Define(stage, self.path + '/Rim')
                curves.CreateTypeAttr('linear')
                curves.CreateWrapAttr('nonperiodic')
                curves.CreateCurveVertexCountsAttr([len(line)])
                curves.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(line.astype(np.float32)))
                curves.CreateWidthsAttr([width])
                curves.SetWidthsInterpolation('constant')
                curves.CreateExtentAttr([Gf.Vec3f(*(line.min(0)-width/2)), Gf.Vec3f(*(line.max(0)+width/2))])
                UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(material)
        except BaseException:
            self.close()
            raise

    def close(self):
        paths = self.stage.GetSessionLayer().subLayerPaths
        if self.layer.identifier in paths:
            paths.remove(self.layer.identifier)
