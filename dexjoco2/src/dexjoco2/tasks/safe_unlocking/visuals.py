"""Unlock indicator and session-only performance visibility aids."""
import numpy as np


class SafeUnlockIndicator:
    """Drive the authored lens without changing asset files or lighting the room."""
    def __init__(self, stage, config):
        from pxr import Sdf, UsdShade
        self.stage = stage
        root = config.handle_path.rsplit('/', 1)[0]
        self.shader = UsdShade.Shader(stage.GetPrimAtPath(root+'/TaskLooks/UnlockIndicator/Shader'))
        if not self.shader:
            raise ValueError('Safe asset requires the unlock indicator material')
        self.layer = Sdf.Layer.CreateAnonymous('safe_unlock_indicator.usda')
        stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        self.enabled = None
        self.set_enabled(False)

    def set_enabled(self, enabled):
        from pxr import Gf, Usd
        enabled = bool(enabled)
        if enabled == self.enabled:
            return
        with Usd.EditContext(self.stage, self.layer):
            self.shader.GetInput('diffuseColor').Set(Gf.Vec3f(*((.015, .5, .035) if enabled else (.003, .025, .006))))
            self.shader.GetInput('emissiveColor').Set(Gf.Vec3f(*((.015, 2., .04) if enabled else (0., 0., 0.))))
        self.enabled = enabled

    def close(self):
        paths = self.stage.GetSessionLayer().subLayerPaths
        if self.layer.identifier in paths:
            paths.remove(self.layer.identifier)


class SafeCollectionVisibility:
    """Attach visible edge curves to moving bodies, without physics schemas.

    All opinions live in an owned session sublayer. Removing it restores the
    original material bindings/inputs exactly, including caller overrides.
    """
    def __init__(self, stage, config):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
        from scipy.spatial import ConvexHull

        self.stage = stage
        self.layer = Sdf.Layer.CreateAnonymous('safe_collection_visibility.usda')
        session = stage.GetSessionLayer()
        session.subLayerPaths.insert(0, self.layer.identifier)
        root = config.handle_path.rsplit('/', 1)[0]
        try:
            with Usd.EditContext(stage, self.layer):
                # These are display substitutes, not changes to asset materials.
                # Black stays dark so the embossed key glyphs retain contrast.
                for name, color, emission in (
                    ('Armor', (.12, .16, .20), (.012, .016, .020)),
                    ('Chrome', (.55, .60, .64), (.025, .028, .030)),
                    ('Black', (.018, .024, .030), (0., 0., 0.)),
                ):
                    shader = UsdShade.Shader(stage.GetPrimAtPath(root+'/TaskLooks/'+name+'/Shader'))
                    if not shader:
                        raise ValueError(f'Missing safe display material: {name}')
                    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
                    shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
                    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
                    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.65)
                    # An appearance can select a different surface shader. The
                    # aid owns this output only while its session layer is active.
                    material = UsdShade.Material(stage.GetPrimAtPath(root+'/TaskLooks/'+name))
                    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')

                material = UsdShade.Material.Define(stage, root+'/CollectionOutlineMaterial')
                shader = UsdShade.Shader.Define(stage, str(material.GetPath())+'/Surface')
                shader.CreateIdAttr('UsdPreviewSurface')
                shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.35, .60, .68))
                shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.035, .06, .068))
                shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
                shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.8)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')

                outlines = [(config.fixture_path+'/OuterArmor', .0012)]
                outlines += [(config.handle_path+'/'+name, .0008) for name in
                             ('Cap', 'Spoke_1', 'Spoke_2', 'Spoke_3', 'Tip_1', 'Tip_2', 'Tip_3')]
                outlines += [(path+'/Cap', .0007) for path in config.button_paths]
                for path, width in outlines:
                    # Build from the actual front face, in mesh-local coordinates.
                    # Child curves inherit all body/mesh motion and randomization.
                    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
                    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                    front_y = points[:, 1].min()
                    face = np.unique(points[np.isclose(points[:, 1], front_y, atol=1e-7, rtol=0)][:, [0, 2]], axis=0)
                    if len(face) < 3 or np.linalg.matrix_rank(face-face.mean(0)) < 2:
                        # Rounded spokes/tips have no planar front face. Use
                        # their projected silhouette as a flat visual guide.
                        face = np.unique(points[:, [0, 2]], axis=0)
                    perimeter = face[ConvexHull(face).vertices]
                    perimeter = np.r_[perimeter, perimeter[:1]]
                    line = np.column_stack((perimeter[:, 0], np.full(len(perimeter), front_y-.0003), perimeter[:, 1]))
                    curves = UsdGeom.BasisCurves.Define(stage, path+'/CollectionOutline')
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
