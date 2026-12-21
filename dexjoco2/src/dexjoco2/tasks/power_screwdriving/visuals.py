"""Session-only screw visuals following PhysX without writing to its actors."""
from dexjoco2.simulation.poses import read_object_pose
from .config import BOARD

VISUAL_ROOT = '/World/PowerScrewdrivingVisuals'


class ScrewVisuals:
    def __init__(self, stage):
        from pxr import Usd, UsdGeom, UsdShade
        self.stage = stage
        self.sources = {}
        self.visibility = {}
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Xform.Define(stage, VISUAL_ROOT)
            path = BOARD + '/Screw'
            target = VISUAL_ROOT + '/Screw'
            UsdGeom.Xform.Define(stage, target)
            self.sources[path] = target
            for mesh in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if not mesh.IsA(UsdGeom.Mesh):
                    continue
                imageable = UsdGeom.Imageable(mesh)
                if imageable.ComputeVisibility() == 'invisible':
                    continue
                # Some visible screw meshes are also colliders. Copy only
                # their drawing data and material bindings; never add a
                # second rigid body or collider to the physics scene.
                for source in Usd.PrimRange(mesh):
                    relative = str(source.GetPath())[len(path):]
                    visual = stage.DefinePrim(target + relative, source.GetTypeName())
                    if source.HasAPI(UsdShade.MaterialBindingAPI):
                        UsdShade.MaterialBindingAPI.Apply(visual)
                    for attribute in source.GetAttributes():
                        if attribute.GetName().startswith(('physics:', 'physx')):
                            continue
                        value = attribute.Get()
                        if value is None:
                            continue
                        copied = visual.CreateAttribute(attribute.GetName(), attribute.GetTypeName(),
                                                        attribute.IsCustom(), attribute.GetVariability())
                        copied.Set(value)
                        for key in ('interpolation', 'elementSize', 'colorSpace'):
                            if attribute.HasAuthoredMetadata(key):
                                copied.SetMetadata(key, attribute.GetMetadata(key))
                    for relationship in source.GetRelationships():
                        if relationship.GetName().startswith('material:binding'):
                            visual.CreateRelationship(relationship.GetName()).SetTargets(relationship.GetTargets())
                self.visibility[str(mesh.GetPath())] = imageable.GetVisibilityAttr().Get()
                imageable.CreateVisibilityAttr('invisible')

    def update(self, objects=None):
        from pxr import Gf, Usd, UsdGeom
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for path, target in self.sources.items():
                if objects is None:
                    # Native Stop restores the authored poses and invalidates
                    # tensor views. Match that display without querying PhysX.
                    matrix = UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
                else:
                    pose = read_object_pose(objects[path], path)
                    matrix = Gf.Matrix4d(1).SetRotate(Gf.Quatd(*map(float, pose[3:])))
                    matrix.SetTranslateOnly(Gf.Vec3d(*map(float, pose[:3])))
                visual = UsdGeom.Xformable(self.stage.GetPrimAtPath(target))
                parent = visual.ComputeParentToWorldTransform(Usd.TimeCode.Default())
                visual.MakeMatrixXform().Set(matrix * parent.GetInverse())

    def close(self):
        from pxr import Usd, UsdGeom
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for path, visibility in self.visibility.items():
                UsdGeom.Imageable(self.stage.GetPrimAtPath(path)).GetVisibilityAttr().Set(visibility)
            self.stage.RemovePrim(VISUAL_ROOT)
