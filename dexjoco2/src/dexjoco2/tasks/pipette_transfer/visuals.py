"""Task materials and state-driven visual updates."""

import math
import numpy as np
from .geometry import rotation


CLEAR = (.92, .96, 1.)

SOLUTION = (.62, .65, .68)

REACTED = (.006, .007, .009)

LIQUID_PROFILES = {
    'water': dict(color=(.95,.95,.95), opacity=.10, diffuse=.08,
                  transmission=(.995,.998,1.), scattering=(0.,0.,0.), depth=0., transmission_weight=1.),
    'starch': dict(color=(.85,.85,.82), opacity=.96, diffuse=1.,
                      transmission=(.98,.98,.97), scattering=(.98,.98,.97), depth=.008, transmission_weight=.12),
    'iodine': dict(color=(.55,.22,.025), opacity=.25, diffuse=.12,
                  transmission=(.70,.32,.055), scattering=(.25,.10,.015), depth=.025, transmission_weight=.94),
    'reaction': dict(color=(.95,.95,.95), opacity=.08, diffuse=.04,
                    transmission=(.995,.998,1.), scattering=(0.,0.,0.), depth=.006, transmission_weight=1.),
    'reacted': dict(color=(.006,.012,.045), opacity=.98, diffuse=.90,
                    transmission=(.015,.025,.08), scattering=(.006,.012,.035), depth=.006, transmission_weight=.04),
}


def reaction_settings(progress):
    """Uniform, smooth two-second fade; no chemical concentration model."""
    t=float(np.clip(progress,0.,1.));t=t*t*(3.-2.*t)
    start,end=LIQUID_PROFILES['reaction'],LIQUID_PROFILES['reacted']
    return {key:(1-t)*np.asarray(value)+t*np.asarray(end[key]) for key,value in start.items()}


def set_reaction_material(material, progress, *, visibility_aid=False):
    from pxr import Gf, UsdShade
    stage=material.GetPrim().GetStage();path=str(material.GetPath())
    settings=reaction_settings(progress)
    preview=UsdShade.Shader(stage.GetPrimAtPath(path+'/Surface'))
    if visibility_aid:
        # Neutral pale liquid, never blue before the reaction. Opaque in the
        # performance preset so disabling RTX transmission cannot erase it.
        t=float(np.clip(progress,0.,1.));t=t*t*(3.-2.*t)
        color=(1-t)*np.array([.68,.72,.73])+t*np.array(LIQUID_PROFILES['reacted']['color'])
        preview.GetInput('diffuseColor').Set(Gf.Vec3f(*color.tolist()))
        UsdShade.Shader(stage.GetPrimAtPath(path+'/Opaque')).GetInput('diffuse_color_constant').Set(Gf.Vec3f(*color.tolist()))
        return
    physical=UsdShade.Shader(stage.GetPrimAtPath(path+'/PhysicalLiquid'))
    preview.GetInput('diffuseColor').Set(Gf.Vec3f(*settings['color'].tolist()))
    preview.GetInput('opacity').Set(float(settings['opacity']))
    for input_name,key in [('diffuse_reflection_weight','diffuse'),('specular_transmission_weight','transmission_weight'),
                           ('specular_transmission_scattering_depth','depth')]:
        physical.GetInput(input_name).Set(float(settings[key]))
    for input_name,key in [('diffuse_reflection_color','color'),('specular_transmission_color','transmission'),
                           ('specular_transmission_scattering_color','scattering')]:
        physical.GetInput(input_name).Set(Gf.Vec3f(*settings[key].tolist()))


def configure_liquid_material(material, profile='water'):
    """Author preview and RTX materials for one closed liquid mesh.

    Current profiles are iodine, clear reaction mixture and dark blue product;
    water/starch profiles remain available to historical asset tooling.
    """
    from pxr import Gf,Sdf,UsdShade
    stage = material.GetPrim().GetStage()
    path = str(material.GetPath())
    settings = LIQUID_PROFILES['water' if profile=='stream' else profile]
    shader = UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*settings['color']))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.055)
    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(settings['opacity'])
    shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.333)
    shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    physical = UsdShade.Shader.Define(stage,path+'/PhysicalLiquid')
    physical.CreateImplementationSourceAttr('sourceAsset')
    physical.SetSourceAsset(Sdf.AssetPath('OmniSurface.mdl'),'mdl')
    physical.SetSourceAssetSubIdentifier('OmniSurface','mdl')
    for name,value in [('diffuse_reflection_weight',settings['diffuse']),
                       ('specular_reflection_weight',1. if profile in ('water','stream') else .5),('specular_reflection_ior',1.333),
                       ('specular_reflection_roughness',.055),
                       ('specular_transmission_weight',settings['transmission_weight']),
                       ('specular_transmission_scattering_depth',settings['depth']),
                       ('specular_transmission_scatter_anisotropy',.15),
                       ('emission_weight',1. if profile in ('water','starch') else 0.),
                       ('emission_intensity',900. if profile=='starch' else 120. if profile=='water' else 0.)]:
        physical.CreateInput(name,Sdf.ValueTypeNames.Float).Set(value)
    for name,value in [('diffuse_reflection_color',settings['color']),
                       ('specular_reflection_color',(1.,1.,1.)),
                       ('specular_transmission_color',settings['transmission']),
                       ('specular_transmission_scattering_color',settings['scattering']),
                       ('emission_color',(.85,.85,.82) if profile=='starch' else (1.,1.,1.))]:
        physical.CreateInput(name,Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*value))
    # Keep clear water transparent; starch uses a closed scattering medium.
    for name,value in [('enable_specular_transmission',True),('thin_walled',profile in ('water','stream'))]:
        physical.CreateInput(name,Sdf.ValueTypeNames.Bool).Set(value)
    physical.CreateOutput('out',Sdf.ValueTypeNames.Token)
    for context in ['surface','volume','displacement']:
        material.CreateOutput('mdl:'+context,Sdf.ValueTypeNames.Token).ConnectToSource(physical.ConnectableAPI(),'out')
    for old in ['OmniGlass','PreviewSurface']:
        stage.RemovePrim(path+'/'+old)
    return material


def configure_clear_material(material):
    """Neutral refractive glass, without an alpha-blended white coating."""
    from pxr import Gf,Sdf,UsdShade
    stage=material.GetPrim().GetStage();path=str(material.GetPath())
    shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    for name,value in [('diffuseColor',Gf.Vec3f(.85,.93,.96)),('emissiveColor',Gf.Vec3f(0.))]:
        shader.CreateInput(name,Sdf.ValueTypeNames.Color3f).Set(value)
    for name,value in [('roughness',.12),('opacity',.12),('ior',1.)]:
        shader.CreateInput(name,Sdf.ValueTypeNames.Float).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    physical=UsdShade.Shader.Define(stage,path+'/PhysicalGlass')
    physical.CreateImplementationSourceAttr('sourceAsset')
    physical.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
    physical.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    for name,value in [('glass_ior',1.47),('frosting_roughness',.025),('depth',0.)]:
        physical.CreateInput(name,Sdf.ValueTypeNames.Float).Set(value)
    for name,value in [('glass_color',Gf.Vec3f(1.)),('reflection_color',Gf.Vec3f(1.))]:
        physical.CreateInput(name,Sdf.ValueTypeNames.Color3f).Set(value)
    physical.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(True)
    physical.CreateOutput('out',Sdf.ValueTypeNames.Token)
    for context in ['surface','volume','displacement']:
        material.CreateOutput('mdl:'+context,Sdf.ValueTypeNames.Token).ConnectToSource(physical.ConnectableAPI(),'out')
    for old in ['OmniGlass','PreviewSurface']:
        stage.RemovePrim(path+'/'+old)
    return material


def configure_vessel_glass(material, vessel):
    """Standard solid OmniGlass for the existing closed beaker walls.

    Printed graduations already have separate geometry/materials. Avoid a
    second layered ink shader and artificial attenuation of Fresnel reflection.
    """
    from pxr import Gf,Sdf,UsdShade
    stage=material.GetPrim().GetStage();path=str(material.GetPath())
    stage.RemovePrim(path+'/PhysicalGlass')
    shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    for name,value in [('diffuseColor',(0.,0.,0.)),('specularColor',(.0362,.0362,.0362)),
                       ('emissiveColor',(0.,0.,0.))]:
        shader.CreateInput(name,Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*value))
    for name,value in [('ior',1.47),('metallic',0.),('opacity',.08),('roughness',.035)]:
        shader.CreateInput(name,Sdf.ValueTypeNames.Float).Set(value)
    shader.CreateInput('useSpecularWorkflow',Sdf.ValueTypeNames.Int).Set(1)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    physical=UsdShade.Shader.Define(stage,path+'/PhysicalGlass')
    physical.CreateImplementationSourceAttr('sourceAsset')
    physical.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
    physical.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    for name,value in [('glass_ior',1.47),('frosting_roughness',.035),('depth',.001)]:
        physical.CreateInput(name,Sdf.ValueTypeNames.Float).Set(value)
    for name in ('glass_color','reflection_color'):
        physical.CreateInput(name,Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.))
    physical.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(False)
    physical.CreateInput('enable_opacity',Sdf.ValueTypeNames.Bool).Set(False)
    physical.CreateOutput('out',Sdf.ValueTypeNames.Token)
    for context in ['surface','volume','displacement']:
        material.CreateOutput('mdl:'+context,Sdf.ValueTypeNames.Token).ConnectToSource(physical.ConnectableAPI(),'out')
    for old in ['OmniGlass','PreviewSurface']:
        stage.RemovePrim(path+'/'+old)
    return material


def configure_clear_mesh(mesh, *, cast_shadows=False):
    """Author the shadow policy explicitly, including over inherited overrides."""
    from pxr import Sdf,UsdGeom
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('doNotCastShadows',Sdf.ValueTypeNames.Bool).Set(not cast_shadows)


def set_liquid_normals(mesh):
    """Keep the flat surface flat; smooth only the cylindrical wall/meniscus.

    The source's vertex normals average the tall wall with its narrow rim and
    even tilt the liquid surface normals. Face-varying normals avoid that
    false second layer without introducing a separate surface mesh/material.
    """
    from pxr import UsdGeom,Vt
    v = np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    assert np.all(counts==3)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    points = v[faces]
    fn = np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    fn /= np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-15)
    normal = np.broadcast_to(fn[:,None,:],points.shape).copy()
    vertical = abs(fn[:,2])<1e-5
    radial = points[vertical].copy();radial[:,:,2]=0
    radial /= np.maximum(np.linalg.norm(radial,axis=2,keepdims=True),1e-15)
    radial *= np.where(np.einsum('fvc,fc->fv',radial,fn[vertical])<0,-1.,1.)[:,:,None]
    normal[vertical]=radial
    mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal.reshape(-1,3).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)


TIP_Z=np.array([0.,.005,.019,.041,.046,.052])

TIP_R=np.array([.00025,.00025,.001,.0031,.0038,.00415])-.00003


def tip_volume(height):
    z=np.r_[TIP_Z[TIP_Z<height],height]
    if len(z)<2:return 0.
    r=np.interp(z,TIP_Z,TIP_R)
    return float(np.sum(np.pi*np.diff(z)*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)/3))


def tip_height(volume_ul):
    lo,hi=0.,TIP_Z[-1]
    for _ in range(48):
        mid=(lo+hi)/2
        if tip_volume(mid)<volume_ul*1e-9:lo=mid
        else:hi=mid
    return (lo+hi)/2


def liquid_mesh(height):
    height=max(height,1e-8)
    z=np.r_[TIP_Z[TIP_Z<height],height]
    r=np.interp(z,TIP_Z,TIP_R)
    n=64;a=np.linspace(0,2*np.pi,n,endpoint=False)
    v=np.concatenate([np.c_[radius*np.cos(a),radius*np.sin(a),np.full(n,h)] for radius,h in zip(r,z)])
    faces=[]
    for k in range(len(z)-1):
        for i in range(n):
            j=(i+1)%n;b=k*n;t=(k+1)*n
            faces.extend([(b+i,b+j,t+j),(b+i,t+j,t+i)])
    for i in range(1,n-1):
        faces.extend([(0,i+1,i),((len(z)-1)*n,(len(z)-1)*n+i,(len(z)-1)*n+i+1)])
    return v,np.asarray(faces,dtype=int)


def configure_vessel_rendering():
    """Resolve the thin printed layer, glass walls and liquid interfaces in RTX."""
    import carb
    settings = carb.settings.get_settings()
    settings.set('/rtx/translucency/maxRefractionBounces', 12)
    settings.set('/rtx/translucency/worldEps', .0001)


class PipetteLiquidVisuals:
    def __init__(self,stage,config,*,visibility_aid=False):
        from pxr import Usd,UsdGeom,UsdShade
        configure_vessel_rendering()
        self.stage=stage;self.config=config;self.aid=None;self.visibility_aid=visibility_aid
        self.root='/World/Objects/PipettingLiquid'
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            # Rebuild session-only visuals after native Reset invalidates
            # transform attributes; no visual prim is a physical body.
            stage.RemovePrim(self.root)
            UsdGeom.Xform.Define(stage,self.root)
            clear=configure_liquid_material(UsdShade.Material.Define(stage,self.root+'/Iodine'),'iodine')
            water=clear
            self.reaction=configure_liquid_material(UsdShade.Material.Define(stage,self.root+'/ReactionMixture'),'reaction')
            # Glass, tip transmission and liquid state are task-owned. Appearance
            # libraries retain these surfaces/UVs and vary the separate prints
            # and equipment housing; do not rebind their randomized materials.
            glass_a=configure_vessel_glass(UsdShade.Material.Define(stage,self.root+'/ClearVesselA'),'beaker_source')
            glass_b=configure_vessel_glass(UsdShade.Material.Define(stage,self.root+'/ClearVesselB'),'beaker_reaction')
            tip_glass=configure_clear_material(UsdShade.Material.Define(stage,self.root+'/ClearTip'))
            if visibility_aid:
                clear=opaque_material(stage,self.root+'/AidIodine',(.55,.22,.025))
                water=clear
                self.reaction=opaque_material(stage,self.root+'/AidReactionMixture',(.68,.72,.73))
                self.aid=CollectionVisibility(stage,config,self.root)
            for path,material in [(config.pipettor_path+'/Body/Visuals/DisposableTip',tip_glass),
                                  (config.beaker_path+'/Visuals/GlassShell',glass_a),
                                  (config.beaker_b_path+'/Visuals/GlassShell',glass_b)]:
                p=stage.GetPrimAtPath(path)
                if p:
                    UsdGeom.Imageable(p).CreateVisibilityAttr().Set('invisible' if visibility_aid else 'inherited')
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(material)
                    configure_clear_mesh(p,cast_shadows=path.endswith("/Visuals/GlassShell"))
            self.tip=UsdGeom.Mesh.Define(stage,self.root+'/TipLiquid')
            self.tip.CreateSubdivisionSchemeAttr('none');self.tip.CreateDoubleSidedAttr(True)
            self.tip_op=self.tip.AddTransformOp()
            self.stream=UsdGeom.Cylinder.Define(stage,self.root+'/DispenseStream')
            self.stream.CreateAxisAttr('Z');self.stream.CreateRadiusAttr(.0006 if visibility_aid else .0003)
            self.stream_op=self.stream.AddTransformOp()
            for g in [self.tip,self.stream]:
                UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(clear)
                g.CreateVisibilityAttr('invisible')
            p=stage.GetPrimAtPath(config.beaker_path+'/Liquid')
            UsdShade.MaterialBindingAPI.Apply(p).Bind(water,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            configure_clear_mesh(stage.GetPrimAtPath(config.beaker_path+'/Liquid/Volume'),cast_shadows=True)
            self.receiver=stage.GetPrimAtPath(config.beaker_b_path+'/Liquid')
            self.receiver_mesh=stage.GetPrimAtPath(config.beaker_b_path+'/Liquid/Volume')
            UsdShade.MaterialBindingAPI.Apply(self.receiver).Bind(self.reaction)
            UsdShade.MaterialBindingAPI.Apply(self.receiver_mesh).Bind(self.reaction)
            configure_clear_mesh(self.receiver_mesh,cast_shadows=True)
            # A display-only PTFE bar: no new rigid body, drive or contact that
            # could destabilize the free cup. Pose follows the native cup.
            from pxr import Gf
            bar=UsdGeom.Capsule.Define(stage,self.root+'/StirBar')
            bar.CreateAxisAttr('X');bar.CreateHeightAttr(.018);bar.CreateRadiusAttr(.003)
            self.stir_bar_op=bar.AddTransformOp()
            UsdShade.MaterialBindingAPI.Apply(bar.GetPrim()).Bind(
                opaque_material(stage,self.root+'/StirBarPTFE',(.94,.95,.96)))
        self._last_tip=-1.;self._last_progress=-1.

    def clear(self):
        from pxr import Usd,UsdShade,Gf
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            for g in [self.tip,self.stream]:g.GetVisibilityAttr().Set('invisible')
            set_reaction_material(self.reaction,0.,visibility_aid=self.visibility_aid)
        self._last_tip=-1.;self._last_progress=-1.

    @staticmethod
    def matrix(pose,offset=None):
        from pxr import Gf
        pose=np.asarray(pose,dtype=float)
        m=Gf.Matrix4d(1)
        m.SetRotate(Gf.Quatd(float(pose[3]),Gf.Vec3d(*pose[4:])))
        pos=pose[:3].copy()
        if offset is not None:pos+=rotation(pose[3:])@offset
        m.SetTranslateOnly(Gf.Vec3d(*pos))
        return m

    def update(self,state,pipettor_pose,beaker_pose,beaker_b_pose):
        from pxr import Usd,UsdShade,Gf,Vt
        c=self.config
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            if self.aid is not None:
                self.aid.update([self.matrix(p) for p in (pipettor_pose,beaker_pose,beaker_b_pose)])
            if abs(state.tip_ul-self._last_tip)>1e-8:
                if state.tip_ul>1e-6:
                    v,f=liquid_mesh(tip_height(state.tip_ul))
                    self.tip.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
                    self.tip.GetFaceVertexCountsAttr().Set([3]*len(f))
                    self.tip.GetFaceVertexIndicesAttr().Set(f.ravel().tolist())
                    self.tip.CreateExtentAttr().Set([Gf.Vec3f(*v.min(0)),Gf.Vec3f(*v.max(0))])
                self._last_tip=state.tip_ul
            self.tip.GetVisibilityAttr().Set('inherited' if state.tip_ul>1e-6 else 'invisible')
            self.tip_op.Set(self.matrix(pipettor_pose))
            end=min(state.stream_length_m,state.stream_distance_m)
            start=min(state.stream_tail_m,end)
            length=end-start
            self.stream.GetVisibilityAttr().Set('inherited' if length>1e-7 else 'invisible')
            if length>1e-7:
                # Presentation only: connect the tip to B's local liquid plane.
                # The state machine uses containment, never this display segment.
                normal=rotation(np.asarray(beaker_b_pose)[3:])[:,2]
                center=np.asarray(pipettor_pose[:3])-normal*((end+start)/2)
                m=self.matrix(beaker_b_pose);m.SetTranslateOnly(Gf.Vec3d(*center))
                self.stream_op.Set(m);self.stream.CreateHeightAttr().Set(float(length))
            if state.reaction_progress!=self._last_progress:
                set_reaction_material(self.reaction,state.reaction_progress,visibility_aid=self.visibility_aid)
                self._last_progress=state.reaction_progress
            bar=Gf.Matrix4d(1)
            bar.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),state.stirrer_angle))
            bar.SetTranslateOnly(Gf.Vec3d(0,0,c.beaker_bottom_z+.0031))
            self.stir_bar_op.Set(bar*self.matrix(beaker_b_pose))
            # Both vessel levels stay fixed; transferred volume is task state.


def opaque_material(stage, path, color):
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, path)
    preview = UsdShade.Shader.Define(stage, path+'/Surface')
    preview.CreateIdAttr('UsdPreviewSurface')
    preview.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    preview.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1.)
    preview.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.45)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), 'surface')
    shader = UsdShade.Shader.Define(stage, path+'/Opaque')
    shader.CreateImplementationSourceAttr('sourceAsset')
    shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    shader.CreateInput('diffuse_color_constant', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('reflection_roughness_constant', Sdf.ValueTypeNames.Float).Set(.45)
    shader.CreateInput('metallic_constant', Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput('enable_opacity', Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    material.CreateOutput('mdl:surface', Sdf.ValueTypeNames.Token).ConnectToSource(shader.ConnectableAPI(), 'out')
    return material


def outline_curves(stage, path, lines, width, material):
    from pxr import Gf, UsdGeom, UsdShade, Vt
    curves = UsdGeom.BasisCurves.Define(stage, path)
    curves.CreateTypeAttr('linear')
    curves.CreateWrapAttr('nonperiodic')
    curves.CreateCurveVertexCountsAttr([len(line) for line in lines])
    vertices = np.concatenate(lines).astype(np.float32)
    curves.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    curves.CreateWidthsAttr([width])
    curves.SetWidthsInterpolation('constant')
    curves.CreateExtentAttr([Gf.Vec3f(*(vertices.min(0)-width/2).tolist()),
                            Gf.Vec3f(*(vertices.max(0)+width/2).tolist())])
    UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(material)


class CollectionVisibility:
    """Outline cup walls and the tip while leaving the liquid unobstructed."""
    def __init__(self, stage, config, root):
        from pxr import Usd, UsdGeom, Gf
        root += '/VisibilityAid'
        self.transforms = []
        material = opaque_material(stage, root+'/OutlineMaterial', (.035, .20, .28))
        tip_material = opaque_material(stage, root+'/TipOutlineMaterial', (1., .16, .015))
        outlet_material = opaque_material(stage, root+'/OutletMaterial', (.015, .015, .015))
        for name, body_path, mesh_path, width in (
            ('Tip', config.pipettor_path+'/Body', config.pipettor_path+'/Body/Visuals/DisposableTip', .0009),
            ('BeakerA', config.beaker_path, config.beaker_path+'/Visuals/GlassShell', .0009),
            ('BeakerB', config.beaker_b_path, config.beaker_b_path+'/Visuals/GlassShell', .0009),
        ):
            prim = stage.GetPrimAtPath(mesh_path)
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            mesh_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            body_world = UsdGeom.Xformable(stage.GetPrimAtPath(body_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            transform = mesh_world*body_world.GetInverse()
            points = np.array([transform.Transform(Gf.Vec3d(*p)) for p in points])
            # Radial envelope of the real shell in body coordinates. Draw the
            # open rim, bottom and four meridians, not an opaque replacement cup.
            z = np.round(points[:,2], 7)
            levels = np.unique(z)
            radius = np.array([np.linalg.norm(points[z==h,:2], axis=1).max() for h in levels])
            lines = []
            angles = np.linspace(0, 2*np.pi, 97)
            for i in (0, -1):
                lines.append(np.c_[radius[i]*np.cos(angles), radius[i]*np.sin(angles), np.full(len(angles), levels[i])])
            for angle in np.arange(4)*np.pi/2:
                lines.append(np.c_[radius*np.cos(angle), radius*np.sin(angle), levels])
            group = UsdGeom.Xform.Define(stage, root+'/'+name)
            self.transforms.append(group.AddTransformOp())
            if name == 'Tip':
                # A 0.25 mm line was easily lost at collection resolution.
                # Orange contrasts with both blue water and white starch;
                # short transverse rings make the narrow lower taper visible.
                outlet = lines.pop(0)
                for height in levels[0]+np.array([.002, .005, .008]):
                    r = np.interp(height, levels, radius)
                    lines.append(np.c_[r*np.cos(angles), r*np.sin(angles), np.full(len(angles), height)])
                outline_curves(stage, str(group.GetPath())+'/Outlet', [outlet], .0012, outlet_material)
            outline_curves(stage, str(group.GetPath())+'/Outline', lines, width,
                           tip_material if name == 'Tip' else material)

    def update(self, matrices):
        for op, matrix in zip(self.transforms, matrices):op.Set(matrix)
