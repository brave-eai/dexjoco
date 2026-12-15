"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('camera', ('/World/Objects/Camera',),
        '/World/Environment/Workspace/robot_desk/Asset/Geometry/g_2_desk_top_geom', (0.02, 0.02), 10.0),
))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/robot_desk',
        '/World/Environment/Workspace/robot_desk/Asset/Geometry/g_2_desk_top_geom',
        0.9, (0.15, 0.3)),),
    carried_roots=(
        '/World/Objects/Camera',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, spring,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('camera_mass', 0.1, MassScale(('/World/Objects/Camera/Body',))),
    PhysicsGroup('shutter_spring', 0.1, spring(('/World/Objects/Camera/ShutterSlide',))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/gallery_shell': {'group': 'room_walls', 'include_original': True}},
 'workspace': {'workspace/robot_desk': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_01/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_01'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_02/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_02'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_03/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_03/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_03'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_04/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_04/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_04'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_06/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_06/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_06'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_05/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_05/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_05'),
    )),
))
