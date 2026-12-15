"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('ipad_and_stand', ('/World/Objects/iPadStand', '/World/Objects/iPad'),
        '/World/Environment/Workspace/service_counter/Geometry/g_9_service_counter_countertop', (0.015, 0.015), 5.0),
))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/service_counter',
        '/World/Environment/Workspace/service_counter/Geometry/g_9_service_counter_countertop',
        0.95, (0.02, 0.115)),),
    carried_roots=(
        '/World/Objects/iPad',
        '/World/Objects/iPadStand',
        '/World/Environment/Background/Props/payment_terminal',
        '/World/Environment/Background/Props/microfiber_cloth',
        '/World/Environment/Background/Props/intake_clipboard',
        '/World/Environment/Background/Props/receipt_printer',
        '/World/Environment/Background/Props/cleaner_bottle',
        '/World/Environment/Background/Props/service_tray',
        '/World/Environment/Background/Props/brochures',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('ipad_mass', 0.1, MassScale(('/World/Objects/iPad',))),
    PhysicsGroup('ipad_grip', 0.1, FrictionScale(('/World/Objects/iPad/Materials/Grip',))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_02': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_03': {'group': 'room_walls', 'include_original': True}},
 'workspace': {'workspace/service_counter': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_02/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_02'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_03/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_03/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_03'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_04/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_04/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_04'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_05/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_05/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_05'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_06/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_06/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_06'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_07/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_07/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_07'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_08/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_08/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_08'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_09/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_09/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_09'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_01/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_01'),
    )),
))
