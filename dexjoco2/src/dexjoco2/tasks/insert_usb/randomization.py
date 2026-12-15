"""Collection placement ranges for this task; replay restores recorded layouts."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('laptop', ('/World/Objects/TaskLaptop',),
        '/World/Environment/Workspace/conference_table/continuous_rounded_oak_top', (.03, .03), 15.),
    PlacementGroup('usb', ('/World/Objects/USBDrive',),
        '/World/Environment/Workspace/conference_table/continuous_rounded_oak_top', (.03, .03), 15.),
),
)

# One continuous height offset for the complete work area, measured from world ground.
WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(
        WorkSurface('/World/Environment/Workspace/conference_table',
            '/World/Environment/Workspace/conference_table/continuous_rounded_oak_top', 0.75, (0.3, 0.5)),
    ),
    carried_roots=(
        '/World/Environment/Background/Props/notebook_west_1',
        '/World/Environment/Background/Props/pen_west_1',
        '/World/Environment/Background/Props/notebook_west_2',
        '/World/Environment/Background/Props/pen_west_2',
        '/World/Environment/Background/Props/notebook_west_3',
        '/World/Environment/Background/Props/pen_west_3',
        '/World/Environment/Background/Props/notebook_east_1',
        '/World/Environment/Background/Props/pen_east_1',
        '/World/Environment/Background/Props/notebook_east_2',
        '/World/Environment/Background/Props/pen_east_2',
        '/World/Environment/Background/Props/notebook_east_3',
        '/World/Environment/Background/Props/pen_east_3',
        '/World/Objects/TaskLaptop',
        '/World/Objects/USBDrive',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, ConfigScale,
)
from .config import GuideConfig

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('usb_mass', 0.05, MassScale(('/World/Objects/USBDrive',))),
    PhysicsGroup('usb_grip', 0.1, FrictionScale(('/World/Objects/USBDrive/PhysicsMaterial',))),
    PhysicsGroup('insertion_friction', 0.05, FrictionScale((
        '/World/Objects/USBDrive/InsertionMaterial',
        '/World/Objects/TaskLaptop/InsertionMaterial',
    ))),
    PhysicsGroup('axial_resistance', 0.05, ConfigScale('guide', GuideConfig, (
        ('axial_damping', 'N*s/m'),
        ('axial_force', 'N'),
    ))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/acoustic_panel': {'group': None, 'include_original': True},
                'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/entry_door': {'group': None, 'include_original': True},
                'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/wall_east': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_north': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_south': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_west': {'group': 'room_walls', 'include_original': True},
                'background/furniture/conference_chair': {'group': None, 'include_original': True},
                'background/furniture/steel_cabinet': {'group': None, 'include_original': True},
                'background/furniture/storage_credenza': {'group': None, 'include_original': True}},
 'workspace': {'workspace/conference_table': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/CeilingLight_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/CeilingLight_01/Looks/light/Shader.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/CeilingLight_01'),
        LightTarget('/World/Environment/Background/Architecture/CeilingLight_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/CeilingLight_02/Looks/light/Shader.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/CeilingLight_02'),
        LightTarget('/World/Environment/Background/Architecture/CeilingLight_03/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/CeilingLight_03/Looks/light/Shader.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/CeilingLight_03'),
    )),
))
