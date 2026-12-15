"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('glasses', ('/World/Objects/Glasses',),
        '/World/Environment/Workspace/dresser/Frame/Geometry/top_slab', (0.03, 0.03), 15.0),
    PlacementGroup('case', ('/World/Objects/GlassesCase',),
        '/World/Environment/Workspace/dresser/Frame/Geometry/top_slab', (0.03, 0.03), 15.0),
), obstacles=tuple('/World/Environment/Background/Props/' + name for name in (
    'powder_compact', 'table_lamp', 'brush_cup', 'lipstick', 'perfume',
)), relative_layout=RelativeLayout(('glasses', 'case'), axes=(1,)))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/dresser',
        '/World/Environment/Workspace/dresser/Frame/Geometry/top_slab',
        0.8, (0.3, 0.47)),),
    carried_roots=(
        '/World/Objects/Glasses',
        '/World/Objects/GlassesCase',
        '/World/Environment/Background/Props/powder_compact',
        '/World/Environment/Background/Props/table_lamp',
        '/World/Environment/Background/Props/brush_cup',
        '/World/Environment/Background/Props/lipstick',
        '/World/Environment/Background/Props/perfume',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, spring,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('glasses_mass', 0.05, MassScale((
        '/World/Objects/Glasses/Frame',
        '/World/Objects/Glasses/LeftTemple',
        '/World/Objects/Glasses/RightTemple',
    ))),
    PhysicsGroup('temple_springs', 0.1, spring((
        '/World/Objects/Glasses/LeftFoldDetent',
        '/World/Objects/Glasses/RightFoldDetent',
    ), distance=True)),
    PhysicsGroup('case_spring', 0.1, spring(('/World/Objects/GlassesCase/LidSpring',), distance=True)),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/baseboard': {'group': None, 'include_original': True},
                'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/curtain_assembly': {'group': None, 'include_original': True},
                'background/architecture/door': {'group': None, 'include_original': True},
                'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_02': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_03': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_04': {'group': 'room_walls', 'include_original': True},
                'background/architecture/window_assembly': {'group': None, 'include_original': True},
                'background/furniture/bed': {'group': None, 'include_original': True},
                'background/furniture/bedside_table': {'group': None, 'include_original': True},
                'background/furniture/stool': {'group': None, 'include_original': True},
                'background/furniture/wardrobe': {'group': None, 'include_original': True}},
 'workspace': {'workspace/dresser': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_01/Materials/opal_diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_01'),
    )),
), intensity_limits=(.75, 1.35))
