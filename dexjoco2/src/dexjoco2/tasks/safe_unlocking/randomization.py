"""Collection placement ranges for this task; replay restores recorded layouts."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


# Keep the complete +/-5 cm XY range after the right/forward relocation.
# verify_safe_placement.py checks its envelope against the cabinet, including
# the full door swing and the independent +/-5 cm work-surface height range.
POLICY = PlacementPolicy(groups=(
    PlacementGroup('safe', ('/World/Objects/task_safe',),
        '/World/Environment/Workspace/task_steel_cabinet/Geometry/Carcass/upper_chamber_support_shelf', (.05, .05), 0.,
        footprint=('/World/Objects/task_safe/CabinetGeometry',)),
),
)

# One continuous height offset for the complete work area, measured from world ground.
WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(
        WorkSurface('/World/Environment/Workspace/task_steel_cabinet',
            '/World/Environment/Workspace/task_steel_cabinet/Geometry/Carcass/upper_chamber_support_shelf', 0.75, (0.33, 0.43)),
    ),
    carried_roots=(
        '/World/Objects/task_safe',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, ConfigScale, spring,
)
from .config import SafeUnlockingConfig

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('door_mass', 0.05, MassScale((
        '/World/Objects/task_safe/SAFE_ROOT___620_x_500_x_850_mm/DOOR_PIVOT___rotate_local_Z_to_open',
    ))),
    PhysicsGroup('keypad_springs', 0.1, spring((
        '/World/Objects/task_safe/KeypadJoint_1',
        '/World/Objects/task_safe/KeypadJoint_2',
        '/World/Objects/task_safe/KeypadJoint_3',
        '/World/Objects/task_safe/KeypadJoint_4',
        '/World/Objects/task_safe/KeypadJoint_5',
        '/World/Objects/task_safe/KeypadJoint_6',
        '/World/Objects/task_safe/KeypadJoint_7',
        '/World/Objects/task_safe/KeypadJoint_8',
        '/World/Objects/task_safe/KeypadJoint_9',
        '/World/Objects/task_safe/KeypadJoint_Delete',
        '/World/Objects/task_safe/KeypadJoint_0',
        '/World/Objects/task_safe/KeypadJoint_Confirm',
    ))),
    PhysicsGroup('handle_resistance', 0.1, ConfigScale('task', SafeUnlockingConfig, (
        ('running_mid_nm', 'N*m'),
        ('running_edge_nm', 'N*m'),
        ('static_extra_nm', 'N*m'),
    ))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/curtains': {'group': None, 'include_original': True},
                'background/architecture/east_baseboard': {'group': None, 'include_original': True},
                'background/architecture/east_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/north_baseboard': {'group': None, 'include_original': True},
                'background/architecture/north_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/south_baseboard_left': {'group': None, 'include_original': True},
                'background/architecture/south_baseboard_right': {'group': None, 'include_original': True},
                'background/architecture/south_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/west_baseboard': {'group': None, 'include_original': True},
                'background/architecture/west_wall': {'group': 'room_walls', 'include_original': True},
                'background/furniture/bed': {'group': None, 'include_original': True},
                'background/furniture/bedside_table': {'group': None, 'include_original': True},
                'background/furniture/desk_chair': {'group': None, 'include_original': True},
                'background/furniture/dresser': {'group': None, 'include_original': True},
                'background/furniture/writing_desk': {'group': None, 'include_original': True}},
 'workspace': {'workspace/steel_cabinet': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/CeilingLight_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_01/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_01'),
    )),
))
