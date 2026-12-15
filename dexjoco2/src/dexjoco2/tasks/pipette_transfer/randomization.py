"""Collection placement ranges for this task; replay restores recorded layouts."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('pipettor_and_stand', ('/World/Objects/task_pipettor', '/World/Objects/task_pipettor_stand'),
        '/World/Environment/Workspace/instructor_bench/solid_epoxy_worktop_with_sink_cutout', (.025, .025), 15.,
        footprint=('/World/Objects/task_pipettor_stand/Geometry/NonSlipFoot',)),
    PlacementGroup('reaction_and_stirrer', ('/World/Objects/task_beaker_b', '/World/Objects/task_magnetic_stirrer'),
        '/World/Environment/Workspace/instructor_bench/solid_epoxy_worktop_with_sink_cutout', (.025, .025), 15.),
    PlacementGroup('source_beaker', ('/World/Objects/task_beaker',),
        '/World/Environment/Workspace/instructor_bench/solid_epoxy_worktop_with_sink_cutout', (.025, .025), 15.),
),
    relative_layout=RelativeLayout(('pipettor_and_stand', 'reaction_and_stirrer'), axes=(0,)),
)

# One continuous height offset for the complete work area, measured from world ground.
WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(
        WorkSurface('/World/Environment/Workspace/instructor_bench',
            '/World/Environment/Workspace/instructor_bench/solid_epoxy_worktop_with_sink_cutout', 0.9, (0.27, 0.39)),
    ),
    carried_roots=(
        '/World/Environment/Background/L3_150_display_beaker_100ml',
        '/World/Environment/Background/L3_151_display_wash_bottle',
        '/World/Environment/Background/L3_152_display_petri_dish',
        '/World/Environment/Background/L3_149_display_tip_box',
        '/World/Objects/task_magnetic_stirrer',
        '/World/Objects/task_pipettor_stand',
        '/World/Objects/task_pipettor',
        '/World/Objects/task_beaker_b',
        '/World/Objects/task_beaker',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, ConfigScale,
)
from .config import PipetteTransferConfig

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('pipettor_mass', 0.05, MassScale(('/World/Objects/task_pipettor/Body',))),
    PhysicsGroup('pipettor_grip', 0.1, FrictionScale(('/World/Objects/task_pipettor/Looks/ContactMaterial',))),
    PhysicsGroup('button_force_curve', 0.05, ConfigScale('task', PipetteTransferConfig, (
        ('button_preload_n', 'N'),
        ('button_first_stiffness_n_m', 'N/m'),
        ('button_second_entry_force_n', 'N'),
        ('button_second_end_force_n', 'N'),
    ))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/front_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/left_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/rear_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/right_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/room_floor': {'group': 'floor', 'include_original': True},
                'background/furniture/apparatus_storage_cabinet': {'group': None, 'include_original': True},
                'background/furniture/chemical_storage_cabinet': {'group': None, 'include_original': True},
                'background/furniture/laboratory_stool': {'group': None, 'include_original': True},
                'background/furniture/student_lab_bench': {'group': None, 'include_original': True}},
 'workspace': {'workspace/instructor_lab_bench': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/CeilingLight_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_01/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_01'),
        LightTarget('/World/Environment/Background/CeilingLight_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_02/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_02'),
        LightTarget('/World/Environment/Background/CeilingLight_03/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_03/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_03'),
        LightTarget('/World/Environment/Background/CeilingLight_04/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_04/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_04'),
        LightTarget('/World/Environment/Background/CeilingLight_05/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_05/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_05'),
        LightTarget('/World/Environment/Background/CeilingLight_06/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_06/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_06'),
    )),
))
