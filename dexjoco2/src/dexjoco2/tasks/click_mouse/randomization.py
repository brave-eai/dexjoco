"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy
from dexjoco2.randomization.layout import SceneLayout
from .config import PAD


POLICY = PlacementPolicy(groups=(
    PlacementGroup('mouse', ('/World/Objects/mouse',),
        '/World/Environment/Workspace/executive_desk/Geometry/g_0_executive_desk_desk_top', (0.05, 0.05), 15.0),
    PlacementGroup('pad', (PAD,),
        '/World/Environment/Workspace/executive_desk/Geometry/g_0_executive_desk_desk_top', (0.015, 0.015), 5.0),
), relative_layout=RelativeLayout(('mouse', 'pad'), axes=(0,)),
    obstacles=('/World/Environment/Background/Props/keyboard',))


class MouseSceneLayout(SceneLayout):
    def _candidate(self, layout_id=0):
        transforms, samples, layout_id = super()._candidate(layout_id)
        if layout_id == 1:
            # Clear the keyboard and keep the whole pad supported in the mouse's slot.
            transforms[PAD][:2, 3] += (-0.125, -0.05)
        return transforms, samples, layout_id


LAYOUT_CLASS = MouseSceneLayout

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/executive_desk',
        '/World/Environment/Workspace/executive_desk/Geometry/g_0_executive_desk_desk_top',
        0.75, (0.25, 0.34)),),
    carried_roots=(
        '/World/Objects/mouse',
        '/World/Objects/mousepad',
        '/World/Objects/monitor',
        '/World/Environment/Background/Props/incoming_documents',
        '/World/Environment/Background/Props/insulated_bottle',
        '/World/Environment/Background/Props/desk_tissue_box',
        '/World/Environment/Background/Props/paper_ream',
        '/World/Environment/Background/Props/desk_pen',
        '/World/Environment/Background/Props/keyboard',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, spring,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('mouse_mass', 0.1, MassScale(('/World/Objects/mouse/Bodies/link_3',))),
    PhysicsGroup('sliding_base', 0.1, FrictionScale(('/World/Objects/mouse/PhysicsMaterials/SlidingBase',))),
    PhysicsGroup('left_button_spring', 0.1, spring(('/World/Objects/mouse/Joints/mouse_joint_0',))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/door_frame': {'group': None, 'include_original': True},
                'background/architecture/linen_curtain': {'group': None, 'include_original': True},
                'background/architecture/linen_curtain_02': {'group': None, 'include_original': True},
                'background/architecture/oak_floor': {'group': 'floor', 'include_original': True},
                'background/architecture/panelled_door': {'group': None, 'include_original': True},
                'background/architecture/wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_02': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_04': {'group': 'room_walls', 'include_original': True},
                'background/architecture/window_beads': {'group': None, 'include_original': True},
                'background/architecture/window_frame': {'group': None, 'include_original': True},
                'background/furniture/bookcase': {'group': None, 'include_original': True},
                'background/furniture/bookcase_low': {'group': None, 'include_original': True},
                'background/furniture/bookcase_tall': {'group': None, 'include_original': True},
                'background/furniture/credenza': {'group': None, 'include_original': True},
                'background/furniture/ergonomic_office_chair': {'group': None, 'include_original': True},
                'background/furniture/round_side_table': {'group': None, 'include_original': True},
                'background/furniture/visitor_armchair': {'group': None, 'include_original': True}},
 'workspace': {'workspace/executive_desk': {'group': None, 'include_original': True}}}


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
    )),
))
