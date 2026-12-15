# Sharpa Wave1.3 right hand

[hand.usda](hand.usda) exposes `/Right_Sharpa_Wave`.
The unmodified `usd/` files come from `wave1.3/right_sharpa_wave/` in
[Sharpa v4.0.0](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)
at `86c51ae27185bafc5c45c7aaa93f7b5a96e035c6`. See [LICENSE](usd/LICENSE).

The wrapper removes instancing from collision subtrees, fixes collision filter
paths and disables five empty fingertip visuals. [wave.usda](wave.usda)
selects the [PhysX payload](physics.usda) that clears the five unresolved
internal references in their original layer stack. The visible pads are meshes
on the elastomer links. The fingertip bodies, joint drives and mass properties
remain intact. The [B mount](../../adapters/mount_b/SOURCE.md)
supplies the wrist and flange visuals and one flange hull. Only the assembled
robot adds estimated bracket and screw mass to the flange.

All 27 original colliders use `contactOffset=0.0002` m and `restOffset=0` m.
The zero rest offset avoids moving the contact reference further inside the
recessed fingertip hulls. The upstream setting is −0.0001 m. The meshes and
convex approximations are unchanged.

The `right_pinky_MC` center of mass retains the upstream negative Z coordinate.

## Tactile sampling and contact

The six [sampling files](tactilesensor_map/) come from
[sharpa-tacmap](https://github.com/sharpa-robotics/sharpa-tacmap)
at `e4f8827407e15625368ef0b9cf5a72c44304e16b`.
See [LICENSE](tactilesensor_map/LICENSE) and [NOTICE](tactilesensor_map/NOTICE).
Sensing uses TH point/normal and 4F point/normal_origin. Visualization also
uses 4F point/normal.

The five pads use the [compliant material](../sharpa_elastomer_material.usda)
with stiffness 280 N/m and damping 20 N·s/m from TacMap's `env_cfg.py`,
friction 0.5 and zero restitution. These are contact parameters. The total force
depends on geometry, contact count and speed. The material remains active
when tactile output is disabled. Leave the rest of the fingers rigid and avoid
overriding pad materials at scene level. Changing these parameters can alter
action replay trajectories and outcomes.
