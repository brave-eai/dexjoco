# Sharpa Wave1.3 left hand

[hand.usda](hand.usda) exposes `/Left_Sharpa_Wave`.
The unmodified `usd/` files come from `wave1.3/left_sharpa_wave/` in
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

Both hands use the [same sampling maps](../sharpa_wave_right_with_flange/SOURCE.md)
and [pad material](../sharpa_elastomer_material.usda). The TH and 4F sampling
geometry matches across hands. Dynamics remain side-specific.
