# Robot assets

The task scene positions a configuration. The configuration composes side-specific
assemblies, which specify mounts, fixed joints and the shared ready pose.
[Ready-state layers](states/franka_sharpa_ready/) require their parent assembly.

| Entry | Purpose |
| --- | --- |
| [Dual Vention configuration](configurations/dual_vention_585/robot.usda) | Task robot with 0.8 m base spacing |
| Vention [left](assemblies/franka_sharpa_left_with_vention_585/robot.usda) and [right](assemblies/franka_sharpa_right_with_vention_585/robot.usda) | Floor origin, arm mounting plane 596.25 mm above ground |
| Rethink [dual](configurations/dual/robot.usda), [left](configurations/single_left/robot.usda) and [right](configurations/single_right/robot.usda) | Fixed [Rethink mount](bases/rethink_mount/SOURCE.md) |

The [Panda](arms/franka_panda/SOURCE.md) uses a [pedestal](bases/vention_pedestal_585/SOURCE.md)
and [mounting plate](adapters/vention_franka_plate/SOURCE.md) in the task scenes.
Initial joint states use radians and rad/s. USD angular drives use degrees and
degrees/s. When changing initial angles, update the local rigid transforms.
When moving assemblies in an editor, update world joint anchors too. At runtime
the session layer updates those anchors.

## Wrist and cameras

The [L bracket](adapters/adapter_l.usda) has [two collision pieces](adapters/hand_mount_collisions.usda).
The [B mount](adapters/mount_b/SOURCE.md) contributes one flange hull. All three
belong to the existing flange body. [Assembly dynamics](adapters/hand_mount_dynamics.usda)
include the estimated bracket and fastener masses. Standalone hands retain the
16 g flange.

[Camera settings](../../src/dexjoco2/simulation/cameras.toml) configure the wrist
views under `panda_link7/CollectionCamera` and the task view at `/World/Cameras/ego`.

## Tactile maps

The [left](hands/sharpa_wave_left_with_flange/SOURCE.md) and
[right](hands/sharpa_wave_right_with_flange/SOURCE.md) hands share the
[TacMap sampling files](hands/sharpa_wave_right_with_flange/tactilesensor_map/).
The [finger bounds](hands/tacmap_li/manifest.json) constrain the tactile geometry.
The pads use a [compliant material](hands/sharpa_elastomer_material.usda) even
when sensor output is disabled. The hand collision offsets are 0.2 mm for contact
and 0 mm at rest. Keep these settings when composing a task.

See [collection settings](../../docs/collection.md#filters-and-tactile-feedback) and
[asset credits](../../ASSET_CREDITS.md).
