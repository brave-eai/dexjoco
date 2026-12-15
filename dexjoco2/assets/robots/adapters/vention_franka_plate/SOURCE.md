# Vention Franka mounting plate

The original STEP file `ST-RB-013-0001.STEP` comes from
[Vention](https://vention.com/parts/franka-robotics-mounting-plate-487).
See [credits and terms](../../../../ASSET_CREDITS.md).
[Conversion metadata](conversion.json) records the source digest and transform.
The [visual model](visual.usdc) preserves the plate, two locating pins and CAD colors in meters, Z up.

The 225 × 255 mm plate is 11.25 mm thick. The pins extend another 5 mm.
[Collision](mount.usda) uses one static box, filling the holes and omitting the pins.
The [pedestal assembly](../../bases/vention_pedestal_585/franka_mount.usda)
sets orientation and offsets. Its support plane is 596.25 mm above ground.
