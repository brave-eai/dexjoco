# Vention 585 mm pedestal

The original STEP file `ST-RB-033-0585__2.STEP` comes from
[Vention](https://vention.com/parts/heavy-duty-cobot-pedestal-585-mm-2285).
See [credits and terms](../../../../ASSET_CREDITS.md).
The converter maps
Y-up millimeters to Z-up meters as `(x, -z, y) / 1000`.
[Conversion metadata](conversion.json) records hashes, transforms and bounds.

[visual.usdc](visual.usdc) preserves the 405 × 405 × 585 mm outline, 11 solids
and CAD colors. [mount.usda](mount.usda) uses static boxes per solid that fill
small holes, grooves and gaps at slopes.

[franka_mount.usda](franka_mount.usda) positions the pedestal at (−0.006, 0, 0) m,
the [plate](../../adapters/vention_franka_plate/SOURCE.md) at (0.009, 0, 0.585) m
with −90° yaw, and the arm at (0.05, 0, 0.59625) m. The 11.25 mm plate sets the
support height. A world joint fixes the [assembly](../../README.md).
