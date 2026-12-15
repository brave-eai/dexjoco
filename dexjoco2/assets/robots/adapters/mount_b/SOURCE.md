# B mount for Wave1.3

[visuals.usdc](visuals.usdc) contains `/MountB/flange_B` and `/MountB/wrist_B`.
The STL inputs match `wave1.4/right_sharpa_wave/meshes/{flange_B,wrist_B}.STL`
from [Sharpa v4.0.0](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)
at `86c51ae27185bafc5c45c7aaa93f7b5a96e035c6` byte for byte.
Each mesh stores `source_sha256` and preserves metric vertices, triangles and normals.
Both hands reference these visuals. [Flange collision](flange_collision.usda)
uses a single convex hull with a 64-vertex limit and fills the mounting holes.

## Model comparison

The [Wave1.3](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/blob/86c51ae27185bafc5c45c7aaa93f7b5a96e035c6/wave1.3/right_sharpa_wave/right_sharpa_wave_with_flange.urdf)
and [Wave1.4](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/blob/86c51ae27185bafc5c45c7aaa93f7b5a96e035c6/wave1.4/right_sharpa_wave/right_sharpa_wave_with_flange.urdf)
URDFs default to A and B respectively. Both sides share matching palm geometry,
wrist collision meshes, flange and wrist mass properties, and fixed-joint rotations.
The flange-to-wrist and wrist-to-palm Z offsets are 0.5 and 29 mm.
Standalone masses are 16 and 50.5 g. See [comparison results](compatibility.json).

This comparison applies to simulation geometry only. For physical interfaces,
consult [Sharpa OpenCAD](https://github.com/sharpa-robotics/sharpa-opencad-library)
and the [manual](https://sharpa-robotics.github.io/sharpa-docs/).

## Assembled mass

The builder
combines the four-hole L bracket and eight screws with the flange using mesh
volumes and the parallel-axis theorem. The assumed densities are 2700 kg/m³
for aluminum and 7850 kg/m³ for steel. These estimates give 164.35 g for the
bracket and screws and 180.35 g with the flange. See the [calculation](../hand_mount_dynamics.json)
and [USD overlay](../hand_mount_dynamics.usda). Hard mount contacts use friction
0.5, zero restitution, 0.2 mm contact offset and zero rest offset.
