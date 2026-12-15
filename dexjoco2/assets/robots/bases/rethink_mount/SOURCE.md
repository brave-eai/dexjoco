# Rethink fixed mount

The XML, STL and [license](LICENSE) come from
[robosuite v1.5.2](https://github.com/ARISE-Initiative/robosuite/tree/824ac14cefcfb7ec125fe5eb2e0bad7364466154/robosuite/models/assets/bases)
at `824ac14cefcfb7ec125fe5eb2e0bad7364466154`.
[mount.usdc](mount.usdc) preserves the metric mesh, normals and XML colors.
Simplified static collisions cover the controller, feet and column.

The [left](../../assemblies/franka_sharpa_left_with_mount/robot.usda) and
[right](../../assemblies/franka_sharpa_right_with_mount/robot.usda) assemblies
use an origin at (0, 0, 0.924) m and a 0.05 m Panda offset along X.
The visual mesh extends 3.5 mm below the ground and the foot collision ends
11 mm above it. A fixed constraint supports the mount. Wheels have no dynamics.
