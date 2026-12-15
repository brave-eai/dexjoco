# Hanoi disk design references

The three disks are original generated meshes, inspired by real wooden Tower of
Hanoi toys: flat circular disks with a central bore and
three wooden posts on a rectangular base. The scene retains three painted disks
with one disk initially centered on each post. A larger disk resting on a smaller disk ends the episode.

Reference consulted on 2026-10-22:

- SiamMandalay, **Pagoda / Tower of Hanoi**:
  https://www.siammandalay.com/products/pagoda
  Manufacturer description identifies handcrafted wooden rings moved between pegs.
  Found using the manufacturer's product search for “hanoi”.

No reference photographs, merchant meshes or branding are included in the asset.
The disks use generated meshes, convex colliders and private painted-wood
textures. Outer diameters are 77.7 / 88.85 / 100 mm; minimum bore diameter is
24 mm (1.5 × the 16 mm post). All three disks are 30 mm thick, with flat
annular top/bottom faces. Yellow and red disks have equally spaced outer
diameters below the blue disk; bores retain their minimum diameter.
The outer side is cylindrical with a 27 mm high straight gripping
surface. Top and bottom outer edges and bore lips have 1.5 mm × 45° chamfers;
the central bore remains 24 mm across. The visual mesh uses 192 angular segments,
smooth circumferential normals and distinct normals across chamfer boundaries.

Masses retain the previously reduced values for easier handling:
39.739 / 53.662 / 69.489 g, small to large. Inertia is integrated from each
new closed visual mesh at its retained mass; density is no longer fixed at
325 kg/m³ after changing the profile. The body origins are 15 mm above
the asset's bottom plane. The three-disk stack is 90 mm high and fits on the
120 mm posts, leaving 30 mm above the stack. Disks use static/dynamic friction
1.2/1.0 with average combining for improved grip, and 24 convex sectors each.
Each sector has 28 vertices, including five outer samples and two inner samples
at each of the four height sections. The polygonal bore's minimum wall-plane
radius is exactly 12 mm; its vertices lie slightly outside the visual circle.
Collision sectors use `visibility = invisible` and `purpose = guide`; only the
painted visual mesh is rendered, avoiding coplanar grey collision surfaces.
The fingertip material remains 0.5/0.5, producing baseline disk–fingertip
coefficients 0.85/0.75. The smooth post material retains coefficients 0.15/0.10
and uses min combining, producing disk–post coefficients 0.15/0.10. Min takes
precedence over average in PhysX, so the grip increase does not also raise
friction against the posts. Disk–disk coefficients are 1.2/1.0. Per-episode disk
friction randomization still scales the authored disk coefficients by a shared
±10% multiplier. Disk position/velocity solver iterations are 64/16 to settle
the higher-friction multi-sector contacts without relaxing stack criteria.
Robot hand parameters are unchanged.

Collision bore profiles are authored alongside the geometry. The task reads their
24 wall normals and chamfered bore sections to check full post containment.
Each outer height section of the convex sectors is a regular 96-sided ring.
The recording stores its height and radius, and the side count for each disk.
Projecting these rings into the board frame gives the vertical bounds for the
2 mm board and inter-disk support tolerance.
The root USD stores no alternate
scene layout. Existing board textures have their own
[provenance](core/hanoi_board/SOURCE.md).
