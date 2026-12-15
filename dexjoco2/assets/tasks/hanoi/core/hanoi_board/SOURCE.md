# Hanoi board and post appearance

The board and posts form one free rigid body. Adjacent post centers are 190 mm
apart. The board builder
uses a density of 710 kg/m³ for the five solid volumes. The nominal combined mass
is 2.302 kg. `sourceGeometrySignature` identifies the original `hanoi_adapter.xml`
geometry before adjustment of the posts.

Post side PBR textures are ambientCG **Wood049**, 1K JPG:

- Source: https://ambientcg.com/a/Wood049
- Download: https://ambientcg.com/get?file=Wood049_1K-JPG.zip
- License: **CC0 1.0 Universal**, https://ambientcg.com/license
- Retrieved: 2026-10-22
- `oak_basecolor.jpg`: original `Wood049_1K-JPG_Color.jpg`.
- `oak_roughness.jpg`: original `Wood049_1K-JPG_Roughness.jpg`.
- `oak_normal_gl.jpg`: original `Wood049_1K-JPG_NormalGL.jpg`.

The shader remaps roughness to 0.4–0.7 and attenuates normal-map XY to 18%
for sanded, satin wood. UV grain follows the post axis with different offsets per
post. The UV layout is retained during axial shortening, with no longitudinal
repetition on a post.
`oak_endgrain_basecolor.png` is generated locally, used only on the cut end faces.

Post visual meshes have 96 radial segments. Their visual and collision meshes
are shortened axially to two thirds of their original length: 120 mm above the
board, with 16 mm diameter. The post base remains at board-local Z=36 mm;
centers are at Z=96 mm and tops at Z=156 mm. Rounded visual edges have 0.6 mm
radial and 0.4 mm axial radii, with inverse-transpose transformed normals.
The existing base geometry and texture are retained.

The two base visual meshes use geometric face normals rather than the imported
diagonal corner normals, removing RTX shadow-terminator black spots on the flat
wood surfaces. This changes only shading; points, topology and collisions remain.

The three post collision materials use static/dynamic friction 0.15/0.10 with
min combining, an estimate for smooth waxed wood. The base retains 0.5/0.35 with average combining. Min takes
precedence over the disk's average mode: both post–disk and post–fingertip
contact have baseline coefficients 0.15/0.10. The disk coefficients remain
above the post coefficients throughout their ±10% randomization range, so the
post–disk pair stays at 0.15/0.10. These settings do not imply a
measured coefficient for a particular wax or wood species.
