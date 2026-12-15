# Assembly sources

The room geometry, clock face, warning signs and carton labels were built for this scene.
Open each object's `asset.usda` to edit its composition. Large arrays live in local mesh layers.

## Surface materials

| Use | Source |
| --- | --- |
| Floor | [Poly Haven / hangar_concrete_floor](https://polyhaven.com/a/hangar_concrete_floor) |
| Wall plaster | [Poly Haven / painted_plaster_wall](https://polyhaven.com/a/painted_plaster_wall) |
| Painted metal, guards, racks and packing surfaces (cropped and recolored) | [Poly Haven / blue_metal_plate](https://polyhaven.com/a/blue_metal_plate) |
| Conveyor belt (grayscale remap) | [Poly Haven / rubberized_track](https://polyhaven.com/a/rubberized_track) |
| Bench, crates and spools | [Poly Haven / plywood](https://polyhaven.com/a/plywood) |
| Peg, socket, flanges, rollers and motor | [ambientCG / Metal032](https://ambientcg.com/a/Metal032) |
| Blue bins (color and roughness remap) | [ambientCG / Plastic001](https://ambientcg.com/a/Plastic001) |
| Cartons | [ambientCG / Cardboard004](https://ambientcg.com/a/Cardboard004) |

See [Poly Haven](https://polyhaven.com/license), [ambientCG](https://docs.ambientcg.com/license/),
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) and [author credits](../../../ASSET_CREDITS.md).

## Peg and socket

The [NVIDIA IndustReal meshes](https://github.com/isaac-sim/IsaacGymEnvs/tree/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/assets/industreal/mesh/industreal_pegs)
were scaled to twice their linear dimensions in meters. The origins are the peg
center and socket base center. Mass and inertia use the scaled solids at 8000 kg/m³.
Both parts use Metal032 and machining normals. Appearance variants share geometry.
See the [license](industreal/LICENSE.txt) and [acknowledgments](industreal/factory-acknowledgments.txt).

| Original OBJ | SHA-256 |
| --- | --- |
| `industreal_round_peg_16mm.obj` | `0127a64576711afdb74db0dcfd122711d7433300f6fd8db17b9c1c7493377379` |
| `industreal_tray_insert_round_peg_16mm.obj` | `35393e244ca01a34130df86f3fae3f0489fdedc93b674e3adf23c2d94bc40af1` |
