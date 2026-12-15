# Watering scene sources

[Asset notes](../README.md#water_plant) · [Project credits](../../../ASSET_CREDITS.md)

## Plants and soil

The [target plant](core/plant/asset.usda), [snake plant](core/snake_plant/asset.usda)
and [succulent](core/succulent_rosette/asset.usda) share the following soil
maps. DexJoCo2 contributors made the leaf meshes, pots, perlite and foliage maps.
Amal Kumar supplied [Farm Soil](https://polyhaven.com/a/farm_soil) through
Poly Haven under [CC0](https://polyhaven.com/license).

| Local map | Original MD5 |
| --- | --- |
| [soil_basecolor.jpg](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/farm_soil/farm_soil_diff_1k.jpg) | `29fad1e29469e644759032c3ade249fa` |
| [soil_normal.jpg](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/farm_soil/farm_soil_nor_gl_1k.jpg) | `e0afe5e537ed2869ddd4d0cfe1b529b5` |
| [soil_roughness.jpg](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/farm_soil/farm_soil_rough_1k.jpg) | `e671f4453ea99fb209d53ded77e7f82b` |

## Table

The [table](environment/workspace/table/asset.usda) uses the 2K base color,
OpenGL normal and roughness maps from [Wood Table 001](https://polyhaven.com/a/wood_table_001)
by Dimitrios Savva and Rico Cilliers, available under [CC0](https://polyhaven.com/license).
Each face has independent UVs in meters and planar corner normals.

| Local map | Original MD5 |
| --- | --- |
| [wood_basecolor.jpg](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/wood_table_001/wood_table_001_diff_2k.jpg) | `a36483628b915dabf82961ab2a62a85c` |
| [wood_normal.jpg](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/wood_table_001/wood_table_001_nor_gl_2k.jpg) | `50dbc9fe086df00f6bce819eae6091d1` |
| [wood_roughness.jpg](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/wood_table_001/wood_table_001_rough_2k.jpg) | `a291ec6bc35b9827175cdd1592c62e03` |

## Sprayer

The project supplied the geometry and label for the [sprayer](core/spray_bottle/asset.usda).
A [200 mL bottle](https://megawiseindustries.com/products/200ml-trigger-spray-plastic-bottle)
informed the shape of the reservoir. The [Tolco Model 320](https://tolcocorp.com/wp-content/uploads/110624-ProdGuide22-to-email.pdf#page=6)
informed the long lever and rear hand support. Dimensions match the simulated hand
and bottle neck.

The sprayer builder
regenerates the meshes, label, maps, mass properties, collision hulls and closed
tactile surfaces. Label generation uses Pillow and DejaVu Sans and Serif.
The default finish uses the printed label. Alternate finishes share the reservoir UVs.
The composed model supplies the nozzle frame and guide geometry.
