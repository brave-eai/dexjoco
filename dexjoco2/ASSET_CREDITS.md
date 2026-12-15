# DexJoCo2 asset credits and licenses

DexJoCo2 contributors created and adapted models, materials and textures, assembled
the task scenes and integrated the [assets](assets/) into the simulation.

The following credits identify third-party sources. Their respective licenses,
copyright notices and acknowledgments apply to the materials they supplied.

## Robots and tactile assets

| Asset | Author or provider and source | Licenses and references |
| --- | --- | --- |
| [Franka Panda](assets/robots/arms/franka_panda/SOURCE.md) | NVIDIA, [Isaac Sim 5.1 asset pack](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html), `Isaac/IsaacLab/Robots/FrankaEmika/`. The assembly disables the stock gripper. | [NVIDIA additional software and materials terms](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/license-isaac-sim-additional.html). |
| Sharpa Wave 1.3 hands | Sharpa Group, [v4.0.0](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/86c51ae27185bafc5c45c7aaa93f7b5a96e035c6). Local layers adjust collision filtering and disable unused visual nodes. | Apache-2.0. [Left license](assets/robots/hands/sharpa_wave_left_with_flange/usd/LICENSE) and [right license](assets/robots/hands/sharpa_wave_right_with_flange/usd/LICENSE). |
| [Type B wrist and flange](assets/robots/adapters/mount_b/SOURCE.md) | Sharpa Group. The converted meshes match the Wave 1.4 source meshes in the release above. | [Wave 1.4 source meshes](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/86c51ae27185bafc5c45c7aaa93f7b5a96e035c6/wave1.4/right_sharpa_wave/meshes). |
| Tactile sampling maps | Sharpa Group, [Sharpa TacMap](https://github.com/sharpa-robotics/sharpa-tacmap/tree/e4f8827407e15625368ef0b9cf5a72c44304e16b). DexJoCo2 computes [finger bounds](assets/robots/hands/tacmap_li/manifest.json) from the hand geometry and sampling maps. | [Apache-2.0](assets/robots/hands/sharpa_wave_right_with_flange/tactilesensor_map/LICENSE) with [Isaac Lab BSD-3-Clause notice](assets/robots/hands/sharpa_wave_right_with_flange/tactilesensor_map/NOTICE). See the [sensor code provenance](src/dexjoco2/sensors/tacmap_sensor/SOURCE.md). |
| [Rethink mount](assets/robots/bases/rethink_mount/SOURCE.md) | Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab, [robosuite](https://github.com/ARISE-Initiative/robosuite/tree/824ac14cefcfb7ec125fe5eb2e0bad7364466154/robosuite/models/assets/bases). Converted from XML and STL to USD. | [MIT and accompanying MuJoCo notice](assets/robots/bases/rethink_mount/LICENSE). |
| Vention pedestal and Franka mounting plate | Vention product pages for [ST-RB-033-0585__2](https://vention.com/parts/heavy-duty-cobot-pedestal-585-mm-2285) and [ST-RB-013-0001](https://vention.com/parts/franka-robotics-mounting-plate-487). STEP conversion produces visual meshes and simplified collision boxes. | [Vention terms](https://vention.com/terms-of-use). |

## Task models and materials

NVIDIA Corporation supplied the [IndustReal peg and hole meshes](assets/tasks/assembly/SOURCE.md)
used in `assembly`. The project doubled their linear dimensions and adjusted their origins.
See the [BSD-3-Clause license](assets/tasks/assembly/industreal/LICENSE.txt) and
[asset acknowledgments](assets/tasks/assembly/industreal/factory-acknowledgments.txt).
NVIDIA MDL shader modules carry their own copyright and redistribution terms in their file headers.

### Poly Haven

[Poly Haven assets](https://polyhaven.com/license) are released under CC0 1.0.
See the [watering scene sources](assets/tasks/water_plant/SOURCE.md) for the
soil and table texture downloads and checksums.

| Author(s) | Source assets |
| --- | --- |
| Fernando Quinn | [Drill 01](https://polyhaven.com/a/Drill_01) |
| James Ray Cock | [Wooden Hammer 01](https://polyhaven.com/a/wooden_hammer_01) |
| BKS | [Screwdrivers 02](https://polyhaven.com/a/screwdrivers_02) |
| Konrad Szałankiewicz | [Handsaw Wood](https://polyhaven.com/a/handsaw_wood) |
| Amal Kumar | [Farm Soil](https://polyhaven.com/a/farm_soil), [Painted Plaster Wall](https://polyhaven.com/a/painted_plaster_wall) and [White Stucco](https://polyhaven.com/a/white_stucco) |
| Rob Tuytel | [Blue Metal Plate](https://polyhaven.com/a/blue_metal_plate) and [Plywood](https://polyhaven.com/a/plywood) |
| Dimitrios Savva | [Hangar Concrete Floor](https://polyhaven.com/a/hangar_concrete_floor) |
| Dimitrios Savva and Dario Barresi | [Plank Flooring 02](https://polyhaven.com/a/plank_flooring_02) |
| Dimitrios Savva and Rico Cilliers | [Wood Table 001](https://polyhaven.com/a/wood_table_001) |
| Charlotte Baglioni | [Rubberized Track](https://polyhaven.com/a/rubberized_track) |
| Charlotte Baglioni and Rico Cilliers | [Wooden Floor 01](https://polyhaven.com/a/wooden_floor_01) and [Wooden Floor 02](https://polyhaven.com/a/wooden_floor_02) |
| Jenelle van Heerden | [Oak Veneer 01](https://polyhaven.com/a/oak_veneer_01) |

### ambientCG

[ambientCG](https://docs.ambientcg.com/license/) provides these assets under CC0 1.0.
The [3DApple002 source record](assets/tasks/cabinet_retrieval/core/apple/source.json)
credits Lennart Demes and describes the scan adjustments.

| Use | Source IDs |
| --- | --- |
| Shared environment surfaces | [Granite002A](https://ambientcg.com/a/Granite002A), [Marble009](https://ambientcg.com/a/Marble009), [Plaster002](https://ambientcg.com/a/Plaster002), Marble012, Marble014, Marble016, Marble024, Marble026, Terrazzo001, Wood049, Wood051, Wood058, Wood068, Wood090A, Wood092 and Wood096 |
| Kitchen, workshop and assembly surfaces | Metal009, Metal032, Metal049A, Plastic001, Plastic018B and Cardboard004 |

See the [shared material catalog](assets/environment/shared/materials/) and [source records](assets/environment/shared/sources/) for details.
