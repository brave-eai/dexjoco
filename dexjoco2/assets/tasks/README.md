# Task assets

[Asset setup](../README.md) · [Check assets](../../examples/README.md#check-assets) · [Credits and licenses](../../ASSET_CREDITS.md)

Select a task ID for object layers and design notes. The goal links to the
success and failure conditions. Open the scene to see the objects, robot and
environment together. The settings file defines placement, physical properties
and appearance choices.

| Task ID | Goal | Scene | Settings |
| --- | --- | --- | --- |
| [childproof_bottle](#childproof_bottle) | [Open a child-resistant bottle](../../src/dexjoco2/tasks/README.md#childproof_bottle) | [USD](../../src/dexjoco2/tasks/childproof_bottle/scene.usda) | [Randomization](../../src/dexjoco2/tasks/childproof_bottle/randomization.py) |
| [insert_usb](#insert_usb) | [Insert a USB drive](../../src/dexjoco2/tasks/README.md#insert_usb) | [USD](../../src/dexjoco2/tasks/insert_usb/scene.usda) | [Randomization](../../src/dexjoco2/tasks/insert_usb/randomization.py) |
| [safe_unlocking](#safe_unlocking) | [Unlock the safe](../../src/dexjoco2/tasks/README.md#safe_unlocking) | [USD](../../src/dexjoco2/tasks/safe_unlocking/scene.usda) | [Randomization](../../src/dexjoco2/tasks/safe_unlocking/randomization.py) |
| [cabinet_retrieval](#cabinet_retrieval) | [Retrieve the corn](../../src/dexjoco2/tasks/README.md#cabinet_retrieval) | [USD](../../src/dexjoco2/tasks/cabinet_retrieval/scene.usda) | [Randomization](../../src/dexjoco2/tasks/cabinet_retrieval/randomization.py) |
| [card_swiping](#card_swiping) | [Swipe a bank card](../../src/dexjoco2/tasks/README.md#card_swiping) | [USD](../../src/dexjoco2/tasks/card_swiping/scene.usda) | [Randomization](../../src/dexjoco2/tasks/card_swiping/randomization.py) |
| [pipette_transfer](#pipette_transfer) | [Transfer liquid](../../src/dexjoco2/tasks/README.md#pipette_transfer) | [USD](../../src/dexjoco2/tasks/pipette_transfer/scene.usda) | [Randomization](../../src/dexjoco2/tasks/pipette_transfer/randomization.py) |
| [power_screwdriving](#power_screwdriving) | [Drive a screw](../../src/dexjoco2/tasks/README.md#power_screwdriving) | [USD](../../src/dexjoco2/tasks/power_screwdriving/scene.usda) | [Randomization](../../src/dexjoco2/tasks/power_screwdriving/randomization.py) |
| [assembly](#assembly) | [Fit a peg into a socket](../../src/dexjoco2/tasks/README.md#assembly) | [USD](../../src/dexjoco2/tasks/assembly/scene.usda) | [Randomization](../../src/dexjoco2/tasks/assembly/randomization.py) |
| [click_mouse](#click_mouse) | [Move and click the mouse](../../src/dexjoco2/tasks/README.md#click_mouse) | [USD](../../src/dexjoco2/tasks/click_mouse/scene.usda) | [Randomization](../../src/dexjoco2/tasks/click_mouse/randomization.py) |
| [fold_glasses](#fold_glasses) | [Fold and store glasses](../../src/dexjoco2/tasks/README.md#fold_glasses) | [USD](../../src/dexjoco2/tasks/fold_glasses/scene.usda) | [Randomization](../../src/dexjoco2/tasks/fold_glasses/randomization.py) |
| [hammer_nail](#hammer_nail) | [Hammer a nail](../../src/dexjoco2/tasks/README.md#hammer_nail) | [USD](../../src/dexjoco2/tasks/hammer_nail/scene.usda) | [Randomization](../../src/dexjoco2/tasks/hammer_nail/randomization.py) |
| [hanoi](#hanoi) | [Stack the Hanoi disks](../../src/dexjoco2/tasks/README.md#hanoi) | [USD](../../src/dexjoco2/tasks/hanoi/scene.usda) | [Randomization](../../src/dexjoco2/tasks/hanoi/randomization.py) |
| [microwave_cook](#microwave_cook) | [Load and start the microwave](../../src/dexjoco2/tasks/README.md#microwave_cook) | [USD](../../src/dexjoco2/tasks/microwave_cook/scene.usda) | [Randomization](../../src/dexjoco2/tasks/microwave_cook/randomization.py) |
| [photograph](#photograph) | [Photograph the statue](../../src/dexjoco2/tasks/README.md#photograph) | [USD](../../src/dexjoco2/tasks/photograph/scene.usda) | [Randomization](../../src/dexjoco2/tasks/photograph/randomization.py) |
| [pick_bucket](#pick_bucket) | [Lift the loaded basket](../../src/dexjoco2/tasks/README.md#pick_bucket) | [USD](../../src/dexjoco2/tasks/pick_bucket/scene.usda) | [Randomization](../../src/dexjoco2/tasks/pick_bucket/randomization.py) |
| [weigh_boxes](#weigh_boxes) | [Discard the empty box](../../src/dexjoco2/tasks/README.md#weigh_boxes) | [USD](../../src/dexjoco2/tasks/weigh_boxes/scene.usda) | [Randomization](../../src/dexjoco2/tasks/weigh_boxes/randomization.py) |
| [unlock_phone](#unlock_phone) | [Unlock the phone](../../src/dexjoco2/tasks/README.md#unlock_phone) | [USD](../../src/dexjoco2/tasks/unlock_phone/scene.usda) | [Randomization](../../src/dexjoco2/tasks/unlock_phone/randomization.py) |
| [water_plant](#water_plant) | [Water the plant](../../src/dexjoco2/tasks/README.md#water_plant) | [USD](../../src/dexjoco2/tasks/water_plant/scene.usda) | [Randomization](../../src/dexjoco2/tasks/water_plant/randomization.py) |

## Object layers

Each object link opens its `asset.usda` entry in the object's local frame.
The list shows each model once, even when the scene uses multiple instances.
Keep display textures alongside the model for runtime screen changes.

| Directory under each task | Contents |
| --- | --- |
| `core/` | Objects and mechanisms used by task logic |
| `environment/workspace/` | Supports, furniture and local props |
| `environment/background/` | Architecture and background assemblies |
| `environment/shared/` | Dependencies shared by layers in this task |

### childproof_bottle

- Objects — [medicine_bottle](childproof_bottle/core/medicine_bottle/asset.usda)
- Workspace — [cashier_counter](childproof_bottle/environment/workspace/cashier_counter/asset.usda), [naphazoline_dropper_bottle_sku_062](childproof_bottle/environment/workspace/checkout_samples/naphazoline_dropper_bottle_sku_062/asset.usda), [petrolatum_wide_jar_sku_049](childproof_bottle/environment/workspace/checkout_samples/petrolatum_wide_jar_sku_049/asset.usda), [sodium_chloride_spray_bottle_sku_066](childproof_bottle/environment/workspace/checkout_samples/sodium_chloride_spray_bottle_sku_066/asset.usda), [vitamin_c_round_bottle_sku_025](childproof_bottle/environment/workspace/checkout_samples/vitamin_c_round_bottle_sku_025/asset.usda)

A pressure clutch and coaxial guide approximate the closure. The guide constrains
tilt and lateral motion until the skirt clears the mouth by 1 mm. Hand pressure includes
axial friction and normal impulses. Pure radial squeezing does not engage the clutch.
Breakaway and sliding torque are 0.04 and 0.025 N·m while engaged.

The bottle has 26 convex thread segments and 28 fixed tablets. The bottle with tablets
weighs 38.4 g and the cap 6 g. The simulated thresholds are engineering choices and
do not establish packaging safety. See the [shelf assembly](childproof_bottle/environment/background/assemblies/medicine_display/asset.usda).

[Packaging design guide](https://www.arthritis.org/getmedia/4d2e6e8b-c7a3-4115-9607-4002a4f1c8a7/ArthritisFoundationChildResistant-FINAL-Interactive.pdf) · [32 mm closure measurements](https://journal.gerontechnology.org/archives/251-253-1-PB.pdf)

### insert_usb

- Objects — [laptop](insert_usb/core/laptop/asset.usda), [usb_flash_drive](insert_usb/core/usb_flash_drive/asset.usda)
- Workspace — [conference_table](insert_usb/environment/workspace/conference_table/asset.usda)

The default guide starts aligning a close plug at 1.5 mm insertion and releases
below 1 mm. Near the end it can assist with up to 1 N over the last 1.5 mm, then
hold with up to 22 N. Backing out by more than 0.35 mm releases the latch.
Use `InsertUSBConfig(insertion_assist=False)` to disable assistance.

`bottom_contact` records physical contact and `contact_duration` records continuous
seating. The six entries in `insertion_guide_state` describe phase, ramp time,
stable time, hold depth, axial mode and deepest assisted insertion. The laptop's
[screen layer](insert_usb/core/laptop/screen.usda) references idle and connected textures.
The close-up outline is separate from the three recorded views.

[USB 2.0 specification](https://www.usb.org/document-library/usb-20-specification)

### safe_unlocking

- Objects — [safe](safe_unlocking/core/safe/asset.usda)
- Workspace — [steel_cabinet](safe_unlocking/environment/workspace/steel_cabinet/asset.usda)

The handle has passive resistance and hard stops. Back-and-forth motion does
not accumulate turns. Keep the arm clear of the moving door. The keypad uses physical
travel in meters. `angle_degrees` measures the handle from its initial orientation.

`task_result.keypad_events` stores accepted key presses at physics-step resolution,
including events before recording. See `failure_code`, `first_violation_step` and
`failure_reasons` for interlock or constraint violations. The key artwork tool
keeps the printed symbols close to the moving caps.

### cabinet_retrieval

- Objects — [apple](cabinet_retrieval/core/apple/asset.usda), [corn](cabinet_retrieval/core/corn/asset.usda), [two_tier_cabinet](cabinet_retrieval/core/two_tier_cabinet/asset.usda)
- Workspace — [cabinet_support](cabinet_retrieval/environment/workspace/cabinet_support/asset.usda), [drawer_cabinet](cabinet_retrieval/environment/workspace/drawer_cabinet/asset.usda)

The door starts fixed at 90°. The nominal counter height is 0.80 m. The upper
opening is 584 mm wide and 214 mm high. The produce swaps slots, with corn oriented
at +45° or −45° according to the slot. Each object also has independent in-plane
offsets of up to 25 mm and yaw of up to 15°.

The [apple scan](cabinet_retrieval/core/apple/source.json) is fitted to the support height and
weighs 180 g. The corn builder
generates geometry and maps. Each object has 128 visibility samples.
`corn_in_region`, `apple_in_region` and `region_duration` describe the visibility test.

[3DApple002](https://ambientcg.com/view?id=3DApple002)

### card_swiping

- Objects — [bank_card](card_swiping/core/bank_card/asset.usda), [pos](card_swiping/core/pos/asset.usda)
- Workspace — [checkout_counter](card_swiping/environment/workspace/checkout_counter/asset.usda)

The 0.76 mm card weighs 5 g. The 0.90 kg POS terminal rests on four rubber feet
and can move. The slot guide and detectors follow the terminal. The straight slot
is 1.60 mm wide and narrows to 1.45 mm at the head. Both entrances flare to 5.15 mm.

After partial entry, the guide aligns the card. At the bottom, alignment within
0.2 mm for 40 ms constrains height and rotation while allowing sliding.
Use `CardSwipingConfig(swipe_assist=False)` to disable the guide. Keep both
`pos_screen_english.png` and `pos_screen_success.png` under `core/pos/textures/`
for the runtime display.

[HID card dimensions](https://www.hidglobal.com/products/ultracard) · [PVC properties](https://www.curbellplastics.com/materials/plastics/pvc/) · [Verifone MX 925 installation](https://verifone.cloud/sites/default/files/inline-files/2024-01/spc132_022_01_a01_mx900_series_installation_guide_4.pdf#page=37)

### pipette_transfer

- Objects — [beaker_reaction](pipette_transfer/core/beaker_reaction/asset.usda), [beaker_source](pipette_transfer/core/beaker_source/asset.usda), [magnetic_stirrer](pipette_transfer/core/magnetic_stirrer/asset.usda), [pipettor](pipette_transfer/core/pipettor/asset.usda), [pipettor_stand](pipette_transfer/core/pipettor_stand/asset.usda)
- Workspace — [instructor_lab_bench](pipette_transfer/environment/workspace/instructor_lab_bench/asset.usda), [teaching_platform](pipette_transfer/environment/workspace/teaching_platform/asset.usda)

Both beaker bottoms are at local z = 4.2 mm. Source and reaction liquid depths
are 60 mm and 30 mm. The tip outlet and a point 52 mm along local +Z determine full
immersion. The volume counter does not change the visual planes, mass or inertia.
The button force, stirring and color change are simulation mechanisms.

The two beakers have independent appearance libraries. Preserve their glass surfaces,
liquid planes, mass and inertia when editing markings.

### power_screwdriving

- Objects — [assembly_fixture](power_screwdriving/core/assembly_fixture/asset.usda), [board_screw](power_screwdriving/core/board_screw/asset.usda), [power_drill](power_screwdriving/core/power_drill/asset.usda)
- Workspace — [workbench](power_screwdriving/environment/workspace/workbench/asset.usda)

A physical spindle motor drives a kinematic feed of 2.5 mm per turn. The 8 mm
board opening uses matching visual and collision geometry. Board-to-screw contact is
filtered. The hand and socket still contact the screw. The mechanism does not model
cutting or load torque. Trigger travel is 6 mm. Drill mass is about 1.098 kg.

The task records board, screw, body, spindle and trigger motion plus commanded
and measured feed and speed. Four background tools move independently.

[Poly Haven Drill 01](https://polyhaven.com/a/Drill_01) · [CC0](https://polyhaven.com/license) · [Wera driver dimensions](https://www.wera.de/en/tools/869-4-m-nutsetters-magnetic/) · [Poly Haven Plywood](https://polyhaven.com/a/plywood)

### assembly

- Objects — [rod](assembly/core/rod/asset.usda), [workpiece](assembly/core/workpiece/asset.usda)
- Workspace — [worktable_assembly](assembly/environment/workspace/worktable_assembly/asset.usda)

The nominal peg is 32 mm in diameter and 100 mm long, with 1 mm chamfers.
Four quarter-cylinder convex pieces approximate its collision surface. Touch queries
use the full visible mesh. `insertion_depth` measures the portion of the centerline
inside the finite bore along the socket axis. The background shelves and conveyor
props use static collision at their settled poses.

See the [mesh and texture credits](assembly/SOURCE.md) and [IndustReal acknowledgment](assembly/industreal/factory-acknowledgments.txt).

### click_mouse

- Objects — [monitor](click_mouse/core/monitor/asset.usda), [mouse](click_mouse/core/mouse/asset.usda), [mousepad](click_mouse/core/mousepad/asset.usda)
- Workspace — [executive_desk](click_mouse/environment/workspace/executive_desk/asset.usda)

Both buttons use 300 N/m return springs, giving 0.60 N at 2 mm travel.
Read left travel from `mouse_joint_position[0]`. The 420 × 320 × 2 mm pad is a
movable rigid body. The placement test follows its current pose. Preserve the
separate top, sliding base and pad edge surfaces when editing collision and touch
geometry. The monitor uses its own wallpaper and display response.

[Omron D2FC switch force](https://components.omron.com/eu-en/system/files/2024-07/datasheet_pdf/B152-E1.pdf) · [AK Rubber neoprene data](https://akrubber.co.uk/wp-content/uploads/2020/02/AKC20-CQ-Neoprene-Data-Sheet-V2-Blue.pdf)

### fold_glasses

- Objects — [glasses](fold_glasses/core/glasses/asset.usda), [glasses_case](fold_glasses/core/glasses_case/asset.usda)
- Workspace — [dresser](fold_glasses/environment/workspace/dresser/asset.usda)

The [glasses](fold_glasses/core/glasses/SOURCE.md) use independent hinges and transparent
lenses. The case lid has stable open and closed positions from a distance spring.
`glasses_com_in_case` uses the measured body masses and current case frame.
`glasses_bounds_in_case` stores minimum and maximum visible coordinates in meters.
The dresser uses a shared roughness map even with base appearances.

### hammer_nail

- Objects — [board](hammer_nail/core/board/asset.usda), [hammer](hammer_nail/core/hammer/asset.usda), [nail](hammer_nail/core/nail/asset.usda)
- Workspace — [workbench](hammer_nail/environment/workspace/workbench/asset.usda)

Three solid collision pieces form the board. The nail follows a guided joint and
only the nail-to-board pair is filtered. Any part of the hammer may drive the nail.
The striking-face normal force is recorded separately from total inward impulse.
`task_result.nail_events` includes contact intervals, peak loads, impulses and first
violation evidence. These intervals do not count individual swings.

### hanoi

- Objects — [hanoi_board](hanoi/core/hanoi_board/asset.usda), [large_disk](hanoi/core/large_disk/asset.usda), [medium_disk](hanoi/core/medium_disk/asset.usda), [small_disk](hanoi/core/small_disk/asset.usda)
- Workspace — [table](hanoi/environment/workspace/table/asset.usda)

The board and three posts form one free rigid body. Post centers are 190 mm apart.
The bore test allows 0.5 mm radial contact tolerance. Reset moves the set together
by up to 30 mm on each horizontal axis and 5° yaw. Disk appearances share a choice.
The board samples independently. See [disk design](hanoi/SOURCE.md) and
[board and post materials](hanoi/core/hanoi_board/SOURCE.md).

[European beech](https://www.wood-database.com/european-beech/)

### microwave_cook

- Objects — [bun](microwave_cook/core/bun/asset.usda), [food_tongs](microwave_cook/core/food_tongs/asset.usda), [microwave](microwave_cook/core/microwave/asset.usda), [plate](microwave_cook/core/plate/asset.usda), [target_plate](microwave_cook/core/target_plate/asset.usda)
- Workspace — [island](microwave_cook/environment/workspace/island/asset.usda)

Use the dark silicone pads to squeeze the 24 cm spring tongs. They start at
26° opening. The source plate is 18 cm across and the receiving plate is 42 cm.
The receiving plate's rim can support the bun. Native contact checks work with
tactile sensing disabled. The door detent provides 4 N·m when closed and fades to
zero at 4°.

`failure_code` distinguishes a bun resting outside the plates (1), floor contact
by the tongs (2) and prolonged contact with another object (3).

#### Start button

The 36 × 22 mm cap projects 1.2 mm from the panel, leaving 0.4 mm at full
travel. A thin plastic bezel surrounds the cap. The stem sits inside the panel.
[Mass properties](microwave_cook/core/microwave/button_mass_properties.json) use the closed cap and stem
meshes with an assumed ABS density of 1050 kg/m³.

A spring of 2000 N/m, damping of 3 N·s/m and a −0.5 mm drive target produce
about 1 N of preload. Trigger and release depths are 0.45 and 0.15 mm.
Estimated static resistance is 1.9 N at trigger and 2.6 N at full travel.
These simulation settings use the native contact and joint solver at 120 Hz.

[Steamed bun references](microwave_cook/SOURCE.md) · [Tongs and receiving plate](microwave_cook/core/food_tongs/SOURCE.md) · [Panasonic NN-CS89LB](https://www.panasonic.com/uk/consumer/home-appliances/microwaves/combination-microwaves/nn-cs89lbbpq.html)

### photograph

- Objects — [camera](photograph/core/camera/asset.usda), [thinker_statue](photograph/core/thinker_statue/asset.usda)
- Workspace — [robot_desk](photograph/environment/workspace/robot_desk/asset.usda)

The camera starts resting on its lens. When the front rim faces the desk and
fits within its bounds, the view is black up to 2 mm from the surface and returns
to normal by 15 mm. This approximation models desk occlusion only.

The shutter has 1.5 mm travel, 0.3 N preload, 1200 N/m stiffness and 2.5 N·s/m
damping. The orange outline follows the shutter during capture. It can appear
in RGB recorded online and is absent in standard replay.

[Camera dimensions and shutter](photograph/core/camera/SOURCE.md)

### pick_bucket

- Objects — [basket](pick_bucket/core/basket/asset.usda), [soda](pick_bucket/core/soda/asset.usda)
- Workspace — [checkout_counter](pick_bucket/environment/workspace/checkout_counter/asset.usda)

The four reference points are (±0.165, ±0.099, 0) m in the basket frame,
ordered (−,−), (−,+), (+,−), (+,+). The independent tests exclude merely tipping
the basket. Both layouts use the same ego view with a 37° vertical field of view.
The handle and basket have separate dynamics.

[Basket, drink and store sources](pick_bucket/SOURCE.md) · [LyondellBasell polypropylene guide](https://www-old.lyondellbasell.com/492c50/globalassets/documents/polymers-technical-literature/profax-moplen_polypropylene_primer.pdf) · [Cambridge dry friction](https://assets.cambridge.org/97811070/06232/excerpt/9781107006232_excerpt.pdf)

### weigh_boxes

- Objects — [desktop_bin](weigh_boxes/core/desktop_bin/asset.usda), [screw_box](weigh_boxes/core/screw_box/asset.usda)
- Workspace — [repair_bench](weigh_boxes/environment/workspace/repair_bench/asset.usda)

The same opaque box model appears twice, with nominal masses of 60 g and 300 g.
Both boxes share one appearance sample. The bin samples separately. The recording
orders boxes by increasing initial world X, followed by the bin.

### unlock_phone

- Objects — [ipad](unlock_phone/core/ipad/asset.usda), [ipad_stand](unlock_phone/core/ipad_stand/asset.usda)
- Workspace — [service_counter](unlock_phone/environment/workspace/service_counter/asset.usda)

The USD names `ipad` and `ipad_stand` refer to the phone and its support.
The phone measures 159.9 × 76.7 × 8.25 mm and weighs 221 g. Each key has a
10 mm square target. Keep the default and variant display textures available
to the runtime.

[iPhone 15 Pro Max dimensions](https://support.apple.com/en-ie/111828)

### water_plant

- Objects — [plant](water_plant/core/plant/asset.usda), [snake_plant](water_plant/core/snake_plant/asset.usda), [spray_bottle](water_plant/core/spray_bottle/asset.usda), [succulent_rosette](water_plant/core/succulent_rosette/asset.usda)
- Workspace — [table](water_plant/environment/workspace/table/asset.usda)

The pump sprays when the trigger passes 13° and moves deeper than any previous
point in the stroke at ≥2°/s. Holding or returning stops the flow. Release to ≤6° to
reset. The moving target cylinder extends from the soil to the highest leaf.
The orange aiming line turns green on target. These guides appear only in the
operator viewport.

Mist droplets have no collision. `mist_packets` supplies the recent emissions for
state replay, including reverse viewing.

#### Fine mist sprayer

The model uses an amber PET bottle, a polypropylene pump and a long trigger.
Only the trigger rotates about local X. The collar, pump rod and side button
are fixed. Dimensions, mass and spring settings are simulation estimates.

| Component | Parameters |
| --- | --- |
| Bottle | 132 mm high, about 54 mm wide |
| Pump | 109.7 × 30.6 mm with a pivot 161 mm above the base and a 21 mm rear palm rest |
| Trigger | 70.5 mm span, 21.2 mm wide, clearance from 27.8 mm at rest to about 5.9 mm |
| Mass | 251.1 g total including a 7.21 g trigger and 191 mL of fixed water |
| Return | 0–25° travel, −7° spring rest angle, 0.24 N·m/rad stiffness and 0.040 N·m·s/rad damping with a shared ±10% multiplier |
| Pump load | Damping ramps up over 13–14.5° to an additional 1.00 N·m·s/rad on inward motion. The torque limit rises from 0.35 to 0.88 N·m. |
| Collision | Segmented bottle, 18 trigger hulls and eight convex nozzle rim pieces around the recess |
| Mist | Local +Y, 300 mm reach, 170 mm diameter at 150 mm |

##### Force reference

A [pump test in Figure 10](https://patents.google.com/patent/EP2569093B1/en)
reported a peak of 20.6 N at a 40 mm lever arm. This provided a scale for tuning.
A separate simulation held the body fixed and pressed along −Y with a 60 g
spherical probe 39 mm below the pivot. The drive used 7000 N/m and 20 N·s/m.

| Probe speed | At 0.1° | At 3° | First spray | Peak |
| --- | ---: | ---: | ---: | ---: |
| 10.1 mm/s | 1.0 N | 1.5 N | 2.7 N | 9.8 N |
| 20.4 mm/s | 1.2 N | 1.7 N | 3.0 N | 14.5 N |
| 76.6 mm/s | 2.2 N | 3.2 N | 4.7 N | 21.9 N |

After probe withdrawal near 20.2°, the trigger returned to 6° within 0.125 s
and 3° within about 0.167 s at all three speeds. Return motion stops the spray.

[Sprayer, plant and table sources](water_plant/SOURCE.md) · [Aptar MTS](https://aptar.com/en-us/products/mts-mini-trigger-spray) · [Lindner spray head](https://www.lindner-kunststoffprodukte.de/wp-content/uploads/2017/12/Lindner_Minitrigger_TS-033.pdf) · [Canyon CHS-3A spray pattern](https://www.canyoneurope.com/products/chs-3a/)
