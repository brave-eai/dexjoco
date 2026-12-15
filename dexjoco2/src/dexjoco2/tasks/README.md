# Task guide

Use the IDs below with the [collection](../../../docs/collection.md) and
[scene preview](../../../examples/README.md) commands. Each goal links to the
default success and failure conditions. A latched failure persists until reset.
Keep watching for violations during the recording tail where indicated.

| Task ID | Goal | Robot mode | Posture | Assets |
| --- | --- | --- | --- | --- |
| `childproof_bottle` | [Open a child-resistant bottle](#childproof_bottle) | `bimanual` | seated | [Layers](../../../assets/tasks/README.md#childproof_bottle) |
| `insert_usb` | [Insert a USB drive](#insert_usb) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#insert_usb) |
| `safe_unlocking` | [Unlock the safe](#safe_unlocking) | `single_right` | standing | [Layers](../../../assets/tasks/README.md#safe_unlocking) |
| `cabinet_retrieval` | [Retrieve the corn](#cabinet_retrieval) | `bimanual` | standing | [Layers](../../../assets/tasks/README.md#cabinet_retrieval) |
| `card_swiping` | [Swipe a bank card](#card_swiping) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#card_swiping) |
| `pipette_transfer` | [Transfer liquid](#pipette_transfer) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#pipette_transfer) |
| `power_screwdriving` | [Drive a screw](#power_screwdriving) | `single_right` | standing | [Layers](../../../assets/tasks/README.md#power_screwdriving) |
| `assembly` | [Fit a peg into a socket](#assembly) | `bimanual` | seated | [Layers](../../../assets/tasks/README.md#assembly) |
| `click_mouse` | [Move and click the mouse](#click_mouse) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#click_mouse) |
| `fold_glasses` | [Fold and store glasses](#fold_glasses) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#fold_glasses) |
| `hammer_nail` | [Hammer a nail](#hammer_nail) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#hammer_nail) |
| `hanoi` | [Stack the Hanoi disks](#hanoi) | `bimanual` | seated | [Layers](../../../assets/tasks/README.md#hanoi) |
| `microwave_cook` | [Load and start the microwave](#microwave_cook) | `bimanual` | seated | [Layers](../../../assets/tasks/README.md#microwave_cook) |
| `photograph` | [Photograph the statue](#photograph) | `bimanual` | seated | [Layers](../../../assets/tasks/README.md#photograph) |
| `pick_bucket` | [Lift the loaded basket](#pick_bucket) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#pick_bucket) |
| `weigh_boxes` | [Discard the empty box](#weigh_boxes) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#weigh_boxes) |
| `unlock_phone` | [Unlock the phone](#unlock_phone) | `bimanual` | seated | [Layers](../../../assets/tasks/README.md#unlock_phone) |
| `water_plant` | [Water the plant](#water_plant) | `single_right` | seated | [Layers](../../../assets/tasks/README.md#water_plant) |

## Success and failure conditions

### childproof_bottle

Stabilize the bottle and apply at least 10 N of net axial pressure to engage the cap.
Keep pressing and turn counterclockwise by 90° as seen from above. The clutch disengages
below 6 N. Reverse motion while engaged reduces progress. Free spinning adds none.
Raise the cap at least 20 mm, clear the mouth and maintain hand contact for 1 s.
Before success, losing the cap can end the attempt. A fall of at least 20 mm after
0.1 s without hand contact, or load-bearing contact with the environment, latches failure.
The hand may release the cap after success.

[Parameters](childproof_bottle/config.py) · [State](childproof_bottle/state.py) · [Environment](childproof_bottle/env.py) · [Scene](childproof_bottle/scene.usda)

### insert_usb

Seat the plug against the bottom of the port and maintain alignment for 1 s.
Depth must be 10.9 ± 0.4 mm with lateral error ≤1 mm, vertical error ≤0.6 mm and
orientation error ≤8°. Initial physical bottom contact is required. Losing the raw
contact signal while still seated preserves the timer. Leaving tolerance resets it.
The notification and the orange port outline are visual feedback only.

[Parameters](insert_usb/config.py) · [State](insert_usb/state.py) · [Environment](insert_usb/env.py) · [Scene](insert_usb/scene.usda)

### safe_unlocking

Enter **12**, confirm and wait for green. Turn the handle a net 90° clockwise
and open the door by at least 30°. Release each key before pressing it again.
Delete removes the last digit. A wrong confirmation clears the input. Moving the locked
door or handle beyond tolerance, exceeding mechanical travel or displacing a key
or hinge can latch failure. Reset to retry.

[Parameters](safe_unlocking/config.py) · [State](safe_unlocking/state.py) · [Environment](safe_unlocking/env.py) · [Scene](safe_unlocking/scene.usda)

### cabinet_retrieval

Make the corn visible in the task's ego view for 1 continuous second. Keep the
apple out of view. Before success, showing the apple or dropping the corn onto the
room floor ends the attempt. A floor contact wins a same-step tie with success.
The task uses surface samples, a camera frustum and occlusion rays. Changing the
output image resolution does not change the recorded decision frustum.

[Parameters](cabinet_retrieval/config.py) · [State](cabinet_retrieval/state.py) · [Environment](cabinet_retrieval/env.py) · [Scene](cabinet_retrieval/scene.usda)

### card_swiping

Swipe in the arrow direction, along local −Y of the terminal. Both card markers
C and D must each cross A before B within one continuous insertion and a shared
4 s window. Leaving the slot clears progress. Backtracking more than 3 mm from
either marker's furthest point also clears progress. Full exit is unnecessary.
A card on the counter can be recovered. If its highest point falls 2 mm below
the counter, failure latches even during the success tail.

[Parameters](card_swiping/config.py) · [State](card_swiping/state.py) · [Environment](card_swiping/env.py) · [Scene](card_swiping/scene.usda)

### pipette_transfer

Press to the first stop (3.5 ± 0.4 mm), immerse the outlet in the source liquid
and release to ≤0.5 mm while submerged to aspirate 200 µL. In the reaction beaker,
hold the outlet above the liquid and below the rim. Press at least 3.1 mm to deliver
198 µL, then at least 7 mm for the remaining 2 µL. Keep the pipette within 30° of
vertical during transfer and allow 2 s for the color change.

Dispensing outside the target, reaching the second stop in the source, fully immersing
the tip before reaction or touching the reaction liquid with a loaded or dispensing tip
before success latches failure.

[Parameters](pipette_transfer/config.py) · [State](pipette_transfer/state.py) · [Environment](pipette_transfer/env.py) · [Scene](pipette_transfer/scene.usda)

### power_screwdriving

Seat the hex socket at least 4.5 mm with the correct phase, lateral alignment
and axis error ≤15°. Once ready, press the trigger at least 4.5 mm. Follow the screw
with ≥3.5 mm engagement until measured advance reaches 10 mm. Release or loss
of engagement pauses progress. Re-engage to continue.

[Parameters](power_screwdriving/config.py) · [State](power_screwdriving/state.py) · [Environment](power_screwdriving/env.py) · [Scene](power_screwdriving/scene.usda)

### assembly

Lift both parts so their lowest points clear the current tabletop by at least 5 mm
before inserting either end of the peg. Seat it 50 mm deep against the blind hole
with a supporting normal force and valid alignment for 1 s. Losing seating resets
the timer. If either part falls below clearance, lift both and withdraw fully before retrying.

[Parameters](assembly/config.py) · [State](assembly/state.py) · [Environment](assembly/env.py) · [Scene](assembly/scene.usda)

### click_mouse

Place the mouse upright with its body and both buttons completely on the pad
and in physical contact. Press the left button at least 2 mm. The screen fades in
over 0.75 s and success follows 1 s after the valid click. A physical left click
before the mouse is on the pad latches failure.

[Parameters](click_mouse/config.py) · [State](click_mouse/state.py) · [Environment](click_mouse/env.py) · [Scene](click_mouse/scene.usda)

### fold_glasses

Fold both temples to 91° ±15°, put the glasses' center of mass inside the case
with 1 mm tolerance and close the lid to within 0.5°. Success is immediate when
all three conditions hold. Visible bounding-box corners are diagnostic only.

[Parameters](fold_glasses/config.py) · [State](fold_glasses/state.py) · [Environment](fold_glasses/env.py) · [Scene](fold_glasses/scene.usda)

### hammer_nail

Drive the nail at least 8 mm along its axis from reset using inward hammer force.
Any inward contribution from another object, including a finger or downward
friction, latches failure above the 1 mN noise threshold. This includes the
post-success tail. Pure lateral touch or an outward pull is allowed.

[Parameters](hammer_nail/config.py) · [State](hammer_nail/state.py) · [Environment](hammer_nail/env.py) · [Scene](hammer_nail/scene.usda)

### hanoi

Move the medium disk and then the small disk onto the right post above the large one.
Keep all three supported for 1 s, tilt ≤5°, height error ≤2 mm, linear speed ≤0.03 m/s
and angular speed ≤0.2 rad/s. Either face may be up. A smaller disk supporting a larger
one anywhere ends the attempt. Passing above it or brushing its edge is allowed.

[Parameters](hanoi/config.py) · [State](hanoi/state.py) · [Environment](hanoi/env.py) · [Scene](hanoi/scene.usda)

### microwave_cook

Lift the bun at least 3 cm with ≥0.05 N on each jaw. Put it fully inside the oven
with its whole footprint on the receiving plate. Release the jaws and keep the bun
supported at ≤0.05 m/s for 0.2 s. Withdraw the tongs, close the door to within 2°
and press Start by at least 0.45 mm. Release an early press before trying again.

After a two-jaw lift of 5 mm, a released bun resting off both plates for 1 s
(≤0.01 m/s and ≤0.2 rad/s) fails. So does ≥0.05 N of contact with anything except
the plates and tongs for 0.2 s. Loaded contact between either tong arm and the
floor fails at any time. A brief slip can be recovered.

[Parameters](microwave_cook/config.py) · [State](microwave_cook/state.py) · [Environment](microwave_cook/env.py) · [Scene](microwave_cook/scene.usda)

### photograph

Frame the entire statue without occlusion and press the shutter through 0.75 mm
with physical contact. Framing is checked on the triggering step. Release below
0.25 mm to retry. A completely darkened lens cannot produce a successful photo.
The framing test uses the handheld camera, independently of the three recorded views.

[Parameters](photograph/config.py) · [State](photograph/state.py) · [Environment](photograph/env.py) · [Scene](photograph/scene.usda)

### pick_bucket

Raise each of the four bottom corners at least 3 cm above its own reset height.
Keep the soda's center of mass inside and apply load to the handle with two distinct
fingers of the same hand. Hold all conditions simultaneously for 1 s. A broken
condition resets the timer.

[Parameters](pick_bucket/config.py) · [State](pick_bucket/state.py) · [Environment](pick_bucket/env.py) · [Scene](pick_bucket/scene.usda)

### weigh_boxes

Compare the weights and place the empty box entirely below the bin opening.
Release it and keep it stable for 0.30 s. The heavy box meeting the same conditions
fails the task. The test follows the moving bin. A box balanced on the rim does
not start the timer.

[Parameters](weigh_boxes/config.py) · [State](weigh_boxes/state.py) · [Environment](weigh_boxes/env.py) · [Scene](weigh_boxes/scene.usda)

### unlock_phone

Lift the phone at least 25 mm with the left hand and clear the stand. Allow
0.2 s for the keypad to appear. Touch 1, 2 and 3 in order with the right hand,
releasing all keys for at least 25 ms between touches. A wrong key, simultaneous
keys or sliding between keys latches failure. After the final release, the display
transitions for 0.2 s and shows the desktop for 1 s.

[Parameters](unlock_phone/config.py) · [State](unlock_phone/state.py) · [Environment](unlock_phone/env.py) · [Scene](unlock_phone/scene.usda)

### water_plant

Aim the 30 cm nozzle segment into the target cylinder. Spray continuously on
target for 0.10 s, then release. The pot's bottom center must be over the table
and within 5 mm of its height. Off-target spray, tilt ≥60°, the whole base 2 cm
below the tabletop or the whole base beyond its edge at or below table height
latches failure, even during the recording tail.

[Parameters](water_plant/config.py) · [State](water_plant/state.py) · [Environment](water_plant/env.py) · [Scene](water_plant/scene.usda)

## Randomization

See [layout controls and slot assignments](../../../docs/collection.md#layouts).
Reset starts from authored transforms and writes the session layer. Placement
samples two axes of the support and yaw about its normal. Related objects move
together. Work surfaces vary by ±5 cm while the robot, floor and camera mounts
stay fixed. Recording uses the previewed layout. Replay restores recorded
transforms and heights.

Each task's `randomization.py` defines the groups below. The [physics sampler](../randomization/physics.py)
draws a uniform multiplier within the given spread of 1. The seed, task ID, reset
index and group name determine the draw independently of placement retries.
Linked properties share a multiplier. Scaling explicit mass and inertia together
preserves the center of mass and principal axes.

| Configuration | Group and spread |
| --- | --- |
| [childproof_bottle](childproof_bottle/randomization.py) | `bottle_mass` ±5%, `cap_grip` ±10%, `turn_resistance` ±10% |
| [insert_usb](insert_usb/randomization.py) | `usb_mass` ±5%, `usb_grip` ±10%, `insertion_friction` ±5%, `axial_resistance` ±5% |
| [safe_unlocking](safe_unlocking/randomization.py) | `door_mass` ±5%, `keypad_springs` ±10%, `handle_resistance` ±10% |
| [cabinet_retrieval](cabinet_retrieval/randomization.py) | `corn_mass` ±10%, `corn_contact` ±10% |
| [card_swiping](card_swiping/randomization.py) | `card_mass` ±5%, `slot_friction` ±5%, `slide_resistance` ±10% |
| [pipette_transfer](pipette_transfer/randomization.py) | `pipettor_mass` ±5%, `pipettor_grip` ±10%, `button_force_curve` ±5% |
| [power_screwdriving](power_screwdriving/randomization.py) | `drill_mass` ±5%, `drill_grip` ±5%, `driver_contact` ±5%, `trigger_spring` ±5% |
| [assembly](assembly/randomization.py) | `rod_mass` ±5%, `workpiece_mass` ±5%, `assembly_contact` ±5% |
| [click_mouse](click_mouse/randomization.py) | `mouse_mass` ±10%, `sliding_base` ±10%, `left_button_spring` ±10% |
| [fold_glasses](fold_glasses/randomization.py) | `glasses_mass` ±5%, `temple_springs` ±10%, `case_spring` ±10% |
| [hammer_nail](hammer_nail/randomization.py) | `hammer_mass` ±10%, `handle_grip` ±10%, `nail_resistance` ±10% |
| [hanoi](hanoi/randomization.py) | `disk_mass` ±10%, `disk_contact` ±10% |
| [microwave_cook](microwave_cook/randomization.py) | `plate_mass` ±10%, `plate_contact` ±10%, `door_damping` ±10%, `button_spring` ±10%, `tongs_spring` ±10%, `target_plate_mass` ±10% |
| [photograph](photograph/randomization.py) | `camera_mass` ±10%, `shutter_spring` ±10% |
| [pick_bucket](pick_bucket/randomization.py) | `basket_mass` ±10%, `soda_mass` ±10%, `handle_grip` ±10% |
| [weigh_boxes](weigh_boxes/randomization.py) | `box_mass` ±10%, `box_grip` ±10% |
| [unlock_phone](unlock_phone/randomization.py) | `ipad_mass` ±10%, `ipad_grip` ±10% |
| [water_plant](water_plant/randomization.py) | `bottle_mass` ±10%, `trigger_spring` ±10% |

## Adding or changing a task

1. Register the ID, environment class, robot mode and posture in the
   [registry](__init__.py). Configure the views in [cameras.toml](../simulation/cameras.toml).
2. Compose `scene.usda` with relative references. Define placements, support
   relationships and physical and visual groups in `randomization.py`.
3. Implement the [episode protocol](protocol.py). Both `reset` and `reset_from_recipe`
   return an observation and reset information. Keep observation reads separate
   from state updates so state replay can display a frame without advancing timers.
4. Declare recorded arrays and comparison thresholds in `DATA_FIELDS` and
   `REPLAY_TOLERANCES`. Describe task geometry in `replay_geometry.py` using the
   [shared helpers](common/replay_geometry.py).
5. [Check the assets](../../../examples/README.md#check-assets), record a short
   episode and test both [replay modes](../../../docs/replay.md). Report differences
   in mechanism and behavior parameters as warnings. Reject corrupt data, invalid
   numbers and missing structures required to execute actions.
