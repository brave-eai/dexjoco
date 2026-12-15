# Stainless food tongs with pinch grips

Procedurally authored specifically for this task; no third-party mesh or texture.

The 240 mm length follows the scale of ordinary 9½-inch utility tongs, e.g.
[Vollrath 47309](https://www.vollrathfoodservice.com/products/smallwares/kitchen-essentials/tongs/utility-tongs/47309).
This is an original generic tool, not a dimensional replica of that product.
The 304 stainless density of 7900 kg/m³ follows the
[Outokumpu Core datasheet](https://www.outokumpu.com/en/products/product-ranges/-/media/files/products/core/outokumpu-core-range-datasheet.pdf).

The 1.2 mm steel arms widen from 14 mm to 28 mm across the grip section.
Each side has a 70 × 28 mm silicone grip with a shallow finger pocket and a
raised perimeter. The intended grasp is a thumb opposing the index and middle
fingers on the dark grips, around 100 mm from the hinge. It does not require the
palm to encircle the tool. At that location the initial outside span is about
65 mm. The food-contact jaws remain exposed stainless steel.

The hinge opens to 26°. Its passive spring uses 0.55 N·m/rad stiffness,
0.020 N·m·s/rad damping and a -42° target behind the physical -26° opening
stop. This gives approximately 0.154 N·m of opening preload: a light pinch can
support the tool without immediately closing the jaws. Squeezing harder closes
them. Full closure produces about 0.40 N·m, equivalent to roughly 4 N at the
100 mm grip lever. The drive limit remains 2 N·m. These are engineering estimates,
not manufacturer-measured force specifications.

Mass, center of mass and full inertia tensors are integrated from the closed
steel and silicone volumes. `mass_properties.json` contains the results (about
140 g total). Silicone density is estimated at 1100 kg/m³. Steel static/dynamic
friction is 0.60/0.45; grip friction is 0.90/0.70, average-combined with the other
surface. Restitution is zero. The grips use 20000 N/m contact stiffness and
10 N·s/m damping to approximate slight compression; the rendered grip is not a
deformable silicone body. Friction and compliance are explicit engineering
assumptions requiring hardware calibration for quantitative force matching.
Under the deliberately overclosed contact fixture, the rigid grip mesh can
intersect the table by up to 2 mm as a proxy for compression. The steel retains
the separate 1 mm numerical penetration bound; the compliant grip allowance
must not mask steel tunnelling or hinge separation.

The grip pocket and perimeter have collision geometry and tactile surfaces.
Continuous handle strips through the grasp zone avoid short coplanar seams;
transitions, curved jaws and grip rims use separate convex patches. The inward
jaw channel is not filled by a solid collision envelope. Sweep and speculative
CCD are enabled, with 0.5 mm contact offset and zero rest offset. Penetration
correction is limited to 0.1 m/s and hinge speed to 720 degrees/s. The articulation
uses 64 position iterations and one velocity iteration in the shared 120 Hz
scene. These are numerical stability settings, not new material properties.

The pinch regression uses three finite-mass, force-limited fingertip proxies to
hold the free tool open, lift it completely off the table, squeeze, reopen and
release it. It checks a thumb/index/middle grasp, not a complete dexterous-hand
controller. The separate transfer fixture verifies real jaw contact can lift
and release the bun. No grasp attachment, magnetic assist, pose correction or
automatic food transport is used by the task. The spring is represented by a
rotational joint rather than deformable steel; tests do not certify hardware feel.

The receiving plate builder
scales the 180 mm source plate to 420 mm across while preserving height.
The nominal mass of the [receiving plate](../target_plate/asset.usda) is 1.524 kg.
The bun retains its 90 g mass, visual/tactile surface, center of mass and inertia.
Its collision shape is a single continuous convex food volume; this removes
internal wedge faces that can trap a thin tong jaw. The bun contact material uses
5000 N/m compliant stiffness and 5 N·s/m damping as an engineering approximation
for slight food compression. It is not a deformable-dough or damage simulation.
