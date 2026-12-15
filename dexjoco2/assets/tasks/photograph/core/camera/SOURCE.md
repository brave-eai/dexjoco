# Camera dimensions and shutter

The [Fujifilm X-E2S](https://fujifilm-dsc.com/en-int/manual/x-e2s/appendix/spec/index.html)
and [XF18–55 mm](https://www.fujifilm-x.com/global/products/lenses/xf18-55mmf28-4-r-lm-ois/specifications/)
provided size and mass references. The model has its own housing, controls and lens.

| Component | Model |
| --- | --- |
| Body including grip | 127.3 × 66.5 × 46.4 mm |
| Complete camera | 133.6 × 69.4 × 115.8 mm |
| Lens barrel | 69.9 mm across and 70.4 mm long |
| Active rear display | 70.15 × 46.575 mm |
| Mass | 348 g body, 310 g lens and 2 g moving shutter |

Local +X is width, +Y is up and +Z is the optical axis. Meshes and offsets use
meters. [Mass properties](mass_properties.json) combine an equivalent body box
and lens cylinder using the parallel-axis theorem. The shutter uses its closed mesh.

## Shutter

The 4.7 mm radius cap fits a 5.05 mm radius bore. The bezel uses 32 collision
sectors. A −0.25 mm force-drive target produces 0.3 N of preload. The spring is
1200 N/m with 2.5 N·s/m damping. Resistance reaches about 1.2 N at 0.75 mm
and 2.1 N at full travel of 1.5 mm. Contact triggers one exposure. Returning
below 0.25 mm arms the next exposure. These are simulation estimates.

## View and placement

The optical center at (11.96575, 0.66815, 76.0656045) mm sits 0.5 mm in front
of the barrel. The simulated aperture is 36 × 24 mm with a 20 mm focal length.
The initial lens-down quaternion is `(w,x,y,z) = (0,√0.5,√0.5,0)`. At the
nominal table height of 0.90 m, the camera starts about 1 mm clear of the table
and settles under gravity.

The builder updates
shutter details and mass properties without rescaling the camera.
