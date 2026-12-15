# Gold wire glasses

This project model measures 49–20–140 mm and weighs 19 g. It has 1.5 mm lenses,
silicone nose pads, dark ear sleeves and 1.8 mm three-piece hinges.

- [Geometry](meshes/geometry.usdc) supplies the visuals and segmented collisions.
  [The entry layer](asset.usda) defines materials, mass and joints. The 2048²
  roughness map spans 80 mm.
- The temples rotate about local Z from −96° to 0° and 0° to 96°. They start at
  −15° and +15° and fold to −91° and +91°. Distance springs and damping retain
  the folded pose. The temples can collide with one another.
- The lens material uses solid refraction with IOR 1.5. The [shading layer](meshes/lens_shading.usdc)
  changes rendering normals to approximate a corrective lens while preserving
  collision and touch geometry. The builder
  bakes normals shared by the RTX modes and all appearances.
