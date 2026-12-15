# Basket, soda and store

The store comes from the `convenience_store_pick_bucket` MuJoCo XML conversion.
The building, counter, shelves, POS terminal, products and labels keep their
materials, collision and internal assembly. `sourceXML` and `geometrySignature`
record provenance. The [task scene](../../../src/dexjoco2/tasks/pick_bucket/scene.usda)
composes the converted USD objects directly.

The project modeled the red lattice basket, pivoting black handle, soda can and
pull tab, and created the polymer roughness and 2048² FIZZ label. Photos of a
[22 L shopping basket](https://www.shopfittingwarehouse.co.uk/products/red-plastic-shopping-basket-22l)
informed the pivot, cross section and folded handle profile. The simulated
basket has a single handle.

Preserve the grip openings, lattice slots and pull-tab holes.
