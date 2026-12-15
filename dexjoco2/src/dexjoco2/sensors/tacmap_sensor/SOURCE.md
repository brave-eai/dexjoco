# Sharpa TacMap code provenance

Source: [Sharpa Robotics/sharpa-tacmap](https://github.com/sharpa-robotics/sharpa-tacmap),
commit `e4f8827407e15625368ef0b9cf5a72c44304e16b`.

- `__init__.py`, `LICENSE`, and `NOTICE` are unchanged upstream copies.
- `sharpa_tacmap_cfg.py` retains the upstream settings with English documentation and comments.
- `sharpa_tacmap_vbts.py` derives from upstream `tacmap_sensor/`, with disabled visualization and unused helpers/buffers removed, and its config annotation corrected to `SharpaTacmapCfg`.
- `../torch_jit_utils.py` derives from the upstream root module, with unused imports removed; numerical functions are unchanged.
- Ray casting, contact filtering, quantization, blur, and inherited Isaac Lab callbacks/debug visualization are unchanged. `../__init__.py` is a local package marker.

Import the sensor only after starting an Isaac Sim / Isaac Lab application.
