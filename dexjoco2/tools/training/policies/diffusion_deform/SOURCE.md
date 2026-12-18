# DP-Deform

DexJoCo2 registers `diffusion_deform` with the LeRobot policy factory. Use `diffusion_deform.json` for single-task or multi-task training. Use `diffusion.json` for the RGB and state baseline. Both use the LeRobot diffusion extra.

## Sources and licenses

- [LeRobot 0.7.1](https://pypi.org/project/lerobot/0.7.1/) (Apache-2.0). The policy subclasses `DiffusionPolicy` and `DiffusionModel` from `lerobot.policies.diffusion.modeling_diffusion`. LeRobot supplies the RGB encoder, U-Net, loss, sampling, normalization, optimizer and action queue.
- [UniVTAC](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b/policy/ACT/detr/models), revision `0dafa10262e22f486f160a55d6f11aeab12d8e7b`. This directory contains its own adaptation of `backbone.py` (ResNet18 and FrozenBatchNorm2d), `position_encoding.py` (sine positions), `network.py` (encoder construction) and `detr_vae.py` (shared projection and spatial tokens). Pretraining decoders are omitted. See [LICENSE.UniVTAC](LICENSE.UniVTAC), [LICENSE.ACT](LICENSE.ACT) and the original Facebook/DETR notices.
- [ManiFeel T3 policy](https://github.com/purdue-mars/manifeel/blob/ebfa9e1784848903f642ba1b5233f42511a6de62/manifeel/policy/diffusion_t3_policy.py#L164-L187) provides the global-condition concatenation pattern. This implementation requires neither the ManiFeel package nor the ACT policy.

## Inputs and conditioning

The reader supplies 240 × 240 float32 maps. The adapter divides legacy depth by the configured range (15 mm by default) or Lite gray levels by 255, then resizes to 256 × 256 and repeats the channel three times. It applies no colormap, quantization, clipping or ImageNet normalization. Depth keys stay outside `input_features` so LeRobot only normalizes the standard observations and actions. Finger wrenches are excluded.

Each observation uses five maps for `single_right` or ten for `bimanual`. All fingers and observation steps share one ResNet18 and one 1 × 1 projection. The default `feat` mode produces a 512-dimensional vector per finger. In `full` mode the adapter averages spatial locations within each finger after projection and position addition.

The presets enable `use_finger_embedding`. Each observation key selects one hand and one finger embedding. It is added to that finger's position branch before the shared `Linear(512,24)` projection. No normalization or activation is inserted in this minimal projection head. The projected features remain in `tactile_keys` order. A single-hand frame is `[5,24]` and flattens to 120 values. A bilateral frame is `[10,24]` and flattens to 240 values. Use `--policy.use_finger_embedding=false` to remove these learned offsets.

The model computes LeRobot's standard state and RGB history, then appends each finger's compact tactile history. With two observations and both hands this adds `2 * 10 * 24 = 480` condition values. The tactile block has shape `[B, 2, 10, 24]` before flattening to `[B, 480]`. Use the same camera resolution and U-Net widths for comparisons. On smaller GPUs try `--policy.down_dims='[128,256,512]' --policy.resize_shape='[224,224]' --policy.gradient_checkpointing=true --batch_size=1`. The presets retain the base DP horizon and execution window.

## Weights and evaluation

The [UniVTAC checkpoint release](https://huggingface.co/datasets/byml/UniVTAC/tree/main/checkpoints) supplies `encoder.pth`. The upstream tactile input is marker RGB. Replicating depth channels preserves checkpoint shapes, but cannot recover marker motion or color. Compare against random initialization to measure transfer. No weights are bundled.

- To initialize a fresh tactile run, pass `--tactile-pretrained-checkpoint /path/to/encoder.pth`. Only `backbone.*` is loaded, excluding the classifier in `full` mode. The encoder remains trainable. Resuming loads the saved encoder automatically.
- For single-task simulation, add `--tactile-modalities deform_map` to `common.sim.prepare` for DP-Deform. Omit it for vision-only DP.
- Direct callers must supply each key in `config.tactile_keys` as float depth in millimetres (`mm`) or decoded gray levels (`tacmap_uint8_v1`) matching the checkpoint, shaped `[B, T, 240, 240]` for offline batches or `[B, 240, 240]` for each `select_action` call. Call `reset()` between episodes. The first observation fills the history.
