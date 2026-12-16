# Source and architecture contract

- UniVTAC: https://github.com/univtac/UniVTAC
- Pinned revision: `0dafa10262e22f486f160a55d6f11aeab12d8e7b`
- LeRobot 0.7.1 from PyPI, Apache-2.0. The policy constructor and forward pass in
  `modeling_act_deform.py` adapt `lerobot/policies/act/modeling_act.py` from this release.

Install the training dependencies in [the training guide](../../README.md).
The DexJoCo2 entry points register `act_deform` with the standard LeRobot policy factory.

Use `--tactile-pretrained-checkpoint` to initialize the encoder from UniVTAC's published `encoder.pth`.

`tactile_backbone.py` adapts these upstream files:

- `policy/ACT/detr/models/backbone.py`: `FrozenBatchNorm2d`, `TactileBackbone`.
- `policy/ACT/detr/models/position_encoding.py`: `PositionEmbeddingSine`.
- `policy/ACT/detr/models/network.py`: `Tactile.backbone` construction.
- `policy/ACT/detr/models/detr_vae.py`: per-sensor shared encoder, projection, flattening, and token concatenation.

`FrozenBatchNorm2d` and `PositionEmbeddingSine` retain upstream operations, with formatting changes.
The encoder is the same torchvision ResNet18 with FrozenBatchNorm2d and a 512-output fully connected layer.
Upstream creates pretraining decoders and then immediately discards them when extracting the policy encoder.
We instantiate only the encoder; discarded decoders and their initialization RNG consumption are omitted.
Therefore identical random seeds alone do not reproduce upstream initialization, but the same state_dict
produces identical features and positional embeddings. Both `feat` and `full` modes are supported.

In `feat`, the full ResNet including average pooling and `fc:512->512` produces one token per sensor,
with `nn.Embedding(1,512)` shared across sensors. In `full`, the layer4 8x8 map at 256x256 input produces
64 tokens per sensor, using the upstream normalized 2D sine position encoding. Both modes share one
encoder and one `Conv2d(512, dim_model, 1)` projection across all fingers.

## Hand and finger identity

The single-task and multi-task `act_deform.json` presets enable `use_finger_embedding`.
DexJoCo2 adds two learned vectors to each tactile position before the ACT encoder and decoder
use it. One identifies the hand (right or left), and one identifies the finger (thumb, index,
middle, ring or pinky) across both hands. The observation key selects the vectors, so changing
the active hands or the order of the keys preserves sensor identity. All spatial tokens from
one sensor share the same offset in `full` mode. This adds `7 * dim_model` parameters and no tokens.

Use `--policy.use_finger_embedding=false` for the original UniVTAC baseline, where swapping
two tactile maps leaves the action prediction unchanged up to numerical error at inference.
When training without a preset, use `--policy.use_finger_embedding=true` to enable the extension.
Configs without this field default to false so older checkpoints load with their original
parameters. Resume with the setting saved in the checkpoint.

## Input and policy integration

Input adaptation is necessary: the upstream policy consumes three-channel tactile RGB. This dataset has
single-channel continuous depth in millimetres. We divide by the declared 15 mm range, resize float tensors
to 256x256, and replicate channels. No RGB reconstruction, colormap, quantization, clipping, or ImageNet
normalization is performed on depth. This preserves the branch architecture and checkpoint shapes,
not the upstream input distribution or pretrained representation quality. Native 240x240 is configurable.

`ACTDeformPolicy` inherits the ACT loss, optimizer groups, action queue and checkpoint handling.
`ACTDeform` reuses the upstream network layers. Its local forward pass appends tactile features
and their positions after the camera tokens, before the transformer encoder. The decoder
receives the same extended positions. With `use_tactile=false`, the native ACT policy
constructor builds an ordinary ACT with no tactile parameters, tokens or extra RNG draws.

Raw tactile fields are specified by `config.tactile_keys` / `tactile_shape`, intentionally outside the
standard `input_features` normalizer contract. The official pipeline passes unknown `observation.*` fields
through and moves them to device. `prepare_tactile` handles both `[H,W]` single observations and `[B,H,W]`
training batches. This also prevents resume-time generic STATE normalization of tactile pixels.
Finger wrench fields are excluded. Serving utilities that build observations only from `input_features`
must additionally supply `tactile_keys`; direct `predict_action_chunk` / `select_action` accept them.

Licensing: root UniVTAC LICENSE is Apache-2.0 (`LICENSE.UniVTAC`); its ACT directory also includes Tony
Zhao's MIT license (`LICENSE.ACT`). Preserve both and upstream Facebook/DETR notices. Formatting and
LeRobot integration are local adaptations. No upstream pretrained tactile weights are bundled or implied.
