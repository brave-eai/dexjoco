"""Offline CPU checks for π0.5 deformation conditioning. No base weights or simulator required."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot", minversion="0.7.1")
pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05 import modeling_pi05 as native
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from tools.training.common import policy_contract as contract
from tools.training.common.checkpoint import integration
from tools.training.common.dataset import validate_policy_features
from tools.training.policies.pi05 import adapter
from tools.training.policies.pi05_deform import modeling_pi05_deform as deform
from tools.training.policies.pi05_deform.configuration_pi05_deform import PI05DeformConfig


def configured(mode, **kwargs):
    sides = contract.control_sides(mode)
    dim = 31 * len(sides)
    spec = dict(sides=sides, dim=dim, image_shapes={"ego": (3, 32, 32)}, control_mode=mode, signature="test")
    config = PI05DeformConfig(device="cpu", dtype=torch.float32, chunk_size=3, n_action_steps=1,
                              num_inference_steps=2, **kwargs)
    modes = contract.policy_tactile(config, spec, fresh=True)
    assert modes == ("deform_map",)
    adapter.prepare_base_config(config, dim)
    assert config.max_state_dim == max(32, dim)
    config.input_features = {
        OBS_STATE: PolicyFeature(FeatureType.STATE, (dim,)),
        "observation.images.ego": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
        **{k: PolicyFeature(FeatureType.STATE, (240, 240)) for k in config.deform_keys},
    }
    config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (dim,))}
    validate_policy_features(config, spec, modes, {})
    assert list(integration(spec, config, modes)["tactile_features"]) == config.deform_keys
    return config, spec


@pytest.mark.parametrize("mode", ["single_right", "bimanual"])
def test_map_contract_and_order(mode):
    cfg, spec = configured(mode, tokens_per_finger=2)
    keys = contract.tactile_keys(spec["sides"])
    encoder = deform.FingerMapEncoder(cfg, 32).eval()
    inputs = {OBS_STATE: torch.zeros(1, spec["dim"]), **{k: torch.zeros(1, 240, 240) for k in keys}}
    before = encoder(inputs)
    assert before.shape == (1, len(keys) * 2, 32)
    inputs[keys[-1]][:, 100:140, 100:140] = 3
    after = encoder(inputs)
    torch.testing.assert_close(before[:, :-2], after[:, :-2])
    assert not torch.equal(before[:, -2:], after[:, -2:])
    inputs[keys[0]][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        encoder(inputs)
    del inputs[keys[0]]
    with pytest.raises(ValueError, match="thumb"):
        encoder(inputs)
    cfg.input_features.pop(keys[0])
    with pytest.raises(ValueError, match="finger maps"):
        validate_policy_features(cfg, spec, ("deform_map",), {})
    cfg.deform_keys.reverse()
    with pytest.raises(ValueError, match="ordered"):
        contract.policy_tactile(cfg, spec)


def test_lite_scale_and_checkpoint_encoding():
    cfg, spec = configured("single_right")
    spec["tactile"] = dict(fingers=list(contract.FINGERS), depth_unit="gray_level",
                           encoding=contract.TACMAP_ENCODING)
    with pytest.raises(ValueError, match="Checkpoint tactile encoding"):
        contract.policy_tactile(cfg, spec)
    contract.policy_tactile(cfg, spec, fresh=True)
    assert cfg.tactile_encoding == contract.TACMAP_ENCODING
    encoder = deform.FingerMapEncoder(cfg, 32).eval()
    batch = {OBS_STATE: torch.zeros(1, 31), **{key: torch.full((1, 240, 240), 255.) for key in cfg.deform_keys}}
    seen = []
    encoder.backbone.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    encoder(batch)
    torch.testing.assert_close(seen[0], torch.ones_like(seen[0]))
    batch[cfg.deform_keys[0]].fill_(256.)
    with pytest.raises(ValueError, match="finite"):
        encoder(batch)
    spec["tactile"] = dict(fingers=list(contract.FINGERS), depth_unit="mm")
    with pytest.raises(ValueError, match="Checkpoint tactile encoding"):
        contract.policy_tactile(cfg, spec)


def test_legacy_merged_right_arm(tmp_path):
    root = tmp_path / "single" / "insert_usb"
    (root / "provenance").mkdir(parents=True)
    report = dict(passed=True, task_name="insert_usb", operation_mode="single_right",
                  converted=[dict(episode_index=0, source="episode")])
    path = root / "provenance/conversion_report.json"
    path.write_text(json.dumps(report))
    src = dict(root=str(root), task="insert_usb", source_episodes=["episode"], control_mode="bimanual",
               sides=["right", "left"], cameras=["ego", "wrist_right", "wrist_left"])
    src["signature"] = contract.signature(src)
    (tmp_path / "sources.json").write_text(json.dumps({"insert_usb": src}))
    (tmp_path / "meta").mkdir()
    features = {f"observation.images.{key}": dict(dtype="video", shape=[3, 32, 32]) for key in src["cameras"]}
    (tmp_path / "meta/info.json").write_text(json.dumps(dict(features=features)))
    merged = contract.merged_sources(tmp_path)["insert_usb"]
    assert merged["inactive_left"] and merged["masked_cameras"] == ["wrist_left"]
    contract.validate_contract(merged)
    report["converted"][0]["source"] = "wrong"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="does not match merged episodes"):
        contract.merged_sources(tmp_path)


@pytest.mark.parametrize("masked", [False, True])
def test_deform_flow_and_checkpoint(monkeypatch, tmp_path, masked):
    """Shrink the Gemma and vision towers, keeping native training and sampling code."""
    torch.manual_seed(123)

    def tiny_gemma(variant):
        return native.GemmaConfig(width=32, depth=1, mlp_dim=64, num_heads=8, num_kv_heads=1, head_dim=4)

    original = native.PaliGemmaForConditionalGenerationWithPiGemma

    def tiny_vlm(config):
        vision = config.vision_config
        vision.hidden_size = vision.projection_dim = config.projection_dim = 32
        vision.num_hidden_layers = 1
        vision.num_attention_heads = 2
        vision.intermediate_size = 64
        return original(config=config)

    monkeypatch.setattr(native, "get_gemma_config", tiny_gemma)
    monkeypatch.setattr(deform, "get_gemma_config", tiny_gemma)
    monkeypatch.setattr(native, "PaliGemmaForConditionalGenerationWithPiGemma", tiny_vlm)
    cfg, spec = configured("bimanual", image_resolution=(28, 28), gradient_checkpointing=True)
    policy = deform.PI05DeformPolicy(cfg).train()
    batch = {OBS_STATE: torch.zeros(1, 62), ACTION: torch.randn(1, 3, 62),
             "observation.images.ego": torch.rand(1, 3, 32, 32),
             OBS_LANGUAGE_TOKENS: torch.tensor([[1, 2, 3]]),
             OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 3, dtype=torch.bool),
             **{k: torch.rand(1, 240, 240) for k in cfg.deform_keys}}
    if masked:
        from tools.training.common import arm_mask

        arm_mask.install_loss(policy, cfg.type)
        batch["active_dims"] = (torch.arange(62) < 31).unsqueeze(0)
        batch["action_is_pad"] = torch.tensor([[False, False, True]])
    loss, _ = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()
    branch = policy.model.deform_encoder
    for p in (branch.backbone[1].weight, branch.finger, branch.projection.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    policy.eval()
    with torch.no_grad():
        maps, valid = policy._prepare_memory_states(batch)
        text = batch[OBS_LANGUAGE_TOKENS]
        prefix, mask, att = policy.model.embed_prefix(
            *policy._preprocess_images(batch), text, batch[OBS_LANGUAGE_ATTENTION_MASK], maps, valid
        )
        stop = prefix.shape[1] - text.shape[1]
        assert stop > 10 and maps.shape == (1, 10, 32)
        torch.testing.assert_close(prefix[:, stop - 10:stop], maps)
        assert mask[:, stop - 10:stop].all() and not att[:, stop - 10:stop].any()
    noise = torch.randn(1, 3, 62)
    expected = policy.predict_action_chunk(batch, noise=noise)
    assert expected.shape == (1, 3, 62)
    policy.save_pretrained(tmp_path)
    restored = deform.PI05DeformPolicy.from_pretrained(tmp_path)
    assert contract.policy_tactile(restored.config, spec) == ("deform_map",)
    torch.testing.assert_close(restored.predict_action_chunk(batch, noise=noise), expected)
    for key in cfg.deform_keys:
        batch[key].zero_()
    assert not torch.equal(restored.predict_action_chunk(batch, noise=noise), expected)
