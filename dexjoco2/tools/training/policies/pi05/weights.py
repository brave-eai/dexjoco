"""Load π0.5 base weights into the wider action expert used by the bilateral dataset."""
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


@torch.no_grad()
def load_pretrained(policy):
    source = policy.config.pretrained_path
    if source is None:
        raise ValueError("pi0.5 requires base weights")
    path = Path(source) / "model.safetensors" if Path(source).is_dir() else hf_hub_download(
        str(source), "model.safetensors", revision=policy.config.pretrained_revision
    )
    weights = policy._convert_openpi_state_dict(load_file(path))
    target = policy.state_dict()
    # Transformers 5 flattened the SigLIP vision_tower. Only translate an exact destination key.
    for key in list(weights):
        new_key = key.replace(".vision_tower.vision_model.", ".vision_tower.")
        if key not in target and new_key in target and new_key not in weights:
            weights[new_key] = weights.pop(key)

    width = weights["model.action_in_proj.weight"].shape[1]
    new_width = policy.config.max_action_dim
    if width > new_width:
        raise ValueError(f"Checkpoint uses {width} action dimensions, target has {new_width}")
    if getattr(policy.config, "dexjoco1_lora", False) and not any(".lora_" in k for k in weights):
        source_config = Path(path).with_name("config.json")
        if source_config.exists() and json.loads(source_config.read_text()).get("dexjoco1_lora"):
            raise ValueError("DexJoCo1 LoRA checkpoint is missing its adapter tensors")
        weights.update({k: v for k, v in target.items() if k.endswith((".lora_a", ".lora_b"))})
    if policy.config.type == "pi05_deform":
        # Only a fresh base import may lack the entire tactile branch. Partial
        # imports and trained deform checkpoints must still load strictly.
        prefix = "model.deform_encoder."
        if not any(key.startswith(prefix) for key in weights):
            config_file = Path(path).with_name("config.json")
            if config_file.exists() and json.loads(config_file.read_text()).get("type") == "pi05_deform":
                raise ValueError("PI05 deform checkpoint is missing its trained encoder")
            weights.update({k: v for k, v in target.items() if k.startswith(prefix)})
    if width != new_width:
        if not policy.config.expand_action:
            raise ValueError(f"Set policy.expand_action=true to reset action projections {width} -> {new_width}")
        for name in ("action_in_proj", "action_out_proj"):
            layer = getattr(policy.model, name)
            layer.reset_parameters()
            for key in ("weight", "bias"):
                full = f"model.{name}.{key}"
                expected = list(target[full].shape)
                if name == "action_out_proj" or key == "weight":
                    expected[1 if name == "action_in_proj" else 0] = width
                if tuple(weights[full].shape) != tuple(expected):
                    raise ValueError(f"Unexpected base projection shape: {full}")
                weights[full] = target[full]
        print(f"Reset both PI05 action projections {width} -> {new_width}", flush=True)
    policy.load_state_dict(weights, strict=True)
    print(f"Loaded PI05 from {source} with {new_width} action dimensions", flush=True)
