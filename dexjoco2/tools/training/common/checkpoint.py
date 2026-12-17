"""DexJoCo metadata saved alongside the native LeRobot checkpoint."""
import json
from pathlib import Path

from tools.training.policies import LEGACY_POLICY_TYPES

from .policy_contract import tactile_features


def integration(contract, policy, modalities):
    return {
        **({"tactile_encoding": contract["tactile"]["encoding"]}
           if "deform_map" in modalities and contract.get("tactile", {}).get("encoding") else {}),
        "contract_signature": contract["signature"],
        "control_mode": contract["control_mode"],
        "model": policy.type,
        "tactile_modalities": list(modalities),
        "tactile_features": {key: list(shape) for key, shape in tactile_features(contract["sides"], modalities).items()},
    }


def validate_checkpoint_contract(checkpoint, contract, policy, modalities):
    path = Path(checkpoint) / "integration.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing DexJoCo training contract: {path}")
    saved = json.loads(path.read_text())
    if isinstance(saved, dict) and isinstance(saved.get("model"), str):
        saved["model"] = LEGACY_POLICY_TYPES.get(saved["model"], saved["model"])
    if saved != integration(contract, policy, modalities):
        raise ValueError("Checkpoint model, action/state layout, control mode or tactile inputs differ")


def save_checkpoint(*, contract, modalities, sampling, rgb_source, **kwargs):
    """All ranks save model state. Only the main rank writes the extra files."""
    from lerobot.common import train_utils
    from lerobot.distributed import is_main_process
    from lerobot.utils.constants import PRETRAINED_MODEL_DIR, PRETRAINED_MODEL_EMA_DIR, TRAINING_STATE_DIR

    train_utils.save_checkpoint(**kwargs)
    if not is_main_process():
        return
    root = kwargs["checkpoint_dir"]
    metadata = integration(contract, kwargs["cfg"].policy, modalities)
    for folder in (PRETRAINED_MODEL_DIR, PRETRAINED_MODEL_EMA_DIR):
        directory = root / folder
        if directory.is_dir():
            (directory / "integration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (root / TRAINING_STATE_DIR / "rgb_source.txt").write_text(rgb_source + "\n")
    if sampling is not None:
        (root / TRAINING_STATE_DIR / "task_sampling.txt").write_text(sampling + "\n")
