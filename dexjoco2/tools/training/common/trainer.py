"""Shared hooks around the native LeRobot training lifecycle."""

import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from .dataset import make_datasets
from .policy_contract import policy_tactile, tactile_features


def integration(contract, policy, modalities):
    return {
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
    if json.loads(path.read_text()) != integration(contract, policy, modalities):
        raise ValueError("Checkpoint model, action/state layout, control mode or tactile inputs differ")


def resolve_training(cfg, contract, weights):
    from lerobot.configs import parser as native_parser
    from lerobot.utils.constants import PRETRAINED_MODEL_DIR

    if cfg.job.is_remote:
        raise ValueError("Run the DexJoCo training entry point on the training machine")
    policy_path = native_parser.get_path_arg("policy")
    if policy_path or cfg.resume:
        cfg._resolve_pretrained_from_cli()
    if cfg.policy is None or not cfg.dataset.root:
        raise ValueError("Select a policy and a local --dataset.root")
    fresh = not (cfg.resume or cfg.policy.pretrained_path)
    if cfg.policy.type == "pi05_tactile":
        fresh = not cfg.resume and not policy_path
    modalities = policy_tactile(cfg.policy, contract, fresh=fresh)
    if cfg.resume:
        validate_checkpoint_contract(cfg.checkpoint_path / PRETRAINED_MODEL_DIR, contract, cfg.policy, modalities)
    if weights is not None:
        if cfg.policy.type not in ("act_tac", "act-tac", "act_univtac") or not modalities or cfg.resume or cfg.policy.pretrained_path:
            raise ValueError("Tactile encoder initialization requires a fresh ACT-TAC policy with depth maps")
        if not weights.is_file():
            raise FileNotFoundError(weights)
    return modalities


def train(cfg, contract, modalities, *, weights=None, evaluation=None, sampling=None, dry_run=False):
    from lerobot.configs import parser as native_parser
    from lerobot.scripts import lerobot_train
    from lerobot.utils.constants import PRETRAINED_MODEL_DIR, PRETRAINED_MODEL_EMA_DIR

    policy_type = cfg.policy.type
    initial_pi05 = False
    if policy_type in ("pi05_dex", "pi05_tactile"):
        from tools.training.policies.pi05 import adapter as pi05

        if cfg.peft is not None:
            raise ValueError("DexJoCo PI05 policies do not use PEFT")
        initial_pi05 = pi05.uses_base_weights(cfg, native_parser.get_path_arg("policy"), contract["dim"])
    if policy_type == "groot":
        from tools.training.policies.gr00t.adapter import validate_training

        validate_training(cfg, contract["dim"])

    def datasets(config):
        if initial_pi05:
            pi05.prepare_base_config(config.policy, contract["dim"])
        return make_datasets(config, contract=contract, modalities=modalities)

    if dry_run:
        training, validation = datasets(cfg)
        print(json.dumps({
            "model": policy_type,
            "contract": contract,
            "tactile_modalities": modalities,
            "train_frames": len(training),
            "validation_frames": len(validation) if validation is not None else 0,
            "remote_evaluation": cfg.env is not None and cfg.env_eval_freq > 0,
            "eval_batch_size": cfg.eval.batch_size,
        }, indent=2))
        return

    original_make_policy = lerobot_train.make_policy
    original_save_checkpoint = lerobot_train.save_checkpoint

    def make_policy(**kwargs):
        if initial_pi05:
            return pi05.initialize(original_make_policy, **kwargs)
        model = original_make_policy(**kwargs)
        if policy_type in ("act_tac", "act-tac", "act_univtac") and modalities:
            if not hasattr(model.model, "tactile_backbone"):
                raise RuntimeError("ACT-TAC requires a tactile encoder when deform maps are enabled")
            if weights is not None:
                from tools.training.policies.act_tac import initialize_encoder

                initialize_encoder(model, weights)
        return model

    def save_checkpoint(**kwargs):
        original_save_checkpoint(**kwargs)
        if lerobot_train.is_main_process():
            metadata = json.dumps(integration(contract, cfg.policy, modalities), indent=2) + "\n"
            for folder in (PRETRAINED_MODEL_DIR, PRETRAINED_MODEL_EMA_DIR):
                directory = kwargs["checkpoint_dir"] / folder
                if directory.is_dir():
                    (directory / "integration.json").write_text(metadata)

    with ExitStack() as stack:
        stack.enter_context(patch.object(lerobot_train, "make_train_eval_datasets", datasets))
        stack.enter_context(patch.object(lerobot_train, "make_policy", make_policy))
        stack.enter_context(patch.object(lerobot_train, "save_checkpoint", save_checkpoint))
        if initial_pi05:
            def processors(policy_cfg, dataset_stats, **_):
                return pi05.base_processors(policy_cfg, dataset_stats, cfg.rename_map or {})

            stack.enter_context(patch.object(lerobot_train, "make_pre_post_processors", processors))
        if sampling is not None:
            stack.enter_context(sampling)
        if evaluation is not None:
            stack.enter_context(evaluation)
            if cfg.trackio.enable and cfg.trackio.project:
                from lerobot.common.trackio_utils import TrackioLogger

                evaluate = lerobot_train.eval_policy_all
                log_video = TrackioLogger.log_video

                def tracked_eval(**kwargs):
                    result = evaluate(**kwargs)
                    # LeRobot 0.7.1 indexes video_paths[0] even when no episode has a video.
                    if not result["overall"]["video_paths"]:
                        result["overall"]["video_paths"] = [None]
                    return result

                def log_if_present(logger, path, *args, **kwargs):
                    if path is not None:
                        return log_video(logger, path, *args, **kwargs)

                stack.enter_context(patch.object(lerobot_train, "eval_policy_all", tracked_eval))
                stack.enter_context(patch.object(TrackioLogger, "log_video", log_if_present))
        lerobot_train.train(cfg)
