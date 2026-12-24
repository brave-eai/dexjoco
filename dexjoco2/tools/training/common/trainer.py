"""Shared hooks around the native LeRobot training lifecycle."""

import json
from functools import partial

from .checkpoint import save_checkpoint, validate_checkpoint_contract
from .lerobot_compat import training_hooks
from .policy_contract import RGB_SOURCES, policy_tactile, select_rgb


def rgb_argument(parser):
    parser.add_argument("--rgb-source", choices=RGB_SOURCES,
                        help="Use standard or randomized RGB. 'both' picks one at random per sample. "
                             "'full' includes both versions of every episode as separate entries. "
                             "Defaults to standard when available, otherwise randomized.")


def training_rgb(cfg, contract, requested):
    from lerobot.utils.constants import TRAINING_STATE_DIR

    if cfg.resume:
        path = cfg.checkpoint_path / TRAINING_STATE_DIR / "rgb_source.txt"
        if path.is_file():
            saved = path.read_text().strip()
            if requested and requested != saved:
                raise ValueError(f"Cannot change the checkpoint RGB source {saved!r} on resume")
            requested = saved
    return select_rgb(contract["rgb_streams"], requested)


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
    if cfg.policy.type in ("pi05_wrench", "pi05_deform"):
        fresh = not cfg.resume and not policy_path
    modalities = policy_tactile(cfg.policy, contract, fresh=fresh)
    if cfg.resume:
        validate_checkpoint_contract(cfg.checkpoint_path / PRETRAINED_MODEL_DIR, contract, cfg.policy, modalities)
    if weights is not None:
        supported = cfg.policy.type in ("act_deform", "diffusion_deform", "pi05_deform")
        if not supported or "deform_map" not in modalities or not fresh:
            raise ValueError("UniVTAC weights require a fresh act_deform, diffusion_deform or pi05_deform policy")
        if not weights.is_file():
            raise FileNotFoundError(weights)
    return modalities


def train(cfg, contract, modalities, *, weights=None, evaluation=None, sampling=None, dry_run=False, rgb_source=None):
    from lerobot.configs import parser as native_parser
    from lerobot.policies import make_policy as original_make_policy
    from lerobot.scripts import lerobot_train

    from . import arm_mask
    from .dataset import make_datasets

    rgb_source = training_rgb(cfg, contract, rgb_source)
    policy_type = cfg.policy.type
    initial_pi05 = False
    if policy_type in ("pi05_dex", "pi05_wrench", "pi05_deform"):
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
        return make_datasets(config, contract=contract, modalities=modalities, rgb_source=rgb_source)

    if dry_run:
        training, validation = datasets(cfg)
        print(json.dumps({
            "model": policy_type,
            "rgb_source": rgb_source,
            "contract": contract,
            "tactile_modalities": modalities,
            "train_episodes": training.num_episodes,
            "train_frames": len(training),
            "validation_episodes": validation.num_episodes if validation is not None else 0,
            "validation_frames": len(validation) if validation is not None else 0,
            "remote_evaluation": cfg.env is not None and cfg.env_eval_freq > 0,
            "eval_batch_size": cfg.eval.batch_size,
        }, indent=2))
        return

    def make_policy(**kwargs):
        model = pi05.initialize(original_make_policy, **kwargs) if initial_pi05 else original_make_policy(**kwargs)
        if arm_mask.enabled(contract):
            arm_mask.install_loss(model, policy_type)
        if policy_type == "act_deform" and modalities:
            if not hasattr(model.model, "tactile_backbone"):
                raise RuntimeError("ACT-Deform requires a tactile encoder when deform maps are enabled")
            if weights is not None:
                from tools.training.policies.act_deform import initialize_encoder

                initialize_encoder(model, weights)
        if policy_type == "diffusion_deform" and modalities:
            if not hasattr(model.diffusion, "tactile_backbone"):
                raise RuntimeError("DP-Deform requires a tactile encoder when deform maps are enabled")
            if weights is not None:
                from tools.training.policies.diffusion_deform import initialize_encoder

                initialize_encoder(model, weights)
        if policy_type == "pi05_deform" and weights is not None:
            from tools.training.policies.pi05_deform import initialize_encoder

            initialize_encoder(model, weights)
        return model

    native_processors = lerobot_train.make_pre_post_processors

    def processors(policy_cfg, **kwargs):
        if initial_pi05:
            pre, post = pi05.base_processors(policy_cfg, kwargs["dataset_stats"], cfg.rename_map or {})
        else:
            pre, post = native_processors(policy_cfg=policy_cfg, **kwargs)
        if arm_mask.enabled(contract):
            arm_mask.install_processor(pre, contract)
        return pre, post

    sampler = None
    if sampling == "balanced":
        from tools.training.multi_task.task_sampler import balanced_sampler_factory

        sampler = balanced_sampler_factory
    save = partial(save_checkpoint, contract=contract, modalities=modalities, sampling=sampling, rgb_source=rgb_source)
    with training_hooks(
        datasets=datasets, make_policy=make_policy, save_checkpoint=save,
        processors=processors, sampler=sampler,
        evaluation=evaluation, trackio=cfg.trackio.enable and cfg.trackio.project,
    ):
        lerobot_train.train(cfg)
