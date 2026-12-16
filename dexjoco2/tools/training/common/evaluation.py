"""Native RemoteVectorEnv evaluation and shared hooks for training-time evaluation."""

import copy
import json
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from .eval_recording import recorded_evaluation, recording_args
from .policy_contract import tactile_features


def env_config(path, contract):
    """Build the native remote EnvHub config from the paired client JSON."""
    from lerobot.envs.configs import EnvClientConfig, HubEnvConfig

    data = json.loads(Path(path).read_text())
    if data.pop("type") != "envhub":
        raise ValueError("Use the matching prepare.py --output client JSON")
    data["server"] = EnvClientConfig(**data["server"])
    cfg = HubEnvConfig(**data)
    validate_env(cfg, contract)
    return cfg


def validate_env(cfg, contract):
    """Reject mismatched task, side selection, rotation, camera or state ordering."""
    if cfg is None or cfg.server is None:
        raise ValueError("Evaluation requires an official remote env server")
    served = cfg.make_env_kwargs.get("contract", {})
    if cfg.task != contract["task"] or served.get("signature") != contract["signature"]:
        raise ValueError("Env client task/mode/layout/cameras do not match training data")


def validate_env_tactile(cfg, modalities):
    served = cfg.make_env_kwargs.get("tactile_modalities", [])
    if set(served) != set(modalities):
        raise ValueError(f"Env server must supply the policy's tactile modalities {list(modalities)}, got {served}")


def checkpoint_args(parser):
    parser.add_argument("--checkpoint", required=True, type=Path, metavar="PRETRAINED_MODEL")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--render-videos", action="store_true")
    recording_args(parser)


def evaluate_checkpoint(args, remaining, configure_env, *, control_mode, task=None):
    import sys
    from tempfile import mkdtemp

    import torch
    from lerobot.configs import parser as native_parser
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.envs.utils import descriptor_features, validate_checkpoint
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.scripts import lerobot_train
    from lerobot.utils.utils import init_logging

    from tools.training.policies import register_policies
    from .dataset import validate_policy_features
    from .policy_contract import policy_tactile, read_contract
    from .trainer import validate_checkpoint_contract

    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "train_config.json").is_file():
        raise FileNotFoundError(f"--checkpoint requires a pretrained_model directory: {checkpoint}")
    register_policies()
    init_logging()

    @native_parser.wrap()
    def run(cfg: TrainPipelineConfig):
        contract = read_contract(cfg.dataset.root, control_mode, task)
        policy_cfg = PreTrainedConfig.from_pretrained(
            checkpoint, cli_overrides=native_parser.get_cli_overrides("policy") or [],
        )
        policy_cfg.pretrained_path = checkpoint
        modalities = policy_tactile(policy_cfg, contract)
        validate_checkpoint_contract(checkpoint, contract, policy_cfg, modalities)
        validate_policy_features(policy_cfg, contract, modalities, cfg.rename_map or {})
        env = configure_env(cfg, contract, modalities)
        options = env.make_env_kwargs
        if args.output_dir:
            output = args.output_dir.expanduser().resolve()
            output.mkdir(parents=True, exist_ok=False)
        else:
            root = Path(cfg.output_dir or "outputs") / "eval"
            root.mkdir(parents=True, exist_ok=True)
            output = Path(mkdtemp(prefix="checkpoint-", dir=root))

        env_pre, env_post = lerobot_train.make_env_pre_post_processors(env, policy_cfg)
        with (
            native_evaluation(output, contract, args.render_videos, ipc_dir=options["ipc_dir"],
                              eval_seed=args.eval_seed, save_episodes=args.save_episodes, modalities=modalities,
                              timeout=options.get("timeout", 600),
                              initialization=options.get("initialization", "task-default"),
                              capped=options.get("max_steps") is not None or cfg.eval.max_episode_steps is not None),
            lerobot_train._make_eval_envs(env, cfg.eval) as envs,
        ):
            first = next(vector for tasks in envs.values() for vector in tasks.values())
            descriptor = getattr(first, "descriptor", None)
            if descriptor is not None:
                env.features = descriptor_features(descriptor)
                validate_checkpoint(descriptor, policy_cfg, cfg.rename_map or {},
                                    env_preprocessor=env_pre, env_postprocessor=env_post)
            else:
                dim = (contract["dim"],)
                env.features = {
                    "action": PolicyFeature(FeatureType.ACTION, dim),
                    "observation.state": PolicyFeature(FeatureType.STATE, dim),
                    **{f"observation.images.{name}": PolicyFeature(FeatureType.VISUAL, (shape[1], shape[2], shape[0]))
                       for name, shape in contract["image_shapes"].items()},
                    **{key: PolicyFeature(FeatureType.STATE, shape)
                       for key, shape in tactile_features(contract["sides"], modalities).items()},
                }
            model = make_policy(cfg=policy_cfg, env_cfg=env, rename_map=cfg.rename_map)
            pre, post = make_pre_post_processors(
                policy_cfg, pretrained_path=checkpoint,
                preprocessor_overrides={"device_processor": {"device": str(policy_cfg.device)},
                                        "rename_observations_processor": {"rename_map": cfg.rename_map or {}}},
            )
            model.eval()
            with torch.inference_mode(), torch.autocast(
                device_type=torch.device(policy_cfg.device).type, enabled=policy_cfg.use_amp,
            ):
                info = lerobot_train.eval_policy_all(
                    envs=envs, policy=model, env_preprocessor=env_pre, env_postprocessor=env_post,
                    preprocessor=pre, postprocessor=post, n_episodes=cfg.eval.n_episodes,
                    max_parallel_tasks=env.max_parallel_tasks, max_episode_steps=cfg.eval.max_episode_steps,
                    videos_dir=output / "videos", max_episodes_rendered=min(10, cfg.eval.n_episodes),
                )
        results = output / "eval_info.json"
        results.write_text(json.dumps(info, indent=2) + "\n")
        print(results, flush=True)

    with patch.object(sys, "argv", [sys.argv[0], f"--config_path={checkpoint / 'train_config.json'}", *remaining]):
        run()


@contextmanager
def native_evaluation(
    output,
    contract,
    render_videos=False,
    timeout=600,
    initialization="task-default",
    capped=False,
    modalities=(),
    ipc_dir=None, eval_seed=2741, save_episodes=None,
):
    """Keep native evaluation while storing complete reports and controlling optional video."""
    from lerobot.envs import factory
    from lerobot.scripts import lerobot_eval, lerobot_train

    original = lerobot_eval.eval_policy_all
    original_check_served = factory.check_served

    def check_contract(served, expected, endpoint):
        """Reject a live server with another control layout even when native shapes match."""
        original_check_served(served, expected, endpoint)
        options = (served.get("kwargs") or {}).get("make_env_kwargs", {})
        live = options.get("contract", {})
        if set(options.get("tactile_modalities", [])) != set(modalities):
            raise ValueError("Live environment server tactile modalities differ from the policy")
        if live.get("signature") != contract["signature"]:
            raise ValueError(
                "Live env server contract differs from training/checkpoint; restart the matching deployment"
            )

    def evaluate(*args, **kwargs):
        """Save native metrics together with the checkpoint execution settings."""
        video_path = str(kwargs.get("videos_dir") or "")
        step_match = re.search(r"videos_step_(\d+)", video_path)
        policy = kwargs.get("policy")
        policy_cfg = getattr(policy, "config", None)
        # cuDNN tuning during training can retain large unused CUDA blocks.
        # Release only allocator cache before Isaac creates its render resources;
        # model/optimizer tensors stay live and keep their original precision.
        cuda_cache = None
        if str(getattr(policy_cfg, "device", "")).startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                with torch.cuda.device(policy_cfg.device):
                    torch.cuda.synchronize()
                    cuda_cache = {"reserved_before": torch.cuda.memory_reserved()}
                    torch.cuda.empty_cache()
                    cuda_cache["reserved_after"] = torch.cuda.memory_reserved()
                    cuda_cache["allocated"] = torch.cuda.memory_allocated()
                print("EVAL_CUDA_CACHE " + json.dumps(cuda_cache), flush=True)
        if not render_videos:
            kwargs.pop("max_episodes_rendered", None)
            kwargs.pop("videos_dir", None)
        # Keep the full native schema; trainer mutates its returned overall metrics later.
        directory = Path(output() if callable(output) else output) / "remote_eval"
        directory.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            run_dir = directory / f"eval_{number:04d}"
            report_path = run_dir.with_suffix(".json")
            if not report_path.exists():
                try:
                    run_dir.mkdir()
                    break
                except FileExistsError:
                    pass
            number += 1
        result = recorded_evaluation(original, kwargs, ipc_dir=ipc_dir, output=run_dir,
                                     seed=eval_seed, limit=save_episodes)
        report = copy.deepcopy(result)
        report["integration"] = {
            "task": contract["task"],
            "control_mode": contract["control_mode"],
            "contract_signature": contract["signature"],
            "initialization": initialization,
            "scope": "fixed demonstrated start diagnostic"
            if initialization == "demo"
            else "task reset distribution",
            "capped": capped,
            "evaluation_status": "smoke_test"
            if capped
            else "demonstration_start_diagnostic"
            if initialization == "demo"
            else "completed",
            "training_step": int(step_match.group(1)) if step_match else None,
            "tactile_modalities": list(modalities),
            "policy_type": getattr(policy_cfg, "type", None),
            "policy_pretrained_path": str(getattr(policy_cfg, "pretrained_path", None)),
            "n_action_steps": getattr(policy_cfg, "n_action_steps", None),
            "chunk_size": getattr(policy_cfg, "chunk_size", None),
            "horizon": getattr(policy_cfg, "horizon", None),
            "cuda_allocator": cuda_cache,
        }
        if any(row["metrics"].get("invalid_seeds") for row in report["per_task"]):
            report["integration"]["evaluation_status"] = "incomplete_simulator_errors"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        return result

    with (
        patch.object(factory, "SERVED_TIMEOUT_S", timeout),
        patch.object(factory, "check_served", check_contract),
        patch.object(lerobot_eval, "eval_policy_all", evaluate),
        patch.object(lerobot_train, "eval_policy_all", evaluate),
    ):
        yield
