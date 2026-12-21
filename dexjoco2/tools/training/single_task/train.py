"""Train a DexJoCo policy on a single-task control view."""

import argparse
from pathlib import Path

from tools.training.common.eval_recording import recording_args
from tools.training.common.lerobot_compat import run_cli
from tools.training.common.policy_contract import MODES, read_contract
from tools.training.common.trainer import rgb_argument


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--task")
    parser.add_argument("--control-mode", choices=MODES)
    rgb_argument(parser)
    parser.add_argument("--env-config", type=Path, help="Client JSON from dexjoco2-prepare-env")
    parser.add_argument("--tactile-pretrained-checkpoint", type=Path)
    parser.add_argument("--render-videos", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    recording_args(parser)
    args, remaining = parser.parse_known_args()

    from lerobot.configs import parser as native_parser
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig

    from tools.training.common.evaluation import env_config, native_evaluation, validate_env, validate_env_tactile
    from tools.training.common.trainer import resolve_training, train
    from tools.training.policies import LEGACY_POLICY_TYPES, register_policies

    register_policies()
    if args.list_models:
        choices = set(PreTrainedConfig.get_known_choices()).difference(LEGACY_POLICY_TYPES, {"pi05"})
        print("\n".join(sorted(choices)))
        return
    if any(arg in ("-h", "--help") for arg in remaining):
        parser.print_help()
    elif not args.task or not args.control_mode:
        parser.error("--task and --control-mode are required")
    flags = {arg.split("=", 1)[0] for arg in remaining}
    if args.env_config and not flags.intersection(("--eval.batch_size", "--config_path")):
        remaining.append("--eval.batch_size=2")

    @native_parser.wrap()
    def run(cfg: TrainPipelineConfig):
        if not cfg.dataset.root:
            raise ValueError("--dataset.root is required")
        contract = read_contract(cfg.dataset.root, args.control_mode, args.task)
        modalities = resolve_training(cfg, contract, args.tactile_pretrained_checkpoint)
        if args.env_config:
            cfg.env = env_config(args.env_config, contract)
        evaluation = None
        if cfg.env_eval_freq and cfg.env is not None:
            validate_env(cfg.env, contract)
            validate_env_tactile(cfg.env, modalities)
            options = cfg.env.make_env_kwargs
            evaluation = native_evaluation(
                lambda: cfg.output_dir, contract, args.render_videos, ipc_dir=options["ipc_dir"],
                eval_seed=args.eval_seed, save_episodes=args.save_episodes, modalities=modalities,
                timeout=options.get("timeout", 600), initialization=options.get("initialization", "task-default"),
                capped=options.get("max_steps") is not None or cfg.eval.max_episode_steps is not None,
            )
        elif cfg.env_eval_freq:
            if "--env_eval_freq" in flags:
                raise ValueError("Nonzero env_eval_freq requires --env-config")
            cfg.env_eval_freq = 0
        train(cfg, contract, modalities, weights=args.tactile_pretrained_checkpoint,
              evaluation=evaluation, dry_run=args.dry_run, rgb_source=args.rgb_source)

    run_cli(run, remaining)


if __name__ == "__main__":
    main()
