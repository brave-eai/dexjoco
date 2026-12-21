"""Train a DexJoCo policy on a merged LeRobot dataset."""

import argparse
from pathlib import Path

from tools.training.common.eval_recording import recording_args
from tools.training.common.lerobot_compat import run_cli
from tools.training.common.policy_contract import merged_sources, read_contract
from tools.training.common.trainer import rgb_argument
from tools.training.multi_task.suite import evaluation_args, evaluation_env
from tools.training.multi_task.task_sampler import resolve_sampling


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    evaluation_args(parser)
    rgb_argument(parser)
    parser.add_argument("--task-sampling", choices=("balanced", "frame"))
    parser.add_argument("--tactile-pretrained-checkpoint", type=Path)
    parser.add_argument("--render-videos", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    recording_args(parser)
    args, remaining = parser.parse_known_args()
    if any(arg in ("-h", "--help") for arg in remaining):
        parser.print_help()

    from lerobot.configs import parser as native_parser
    from lerobot.configs.train import TrainPipelineConfig

    from tools.training.common.evaluation import native_evaluation
    from tools.training.common.trainer import resolve_training, train
    from tools.training.policies import register_policies

    register_policies()
    flags = {arg.split("=", 1)[0] for arg in remaining}
    if args.sim_python and not flags.intersection(("--eval.batch_size", "--config_path")):
        remaining.append("--eval.batch_size=6")

    @native_parser.wrap()
    def run(cfg: TrainPipelineConfig):
        if not cfg.dataset.root:
            raise ValueError("--dataset.root must be a merged LeRobot dataset")
        merged_sources(cfg.dataset.root)
        contract = read_contract(cfg.dataset.root, "bimanual")
        modalities = resolve_training(cfg, contract, args.tactile_pretrained_checkpoint)
        evaluation = None
        if cfg.env_eval_freq and (args.sim_python or cfg.env is not None):
            cfg.env = evaluation_env(args, cfg, modalities)
            evaluation = native_evaluation(
                lambda: cfg.output_dir, contract, args.render_videos, ipc_dir=cfg.env.make_env_kwargs["ipc_dir"],
                modalities=modalities, eval_seed=args.eval_seed, save_episodes=args.save_episodes,
                capped=cfg.eval.max_episode_steps is not None,
            )
        elif cfg.env_eval_freq:
            if "--env_eval_freq" in flags:
                raise ValueError("Nonzero env_eval_freq requires --sim-python")
            cfg.env_eval_freq = 0
        train(cfg, contract, modalities, weights=args.tactile_pretrained_checkpoint,
              evaluation=evaluation, sampling=resolve_sampling(cfg, args.task_sampling), dry_run=args.dry_run,
              rgb_source=args.rgb_source)

    run_cli(run, remaining)


if __name__ == "__main__":
    main()
