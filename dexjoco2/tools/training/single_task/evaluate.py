"""Evaluate a single-task checkpoint in Isaac Sim."""

import argparse
from pathlib import Path

from tools.training.common.evaluation import checkpoint_args, env_config, evaluate_checkpoint, validate_env_tactile
from tools.training.common.policy_contract import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", required=True)
    parser.add_argument("--control-mode", choices=MODES, required=True)
    parser.add_argument("--env-config", type=Path, required=True)
    checkpoint_args(parser)
    if any(flag in ("-h", "--help") for flag in __import__("sys").argv[1:]):
        parser.print_help()
        return
    args, remaining = parser.parse_known_args()

    def configure_env(cfg, contract, modalities):
        env = env_config(args.env_config, contract)
        validate_env_tactile(env, modalities)
        return env

    evaluate_checkpoint(args, remaining, configure_env, control_mode=args.control_mode, task=args.task)


if __name__ == "__main__":
    main()
