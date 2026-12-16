"""Evaluate a merged-dataset checkpoint on a subset or all of its tasks."""

import argparse

from tools.training.common.evaluation import checkpoint_args, evaluate_checkpoint
from tools.training.multi_task.suite import evaluation_args, evaluation_env


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    checkpoint_args(parser)
    evaluation_args(parser)
    args, remaining = parser.parse_known_args()

    def configure_env(cfg, contract, modalities):
        return evaluation_env(args, cfg, modalities)

    evaluate_checkpoint(args, remaining, configure_env, control_mode="bimanual")


if __name__ == "__main__":
    main()
