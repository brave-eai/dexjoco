"""Scoped integration points for LeRobot 0.7.1.

The native CLI and training loop look up dependencies on their modules. Keep
these process-wide overrides inside one CLI invocation, never in Isaac workers.
"""
import sys
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch


def run_cli(run, args):
    """The native parser and nested policy option helpers both read sys.argv."""
    with patch.object(sys, "argv", [sys.argv[0], *args]):
        return run()


@contextmanager
def training_hooks(*, datasets, make_policy, save_checkpoint, processors=None,
                   sampler=None, evaluation=None, trackio=False):
    """Supply the hooks missing from the native train(cfg) signature."""
    from lerobot.scripts import lerobot_train

    with ExitStack() as stack:
        stack.enter_context(patch.object(lerobot_train, "make_train_eval_datasets", datasets))
        stack.enter_context(patch.object(lerobot_train, "make_policy", make_policy))
        stack.enter_context(patch.object(lerobot_train, "save_checkpoint", save_checkpoint))
        if processors is not None:
            stack.enter_context(patch.object(lerobot_train, "make_pre_post_processors", processors))
        if sampler is not None:
            make_loaders = lerobot_train.make_dataloaders

            @wraps(make_loaders)
            def dataloaders(cfg, dataset, eval_dataset, step, parallel_dims):
                create_sampler = sampler(cfg, dataset, step, parallel_dims)
                with patch.object(lerobot_train, "EpisodeAwareSampler", create_sampler):
                    return make_loaders(cfg, dataset, eval_dataset, step, parallel_dims)

            stack.enter_context(patch.object(lerobot_train, "make_dataloaders", dataloaders))
        if evaluation is not None:
            evaluate = stack.enter_context(evaluation)
            if trackio:
                evaluate = stack.enter_context(_trackio_videos(evaluate))
            stack.enter_context(patch.object(lerobot_train, "eval_policy_all", evaluate))
        yield


@contextmanager
def _trackio_videos(evaluate):
    """0.7.1 indexes video_paths[0] even when there are no recorded videos."""
    from lerobot.common.trackio_utils import TrackioLogger

    log_video = TrackioLogger.log_video

    def log_if_present(logger, path, *args, **kwargs):
        if path is not None:
            return log_video(logger, path, *args, **kwargs)

    def tracked_eval(**kwargs):
        result = evaluate(**kwargs)
        if not result["overall"]["video_paths"]:
            result["overall"]["video_paths"] = [None]
        return result

    with patch.object(TrackioLogger, "log_video", log_if_present):
        yield tracked_eval


def validate_reset_options(served, expected):
    """LeRobot only warns about kwargs, including a different fixture or rollout cap."""
    def options(config):
        return (config.get("kwargs") or {}).get("make_env_kwargs") or {}

    actual, requested = options(served), options(expected)
    for field, default in (("initialization", "task-default"), ("max_steps", None), ("reset_episode", None)):
        if actual.get(field, default) != requested.get(field, default):
            raise ValueError(f"Live environment differs from client configuration: {field}")


@contextmanager
def served_environment(timeout, validate):
    """Check the live server descriptor while LeRobot creates the remote env."""
    from lerobot.envs import factory

    original = factory.check_served

    def check_served(served, expected, endpoint):
        original(served, expected, endpoint)
        validate_reset_options(served, expected)
        validate(served)

    with (
        patch.object(factory, "SERVED_TIMEOUT_S", timeout),
        patch.object(factory, "check_served", check_served),
    ):
        yield


def evaluate_tasks(evaluate, evaluate_one, **kwargs):
    """Retain native task scheduling and aggregation with our per-seed runner."""
    from lerobot.scripts import lerobot_eval

    with patch.object(lerobot_eval, "eval_one", evaluate_one):
        return evaluate(**kwargs)


def create_conversion_dataset(**kwargs):
    """Keep offline encoding lossless on both LeRobot 0.7.1 writer APIs."""
    from inspect import signature
    from queue import Full

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if "encoder_drop_on_full" in signature(LeRobotDataset.create).parameters:
        return LeRobotDataset.create(**kwargs, encoder_drop_on_full=False)

    dataset = LeRobotDataset.create(**kwargs)
    encoder = dataset.writer._streaming_encoder
    if encoder is not None:
        # Older streaming encoders silently skip frames on timeout. Only override
        # this conversion's writer and check worker health between bounded waits.
        def feed_frame(video_key, image):
            frame = image.copy()
            while encoder._threads[video_key].is_alive():
                try:
                    encoder._frame_queues[video_key].put(frame, timeout=0.1)
                    return
                except Full:
                    continue
            raise RuntimeError(f"Encoder thread for {video_key} stopped during conversion")

        encoder.feed_frame = feed_frame
    return dataset


@contextmanager
def conversion_writers(codec, from_dict, compute_stats):
    """Override only LeRobot writer bindings, never PyArrow or datasets globally.

    The native writer hardcodes Snappy, Dataset.from_dict and episode statistics.
    The metadata writer also flushes buffered episodes during finalize().
    """
    from types import SimpleNamespace

    import pyarrow.parquet as pq
    from lerobot.datasets import dataset_metadata, dataset_writer
    from lerobot.datasets.io_utils import DEFAULT_TASKS_PATH

    compression = {"compression": codec}
    if codec == "zstd":
        compression["compression_level"] = 3

    def writer(*args, **kwargs):
        return pq.ParquetWriter(*args, **{**kwargs, **compression})

    def write_tasks(tasks, root):
        path = root / DEFAULT_TASKS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        tasks.to_parquet(path, **compression)

    parquet = SimpleNamespace(ParquetWriter=writer)
    tables = SimpleNamespace(Dataset=SimpleNamespace(from_dict=from_dict))
    with (
        patch.object(dataset_writer, "pq", parquet),
        patch.object(dataset_metadata, "pq", parquet),
        patch.object(dataset_metadata, "write_tasks", write_tasks),
        patch.object(dataset_writer, "datasets", tables),
        patch.object(dataset_writer, "compute_episode_stats", compute_stats),
    ):
        yield
