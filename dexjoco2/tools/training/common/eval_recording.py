"""Coordinate native evaluation recordings across LeRobot and its Isaac workers."""

import argparse
import fcntl
import json
import os
import shutil
import traceback
from fractions import Fraction
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from .lerobot_compat import evaluate_tasks


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def recording_args(parser):
    parser.add_argument("--save-episodes", type=nonnegative, metavar="N",
                        help="Save the first N episodes of each task per evaluation (default: all)")
    parser.add_argument("--eval-seed", type=nonnegative, default=2741,
                        help="First environment reset seed for each task (default: 2741)")


def recorded_evaluation(evaluate, kwargs, *, ipc_dir, output, seed, limit):
    """RemoteVectorEnv transmits seeds only. Use its shared IPC mount for the recording plan."""
    from lerobot.utils.random_utils import seeded_context

    ipc = Path(ipc_dir)
    ipc.mkdir(parents=True, exist_ok=True)
    count = kwargs["n_episodes"] if limit is None else min(limit, kwargs["n_episodes"])
    tasks = list(kwargs["envs"])
    plan_path = ipc / "recording.json"
    with (ipc / "recording.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = Path(output).resolve()
        root.mkdir(parents=True, exist_ok=True)
        destination = root / "trajectory"
        if destination.exists():
            raise FileExistsError(f"Trajectory directory already exists: {destination}")
        # Isaac containers can write to the shared project even when the final
        # training output lives on a host-only mount.
        staging = Path(os.environ.get("DEXJOCO_EVAL_STAGING_DIR", root)).resolve()
        staging.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix=".recording-", dir=staging))
        plan = dict(directory=str(directory), first_seed=seed, count=count,
                    max_steps=kwargs.get("max_episode_steps"), tasks=tasks)
        external = os.getenv("DEXJOCO_EVAL_TRACE_DIR")
        trace_root = Path(external).resolve() / directory.name.lstrip(".") if external else directory / "seed_traces"
        plan["trace_root"] = str(trace_root)
        temporary = plan_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(plan))
        temporary.replace(plan_path)
        try:
            with seeded_context(seed):
                result = evaluate_tasks(evaluate, partial(evaluate_seeds, plan), **dict(kwargs, start_seed=seed))
        finally:
            plan_path.unlink(missing_ok=True)
    for task in tasks:
        expected = set(range(seed, seed + count))
        metrics, = [row["metrics"] for row in result["per_task"] if row["task_group"] == task]
        expected.difference_update(metrics["invalid_seeds"])
        if set(published(directory, task)) != expected:
            raise RuntimeError(f"{task}: missing or duplicate native episodes in {directory}; "
                               "check that the simulator shares the IPC and output directories")
    if directory.parent == root:
        directory.rename(destination)
    else:
        # Keep the shared original until the full cross-filesystem copy succeeds.
        with TemporaryDirectory(prefix=".publishing-", dir=root) as temporary:
            copy = Path(temporary) / destination.name
            shutil.copytree(directory, copy)
            copy.rename(destination)
        shutil.rmtree(directory)
    plan["directory"] = str(destination)
    if not external:
        plan["trace_root"] = str(destination / "seed_traces")
    result["dexjoco_recording"] = plan
    return result


def published(directory, task):
    rows = {}
    for path in (directory / task).glob("*/metadata.json"):
        if path.parent.name.startswith(".") or path.parent.name.endswith(".partial"):
            continue
        meta = json.loads(path.read_text())
        seed = meta["evaluation_seed"]
        if seed in rows or not (path.parent / "episode.zarr").is_dir():
            raise ValueError(f"Duplicate or incomplete episode {task}/{seed}: {path}")
        rows[seed] = meta
    return rows


def terminal_metrics(info):
    """Match the terminal step metrics provided to LeRobot for a completed rollout."""
    return dict(executed_physics_steps=info["executed_physics_steps"],
                task_terminated=info["task_terminated"],
                runner_step_limit_reached=info["runner_step_limit_reached"], simulator_error=False)


def completed_metrics(trace_root, task, seed):
    """Recover unsaved episodes only from an intact terminal trace of this run."""
    for path in (trace_root / task / f"seed-{seed}").glob("*.jsonl"):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 65536))
            tail = stream.read().splitlines()
            if not tail or not tail[-1].startswith(b'{"event":"episode_end",'):
                continue
            stream.seek(0)
            total, peak, success = 0., float("-inf"), False
            for line in stream:
                if not line.startswith((b'{"event":"transition",', b'{"event":"episode_end",')):
                    continue
                row = json.loads(line)
                total += row["reward"]
                peak = max(peak, row["reward"])
                success |= bool(row["success"])
            return dict(sum_reward=total, max_reward=peak, success=success,
                        metrics=terminal_metrics(row["task_info"]))
    return None


class SeededVectorEnv:
    """One rollout's seed vector, including disabled slots for padding/retries."""

    def __init__(self, env, seeds):
        self.env = env
        self.seeds = seeds

    def reset(self, *, seed=None, **kwargs):
        return self.env.reset(seed=self.seeds, **kwargs)

    def __getattr__(self, name):
        return getattr(self.env, name)


def evaluate_seeds(plan, env, **kwargs):
    from .arm_mask import for_task
    from lerobot.env_server.client import RemoteVectorEnv
    from lerobot.scripts import lerobot_eval
    from lerobot.sim.local_vector_env import LocalVectorEnv
    try:
        from lerobot.transport import ErrorCode, ProtocolError
    except ImportError:
        # Some LeRobot 0.7.1 checkouts export these only from the protocol module.
        from lerobot.transport.protocol.envelope import ErrorCode, ProtocolError

    task = env.task_group
    kwargs["preprocessor"] = for_task(kwargs["preprocessor"], task)
    first = kwargs.pop("start_seed")
    count = kwargs.pop("n_episodes")
    directory = Path(plan["directory"])
    summaries = directory / "seed_results" / task
    summaries.mkdir(parents=True, exist_ok=True)
    records, retried = {}, []
    if kwargs.get("max_episodes_rendered", 0):
        # RemoteVectorEnv sends float fps. PyAV requires an integer or rational rate.
        env.metadata["render_fps"] = Fraction(str(env.metadata["render_fps"]))

    def record(seed, metrics):
        row = dict(metrics, seed=seed, episode_ix=seed - first)
        path = summaries / f"{seed}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False))
        tmp.replace(path)
        records[seed] = row

    def attempt(batch, number, slot=0):
        # LeRobot always resets the full vector. Mask padding and pin retries to the original slot.
        seeds = [None] * env.num_envs
        seeds[slot:slot + len(batch)] = batch
        print(f"EVAL {task}: seeds {batch}, attempt {number}", flush=True)
        options = dict(kwargs)
        for key in ("recording_dir", "videos_dir"):
            if options.get(key) is not None:
                options[key] = Path(options[key]) / f"seed-{batch[0]}-attempt-{number}"
        remaining = kwargs.get("max_episodes_rendered", 0) - (batch[0] - first)
        # LeRobot renders a prefix of slots. Keep only the actual seed's video on retry.
        options["max_episodes_rendered"] = slot + min(len(batch), remaining) if remaining > 0 else 0
        try:
            result = lerobot_eval.eval_policy(
                SeededVectorEnv(env, seeds), start_seed=batch[0] - slot,
                n_episodes=slot + len(batch), **options,
            )
        except (RuntimeError, ProtocolError, OSError) as exc:
            # A dead vector process loses the batch. Reopen only for known simulator failures.
            message = str(exc)
            lost = (message.startswith("Environment process exited with code ")
                    or message == "got end of file during message" or "[DEXJOCO_SIM_FAULT]" in message)
            if not lost:
                raise
            if (isinstance(env, RemoteVectorEnv) and isinstance(exc, ProtocolError)
                    and exc.code == ErrorCode.EXECUTION):
                env.client.close()
            elif isinstance(env, LocalVectorEnv):
                env._close_envs()
            else:
                raise
            with (summaries / "errors.jsonl").open("a") as out:
                out.write(json.dumps(dict(seeds=batch, attempt=number, traceback=traceback.format_exc())) + "\n")
        else:
            videos = dict(enumerate(result.get("video_paths", [])))
            predictions = dict(enumerate(result.get("predicted_video_paths", [])))
            rows = zip(batch, result["per_episode"][slot:], strict=True)
            for i, (seed, row) in enumerate(rows, slot):
                if seed != row["seed"]:
                    raise ValueError(f"{task}: unexpected LeRobot seed {row['seed']}, expected {seed}")
                if not row["metrics"]["simulator_error"]:
                    for paths, key in ((videos, "video_path"), (predictions, "predicted_video_path")):
                        if i in paths:
                            path = paths.pop(i)
                            if Path(path).is_file() and Path(path).stat().st_size:
                                row[key] = path
                            else:
                                print(f"EVAL {task}: missing video for seed {seed}: {path}", flush=True)
                    record(seed, row)
            for path in (*videos.values(), *predictions.values()):
                Path(path).unlink(missing_ok=True)
        for seed in batch:
            if seed in records:
                continue
            # A worker can exit between publishing the episode and sending the final observation.
            if seed < first + plan["count"]:
                metrics = published(directory, task).get(seed, {}).get("evaluation_metrics")
            else:
                metrics = completed_metrics(Path(plan["trace_root"]), task, seed)
            if metrics is not None:
                record(seed, metrics)

    seeds = list(range(first, first + count))
    for index in range(0, count, env.num_envs):
        batch = seeds[index:index + env.num_envs]
        attempt(batch, 1)
        for slot, seed in enumerate(batch):
            if seed not in records:
                retried.append(seed)
                for number in (2, 3):
                    attempt([seed], number, slot)
                    if seed in records:
                        break
                else:
                    record(seed, {"status": "simulator_error"})
                    print(f"EVAL {task}: simulator_error seed={seed}", flush=True)

    invalid = [s for s in seeds if records[s].get("status") == "simulator_error"]
    valid = [records[s] for s in seeds if s not in invalid]
    return dict(sum_rewards=[r["sum_reward"] for r in valid], max_rewards=[r["max_reward"] for r in valid],
                successes=[r["success"] for r in valid], seeds=[r["seed"] for r in valid],
                requested_episodes=count, valid_episodes=len(valid), simulator_errors=len(invalid),
                invalid_seeds=invalid, retried_seeds=retried, per_episode=valid,
                video_paths=[r["video_path"] for r in valid if "video_path" in r],
                predicted_video_paths=[r["predicted_video_path"] for r in valid if "predicted_video_path" in r])


def start_writer(env, destination, seed):
    from dexjoco2.data.episode_writer import EpisodeWriter
    from dexjoco2.data.samples import dataset_metadata, tactile_metadata
    from dexjoco2.simulation.assets import scene_asset_metadata
    from dexjoco2.simulation.state import simulation_configuration
    from dexjoco2.tasks import load_task, load_task_config

    scene, _ = load_task(env.task_name)
    if not hasattr(env, "scene_assets"):
        env.scene_assets = scene_asset_metadata(env.task_name, scene)
    config = load_task_config(env.task_name)
    source = env.episode.metadata
    metadata = dataset_metadata(env.native_task, env.session)
    metadata.update(env.scene_assets)
    metadata.update(env.cameras.metadata())
    metadata.update(tactile_metadata(env.native_task.tactile))
    metadata.update(episode_source="policy_evaluation", evaluation_seed=seed,
                    fixture_id=source["episode_id"], operation_mode=source["operation_mode"],
                    policy_sides=list(env.contract["sides"]), execution_sides=list(env.session.active_sides),
                    reset_recipe=env.reset_recipe, scene_file=str(scene),
                    physics_hz=env.session.physics_hz, render_hz=env.episode.fps,
                    post_success_seconds=0., success_sim_time=None, video_timebase="simulation",
                    rendering_mode="quality", renderer=source.get("renderer", "rtx"),
                    samples_per_pixel=source.get("samples_per_pixel"),
                    stationary_render_updates=env.rendering.updates, save_depth=False,
                    simulation_configuration=simulation_configuration(env.runtime))
    writer = EpisodeWriter(destination, metadata, env.episode.fps, blocking=True,
                           task_fields=config.DATA_FIELDS, comparison_fields=tuple(config.REPLAY_TOLERANCES))
    try:
        writer.set_initialization(env.session.initialization)
    except BaseException:
        writer.close()
        raise
    return writer
