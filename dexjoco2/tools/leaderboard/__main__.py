"""Run Sync or measured-latency Real-Time Async on DexJoCo2 cases."""

import argparse
from concurrent.futures import CancelledError
from functools import partial
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading

from dexjoco2_common.leaderboard.bundle import PROTOCOL, RULES, digest, load_catalog
from dexjoco2_common.leaderboard.manifest import CONDITIONS, PAIRS, PUBLIC, TIERS, Suite, manifest
from dexjoco2_common.leaderboard.protocol import ASYNC, ASYNC_SETTINGS, deform_options
from dexjoco2_common.leaderboard.scoring import METHOD_TYPES, MODEL_FIELDS, validate_model, validate_usage
from dexjoco2_common.leaderboard.transport import PendingExits
from tools.training.common.sim.envhub import parse_sim_devices

from .evaluator import Slot, evaluate
from .options import add_policy_arguments, policy_settings, policy_timeouts, prepare_policy
from .policy import PolicyClient
from .progress import WorkerProgress
from .reporting import summary
from .runtime import environment
from .simulation import open_worker


def select_cases(tasks, condition, count, shard, shards, *, mode="sync", suite=Suite(), tier="full"):
    """Apply the diagnostic cap before partitioning so shard count cannot change the sample."""
    selected = []
    for case in manifest(mode, suite=suite, tier=tier, tasks=tasks, shard=shard, shards=shards):
        index = suite.seeds.index(case["seed"]) * PAIRS + case["pair_index"]
        if index < count and condition in ("paired", case["condition"]):
            selected.append(case)
    # Keep standard cases together so a slot can reuse the scene across seeds.
    return sorted(selected, key=lambda c: (tasks.index(c["task"]), CONDITIONS.index(c["condition"])))


def parse_args(parser, argv, tasks):
    parser.add_argument("--output", type=Path, required=True, help="New or matching private run directory")
    parser.add_argument("--progress", choices=("auto", "plain", "off"), default="auto",
                        help="Live terminal display, periodic text, or no progress output. Always save progress.json.")
    add_policy_arguments(parser)
    parser.add_argument("--private-seeds", type=Path, help="Official use only, outside all policy mounts")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", action="append", choices=sorted(tasks))
    selection.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--condition", choices=["standard", "randomized", "paired"], default="paired")
    parser.add_argument("--episodes-per-task", type=int, help="Diagnostic cases per task per condition (default 1)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    tiers = parser.add_mutually_exclusive_group()
    for name, spec in TIERS.items():
        size = len(tasks) * len(CONDITIONS) * spec["pairs"] * spec["seeds"]
        tiers.add_argument("--" + name, dest="tier", action="store_const", const=name,
                           help=f"{size} episodes, " + ("rankable" if spec["ranked"] else "local score only"))
    parser.add_argument("--extend-from", type=Path, help="Reuse a completed smaller tier in a new output directory")
    parser.add_argument("--model-name", help="Stable model or system name across versions")
    parser.add_argument("--model-version", help="Version of the evaluated system")
    parser.add_argument("--method-type", choices=METHOD_TYPES, help="How the system generates actions")
    parser.add_argument("--policy-scope", choices=("single_frozen", "task_specific"), default="single_frozen")
    parser.add_argument("--external-data", action="append", default=[], help="One training data source per flag")
    parser.add_argument("--debug-steps", type=int, help="Stop after this many actions, independently of task limits")
    parser.add_argument("--sim-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--sim-devices", type=parse_sim_devices, default=["cuda:0"])
    parser.add_argument("--sim-timeout", type=float, default=180)
    for sensor, rates in RULES["tactile_hz"].items():
        parser.add_argument("--used-" + sensor.replace("_", "-"), type=int, choices=(0, *rates),
                            help="Actual use in Hz. For Vision, omit both tactile inputs.")
    args = parser.parse_args(argv)
    if args.tier:
        if args.task or args.condition != "paired" or args.debug_steps is not None or args.episodes_per_task is not None:
            parser.error(f"--{args.tier} requires all paired cases without debug limits")
        try:
            validate_model(vars(args))
        except ValueError:
            parser.error(f"--{args.tier} requires --model-name, --model-version and --method-type")
    if args.extend_from and args.tier not in ("core", "full"):
        parser.error("--extend-from requires --core or --full")
    if args.private_seeds and (args.trusted_local or args.api_model):
        parser.error("Private evaluation requires offline Bubblewrap isolation")
    if args.tier or args.all_tasks:
        args.task = list(tasks)
    elif not args.task:
        args.task = ["insert_usb", "cabinet_retrieval"]
    if args.episodes_per_task is None:
        args.episodes_per_task = len(PUBLIC) * PAIRS if args.tier else 1
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    if (len(set(args.task)) != len(args.task) or not 1 <= args.episodes_per_task <= len(PUBLIC) * PAIRS
            or (args.debug_steps is not None and args.debug_steps < 1)
            or not math.isfinite(args.sim_timeout) or args.sim_timeout <= 0):
        parser.error(f"Use unique tasks, 1–{len(PUBLIC) * PAIRS} episodes, positive timeouts and a positive step cap")
    return args


def main(argv=None):
    catalog, fingerprint = load_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    args = parse_args(parser, argv, catalog["tasks"])
    output = args.output.resolve()
    script, checkpoint, rates, deform = policy_settings(parser, args)
    usage = {sensor: getattr(args, "used_" + sensor) for sensor in RULES["tactile_hz"]}
    if args.tier and script:
        for sensor in rates:
            if usage[sensor] is None:
                parser.error(f"Declare use with --used-{sensor.replace('_', '-')} or disable this input")
    used = {sensor: hz for sensor, hz in usage.items() if hz}
    if used and not script:
        parser.error("Only a custom policy can declare use of delivered tactile samples")
    if args.tier or used:
        try:
            validate_usage(rates, used)
        except ValueError as exc:
            parser.error(str(exc))
    shared = [Path("/usr"), args.policy_python.absolute().parent.parent, Path(__file__).resolve().parents[1]]
    if script or checkpoint:
        shared.append(script or checkpoint)
    if any(output.is_relative_to(p.resolve()) for p in shared):
        parser.error("Keep evaluator output outside all policy mounts")
    if args.private_seeds and any(args.private_seeds.resolve().is_relative_to(p.resolve()) for p in shared):
        parser.error("Keep the private seed file outside all policy mounts")
    if args.progress != "off" and (script or checkpoint):
        print("Checking policy files and devices…", flush=True)
    try:
        suite = Suite.from_file(args.private_seeds)
        system, devices, commands = prepare_policy(args, script, checkpoint, len(args.sim_devices))
        profile = environment(args, devices) if args.tier else None
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    run = dict(protocol=PROTOCOL, mode=args.mode, suite=suite.name, suite_sha256=fingerprint, system_id=system,
               isolation="trusted-local" if args.trusted_local else "bubblewrap",
               evaluation=args.tier or "diagnostic", delivered_hz=rates, **deform_options(rates, deform))
    if args.api_model:
        run["api_model"] = args.api_model
    if profile is not None:
        run["environment_sha256"] = digest(profile)
    elif any(d != "cpu" for d in devices):
        run.update(policy_devices=devices, torch_memory_mib=args.policy_memory_mib)
    if args.mode == ASYNC:
        run["async_settings"] = dict(ASYNC_SETTINGS)
    run.update(used_hz=used, external_data=args.external_data, policy_scope=args.policy_scope,
               **{k: vars(args)[k] for k in MODEL_FIELDS if vars(args)[k] is not None})
    if not args.tier:
        run["debug_steps"] = args.debug_steps
    cases = select_cases(args.task, args.condition, args.episodes_per_task, args.shard, args.shards,
                         mode=args.mode, suite=suite, tier=args.tier or "full")
    if not cases:
        parser.error("No cases in this shard. Select more cases or fewer shards.")

    cancel = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: cancel.set())
    with tempfile.TemporaryDirectory(prefix="dex-eval-") as sockets:
        slots = []
        for i, device in enumerate(args.sim_devices):
            directory = output / "workers" / str(i)
            state = WorkerProgress(device)
            pending_exits = PendingExits()
            worker = partial(open_worker, rates=rates, interpreter=args.sim_python.absolute(),
                             device=device, directory=directory, socket_dir=sockets,
                             cancel=cancel, timeout=args.sim_timeout, deform=deform, on_log=state.attach,
                             pending_exits=pending_exits)
            policy = partial(PolicyClient, commands[i], rates, output / f"policy-{i}.log",
                             cancel=cancel, **policy_timeouts(args), deform=deform, mode=args.mode,
                             pending_exits=pending_exits)
            slots.append(Slot(worker, policy, cancel, state=state))
        try:
            data = evaluate(cases, run, output, slots, cancel, debug_steps=args.debug_steps,
                            suite=suite, environment=profile, extend_from=args.extend_from, progress=args.progress)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"Evaluation failed: {exc}\n")
        except CancelledError:
            print("Evaluation interrupted. Completed episodes are available for resume.", file=sys.stderr)
            raise SystemExit(130) from None
    print(summary(data))
    print(f"Reports\n  {output / 'report.md'}\n  {output / 'report.json'}")
    if data["diagnostics"]["unresolved_episodes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
