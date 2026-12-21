"""Run Sync or measured-latency Real-Time Async on public DexJoCo2 cases."""

import argparse
from collections import Counter
from concurrent.futures import CancelledError
from functools import partial
import math
from pathlib import Path
import signal
import sys
import tempfile
import threading

from dexjoco2_common.leaderboard.bundle import PROTOCOL, RULES, canonical, digest, load_catalog
from dexjoco2_common.leaderboard.freeze import file_hash
from dexjoco2_common.leaderboard.manifest import CONDITIONS, PAIRS, PUBLIC, manifest
from dexjoco2_common.leaderboard.protocol import ASYNC, ASYNC_SETTINGS, deform_options, tactile_rates
from tools.training.common.sim.envhub import parse_sim_devices

from .evaluator import Slot, evaluate
from .options import add_deform_arguments, deform_settings
from .policy import PolicyClient, launch_command
from .simulation import open_worker


def identity(script, checkpoint):
    if script:
        return "script-" + file_hash(script)
    if checkpoint:
        files = {str(p.relative_to(checkpoint)): file_hash(p)
                 for p in sorted(checkpoint.rglob("*")) if p.is_file()}
        if "config.json" not in files:
            raise ValueError("Expected a local pretrained_model directory")
        return "lerobot-" + digest(files)
    return "hold"


def select_cases(tasks, condition, count, shard, shards, *, mode="sync"):
    """Apply the diagnostic cap before partitioning so shard count cannot change the sample."""
    selected = []
    for case in manifest(mode, tasks=tasks, shard=shard, shards=shards):
        index = PUBLIC.index(case["seed"]) * PAIRS + case["pair_index"]
        if index < count and condition in ("paired", case["condition"]):
            selected.append(case)
    # Keep standard cases together so a slot can reuse the scene across seeds.
    return sorted(selected, key=lambda c: (tasks.index(c["task"]), CONDITIONS.index(c["condition"])))


def main():
    catalog, fingerprint = load_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or matching private run directory")
    parser.add_argument("--mode", choices=RULES["modes"], default="sync")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", action="append", choices=sorted(catalog["tasks"]))
    selection.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--condition", choices=["standard", "randomized", "paired"], default="paired")
    parser.add_argument("--episodes-per-task", type=int, help="Diagnostic cases per task per condition (default 1)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--full", action="store_true", help="All public pairs, optionally partitioned across runs")
    parser.add_argument("--agent", help="Agent tag for a full evaluation")
    parser.add_argument("--policy-scope", choices=("single_frozen", "task_specific"), default="single_frozen")
    parser.add_argument("--external-data", action="append", default=[], help="One training data source per flag")
    parser.add_argument("--debug-steps", type=int, help="Stop after this many actions, independently of task limits")
    parser.add_argument("--sim-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--sim-devices", type=parse_sim_devices, default=["cuda:0"])
    parser.add_argument("--sim-timeout", type=float, default=180)
    parser.add_argument("--policy-timeout", type=float, default=60)
    wrench_hz, map_hz = RULES["tactile_hz"]["finger_wrench"], RULES["tactile_hz"]["deform_map"]
    parser.add_argument("--finger-wrench", type=int, nargs="?", const=RULES["tactile_default_hz"], choices=wrench_hz)
    add_deform_arguments(parser)
    parser.add_argument("--used-finger-wrench", type=int, choices=(0, *wrench_hz))
    parser.add_argument("--used-deform-map", type=int, choices=(0, *map_hz))
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--policy-script", type=Path, help="Self-contained Python policy using the stdio service")
    backend.add_argument("--checkpoint", type=Path, help="Local LeRobot RGB checkpoint")
    parser.add_argument("--trusted-local", action="store_true",
                        help="Disable the Bubblewrap sandbox for trusted local development only")
    args = parser.parse_args()
    if args.full and (args.task or args.condition != "paired" or args.debug_steps is not None
                      or args.episodes_per_task is not None or args.trusted_local or not args.agent):
        parser.error("--full requires --agent, isolation and all paired cases without debug limits")
    tasks = list(catalog["tasks"]) if args.all_tasks or args.full else args.task or ["insert_usb", "cabinet_retrieval"]
    count = len(PUBLIC) * PAIRS if args.full else (1 if args.episodes_per_task is None else args.episodes_per_task)
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    if (len(set(tasks)) != len(tasks) or not 1 <= count <= len(PUBLIC) * PAIRS
            or (args.debug_steps is not None and args.debug_steps < 1)
            or any(not math.isfinite(v) or v <= 0 for v in (args.sim_timeout, args.policy_timeout))):
        parser.error("Use unique tasks, 1–75 episodes, positive timeouts and a positive step cap")
    output = args.output.resolve()
    map_rate, deform = deform_settings(parser, args)
    rates = tactile_rates(args.finger_wrench, map_rate)
    usage = dict(finger_wrench=args.used_finger_wrench, deform_map=args.used_deform_map)
    if args.full and args.policy_script and any(usage[k] is None for k in rates):
        parser.error("Declare actual sensor use with --used-finger-wrench or --used-deform-map (0 if unused)")
    used = tactile_rates(args.used_finger_wrench or None, args.used_deform_map or None)
    if any(v > rates.get(k, 0) for k, v in used.items()) or (used and not args.policy_script):
        parser.error("Only a custom policy can declare use of delivered tactile samples")
    if args.checkpoint and rates:
        parser.error("Use the RGB adapter without tactile inputs or supply a custom policy")
    script = args.policy_script.resolve() if args.policy_script else None
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    shared = [Path("/usr"), args.policy_python.absolute().parent.parent, Path(__file__).resolve().parents[1]]
    if checkpoint:
        shared.append(checkpoint)
    if any(output.is_relative_to(p.resolve()) for p in shared):
        parser.error("Keep evaluator output outside all policy mounts")
    if script and not script.is_file():
        parser.error("--policy-script must identify one Python file")
    command = launch_command(args.policy_python, script, checkpoint, trusted_local=args.trusted_local)
    system = identity(script, checkpoint)
    run = dict(protocol=PROTOCOL, mode=args.mode, suite="public", suite_sha256=fingerprint, system_id=system,
               evaluation="full" if args.full else "diagnostic", delivered_hz=rates, **deform_options(rates, deform))
    if args.mode == ASYNC:
        run["async_settings"] = dict(ASYNC_SETTINGS)
    if args.full or args.agent or args.external_data or args.policy_scope != "single_frozen" or any(
            rate is not None for rate in usage.values()):
        run.update(used_hz=used, agent=args.agent, external_data=args.external_data, policy_scope=args.policy_scope)
    if not args.full:
        run.update(isolation="trusted-local" if args.trusted_local else "bubblewrap", debug_steps=args.debug_steps)
    cases = select_cases(tasks, args.condition, count, args.shard, args.shards, mode=args.mode)
    if not cases:
        parser.error("No cases in this shard. Select more cases or fewer shards.")

    cancel = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: cancel.set())
    with tempfile.TemporaryDirectory(prefix="dex-eval-") as sockets:
        slots = []
        for i, device in enumerate(args.sim_devices):
            directory = output / "workers" / str(i)
            worker = partial(open_worker, rates=rates, interpreter=args.sim_python.absolute(),
                             device=device, directory=directory, socket_dir=sockets,
                             cancel=cancel, timeout=args.sim_timeout, deform=deform)
            policy = partial(PolicyClient, command, rates, output / f"policy-{i}.log",
                             cancel=cancel, timeout=args.policy_timeout, deform=deform, mode=args.mode)
            slots.append(Slot(worker, policy, cancel))
        try:
            rows = evaluate(cases, run, output, slots, cancel, debug_steps=args.debug_steps)
        except CancelledError:
            print("Evaluation interrupted. Completed episodes are available for resume.", file=sys.stderr)
            raise SystemExit(130) from None
    counts = Counter(row["outcome"] for row in rows)
    print(canonical(dict(mode=args.mode, evaluation=run["evaluation"], outcomes=counts, directory=str(output))))
    if any(key in counts for key in ("policy_error", "invalid_config", "simulator_fault")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
