"""Run a private diagnostic Sync evaluation on standard DexJoCo2 cases."""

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

from dexjoco2_common.leaderboard.bundle import PROTOCOL, canonical, digest, load_catalog
from dexjoco2_common.leaderboard.freeze import file_hash
from dexjoco2_common.leaderboard.manifest import manifest
from dexjoco2_common.leaderboard.protocol import tactile_rates
from tools.training.common.sim.envhub import parse_sim_devices

from .evaluator import Slot, evaluate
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


def main():
    catalog, fingerprint = load_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or matching private run directory")
    parser.add_argument("--task", action="append", choices=sorted(catalog["tasks"]))
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--debug-steps", type=int, help="Stop after this many actions, independently of task limits")
    parser.add_argument("--sim-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--sim-devices", type=parse_sim_devices, default=["cuda:0"])
    parser.add_argument("--sim-timeout", type=float, default=180)
    parser.add_argument("--policy-timeout", type=float, default=60)
    parser.add_argument("--finger-wrench", action="store_true")
    parser.add_argument("--deform-map", action="store_true")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--policy-script", type=Path, help="Self-contained Python policy using the stdio service")
    backend.add_argument("--checkpoint", type=Path, help="Local LeRobot RGB checkpoint")
    parser.add_argument("--trusted-local", action="store_true",
                        help="Disable the Bubblewrap sandbox for trusted local development only")
    args = parser.parse_args()
    tasks = args.task or ["insert_usb", "cabinet_retrieval"]
    if (len(set(tasks)) != len(tasks) or not 1 <= args.episodes_per_task <= 75
            or (args.debug_steps is not None and args.debug_steps < 1)
            or any(not math.isfinite(v) or v <= 0 for v in (args.sim_timeout, args.policy_timeout))):
        parser.error("Use unique tasks, 1–75 episodes, positive timeouts and a positive step cap")
    output = args.output.resolve()
    rates = tactile_rates(30 if args.finger_wrench else None, 30 if args.deform_map else None)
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
    run = dict(protocol=PROTOCOL, mode="sync", suite="public", suite_sha256=fingerprint, system_id=system,
               evaluation="diagnostic", isolation="trusted-local" if args.trusted_local else "bubblewrap",
               delivered_hz=rates, debug_steps=args.debug_steps)
    cases = []
    for task in tasks:
        standard = [c for c in manifest("sync", tasks=[task]) if c["condition"] == "standard"]
        cases.extend(standard[:args.episodes_per_task])

    cancel = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: cancel.set())
    with tempfile.TemporaryDirectory(prefix="dex-sync-") as sockets:
        slots = []
        for i, device in enumerate(args.sim_devices):
            directory = output / "workers" / str(i)
            worker = partial(open_worker, rates=rates, interpreter=args.sim_python.absolute(),
                             device=device, directory=directory, socket_dir=sockets,
                             cancel=cancel, timeout=args.sim_timeout)
            policy = partial(PolicyClient, command, rates, output / f"policy-{i}.log",
                             cancel=cancel, timeout=args.policy_timeout)
            slots.append(Slot(worker, policy, cancel))
        try:
            rows = evaluate(cases, run, output, slots, cancel, debug_steps=args.debug_steps)
        except CancelledError:
            print("Evaluation interrupted. Completed episodes are available for resume.", file=sys.stderr)
            raise SystemExit(130) from None
    counts = Counter(row["outcome"] for row in rows)
    print(canonical(dict(evaluation="diagnostic", outcomes=counts, directory=str(output))))
    if any(key in counts for key in ("policy_error", "invalid_config", "simulator_fault")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
