"""Shared launcher options for evaluation, preflight and performance probes."""

import math
from pathlib import Path
import sys

from dexjoco2_common.leaderboard.bundle import RULES
from dexjoco2_common.leaderboard.protocol import tactile_rates

from .policy import has_bubblewrap, launch_command
from .runtime import identity, policy_devices


def add_policy_arguments(parser):
    parser.add_argument("--mode", choices=RULES["modes"], default="sync")
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--policy-device", default="cpu", help="cpu or cuda:N, optionally one per simulator slot")
    parser.add_argument("--policy-memory-mib", type=int, help="Optional per-process PyTorch CUDA allocator limit")
    parser.add_argument("--policy-timeout", type=float, default=60)
    parser.add_argument("--finger-wrench", type=int, nargs="?", const=RULES["tactile_default_hz"],
                        choices=RULES["tactile_hz"]["finger_wrench"])
    add_deform_arguments(parser)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--policy-script", type=Path, help="Self-contained Python policy")
    backend.add_argument("--policy-dir", type=Path, help="Project containing policy.py and its assets")
    backend.add_argument("--checkpoint", type=Path, help="Local LeRobot RGB checkpoint")
    parser.add_argument("--trusted-local", action="store_true",
                        help="Run your own trusted policy without Bubblewrap for checks or public evaluations")


def policy_settings(parser, args):
    if not math.isfinite(args.policy_timeout) or args.policy_timeout <= 0:
        parser.error("Expected a positive policy timeout")
    if args.trusted_local:
        print("Warning: --trusted-local runs the policy without a sandbox, with your account's permissions.",
              file=sys.stderr)
    elif not has_bubblewrap():
        parser.error("Bubblewrap (bwrap) not found. Ask your administrator to install it, or use "
                     "--trusted-local only for your own trusted policy on public cases.")
    map_rate, deform = deform_settings(parser, args)
    rates = tactile_rates(args.finger_wrench, map_rate)
    if args.checkpoint and rates:
        parser.error("Use the RGB adapter without tactile inputs or supply a custom policy")
    if args.policy_script and not args.policy_script.is_file():
        parser.error("--policy-script must identify one Python file")
    if args.policy_dir and not args.policy_dir.is_dir():
        parser.error("--policy-dir must identify a policy project directory")
    script = args.policy_script or args.policy_dir
    return (script.resolve() if script else None, args.checkpoint.resolve() if args.checkpoint else None,
            rates, deform)


def prepare_policy(args, script, checkpoint, slots=1):
    """Resolve the same policy assets and launch options for preflight and evaluation."""
    devices = policy_devices(args.policy_device, slots)
    commands = [launch_command(args.policy_python, script, checkpoint, trusted_local=args.trusted_local,
                               device=d, memory_mib=args.policy_memory_mib) for d in devices]
    return identity(script, checkpoint), devices, commands


def add_deform_arguments(parser):
    rates = RULES["tactile_hz"]["deform_map"]
    parser.add_argument("--deform-map", nargs="?", const=str(RULES["tactile_default_hz"]),
                        choices=[*map(str, rates), "tacmap", "mm"],
                        help="Enable deformation maps at this rate in Hz (default 30)")
    parser.add_argument("--deform-format", choices=("tacmap", "mm"),
                        help="LeRobot uint8 gray levels (default) or Raw float32 millimetres")
    parser.add_argument("--compress-deform", action="store_true", help="Use lossless LZ4 for both map transfers")


def deform_settings(parser, args):
    if args.deform_map is None:
        if args.deform_format or args.compress_deform:
            parser.error("--deform-format and --compress-deform require --deform-map")
        return None, None
    # Preserve the original 30 Hz shorthand while allowing either format at every rate.
    selection = args.deform_format
    if args.deform_map in ("mm", "tacmap"):
        if selection and selection != args.deform_map:
            parser.error("Conflicting --deform-map and --deform-format choices")
        selection = args.deform_map
        rate = RULES["tactile_default_hz"]
    else:
        rate = int(args.deform_map)
    encoding = "mm" if selection == "mm" else RULES["deform_default_encoding"]
    return rate, dict(encoding=encoding, compression="lz4" if args.compress_deform else "none")
