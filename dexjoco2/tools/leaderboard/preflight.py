"""Check a policy on synthetic single-arm and bimanual observations without starting Isaac."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import struct
import tempfile
import time

from dexjoco2_common.leaderboard.manifest import manifest
from dexjoco2_common.leaderboard.protocol import ASYNC, observation_header, validate_observation, wire_blocks

from .options import add_policy_arguments, policy_settings
from .policy import PolicyClient, PolicyError, launch_command
from .runtime import identity, policy_devices


def synthetic(reset, step, windows):
    header = observation_header(reset, step, windows=windows)
    buffers = []
    for spec in header["buffers"]:
        for block in wire_blocks(spec):
            if block["name"] == "proprioception":
                data = struct.pack("<31f", *([0.] * 25 + [1., 0., 0., 0., 1., 0.])) * len(reset["sides"])
            else:
                data = bytes(math.prod(block["shape"]) * (4 if block["dtype"] == "<f4" else 1))
            if block.get("wire_compression") == "lz4":
                from numcodecs import LZ4
                data = LZ4().encode(data)
            buffers.append(data)
    validate_observation(reset, header, buffers)
    return header, buffers


def probe(client, case):
    client.start(case)
    parts = 0
    latencies = []
    if client.mode == ASYNC:
        for step in (0, 3):
            header, buffers = synthetic(client.reset, step, 3 if step and client.rates else 1)
            start = time.monotonic_ns()
            for message, final in client.responses(header, buffers):
                parts += int(message is not None)
                if final:
                    latencies.append((time.monotonic_ns() - start) / 1e6)
                    client.pause(True)
    else:
        for step in (0, 1):
            _, buffers = synthetic(client.reset, step, 1)
            previous = client.total_ns
            client.action(step, buffers)
            if previous != client.total_ns:
                latencies.append((client.total_ns - previous) / 1e6)
        parts = client.count
    client.end()
    return dict(task=case["task"], action_dim=31 * len(client.reset["sides"]), parts=parts, latency_ms=latencies)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_arguments(parser)
    parser.add_argument("--task", action="append", help="Limit self-check to selected tasks")
    args = parser.parse_args(argv)
    if not math.isfinite(args.policy_timeout) or args.policy_timeout <= 0:
        parser.error("Expected a positive policy timeout")
    script, checkpoint, rates, deform = policy_settings(parser, args)
    with tempfile.TemporaryDirectory(prefix="dex-policy-") as folder:
        log = Path(folder) / "policy.log"
        try:
            system = identity(script, checkpoint)
            device, = policy_devices(args.policy_device, 1)
            command = launch_command(args.policy_python, script, checkpoint, trusted_local=args.trusted_local,
                                     device=device, memory_mib=args.policy_memory_mib)
            checks = []
            for task in args.task or ("insert_usb", "cabinet_retrieval"):
                case = next(manifest(args.mode, tasks=[task]))
                with closing(PolicyClient(command, rates, log, timeout=args.policy_timeout,
                                          cancel=None, mode=args.mode, deform=deform)) as policy:
                    checks.append(probe(policy, case))
            print(json.dumps(dict(system_id=system, mode=args.mode, device=device,
                                  isolation=policy.isolation, checks=checks), indent=2))
        except (ValueError, OSError, PolicyError, ImportError) as exc:
            detail = ""
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 2048))
                    detail = stream.read().decode(errors="replace")
            parser.exit(1, f"Policy check failed: {exc}\n{detail}")
