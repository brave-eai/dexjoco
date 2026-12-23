"""Check a policy on synthetic single-arm and bimanual observations without starting Isaac."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import struct
import tempfile
import time

from dexjoco2_common.leaderboard.manifest import manifest
from dexjoco2_common.leaderboard.protocol import ASYNC, block_size, observation_header, validate_observation, wire_blocks

from .options import add_policy_arguments, policy_settings, prepare_policy
from .policy import PolicyClient, PolicyError


def synthetic(reset, step, windows):
    header = observation_header(reset, step, windows=windows)
    buffers = []
    for spec in header["buffers"]:
        for block in wire_blocks(spec):
            if block["name"] == "proprioception":
                data = struct.pack("<31f", *([0.] * 25 + [1., 0., 0., 0., 1., 0.])) * len(reset["sides"])
            else:
                data = bytes(block_size(block))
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
    script, checkpoint, rates, deform, async_settings = policy_settings(parser, args)
    with tempfile.TemporaryDirectory(prefix="dex-policy-") as folder:
        log = Path(folder) / "policy.log"
        try:
            system, (device,), (command,) = prepare_policy(args, script, checkpoint)
            checks = []
            tasks = args.task or ("insert_usb", "cabinet_retrieval")
            groups = [[task] for task in tasks] if args.restart_policy_per_episode else [tasks]
            for group in groups:
                with closing(PolicyClient(command, rates, log, timeout=args.policy_timeout, cancel=None,
                                          mode=args.mode, deform=deform, async_settings=async_settings)) as policy:
                    for task in group:
                        checks.append(probe(policy, next(manifest(args.mode, tasks=[task]))))
            print(json.dumps(dict(system_id=system, mode=args.mode, device=device,
                                  **({"async_settings": async_settings} if async_settings else {}),
                                  isolation=policy.isolation, api_model=policy.api_model, checks=checks), indent=2))
        except (ValueError, OSError, PolicyError, ImportError) as exc:
            detail = ""
            if args.api_key_env:
                detail = "API policy logs are withheld to protect credentials."
            elif log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 2048))
                    detail = stream.read().decode(errors="replace")
            parser.exit(1, f"Policy check failed: {exc}\n{detail}")
