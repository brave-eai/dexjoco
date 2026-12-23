"""Run DexJoCo2 Leaderboard evaluations, check policies and verify public submissions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from .bundle import HZ, RULES, PROTOCOL, canonical, digest, load_catalog, load_fixtures, parse
from .manifest import TIERS, Suite, manifest, validate_manifest
from .protocol import ASYNC, ASYNC_SETTINGS, earliest_step, observation_header, reset_message, tactile_rates
from .scoring import score, validate_result
from .submission import CHOICES, OPTIONAL, REQUIRED, export, rank, validate as validate_submission
from .timeline import Timeline, replay
from .timing import timing_report


def check(suite, raw=None, root=None, *, tier="full"):
    catalog, fingerprint = load_catalog()
    tasks = catalog["tasks"]
    fixtures = load_fixtures(catalog)
    if raw is not None:
        from .freeze import scan_raw

        reference, sampled = scan_raw(raw)
        if reference["raw_checksums_sha256"] != catalog["raw_checksums_sha256"]:
            raise ValueError("Raw release differs from the leaderboard reference")
        for name, entry in reference["tasks"].items():
            if digest(sampled[name]) != digest(fixtures[name]) or any(
                    value != tasks[name][key] for key, value in entry.items()):
                raise ValueError(f"{name}: Raw reference mismatch")
    if root is not None:
        from .freeze import resource_lock

        if resource_lock(root) != catalog["resources"]:
            raise ValueError("Simulator sources or assets differ from the leaderboard release")

    sync = list(manifest("sync", suite=suite, tier=tier))
    spec = TIERS[tier]
    seeds = suite.seeds[:spec["seeds"]]
    expected_pairs = len(tasks) * len(seeds) * spec["pairs"]
    if len(sync) != 2 * expected_pairs or len({row["pair_id"] for row in sync}) != expected_pairs:
        raise ValueError("Incomplete pair set")
    for standard, randomized in zip(sync[::2], sync[1::2], strict=True):
        if ((standard["condition"], randomized["condition"]) != ("standard", "randomized")
                or any(standard[key] != randomized[key] for key in
                       ("pair_id", "physics_seed", "policy_seed", "fixture_sha256", "limit_ticks"))):
            raise ValueError("Mismatched Standard and Randomized pair")
    async_rows = manifest(ASYNC, suite=suite, tier=tier)
    counts = defaultdict(Counter)
    for row, other in zip(sync, async_rows, strict=True):
        if any(v != other[k] for k, v in row.items() if k not in ("mode", "episode_id")):
            raise ValueError("Different scenes across execution modes")
        if row["condition"] == "randomized":
            counts[row["task"], row["seed"]][row["instruction_id"]] += 1
    def check_balance(name, block, pairs):
        base, extra = divmod(pairs, 10)
        if set(block) != set(range(1, 11)) or sorted(block.values()) != [base] * (10 - extra) + [base + 1] * extra:
            raise ValueError(f"{name}: unbalanced instructions")

    for name in tasks:
        total = Counter()
        for seed in seeds:
            check_balance(name, counts[name, seed], spec["pairs"])
            total.update(counts[name, seed])
        check_balance(name, total, spec["pairs"] * len(seeds))
    # Check a different generation order and worker count against the full release.
    validate_manifest((row for i in (1, 0) for row in manifest(
        "sync", suite=suite, tier=tier, tasks=reversed(tasks), shard=i, shards=2)), "sync", suite=suite, tier=tier)
    return dict(protocol=PROTOCOL, suite=suite.name, suite_sha256=fingerprint, tasks=len(tasks),
                demonstrations=sum(len(t["human_ticks"]) for t in tasks.values()),
                variants=sum(len(t["variants"]) for t in tasks.values()),
                evaluation=tier, episodes_per_mode=len(sync), pairs=len(sync) // 2,
                budget_s=sum(t["limit_s"] for t in tasks.values()) * 2 * len(seeds) * spec["pairs"],
                raw_verified=raw is not None, resources_verified=root is not None)


def example(mode="sync", tier="full"):
    case = next(manifest(mode, tasks=["insert_usb"], tier=tier))
    rates = tactile_rates(finger_wrench=120)
    reset = reset_message(case, "example-session", rates)
    run = dict(protocol=PROTOCOL, suite=case["suite"], suite_sha256=case["suite_sha256"],
               mode=case["mode"], system_id="example-system", policy_scope="single_frozen",
               model_name="example", model_version="1", method_type="il",
               external_data=[], delivered_hz=rates, used_hz=rates, evaluation=tier,
               isolation="bubblewrap",
               deform_format=reset["deform_format"])
    action = dict(protocol=PROTOCOL, type="action", session=reset["session"], observation_step=0,
                  target_step=0, revision=0, actions=[[0] * 25 + [1, 0, 0, 0, 1, 0]])
    count = case["limit_ticks"] // (HZ // RULES["control_hz"])
    result = dict(protocol=PROTOCOL, episode_id=case["episode_id"], case_sha256=digest(case),
                  run_sha256=digest(run), attempt=1, outcome="failure", termination_reason="max_steps",
                  elapsed_ticks=case["limit_ticks"], first_success_tick=None, inference_count=count,
                  inference_ns=10_000_000 * count, timing=dict(latency_ns=[10_000_000] * count))
    extra = {}
    if mode == ASYNC:
        run["async_settings"] = dict(ASYNC_SETTINGS)
        action.update(target_step=None, actions=action["actions"] * 30)
        clock = Timeline(False, True)
        clock.advance()
        clock.request(0, 0)
        clock.receive(80_000_000, None, 0, action["actions"])
        clock.complete(80_000_000)
        for _ in range(3):
            clock.advance()
        extra["timeline"], timing = clock.finish(150_000_000)
        result.update(run_sha256=digest(run), outcome="success", termination_reason="task_success",
                      elapsed_ticks=14, first_success_tick=14,
                      inference_count=1, inference_ns=80_000_000, timing=timing)
    return dict(run=run, result=result, reset=reset, observation=observation_header(reset, 0), **extra,
                action=action, async_delay_steps={f"{ms}ms": earliest_step(0, ms * 10**6) for ms in (20, 40, 80)})


def verify_timing(record, *, suite=Suite()):
    row = record["result"]
    case = next((c for c in manifest(ASYNC, suite=suite) if c["episode_id"] == row["episode_id"]), None)
    if not case or row.get("timing") is None:
        raise ValueError("Expected a completed Async attempt for this suite")
    validate_result(row, case, row["run_sha256"])
    timing = row["timing"]
    if replay(record["timeline"], timing["wall_ns"]) != timing:
        raise ValueError("Attempt timing does not match replay")
    return dict(episode_id=row["episode_id"], timing=timing_report([row]), replay_match=True)


def read_rows(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    yield parse(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "evaluate":
        from tools.leaderboard.__main__ import main as evaluate
        return evaluate(argv[1:])
    if argv and argv[0] == "check-policy":
        from tools.leaderboard.preflight import main as preflight
        return preflight(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("evaluate", help="Run paired simulations or a complete board")
    sub.add_parser("check-policy", help="Test an isolated policy on synthetic observations without Isaac")
    pack = sub.add_parser("export", help="Package results and rollout trajectories from complete evaluator outputs")
    pack.add_argument("--run", type=Path, action="append", required=True, help="Run directory, repeat for shards")
    pack.add_argument("--output", type=Path, required=True)
    for key in (*REQUIRED, *OPTIONAL):
        pack.add_argument("--" + key.replace("_", "-"), required=key in REQUIRED, choices=CHOICES.get(key))
    submission = sub.add_parser("validate", help="Check rollout trajectories and recompute a submission's scores")
    submission.add_argument("archive", type=Path)
    ranking = sub.add_parser("rank", help="Preview each model's best result per board in the selected view")
    ranking.add_argument("archives", type=Path, nargs="+")
    ranking.add_argument("--view", choices=("overall", "vision", "visuotactile"), default="overall")
    verify = sub.add_parser("check", help="Verify the bundle and optionally compare Raw or native resources")
    verify.add_argument("--raw", type=Path, help="Extracted Raw root with metadata/ and core/")
    verify.add_argument("--root", type=Path, help="DexJoCo2 directory with source and LFS assets")
    generate = sub.add_parser("manifest", help="Print evaluator cases as JSONL")
    generate.add_argument("--task", action="append", help="Repeat to select multiple tasks")
    generate.add_argument("--shard", type=int, default=0)
    generate.add_argument("--shards", type=int, default=1)
    validate = sub.add_parser("verify-manifest", help="Check one complete suite in any shard order")
    scoring = sub.add_parser("score", help="Score all episodes of a declared tier")
    scoring.add_argument("--run", type=Path, required=True)
    sample = sub.add_parser("example", help="Print a public policy exchange and example scoring records")
    sample.add_argument("--mode", choices=RULES["modes"], default="sync")
    replay_cmd = sub.add_parser("verify-timing", help="Replay an Async attempt without a simulator")
    replay_cmd.add_argument("attempt", type=Path)
    for command in (generate, validate, verify, sample):
        command.add_argument("--tier", choices=TIERS, default="full")
    for command in (generate, validate):
        command.add_argument("--mode", choices=RULES["modes"], required=True)
    for command in (validate, scoring):
        command.add_argument("files", type=Path, nargs="+")
    for command in (generate, validate, scoring, verify, replay_cmd):
        command.add_argument("--private-seeds", type=Path, help="Local JSON array of three non-public seeds")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            metadata = {k: vars(args)[k] for k in (*REQUIRED, *OPTIONAL) if vars(args)[k] is not None}
            result = export(args.run, metadata, args.output)
        elif args.command == "rank":
            result = rank(args.archives, args.view)
        elif args.command == "validate":
            result = validate_submission(args.archive)
        elif args.command == "example":
            result = example(args.mode, args.tier)
        elif args.command == "verify-timing":
            result = verify_timing(parse(args.attempt.read_bytes()), suite=Suite.from_file(args.private_seeds))
        else:
            suite = Suite.from_file(args.private_seeds)
            if args.command == "manifest":
                for row in manifest(args.mode, suite=suite, tier=args.tier, tasks=args.task,
                                    shard=args.shard, shards=args.shards):
                    print(canonical(row))
                return
            if args.command == "check":
                result = check(suite, args.raw, args.root, tier=args.tier)
            elif args.command == "verify-manifest":
                validate_manifest(read_rows(args.files), args.mode, suite=suite, tier=args.tier)
                result = dict(suite=suite.name, mode=args.mode, evaluation=args.tier, valid=True)
            else:
                result = score(parse(args.run.read_bytes()), read_rows(args.files), suite=suite)
        print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        parser.exit(1, f"Leaderboard validation failed: {exc}\n")


if __name__ == "__main__":
    main()
