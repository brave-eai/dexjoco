"""Validate complete leaderboard attempts against the pinned cases and recompute scores."""

from collections import Counter
from fractions import Fraction
from statistics import stdev

from .bundle import HZ, RULES, PROTOCOL, canonical, digest, load_catalog
from .manifest import CONDITIONS, PAIRS, Suite, match_cases
from .protocol import ASYNC, ASYNC_SETTINGS, deform_options, integer, validate_rates
from .timing import timing_report, validate_timing

OUTCOMES = ("success", "failure", "timeout")
ERRORS = ("simulator_fault", "policy_error", "invalid_config", "debug_truncation")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_delivery(run):
    """Persist explicit units even for the default uncompressed map."""
    rates = run["delivered_hz"]
    if run["mode"] == ASYNC:
        if canonical(run.get("async_settings")) != canonical(ASYNC_SETTINGS):
            raise ValueError("Unexpected Async scheduling settings")
    elif "async_settings" in run:
        raise ValueError("Unexpected Async settings on Sync board")
    validate_rates(rates)
    declared = {"deform_format": run["deform_format"]} if "deform_format" in run else {}
    if declared != deform_options(rates, run.get("deform_format")):
        raise ValueError("Declare a deformation map format exactly when maps are delivered")


def validate_isolation(run, suite):
    if run.get("isolation") not in ("bubblewrap", "trusted-local"):
        raise ValueError("Missing or invalid policy isolation mode")
    if suite.name != "public" and run["isolation"] != "bubblewrap":
        raise ValueError("Private evaluation requires Bubblewrap")


def validate_run(run, suite):
    _, fingerprint = load_catalog()
    fields = {"protocol", "suite", "suite_sha256", "mode", "system_id", "policy_scope",
              "agent", "external_data", "delivered_hz", "used_hz", "evaluation"}
    # Older public score files predate both the environment profile and isolation field.
    if isinstance(run, dict) and (suite.name != "public" or "environment_sha256" in run or "isolation" in run):
        validate_isolation(run, suite)
        fields.add("isolation")
    if isinstance(run, dict) and run.get("mode") == ASYNC:
        fields.add("async_settings")
    if isinstance(run, dict) and "environment_sha256" in run:
        fingerprint_env = run["environment_sha256"]
        if (not isinstance(fingerprint_env, str) or len(fingerprint_env) != 64
                or set(fingerprint_env) - set("0123456789abcdef")):
            raise ValueError("Invalid execution environment digest")
        fields.add("environment_sha256")
    if (not isinstance(run, dict) or run.keys() not in (fields, fields | {"deform_format"}) or run["protocol"] != PROTOCOL
            or run["suite_sha256"] != fingerprint or run["suite"] != suite.name
            or run["mode"] not in RULES["modes"] or run["evaluation"] != "full"
            or run["policy_scope"] not in ("single_frozen", "task_specific")
            or not _text(run["system_id"]) or not _text(run["agent"])
            or not isinstance(run["external_data"], list) or not all(map(_text, run["external_data"]))):
        raise ValueError("Expected a full leaderboard run declaration for this suite")
    validate_delivery(run)
    validate_rates(run["used_hz"])
    for sensor, hz in run["used_hz"].items():
        if hz > run["delivered_hz"].get(sensor, 0):
            raise ValueError("Declared sensor use exceeds delivered frequency")


def validate_result(row, case, run_hash):
    fields = {"protocol", "episode_id", "case_sha256", "run_sha256", "attempt", "outcome",
              "elapsed_ticks", "first_success_tick", "inference_count", "inference_ns"}
    if case["mode"] == ASYNC:
        fields.add("timing")
    if (row.keys() != fields or row["episode_id"] != case["episode_id"] or row["protocol"] != PROTOCOL
            or row["case_sha256"] != digest(case) or row["run_sha256"] != run_hash
            or not integer(row["attempt"], 1)):
        raise ValueError(f"Invalid or mismatched result for {case['episode_id']}")
    outcome = row["outcome"]
    if outcome not in OUTCOMES + ERRORS:
        raise ValueError(f"Unknown outcome: {outcome!r}")
    elapsed = row["elapsed_ticks"]
    first = row["first_success_tick"]
    if (not integer(elapsed) or elapsed > case["limit_ticks"]
            or not integer(row["inference_ns"]) or not integer(row["inference_count"])
            or (row["inference_count"] == 0 and row["inference_ns"] != 0)):
        raise ValueError("Invalid simulation or inference timing")
    if outcome == "success":
        if not integer(first, 1) or first != elapsed:
            raise ValueError("Scored success must stop at the first successful physics tick")
    elif first is not None:
        raise ValueError("Only success can have a first_success_tick")
    if outcome == "timeout" and elapsed != case["limit_ticks"]:
        raise ValueError("Premature timeout")
    if outcome in OUTCOMES and not elapsed:
        raise ValueError("An empty rollout cannot count towards a score")
    if case["mode"] == ASYNC:
        if outcome in (*OUTCOMES, "debug_truncation"):
            validate_timing(row)
        elif row["timing"] is not None:
            raise ValueError("Failed attempts cannot publish Async metrics")


def score(run, rows, *, suite=Suite()):
    """Consume final results in any order. Attempt logs are never a scoring input."""
    validate_run(run, suite)
    run_hash = digest(run)
    successes = Counter()
    outcomes = Counter()
    ticks = inferences = latency = 0
    arms = {}
    timed = []
    for row, case in match_cases(rows, run["mode"], suite):
        validate_result(row, case, run_hash)
        if run["mode"] == ASYNC:
            timed.append(row)
        status = row["outcome"]
        if status in ERRORS:
            raise ValueError(f"Incomplete evaluation: {case['episode_id']} ended with {status}")
        arms[case["task"]] = case["operation_mode"]
        outcomes[status] += 1
        inferences += row["inference_count"]
        latency += row["inference_ns"]
        if status == "success":
            successes[case["seed"], case["task"], case["condition"]] += 1
            ticks += row["first_success_tick"]

    def rate(seeds, tasks, conditions):
        count = sum(successes[s, t, c] for s in seeds for t in tasks for c in conditions)
        # Each cell has exactly PAIRS valid trials. Equal cell weights equal task weights.
        return Fraction(count, PAIRS * len(seeds) * len(tasks) * len(conditions))

    tasks = sorted(arms)
    seeds = suite.seeds
    by_seed = {str(s): rate([s], tasks, CONDITIONS) for s in seeds}
    mean = rate(seeds, tasks, CONDITIONS)
    return {
        **({"timing": timing_report(timed)} if timed else {}),
        "run": run, "run_sha256": run_hash, "episodes": sum(outcomes.values()),
        "outcomes": {k: outcomes[k] for k in OUTCOMES},
        "eligible": suite.name == "public" and run["policy_scope"] == "single_frozen",
        "mean": float(mean), "std": stdev(by_seed.values()),
        "by_seed": {s: float(v) for s, v in by_seed.items()},
        "by_condition": {c: float(rate(seeds, tasks, [c])) for c in CONDITIONS},
        "by_task": {
            t: {"mean": float(rate(seeds, [t], CONDITIONS)),
                **{c: float(rate(seeds, [t], [c])) for c in CONDITIONS}} for t in tasks
        },
        "by_arm": {arm: float(rate(seeds, [t for t in tasks if arms[t] == arm], CONDITIONS))
                   for arm in sorted(set(arms.values()))},
        "mean_success_s": ticks / (HZ * outcomes["success"]) if outcomes["success"] else None,
        "mean_inference_ms": latency / (1e6 * inferences) if inferences else None,
    }
