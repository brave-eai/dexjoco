"""Validate complete leaderboard attempts against the pinned cases and recompute scores."""

from collections import Counter
from fractions import Fraction
from statistics import stdev

from .bundle import RULES, PROTOCOL, canonical, digest, is_digest, load_catalog
from .manifest import CONDITIONS, TIERS, Suite, match_cases
from .protocol import ASYNC, ASYNC_SETTINGS, deform_options, integer, validate_rates
from .timing import performance, validate_timing

MODEL_FIELDS = ("model_name", "model_version", "method_type")
METHOD_TYPES = {
    "il": "IL", "vla": "VLA", "wam": "WAM", "vla_wam": "VLA + WAM",
    "vlm_il": "VLM + IL", "vlm_vla": "VLM + VLA", "vlm_wam": "VLM + WAM",
    "agent": "Agent", "agent_il": "Agent + IL", "agent_vla": "Agent + VLA", "agent_wam": "Agent + WAM",
    "other": "Other",
}
OUTCOMES = {"task_success": "success", "task_failure": "failure", "max_steps": "failure"}
ERRORS = ("simulator_fault", "policy_error", "invalid_config", "debug_truncation")
MAX_ATTEMPTS = 3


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


def validate_usage(delivered, used):
    validate_rates(used)
    if delivered and not used:
        raise ValueError("Tactile delivery requires declared use. Disable all tactile inputs for Vision.")
    if any(hz > delivered.get(sensor, 0) for sensor, hz in used.items()):
        raise ValueError("Declared sensor use exceeds delivered frequency")


def validate_isolation(run, suite):
    if run.get("isolation") not in ("bubblewrap", "trusted-local"):
        raise ValueError("Missing or invalid policy isolation mode")
    if suite.name != "public" and run["isolation"] != "bubblewrap":
        raise ValueError("Private evaluation requires Bubblewrap")
    if "api_model" in run and (suite.name != "public" or not _text(run["api_model"])):
        raise ValueError("Remote models require a public suite and a declared model version")


def validate_model(run):
    for field in MODEL_FIELDS:
        value = run.get(field)
        if not _text(value) or not value.isprintable() or value != value.strip() or len(value) > 256:
            raise ValueError(f"Missing or invalid {field}")
    if run["method_type"] not in METHOD_TYPES:
        raise ValueError("Invalid method_type")


def validate_run(run, suite):
    if not isinstance(run, dict):
        raise ValueError("Expected a run declaration")
    _, fingerprint = load_catalog()
    fields = {"protocol", "suite", "suite_sha256", "mode", "system_id", "policy_scope",
              *MODEL_FIELDS, "external_data", "delivered_hz", "used_hz", "evaluation", "isolation"}
    validate_isolation(run, suite)
    validate_model(run)
    if run.get("mode") == ASYNC:
        fields.add("async_settings")
    if "api_model" in run:
        fields.add("api_model")
    if "environment_sha256" in run:
        if not is_digest(run["environment_sha256"]):
            raise ValueError("Invalid execution environment digest")
        fields.add("environment_sha256")
    if (run.keys() not in (fields, fields | {"deform_format"}) or run["protocol"] != PROTOCOL
            or run["suite_sha256"] != fingerprint or run["suite"] != suite.name
            or run["mode"] not in RULES["modes"] or not _text(run["evaluation"]) or run["evaluation"] not in TIERS
            or run["policy_scope"] not in ("single_frozen", "task_specific")
            or not _text(run["system_id"])
            or not isinstance(run["external_data"], list) or not all(map(_text, run["external_data"]))):
        raise ValueError("Expected a leaderboard run declaration for this suite")
    validate_delivery(run)
    validate_usage(run["delivered_hz"], run["used_hz"])


def validate_result(row, case, run_hash):
    fields = {"protocol", "episode_id", "case_sha256", "run_sha256", "attempt", "outcome",
              "termination_reason", "elapsed_ticks", "first_success_tick", "inference_count", "inference_ns", "timing"}
    if (not isinstance(row, dict) or row.keys() != fields or row["protocol"] != PROTOCOL
            or row["episode_id"] != case["episode_id"] or row["case_sha256"] != digest(case)
            or row["run_sha256"] != run_hash or not integer(row["attempt"], 1) or row["attempt"] > MAX_ATTEMPTS):
        raise ValueError(f"Invalid or mismatched result for {case['episode_id']}")
    outcome = row["outcome"]
    reason = row["termination_reason"]
    if (not isinstance(reason, str) or (reason not in OUTCOMES and reason not in ERRORS)
            or outcome != OUTCOMES.get(reason)):
        raise ValueError("Invalid outcome or termination reason")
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
    if reason == "max_steps" and elapsed != case["limit_ticks"]:
        raise ValueError("The episode has not reached its step limit")
    if outcome is not None or reason == "debug_truncation":
        if not elapsed:
            raise ValueError("An empty rollout cannot count towards a score")
        validate_timing(row, case["mode"])
    elif row["timing"] is not None:
        raise ValueError("Failed attempts cannot publish timing metrics")


def input_labels(run):
    used = run.get("used_hz", {})
    if not run["delivered_hz"]:
        return dict(input="vision", view="vision")
    inputs = {(False, False): None, (True, False): "wrench", (False, True): "deform", (True, True): "both"}
    return dict(input=inputs["finger_wrench" in used, "deform_map" in used], view="visuotactile")


def score(run, rows, *, suite=Suite()):
    """The manifest guarantees equal counts across seeds, tasks and conditions."""
    validate_run(run, suite)
    run_hash = digest(run)
    successes = Counter()
    arms = {}
    validated = []
    tier = run["evaluation"]
    spec = TIERS[tier]
    for row, case in match_cases(rows, run["mode"], suite, tier):
        validate_result(row, case, run_hash)
        if row["outcome"] is None:
            raise ValueError(f"Incomplete evaluation: {case['episode_id']} ended with {row['termination_reason']}")
        validated.append(row)
        arms[case["task"]] = case["operation_mode"]
        if row["outcome"] == "success":
            successes[case["seed"], case["task"], case["condition"]] += 1

    tasks = sorted(arms)
    seeds = suite.seeds[:spec["seeds"]]

    def stats(seeds=seeds, tasks=tasks, conditions=CONDITIONS):
        count = sum(successes[s, t, c] for s in seeds for t in tasks for c in conditions)
        total = spec["pairs"] * len(seeds) * len(tasks) * len(conditions)
        return dict(episodes=total, success=count, failure=total - count, mean=count / total)

    by_seed = {str(s): stats(seeds=[s]) for s in seeds}
    std = stdev(Fraction(v["success"], v["episodes"]) for v in by_seed.values()) if len(seeds) > 1 else None
    breakdown = dict(
        by_condition={c: stats(conditions=[c]) for c in CONDITIONS},
        by_arm={arm: stats(tasks=[t for t in tasks if arms[t] == arm]) for arm in sorted(set(arms.values()))},
        by_seed=by_seed,
        by_task={t: dict(**stats(tasks=[t]), **{c: stats(tasks=[t], conditions=[c])["mean"] for c in CONDITIONS})
                 for t in tasks},
    )
    return dict(run=run, run_sha256=run_hash, **input_labels(run),
                eligible=spec["ranked"] and suite.name == "public" and run["policy_scope"] == "single_frozen",
                results=dict(**stats(), std=std), breakdown=breakdown, performance=performance(validated))
