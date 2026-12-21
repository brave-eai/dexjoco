"""Check and aggregate measured Async timing without any policy or simulator dependencies."""

from .bundle import CONTROL_HZ, HZ
from .protocol import earliest_step, integer

TICKS = HZ // CONTROL_HZ
COUNTERS = {"wall_ns", "held_steps", "age_steps", "offered", "expired", "replaced", "unused", "dropped_windows"}


def validate_timing(row):
    t = row["timing"]
    count = row["inference_count"]
    steps = (row["elapsed_ticks"] + TICKS - 1) // TICKS
    if (not isinstance(t, dict) or t.keys() != COUNTERS | {"trace_sha256", "latency_ns"}
            or not all(integer(t[k]) for k in COUNTERS) or not t["wall_ns"]
            or not isinstance(t["trace_sha256"], str) or len(t["trace_sha256"]) != 64
            or set(t["trace_sha256"]) - set("0123456789abcdef")
            or not isinstance(t["latency_ns"], list) or len(t["latency_ns"]) != count
            or not all(integer(n, 1) for n in t["latency_ns"]) or sum(t["latency_ns"]) != row["inference_ns"]
            or not 1 <= count <= steps or not 1 <= t["held_steps"] <= steps
            or t["dropped_windows"] > steps - count or t["offered"] < count):
        raise ValueError("Invalid Async timing")
    used = steps - t["held_steps"]
    # Only the final request can finish during the post-episode drain. All
    # previous requests occupy both the wall clock and their virtual slots.
    previous = t["latency_ns"][:-1]
    if sum(previous) > t["wall_ns"] or sum(earliest_step(0, ns) for ns in previous) >= steps:
        raise ValueError("Inferences cannot fit on one Async channel")
    if (t["offered"] != used + t["expired"] + t["replaced"] + t["unused"]
            or not used <= t["age_steps"] <= used * (steps - 1)):
        raise ValueError("Inconsistent Async action accounting")


def timing_report(rows):
    """Pool individual latencies and weight rates by their actual denominators."""
    ticks = steps = 0
    totals = dict.fromkeys(COUNTERS, 0)
    latencies = []
    for row in rows:
        t = row["timing"]
        if t is None:
            continue
        ticks += row["elapsed_ticks"]
        steps += (row["elapsed_ticks"] + TICKS - 1) // TICKS
        latencies.extend(t["latency_ns"])
        for k in COUNTERS:
            totals[k] += t[k]
    if not steps:
        return None
    latencies.sort()
    used = steps - totals["held_steps"]
    return dict(**totals, control_steps=steps, applied_actions=used, skipped_observations=steps-len(latencies),
                latency_ms={f"p{p}": latencies[(p * len(latencies) - 1) // 100] / 1e6 for p in (50, 95, 99)},
                mean_action_age_ms=1000 * totals["age_steps"] / (CONTROL_HZ * used) if used else None,
                hold_rate=totals["held_steps"] / steps, expiry_rate=totals["expired"] / totals["offered"],
                rtf=ticks * 1e9 / (HZ * totals["wall_ns"]))
