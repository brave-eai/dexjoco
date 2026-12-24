"""Check and aggregate measured policy timing without any policy or simulator dependencies."""

from .bundle import CONTROL_HZ, HZ, is_digest
from .protocol import earliest_step, integer

TICKS = HZ // CONTROL_HZ
COUNTERS = {"wall_ns", "held_steps", "age_steps", "offered", "expired", "blended", "replaced", "unused",
            "dropped_windows"}


def validate_timing(row, mode):
    t = row["timing"]
    count = row["inference_count"]
    steps = (row["elapsed_ticks"] + TICKS - 1) // TICKS
    cancelled = isinstance(t, dict) and "cancelled_ns" in t
    requests = count + int(cancelled)
    if (not isinstance(t, dict) or not isinstance(t.get("latency_ns"), list)
            or not 1 <= requests <= steps or len(t["latency_ns"]) != count
            or not all(integer(n, 1) for n in t["latency_ns"]) or sum(t["latency_ns"]) != row["inference_ns"]):
        raise ValueError("Invalid inference latencies")
    if mode == "sync":
        if t.keys() != {"latency_ns"}:
            raise ValueError("Unexpected Sync timing fields")
        return
    fields = COUNTERS | {"trace_sha256", "latency_ns"}
    if cancelled:
        fields.add("cancelled_ns")
    if (t.keys() != fields or (cancelled and not integer(t["cancelled_ns"], 1))
            or not all(integer(t[k]) for k in COUNTERS) or not t["wall_ns"]
            or not is_digest(t["trace_sha256"]) or not 1 <= t["held_steps"] <= steps
            or t["dropped_windows"] > steps - requests or t["offered"] < count):
        raise ValueError("Invalid Async timing")
    used = steps - t["held_steps"]
    # Only the final request can finish during the post-episode drain. All
    # previous requests occupy both the wall clock and their virtual slots.
    previous = t["latency_ns"] if cancelled else t["latency_ns"][:-1]
    if (sum(previous) + t.get("cancelled_ns", 0) > t["wall_ns"]
            or sum(earliest_step(0, ns) for ns in previous) >= steps):
        raise ValueError("Inferences cannot fit on one Async channel")
    # Each pairwise blend reduces two scheduled targets to one.
    if (t["offered"] != used + t["expired"] + t["blended"] + t["replaced"] + t["unused"]
            or not used <= t["age_steps"] <= used * (steps - 1)):
        raise ValueError("Inconsistent Async action accounting")


def performance(rows):
    """Pool calls across final rollouts. Never average episode percentiles."""
    timed = [r for r in rows if r["timing"] is not None]
    samples = sorted(n for r in timed for n in r["timing"]["latency_ns"])
    count, total = len(samples), sum(samples)
    successes = [r["first_success_tick"] for r in timed if r["outcome"] == "success"]
    data = dict(simulation_s=sum(r["elapsed_ticks"] for r in timed) / HZ,
                mean_success_s=sum(successes) / (HZ * len(successes)) if successes else None,
                inference_count=count, inference_s=total / 1e9,
                latency_ms=dict(mean=total / (1e6 * count) if count else None,
                                **{f"p{p}": samples[(p * count - 1) // 100] / 1e6 if count else None
                                   for p in (50, 95, 99)}))
    if timed and "wall_ns" in timed[0]["timing"]:
        data["async"] = timing_report(timed)
    return data


def timing_report(rows):
    """Async action accounting weighted by actual steps, actions and rollout time."""
    steps = sum((r["elapsed_ticks"] + TICKS - 1) // TICKS for r in rows)
    totals = {k: sum(r["timing"][k] for r in rows) for k in sorted(COUNTERS)}
    used = steps - totals["held_steps"]
    cancelled = [r["timing"]["cancelled_ns"] for r in rows if "cancelled_ns" in r["timing"]]
    # Preserve the metrics of existing submissions when every request completed.
    if cancelled:
        totals.update(cancelled_requests=len(cancelled), cancelled_s=sum(cancelled) / 1e9)
    return dict(**totals, control_steps=steps, applied_actions=used,
                skipped_observations=steps-len(cancelled)-sum(r["inference_count"] for r in rows),
                mean_action_age_ms=1000 * totals["age_steps"] / (CONTROL_HZ * used) if used else None,
                hold_rate=totals["held_steps"] / steps,
                expiry_rate=totals["expired"] / totals["offered"] if totals["offered"] else None,
                rtf=sum(r["elapsed_ticks"] for r in rows) * 1e9 / (HZ * totals["wall_ns"]))
