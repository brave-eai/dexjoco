"""Local evaluation reports. Only the scorer produces rankings and success rates."""

from collections import Counter
from html import escape

from dexjoco2_common.leaderboard.bundle import HZ, digest, parse
from dexjoco2_common.leaderboard.manifest import TIERS, Suite
from dexjoco2_common.leaderboard.scoring import METHOD_TYPES, MODEL_FIELDS, input_labels, score
from dexjoco2_common.leaderboard.timing import performance


class Runtime:
    """Count parallel wall time once per invocation and exclude imported journals."""

    def __init__(self, output):
        self.sessions = {int(p.stem): parse(p.read_bytes()) for p in (output / "sessions").glob("*.json")}
        self.ticks = Counter()
        self.rollout_ns = Counter()
        self.faults = Counter()
        self.reused = self.executed = 0

    def add(self, records):
        self.faults.update(r["fault_reason"] for r in records if "fault_reason" in r)
        if "origin_run_sha256" in records[-1]:
            self.reused += 1
            return
        self.executed += 1
        for record in records:
            # A hard stop can leave attempt journals without a session end record.
            session, slot = record["session"], str(record["slot"])
            self.sessions[session] = max(self.sessions.get(session, 0), record["session_ns"])
            self.ticks[slot] += record["result"]["elapsed_ticks"]
            self.rollout_ns[slot] += record["rollout_ns"]

    def metrics(self):
        wall = sum(self.sessions.values()) / 1e9
        return dict(executed_episodes=self.executed, reused_episodes=self.reused, wall_time_s=wall,
                    episodes_per_hour=self.executed * 3600 / wall if wall else None,
                    rtf_by_slot={s: self.ticks[s] * 1e9 / (HZ * n) if n else None
                                 for s, n in sorted(self.rollout_ns.items())})


def report(run, rows, table, *, suite=Suite(), runtime=None):
    """A shard, a diagnostic or an unresolved episode never gets a provisional score."""
    cases = [table[r["episode_id"]] for r in rows]
    counts = Counter(r["outcome"] for r in rows)
    reasons = Counter(r["termination_reason"] for r in rows)
    retries = sum(r["attempt"] - 1 for r in rows)
    tier = run["evaluation"]
    diagnostic = tier not in TIERS
    complete = not diagnostic and len(rows) == len(table) and not counts[None]
    metrics = score(run, rows, suite=suite) if complete else None
    model = {k: run[k] for k in (*MODEL_FIELDS, "policy_scope", "system_id", "api_model", "external_data") if k in run}
    evaluation = dict(tier=tier, mode=run["mode"], suite=run["suite"], isolation=run["isolation"],
                      status="diagnostic" if diagnostic else "complete" if complete else "incomplete",
                      eligible=complete and metrics["eligible"], **input_labels(run),
                      delivered_hz=run["delivered_hz"], used_hz=run.get("used_hz", {}),
                      tasks=len({c["task"] for c in cases}), seeds=sorted({c["seed"] for c in cases}),
                      expected_episodes=len(rows) if diagnostic else len(table), run_sha256=digest(run))
    for key in ("deform_format", "async_settings"):
        if key in run:
            evaluation[key] = run[key]
    results = metrics["results"] if complete else dict(episodes=len(rows), success=counts["success"],
                                                      failure=counts["failure"], mean=None, std=None)
    perf = metrics["performance"] if complete else performance(rows)
    if runtime is not None:
        perf["local"] = runtime.metrics()
    recovered = sum(r["attempt"] > 1 and r["outcome"] is not None for r in rows)
    diagnostics = dict(retries=retries, recovered_episodes=recovered,
                       unresolved_episodes=counts[None] - reasons["debug_truncation"],
                       missing_episodes=evaluation["expected_episodes"] - len(rows),
                       simulator_faults=retries + reasons["simulator_fault"], policy_errors=reasons["policy_error"],
                       invalid_configs=reasons["invalid_config"], debug_truncations=reasons["debug_truncation"])
    if runtime is not None and runtime.faults:
        diagnostics["simulator_faults_by_reason"] = dict(sorted(runtime.faults.items()))
    return dict(model=model, evaluation=evaluation, results=results, breakdown=metrics["breakdown"] if complete else {},
                performance=perf, diagnostics=diagnostics)


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _num(value, unit=""):
    return "—" if value is None else f"{value:,.2f}{unit}"


def summary(data):
    ev, results, diag = data["evaluation"], data["results"], data["diagnostics"]
    mode = "Synchronous" if ev["mode"] == "sync" else "Real-Time Async"
    title = f"{ev['tier'].title()} · {mode} · {ev['isolation']}"
    totals = f"{results['success']} successful · {results['failure']} failed"
    if results["mean"] is None:
        title += " · Incomplete" if ev["status"] == "incomplete" else ""
        if diag["unresolved_episodes"]:
            totals += f" · {diag['unresolved_episodes']} unresolved"
        stops = diag["debug_truncations"]
        if stops:
            totals += f" · {stops} debug stop{'s' if stops != 1 else ''}"
        return f"{title} · No score\nEpisodes recorded {results['episodes']}/{ev['expected_episodes']} · {totals}"
    score_text = _pct(results["mean"])
    if results["std"] is not None:
        score_text += f" ± {_pct(results['std'])}"
    conditions = data["breakdown"]["by_condition"]
    return (f"{title} · {'Rank eligible' if ev['eligible'] else 'Unranked'}\n"
            f"Overall {score_text} · Standard {_pct(conditions['standard']['mean'])} · "
            f"Randomized {_pct(conditions['randomized']['mean'])}\n"
            f"{results['episodes']} episodes · {totals}")


def markdown(data):
    model, ev, details = data["model"], data["evaluation"], data["breakdown"]
    perf, diag = data["performance"], data["diagnostics"]
    name = escape(model.get("model_name", "Unnamed system"))
    version = escape(model.get("model_version", ""))
    method = METHOD_TYPES.get(model.get("method_type"), "")
    lines = ["# DexJoCo2 evaluation", "", " · ".join(filter(None, [name, version, method])), "",
             summary(data).replace("\n", "  \n"), "",
             f"Tasks {ev['tasks']} · Seeds {', '.join(map(str, ev['seeds']))} · {(ev['input'] or 'Undeclared').title()}"]
    for sensor, hz in ev["delivered_hz"].items():
        lines += [f"- {sensor.replace('_', ' ').title()} · {hz} Hz delivered · {ev['used_hz'].get(sensor, 0)} Hz used"]
    if details:
        lines += ["", "## Success rates", "", "| Group | Episodes | Success | Failure | Rate |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for key in ("by_condition", "by_arm", "by_seed"):
            for label, row in details[key].items():
                label = f"Seed {label}" if key == "by_seed" else label.replace("_", " ").title()
                lines.append(f"| {label} | {row['episodes']} | {row['success']} | {row['failure']} | {_pct(row['mean'])} |")
        lines += ["", "## Tasks", "", "| Task | Episodes | Success | Failure | Overall | Standard | Randomized |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for task, row in details["by_task"].items():
            lines.append(f"| {task} | {row['episodes']} | {row['success']} | {row['failure']} | "
                         f"{_pct(row['mean'])} | {_pct(row['standard'])} | {_pct(row['randomized'])} |")
    latency = perf["latency_ms"]
    lines += ["", "## Performance", "",
              f"- Mean time to success · {_num(perf['mean_success_s'], ' s')}",
              f"- Simulation time · {_num(perf['simulation_s'], ' s')}",
              f"- Completed predictions · {perf['inference_count']:,} · {_num(perf['inference_s'], ' s')} total",
              "- Latency (ms) · " + " · ".join(f"{k.title()} {_num(v)}" for k, v in latency.items())]
    if "async" in perf:
        timing = perf["async"]
        if "cancelled_requests" in timing:
            lines.append(f"- Predictions cancelled at episode end · {timing['cancelled_requests']:,} · "
                         f"{_num(timing['cancelled_s'], ' s')} in flight")
        lines += [f"- Held actions · {_pct(timing['hold_rate'])} · Expired actions · {_pct(timing['expiry_rate'])}",
                  f"- Overlapping targets blended · {timing['blended']:,}",
                  f"- Mean action age · {_num(timing['mean_action_age_ms'], ' ms')}"]
    if "local" in perf:
        local = perf["local"]
        lines += ["", "### Work in this run directory", "",
                  f"- Episodes · {local['executed_episodes']} executed · {local['reused_episodes']} reused",
                  f"- Active wall time · {_num(local['wall_time_s'], ' s')} · {_num(local['episodes_per_hour'])} episodes/h"]
        for slot, rtf in local["rtf_by_slot"].items():
            lines.append(f"- Slot {slot} real-time factor · {_num(rtf)}")
    lines += ["", "## Diagnostics", "",
              f"- Retries · {diag['retries']} · Recovered episodes · {diag['recovered_episodes']}",
              f"- Unresolved episodes · {diag['unresolved_episodes']} · Missing episodes · {diag['missing_episodes']}",
              f"- Simulator faults · {diag['simulator_faults']} · Policy errors · {diag['policy_errors']} · "
              f"Configuration errors · {diag['invalid_configs']} · Debug stops · {diag['debug_truncations']}"]
    labels = {"gpu_oom": "GPU out of memory", "startup_timeout": "Startup deadline exceeded"}
    for reason, count in diag.get("simulator_faults_by_reason", {}).items():
        lines.append(f"  - {labels.get(reason, reason.replace('_', ' ').capitalize())} · {count}")
    return "\n".join(lines) + "\n"
