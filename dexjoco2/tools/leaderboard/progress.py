"""Local progress snapshots and terminal display, independent of the scoring inputs."""

from collections import Counter, deque
from concurrent.futures import CancelledError
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

from dexjoco2_common.leaderboard.bundle import HZ
from dexjoco2_common.leaderboard.manifest import CONDITIONS, TIERS
from dexjoco2_common.leaderboard.scoring import MAX_ATTEMPTS, METHOD_TYPES, MODEL_FIELDS, input_labels

from .simulation import TICKS


class WorkerProgress:
    def __init__(self, device):
        self.device = device
        self.reset()

    def reset(self):
        self.case = self.log = self.last_task = None
        self.phase = "initializing"
        self.attempt = 0
        self.began = self.changed = time.monotonic()
        self.last = None

    def attach(self, log):
        self.log = log

    def startup_phase(self):
        # Read just the latest stage markers while the factory is blocked waiting for Kit.
        log = self.log
        if self.phase != "starting_simulator" or log is None:
            return None
        try:
            with log.open("rb") as stream:
                stream.seek(max(0, stream.seek(0, os.SEEK_END) - 65536))
                markers = re.findall(rb"ISAAC_STAGE \S+ \d+ (\w+)", stream.read(65536))
        except OSError:
            return None
        if not markers or markers[-1] in (b"connected", b"build_environment"):
            return None
        if markers[-1] in (b"renderer_startup", b"app_launcher"):
            return "preparing_renderer"
        return "loading_scene"

    def snapshot(self, index, slot, now, progress, startup):
        phase = self.phase
        if startup and phase == "starting_simulator":
            phase = startup
        row = dict(slot=index, device=self.device, status=phase)
        ticks = 0
        if self.case:
            case = self.case
            row.update(task=case["task"], condition=case["condition"], seed=progress.seeds[case["seed"]],
                       episode=case["pair_index"] + 1, episodes=progress.pairs, attempt=self.attempt)
            if self.log is not None:
                row["log"] = str(self.log)
            if phase == "running":
                limit = progress.limit(case)
                ticks = slot.ticks
                elapsed = max(0, now - slot.started_ns / 1e9)
                prediction = getattr(slot.policy, "prediction", None)
                if prediction:
                    start, pulse = prediction
                    row["prediction_s"] = round(max(0, now - start), 1)
                    if pulse is not None:
                        row["heartbeat_age_s"] = round(max(0, now - pulse), 1)
                row.update(step=(ticks + TICKS - 1) // TICKS, max_steps=limit // TICKS,
                           simulation_s=ticks / HZ, limit_s=limit / HZ,
                           inference_ms=slot.latency / (1e6 * slot.count) if slot.count else None,
                           rtf=ticks / HZ / elapsed if elapsed else None)
        if self.last != (phase, ticks):
            self.last, self.changed = (phase, ticks), now
        return dict(row, unchanged_s=round(now - self.changed, 1))


class Progress:
    """Serialize display and disk I/O on a single thread. Only episode boundaries take the lock."""

    def __init__(self, output, run, cases, slots, mode, debug_steps):
        self.output, self.run, self.slots = output, run, slots
        for slot in slots:
            slot.state.reset()
        self.mode = mode
        fields = (*MODEL_FIELDS, "evaluation", "mode", "delivered_hz", "used_hz")
        self.metadata = {key: run[key] for key in fields if key in run}
        self.metadata.update(input_labels(run))
        self.cap = debug_steps * TICKS if debug_steps else None
        self.total = len(cases)
        self.tasks = len({c["task"] for c in cases})
        self.pairs = TIERS.get(run["evaluation"], {}).get("pairs", max(c["pair_index"] for c in cases) + 1)
        self.seeds = {s: s if run["suite"] == "public" else f"private-{i}"
                      for i, s in enumerate(dict.fromkeys(c["seed"] for c in cases), 1)}
        self.status = "initializing"
        self.counts = Counter()
        self.events = deque(maxlen=5)
        self.alerts = deque()
        self.remaining = [deque() for _ in slots]
        self.cost, self.setup = {}, {}
        self.samples = 0
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stopping = False
        self.started = time.monotonic()
        self.scheduled = None
        self.thread = threading.Thread(target=self.display, name="leaderboard-progress", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, kind, exc, tb):
        if kind:
            self.status = "interrupted" if isinstance(exc, (CancelledError, KeyboardInterrupt)) else "failed"
        self.stopping = True
        self.wake.set()
        self.thread.join()

    def limit(self, case):
        return min(self.cap, case["limit_ticks"]) if self.cap else case["limit_ticks"]

    def schedule(self, pending):
        with self.lock:
            for worker, cases in zip(self.remaining, pending, strict=True):
                previous = None
                for case in cases:
                    scene = case["task"], case["visual_seed"]
                    setup = "cold" if previous is None else "reset" if scene == previous else "reload"
                    worker.append((case["task"], case["condition"], self.limit(case) / HZ, setup))
                    previous = scene
            self.scheduled = time.monotonic()
            self.status = "running"
        self.wake.set()

    def count(self, case, row, source):
        self.counts[source] += 1
        self.counts["retries"] += row["attempt"] - 1
        outcome = row["outcome"] or ("debug" if row["termination_reason"] == "debug_truncation" else "unresolved")
        self.counts[outcome] += 1
        self.counts[case["condition"], outcome] += 1

    def restore(self, case, row, reused):
        with self.lock:
            self.count(case, row, "reused" if reused else "resumed")

    def begin(self, slot, case, attempt):
        state = slot.state
        with self.lock:
            state.began = time.monotonic()
            state.case, state.attempt = case, attempt
            state.phase, state.last = "initializing", None
            if slot.env is None or slot.scene != (case["task"], case["visual_seed"]):
                state.log = None
            if state.last_task != case["task"]:
                state.last_task = case["task"]
                self.event(slot, case, "starting task")
                self.wake.set()

    def event(self, slot, case, message, *, alert=False):
        line = (f"{time.strftime('%H:%M:%S')}  #{slot.index} {case['task']} "
                f"{case['condition'].title()} {case['pair_index'] + 1}  {message}")
        self.events.append(line)
        if alert and self.mode != "off":
            self.alerts.append(line)
            self.wake.set()

    def fault(self, slot, case, record):
        with self.lock:
            row = record["result"]
            reason = row["termination_reason"]
            retry = reason == "simulator_fault" and row["attempt"] < MAX_ATTEMPTS
            slot.state.phase = "retrying" if retry else "error"
            message = reason.replace("_", " ")
            if "fault_reason" in record:
                message += f" ({record['fault_reason']})"
            if retry:
                message += f" · retrying {row['attempt'] + 1}/{MAX_ATTEMPTS}"
            log = self.output / f"policy-{slot.index}.log" if reason == "policy_error" else slot.state.log
            self.event(slot, case, message + (f" · {log}" if log else ""), alert=True)

    def finish(self, slot, case, record, restored):
        row = record["result"]
        state = slot.state
        with self.lock:
            task, condition, limit, setup = self.remaining[slot.index].popleft()
            state.case = None
            state.phase = "finishing"
            if restored:
                self.count(case, row, "reused" if "origin_run_sha256" in record else "resumed")
                return
            self.count(case, row, "executed")
            if row["outcome"] or row["termination_reason"] == "debug_truncation":
                elapsed = time.monotonic() - state.began
                rollout = record["rollout_ns"] / 1e9
                # A first launch, a scene rebuild and a reset have different costs.
                self.samples += 1
                overhead = max(0, elapsed - rollout)
                if row["attempt"] > 1:
                    setup = "cold"
                self.setup[setup] = .75 * self.setup.get(setup, overhead) + .25 * overhead
                scale = rollout / limit
                for group in ((slot.index, task, condition), (task, condition), (slot.index, condition), condition, "all"):
                    self.cost[group] = .75 * self.cost.get(group, scale) + .25 * scale
                outcome = row["outcome"] or "debug stop"
                prefix = "recovered · " if row["attempt"] > 1 else ""
                self.event(slot, case, f"{prefix}{outcome} · {row['elapsed_ticks'] / HZ:.2f} s", alert=bool(prefix))

    def eta(self, now):
        if self.samples < 2 or self.status != "running":
            return None
        estimates = []
        for index, (slot, work) in enumerate(zip(self.slots, self.remaining)):
            seconds = 0
            for key, n in Counter(work).items():
                task, condition, limit, setup = key
                scale = self.cost.get((index, condition), self.cost.get(condition, self.cost["all"]))
                scale = self.cost.get((index, task, condition), self.cost.get((task, condition), scale))
                # Only use first launch as a proxy until we have measured an actual scene change.
                overhead = self.setup.get(setup, self.setup.get("cold", 0) if setup == "reload" else 0)
                expected = overhead + limit * scale
                seconds += n * expected
                if slot.state.case and key == work[0]:
                    seconds -= min(expected, now - slot.state.began)
            estimates.append(seconds)
        return max(1, round(max(estimates))) if max(estimates) > 0 else None

    def snapshot(self):
        stages = [slot.state.startup_phase() for slot in self.slots]
        with self.lock:
            now = time.monotonic()
            c = self.counts
            completed = c["resumed"] + c["reused"] + c["executed"]
            elapsed = now - self.started
            active_s = now - self.scheduled if self.scheduled else 0
            workers = []
            retries = c["retries"]
            for index, slot in enumerate(self.slots):
                state = slot.state
                if state.case:
                    retries += state.attempt - 1
                workers.append(state.snapshot(index, slot, now, self, stages[index]))

            def rate(success, failure):
                return success / (success + failure) if success + failure else None

            return dict(**self.metadata, tasks=self.tasks, updated_at=time.time(),
                        status=self.status, total=self.total, completed=completed,
                        executed=c["executed"], resumed=c["resumed"], reused=c["reused"], retries=retries,
                        success=c["success"], failure=c["failure"], unresolved=c["unresolved"], debug_stops=c["debug"],
                        running_success_rate=rate(c["success"], c["failure"]),
                        by_condition={k: rate(c[k, "success"], c[k, "failure"]) for k in CONDITIONS},
                        elapsed_s=round(elapsed, 2), eta_s=0 if completed == self.total else self.eta(now),
                        episodes_per_hour=round(3600 * c["executed"] / active_s, 1) if active_s else 0,
                        workers=workers, recent_events=list(self.events))

    def save(self, data):
        with tempfile.NamedTemporaryFile("w", dir=self.output, prefix=".progress-", delete=False) as stream:
            path = Path(stream.name)
            try:
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.replace(path, self.output / "progress.json")
            finally:
                path.unlink(missing_ok=True)

    def start_display(self):
        print(header(self.run, self.tasks, len(self.slots), self.output), flush=True)
        if self.mode == "auto" and sys.stdout.isatty():
            try:
                from rich.console import Console
                from rich.live import Live
            except ImportError:
                return None  # Minimal installations still get periodic text.
            console = Console(highlight=False, markup=False)
            if console.is_terminal and not console.is_dumb_terminal:
                live = Live(console=console, auto_refresh=False, redirect_stdout=False, redirect_stderr=False)
                live.start()
                return live

    def render(self, data, last):
        if not self.live and not self.next_print:
            self.live = self.start_display()
        while self.alerts:
            message = self.alerts.popleft()
            if self.live:
                self.live.console.print(message)
            else:
                print(message, flush=True)
        if self.live:
            if last:
                view = next(lines(data, self.live.console.width))
                if data["resumed"] or data["reused"] or data["retries"]:
                    view += (f"\nExecuted {data['executed']}  Resumed {data['resumed']}  "
                             f"Reused {data['reused']}  Retries {data['retries']}")
            else:
                view = panel(data, self.live.console.width)
            self.live.update(view, refresh=not last)
            return
        active = any("task" in w for w in data["workers"])
        if last or time.monotonic() >= self.next_print or (active and not self.shown_worker):
            print("\n".join(lines(data)), flush=True)
            self.next_print = time.monotonic() + 30
            self.shown_worker |= active

    def display(self):
        self.live = None
        self.next_print = 0
        self.shown_worker = warned = False
        try:
            while True:
                self.wake.clear()
                last = self.stopping
                data = self.snapshot()
                try:
                    self.save(data)
                except OSError as exc:
                    if not warned:
                        print(f"Cannot update progress.json ({exc})", file=sys.stderr)
                        warned = True
                if self.mode != "off":
                    try:
                        self.render(data, last)
                    except (OSError, ValueError):
                        # A closed terminal must not stop local snapshots.
                        self.mode = "off"
                if last:
                    break
                self.wake.wait(1)
        finally:
            if self.live:
                with suppress(OSError, ValueError):
                    self.live.stop()


def header(run, tasks, workers, output):
    model = run.get("model_name", "Local policy")
    version = run.get("model_version", "")
    method = METHOD_TYPES.get(run.get("method_type"), "")
    mode = "Synchronous" if run["mode"] == "sync" else "Real-Time Async"
    sensors = ["Vision"]
    for k, hz in run["delivered_hz"].items():
        used = run.get("used_hz", {}).get(k)
        rate = f"{used}/{hz} Hz used/delivered" if used != hz and used else f"{hz} Hz"
        sensors.append(f"{k.replace('_', ' ')} {rate}")
    return ("DexJoCo2 Leaderboard  |  " + "  ".join(filter(None, (model, version, method))) +
            f"\n{run['evaluation'].title()}  |  {mode}  |  {' + '.join(sensors)}  |  Tasks {tasks}  |  Workers {workers}"
            f"\nOutput  {output}")


def duration(seconds):
    if seconds is None:
        return "estimating"
    minutes, s = divmod(int(seconds), 60)
    h, m = divmod(minutes, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def lines(data, width=100):
    done, total = data["completed"], data["total"]
    status = data["status"].replace("_", " ").capitalize()
    eta = "—" if data["status"] in ("failed", "interrupted") else duration(data["eta_s"])
    title = f"{status}  {done}/{total} ({done / total:.1%})"
    timing = f"Elapsed {duration(data['elapsed_s'])}  ETA {eta}  {data['episodes_per_hour']:.1f} ep/h"
    yield title + ("  " if len(title) + len(timing) + 2 <= width else "\n") + timing
    counts = ["success", "failure", "retries", "resumed", "reused", "unresolved", "debug_stops"]
    yield "  ".join(f"{key.replace('_', ' ').capitalize()} {data[key]}" for key in counts
                    if data[key] or key in ("success", "failure", "retries"))
    if data["running_success_rate"] is not None:
        rates = [f"{k.title()} {v:.2%}" for k, v in data["by_condition"].items() if v is not None]
        yield f"Success rate so far {data['running_success_rate']:.2%}  |  " + "  |  ".join(rates)
    for w in data["workers"]:
        label = f"#{w['slot']} {w['device']}"
        if "task" in w:
            label += (f"  {w['task']}  {w['condition'].title()}  Seed {w['seed']}  "
                      f"Episode {w['episode']}/{w['episodes']}")
            if w["attempt"] > 1:
                label += f"  Attempt {w['attempt']}/{MAX_ATTEMPTS}"
        status = w["status"].replace("_", " ").capitalize()
        if w.get("prediction_s", 0) >= 5:
            status += f" (predicting for {int(w['prediction_s'])}s"
            if "heartbeat_age_s" in w:
                status += f", heartbeat {int(w['heartbeat_age_s'])}s ago"
            status += ")"
        elif w["unchanged_s"] >= 5 and "task" in w:
            status += f" ({int(w['unchanged_s'])}s unchanged)"
        yield f"{label}  {status}" if len(label + status) + 2 <= width else f"{label}\n    {status}"
        if "step" in w:
            text = f"    Step {w['step']}/{w['max_steps']}  Sim {w['simulation_s']:.1f}/{w['limit_s']:g} s"
            if w["inference_ms"] is not None:
                text += f"  Inference {w['inference_ms']:.1f} ms"
            if w["rtf"] is not None:
                text += f"  RTF {w['rtf']:.2f}"
            yield text


def panel(data, width):
    from rich.console import Group
    from rich.text import Text

    first, *rest = lines(data, width)
    size = max(1, min(width - 2, 100))
    filled = size * data["completed"] // data["total"]
    bar = Text.assemble("[", ("━" * filled, "bold green"), ("─" * (size - filled), "dim"), "]")
    parts = [Text(first, style="bold cyan"), bar, *(Text(line) for line in rest)]
    if data["recent_events"]:
        parts.extend([Text("Recent events", style="bold"), Text("\n".join(data["recent_events"]), style="dim")])
    return Group(*parts)
