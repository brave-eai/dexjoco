"""Leaderboard orchestration. The evaluator owns the case list, clock and scoring."""

from collections import Counter
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing, ExitStack
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import traceback

from dexjoco2_common.leaderboard.bundle import PROTOCOL, RULES, canonical, digest, is_digest, parse
from dexjoco2_common.leaderboard.manifest import CONDITIONS, TIERS, Suite, expected_cases
from dexjoco2_common.leaderboard.protocol import ASYNC
from dexjoco2_common.leaderboard.scoring import (
    MAX_ATTEMPTS, OUTCOMES, score, validate_delivery, validate_isolation, validate_result, validate_run,
)
from dexjoco2_common.leaderboard.timeline import replay
from dexjoco2_common.leaderboard.trajectories import local_block
from dexjoco2_common.leaderboard.transport import ShutdownTimeout
from tools.training.common.sim.seed_trace import SimulatorFault

from .async_loop import AsyncLoop
from .policy import PolicyError
from .progress import Progress, WorkerProgress
from .recording import capture
from .reporting import Runtime, markdown, report
from .simulation import TICKS, public_buffers, validate_worker


def publish(path, data):
    """Atomic create without replacement. A partial file never counts as a result."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data.encode())
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def pin(path, value):
    """Write a JSON document or preformatted JSONL once and verify it on resume."""
    text = value if isinstance(value, str) else canonical(value) + "\n"
    if not path.exists():
        try:
            publish(path, text)
            return
        except FileExistsError:
            pass  # The other slot published this pair during the write.
    if path.read_text() != text:
        if path.parent.name == "pairs":
            raise ValueError(f"Paired physical recipe or judgement differs: {path}")
        raise ValueError(f"Resume configuration differs: {path}")


def result(case, run_hash, attempt, reason, ticks, count, latency, *, timing=None):
    row = dict(protocol=PROTOCOL, episode_id=case["episode_id"], case_sha256=digest(case),
               run_sha256=run_hash, attempt=attempt, outcome=OUTCOMES.get(reason), termination_reason=reason,
               elapsed_ticks=ticks, first_success_tick=ticks if reason == "task_success" else None,
               inference_count=count, inference_ns=latency, timing=timing)
    validate_result(row, case, run_hash)
    return row


def validate_journal(output, case, row, *, require_trajectory=True):
    """Cross-check persisted attempts and pair fingerprints on first export and resume."""
    folder = output / "attempts" / digest(case)
    records = []
    for i in range(1, row["attempt"] + 1):
        attempt = parse((folder / f"{i}.json").read_bytes())
        records.append(attempt)
        saved = attempt["result"]
        validate_result(saved, case, row["run_sha256"])
        if saved["attempt"] != i or (i < row["attempt"] and saved["termination_reason"] != "simulator_fault"):
            raise ValueError("Inconsistent attempt history")
    if canonical(saved) != canonical(row):
        raise ValueError("Final result differs from last attempt")
    if row["outcome"] is not None or row["termination_reason"] == "debug_truncation":
        if case["mode"] == ASYNC:
            timing = row["timing"]
            if replay(attempt["timeline"], timing["wall_ns"]) != timing:
                raise ValueError("Recorded timing differs from replay")
        path = output / "pairs" / (digest(case["pair_id"]) + ".json")
        if path.read_text() != canonical(attempt["reset"]) + "\n":
            raise ValueError("Pair settings differ from the completed attempt")
        if require_trajectory or "replay" in attempt:
            local_block(attempt)
    return records


def reuse(source, output, run, cases, suite, cancel):
    """Recheck the smaller run and copy its verified journals without changing the original."""
    prior = parse((source / "run.json").read_bytes())
    tier = prior["evaluation"]
    if tier not in TIERS:
        raise ValueError("Only a completed scored tier can be extended")
    before, after = TIERS[tier], TIERS[run["evaluation"]]
    if before["pairs"] * before["seeds"] >= after["pairs"] * after["seeds"]:
        raise ValueError("Expected a smaller scored evaluation tier")
    if (canonical(prior) != canonical(dict(run, evaluation=tier))
            or digest(parse((source / "environment.json").read_bytes())) != run.get("environment_sha256")):
        raise ValueError("The earlier policy, configuration or environment differs")
    with (source / "results.jsonl").open() as stream:
        rows = [parse(line) for line in stream]
    score(prior, rows, suite=suite)  # Require all cases in the earlier tier and no unresolved outcomes.
    selected = {case["episode_id"]: case for case in cases}
    run_hash = digest(run)
    for row in rows:
        if cancel.is_set():
            raise CancelledError()
        case = selected.get(row["episode_id"])
        if case is None:
            continue  # Another shard owns this pair.
        key = digest(case)
        if canonical(parse((source / "episodes" / f"{key}.json").read_bytes())) != canonical(row):
            raise ValueError("Source episode differs from the result export")
        records = validate_journal(source, case, row)
        pin(output / "pairs" / (digest(case["pair_id"]) + ".json"), records[-1]["reset"])
        folder = output / "attempts" / key
        folder.mkdir(exist_ok=True)
        for i, record in enumerate(records, 1):
            record.setdefault("origin_run_sha256", row["run_sha256"])
            record["result"]["run_sha256"] = run_hash
            pin(folder / f"{i}.json", record)
        pin(output / "episodes" / f"{key}.json", records[-1]["result"])


class Slot:
    """Each slot owns one worker and one policy stream. No shared batch RNG."""

    def __init__(self, worker_factory, policy_factory, cancel, *, state=None):
        self.worker_factory = worker_factory
        self.policy_factory = policy_factory
        self.cancel = cancel
        self.env = self.policy = None
        self.scene = None
        self.state = state or WorkerProgress("local")

    def close(self):
        try:
            if self.policy is not None:
                self.policy.close()
        finally:
            if self.env is not None:
                self.env.close()
            self.env = self.policy = None
            self.scene = None

    def rollout(self, case, run, debug_steps, output):
        # Appearance references must be composed before PhysX builds the scene.
        scene = (case["task"], case["visual_seed"])
        if self.scene != scene and self.env is not None:
            self.state.phase = "closing_scene"
            self.env.close()
            self.env = None
        if self.policy is None:
            self.state.phase = "loading_policy"
            self.policy = self.policy_factory()
        if self.policy.isolation != run["isolation"] or self.policy.api_model != run.get("api_model"):
            raise ValueError("Policy launcher differs from the declared isolation mode")
        if self.policy.async_settings != run.get("async_settings"):
            raise ValueError("Async policy settings differ from the declared run")
        if (self.policy.mode != run["mode"] or self.policy.rates != run["delivered_hz"]
                or self.policy.deform != run.get("deform_format")):
            raise ValueError("Policy sensor configuration differs from the declared run")
        if self.env is None:
            self.state.phase = "starting_simulator"
            self.env = self.worker_factory(case)
            self.scene = scene
        validate_worker(self.env.descriptor, case, run["delivered_hz"], deform=run.get("deform_format"))
        self.state.phase = "resetting"
        obs, ack = self.env.reset(seed=case["physics_seed"])
        self.reset_info = ack
        expected = dict(seed=case["physics_seed"], steps=case["limit_ticks"] // TICKS)
        for key in ("recipe_sha256", "judgement_sha256"):
            value = ack.get(key)
            if not is_digest(value):
                raise ValueError(f"Missing reset fingerprint: {key}")
            expected[key] = value
        if canonical(ack) != canonical(expected):
            raise ValueError("Unexpected actual seed or episode horizon")
        pin(output / "pairs" / (digest(case["pair_id"]) + ".json"), ack)
        self.policy.start(case)
        self.started_ns = time.monotonic_ns()
        self.state.phase = "running"
        loop = AsyncLoop(self.policy, self.started_ns) if run["mode"] == ASYNC else None
        try:
            status = self.control(case, debug_steps, obs, loop)
            if loop:
                self.timeline, self.timing = loop.finish(time.monotonic_ns() - self.started_ns)
                self.count, self.latency = self.policy.count, self.policy.total_ns
            else:
                self.timing = dict(latency_ns=self.policy.latency_ns)
        finally:
            if loop:
                loop.close()
        if loop and "cancelled_ns" in self.timing:
            # A late reply must never be read by a subsequent episode.
            self.policy.close()
            self.policy = None
        else:
            self.policy.end()
        return status

    def control(self, case, debug_steps, obs, loop):
        while True:
            if self.cancel.is_set():
                raise CancelledError()
            step = self.ticks // TICKS
            action = (loop.action(step, obs) if loop else
                      self.policy.action(step, public_buffers(self.policy.reset, obs)))
            self.count, self.latency = self.policy.count, self.policy.total_ns
            obs, _, terminated, truncated, info = self.env.step(action)
            count = info["metrics"]["executed_physics_steps"]
            if type(count) is not int or not 1 <= count <= TICKS:
                raise ValueError("Invalid executed physics step count")
            self.ticks += count
            if info["is_success"]:
                status = "task_success"
            elif terminated:
                status = "task_failure"
            elif self.ticks == case["limit_ticks"]:
                status = "max_steps"
            elif truncated or count != TICKS:
                raise ValueError("Unexpected early truncation or incomplete control interval")
            elif debug_steps and step + 1 >= debug_steps:
                status = "debug_truncation"
            else:
                continue
            return status

    def evaluate(self, case, run_hash, run, debug_steps, output, monitor):
        key = digest(case)
        final = output / "episodes" / f"{key}.json"
        folder = output / "attempts" / key
        folder.mkdir(exist_ok=True)
        attempt = 1
        while True:
            if self.cancel.is_set():
                raise CancelledError()
            path = folder / f"{attempt}.json"
            restored = path.exists()
            if restored:
                # A crash between writing the attempt and publishing the final result
                # must not rerun a completed episode or reset the retry budget.
                record = parse(path.read_bytes())
                row = record["result"]
                validate_result(row, case, run_hash)
                if row["attempt"] != attempt:
                    raise ValueError("Inconsistent attempt journal")
            else:
                self.did_work = True
                self.ticks = self.count = self.latency = 0
                self.timeline = self.timing = None
                error = reason = self.reset_info = self.started_ns = None
                monitor.begin(self, case, attempt)
                try:
                    status = self.rollout(case, run, debug_steps, output)
                except CancelledError:
                    raise
                except (SimulatorFault, PolicyError, ValueError, RuntimeError) as exc:
                    error = traceback.format_exc()
                    if isinstance(exc, SimulatorFault):
                        status = "simulator_fault"
                        # Transport errors are wrapped after the worker log was archived.
                        reason = getattr(exc, "fault_reason", None) or getattr(exc.__cause__, "fault_reason", "unknown")
                    elif isinstance(exc, PolicyError):
                        status = "policy_error"
                    else:
                        status = "invalid_config"
                row = result(case, run_hash, attempt, status, self.ticks, self.count, self.latency,
                             timing=None if error else self.timing)
                descriptor = self.env.descriptor if self.env is not None else None
                duration = time.monotonic_ns() - self.started_ns if self.started_ns else 0
                record = dict(result=row, worker=descriptor, error=error, finished_ns=time.time_ns(),
                              slot=self.index, session=self.session, session_ns=time.monotonic_ns() - self.session,
                              rollout_ns=duration, reset=self.reset_info,
                              instruction_id=case["instruction_id"], visual_seed=case["visual_seed"])
                if reason:
                    record["fault_reason"] = reason
                if self.timeline is not None:
                    record["timeline"] = self.timeline
                if not error and (run["evaluation"] in TIERS or hasattr(self.env, "trace_path")):
                    record.update(capture(self.env, case, record))
                publish(path, canonical(record) + "\n")
                if error:
                    monitor.fault(self, case, record)
                    self.close()
            if row["termination_reason"] != "simulator_fault" or attempt == MAX_ATTEMPTS:
                publish(final, canonical(row) + "\n")
                monitor.finish(self, case, record, restored)
                return row
            attempt += 1


def evaluate(cases, run, output, slots, cancel, *, debug_steps=None, suite=Suite(), environment=None, extend_from=None,
             progress="off"):
    """Process only scheduled cases. Joining the pool always drains and closes siblings."""
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.stat().st_mode & 0o077:
        raise ValueError("Use a dedicated private output directory with mode 0700")
    if not cases or not slots or len({row["episode_id"] for row in cases}) != len(cases):
        raise ValueError("Expected unique cases and at least one execution slot")
    if run["protocol"] != PROTOCOL or run["mode"] not in RULES["modes"]:
        raise ValueError("Unknown evaluation mode")
    if run["evaluation"] == "diagnostic":
        if extend_from:
            raise ValueError("Cannot extend a diagnostic run")
        validate_isolation(run, suite)
        validate_delivery(run)
    else:
        validate_run(run, suite)
        if debug_steps is not None:
            raise ValueError("Scored runs cannot use a debug cap")
        if any(n != len(CONDITIONS) for n in Counter(c["pair_id"] for c in cases).values()):
            raise ValueError("Scored shards must contain complete pairs")
    tier = run["evaluation"] if run["evaluation"] in TIERS else "full"
    table = expected_cases(run["mode"], suite, tier)
    for case in cases:
        if (canonical(table.get(case["episode_id"])) != canonical(case)
                or run["suite_sha256"] != case["suite_sha256"] or run["suite"] != case["suite"]):
            raise ValueError("Unexpected or modified evaluation case")
    if (environment is not None or "environment_sha256" in run) and digest(environment) != run.get("environment_sha256"):
        raise ValueError("Execution environment does not match the run")
    run_hash = digest(run)
    with (output / ".lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("episodes", "attempts", "workers", "pairs", "sessions"):
            (output / name).mkdir(exist_ok=True)
        pin(output / "run.json", run)
        if environment is not None:
            pin(output / "environment.json", environment)
        plan = dict(debug_steps=debug_steps, cases=sorted(map(digest, cases)))
        if extend_from:
            plan["extend_from"] = str(Path(extend_from).resolve())
        pin(output / "plan.json", plan)
        monitor = stack.enter_context(Progress(output, run, cases, slots, progress, debug_steps))
        session = time.monotonic_ns()
        if extend_from and not (output / "reuse.json").exists():
            monitor.status = "verifying_reuse"
            reuse(Path(extend_from), output, run, cases, suite, cancel)
            pin(output / "reuse.json", dict(run_sha256=run_hash))

        # Count restored episodes before scheduling, even when interleaved with new pairs.
        rows = []
        pending = [[] for _ in slots]
        monitor.status = "checking_episodes"
        for i, case in enumerate(cases):
            if cancel.is_set():
                raise CancelledError()
            key = digest(case)
            final = output / "episodes" / f"{key}.json"
            if not final.exists():
                pending[i % len(slots)].append(case)
                continue
            row = parse(final.read_bytes())
            validate_result(row, case, run_hash)
            rows.append(row)
            attempt = output / "attempts" / key / f"{row['attempt']}.json"
            reused = bool(extend_from and "origin_run_sha256" in parse(attempt.read_bytes()))
            monitor.restore(case, row, reused)
        monitor.schedule(pending)

        def execute(index, slot):
            slot.index, slot.session, slot.did_work = index, session, False
            try:
                with closing(slot):
                    results = [slot.evaluate(case, run_hash, run, debug_steps, output, monitor)
                               for case in pending[index]]
            except CancelledError:
                slot.state.phase = "interrupted"
                raise
            except ShutdownTimeout as exc:
                slot.state.phase = "blocked"
                with monitor.lock:
                    monitor.event(slot, slot.state.case, str(exc), alert=True)
                raise
            except BaseException:
                slot.state.phase = "error"
                raise
            slot.state.phase = "completed"
            return results

        try:
            with ThreadPoolExecutor(max_workers=len(slots)) as pool:
                jobs = [pool.submit(execute, i, slot) for i, slot in enumerate(slots)]
                try:
                    blocked = []
                    for index, job in enumerate(jobs):
                        try:
                            rows.extend(job.result())
                        except ShutdownTimeout as exc:
                            # Let healthy slots finish. The blocked slot's unwritten
                            # cases remain pending for resume, outside the retry budget.
                            blocked.append(f"Slot {index}: {exc}")
                    if blocked:
                        raise ShutdownTimeout("\n".join(blocked))
                except BaseException:
                    cancel.set()
                    raise
        finally:
            if any(slot.did_work for slot in slots):
                pin(output / "sessions" / f"{session}.json", time.monotonic_ns() - session)

        monitor.status = "finalizing"
        ordered = sorted(rows, key=lambda row: row["episode_id"])
        runtime = Runtime(output)
        for row in ordered:
            runtime.add(validate_journal(output, table[row["episode_id"]], row,
                                         require_trajectory=run["evaluation"] in TIERS))
        if {f.stem for f in (output / "episodes").glob("*.json")} != {r["case_sha256"] for r in ordered}:
            raise ValueError("Unexpected episode files in output")
        pin(output / "results.jsonl", "".join(canonical(row) + "\n" for row in ordered))
        data = report(run, ordered, table, suite=suite, runtime=runtime)
        pin(output / "report.json", json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        pin(output / "report.md", markdown(data))
        monitor.status = "failed" if data["diagnostics"]["unresolved_episodes"] else "completed"
        return data
