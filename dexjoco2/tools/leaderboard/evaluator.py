"""Sync orchestration. The policy has no control over the case list, clock or scoring."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing
import fcntl
import os
from pathlib import Path
import tempfile
import time
import traceback

from dexjoco2_common.leaderboard.bundle import PROTOCOL, canonical, digest, parse
from dexjoco2_common.leaderboard.manifest import manifest
from dexjoco2_common.leaderboard.scoring import validate_result
from tools.training.common.sim.seed_trace import SimulatorFault

from .policy import PolicyError
from .simulation import TICKS, public_buffers, validate_worker

MAX_ATTEMPTS = 3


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
    text = canonical(value) + "\n"
    if not path.exists():
        publish(path, text)
    elif path.read_text() != text:
        raise ValueError(f"Resume configuration differs: {path}")


def result(case, run_hash, attempt, status, ticks, count, latency):
    row = dict(protocol=PROTOCOL, episode_id=case["episode_id"], case_sha256=digest(case),
               run_sha256=run_hash, attempt=attempt, outcome=status, elapsed_ticks=ticks,
               first_success_tick=ticks if status == "success" else None,
               inference_count=count, inference_ns=latency)
    validate_result(row, case, run_hash)
    return row


class Slot:
    """Each slot owns one worker and one policy stream. No shared batch RNG."""

    def __init__(self, worker_factory, policy_factory, cancel):
        self.worker_factory = worker_factory
        self.policy_factory = policy_factory
        self.cancel = cancel
        self.env = self.policy = None
        self.task = None

    def close(self):
        try:
            if self.policy is not None:
                self.policy.close()
        finally:
            if self.env is not None:
                self.env.close()
            self.env = self.policy = None
            self.task = None

    def rollout(self, case, rates, debug_steps):
        if self.task != case["task"] and self.env is not None:
            self.env.close()
            self.env = None
        if self.policy is None:
            self.policy = self.policy_factory()
        if self.env is None:
            self.env = self.worker_factory(case)
            self.task = case["task"]
        validate_worker(self.env.descriptor, case, rates)
        obs, ack = self.env.reset(seed=case["physics_seed"])
        expected = dict(seed=case["physics_seed"], steps=case["limit_ticks"] // TICKS)
        if canonical(ack) != canonical(expected):
            raise ValueError("Unexpected actual seed or episode horizon")
        self.policy.start(case)
        while True:
            if self.cancel.is_set():
                raise CancelledError()
            step = self.ticks // TICKS
            action = self.policy.action(step, public_buffers(self.policy.reset, obs))
            self.count, self.latency = self.policy.count, self.policy.total_ns
            obs, _, terminated, truncated, info = self.env.step(action)
            count = info["metrics"]["executed_physics_steps"]
            if type(count) is not int or not 1 <= count <= TICKS:
                raise ValueError("Invalid executed physics step count")
            self.ticks += count
            if info["is_success"]:
                status = "success"
            elif terminated:
                status = "failure"
            elif self.ticks == case["limit_ticks"]:
                status = "timeout"
            elif truncated or count != TICKS:
                raise ValueError("Unexpected early truncation or incomplete control interval")
            elif debug_steps and step + 1 >= debug_steps:
                status = "debug_truncation"
            else:
                continue
            self.policy.end()
            return status

    def evaluate(self, case, run_hash, rates, debug_steps, output):
        key = digest(case)
        final = output / "episodes" / f"{key}.json"
        if final.exists():
            row = parse(final.read_bytes())
            validate_result(row, case, run_hash)
            return row

        folder = output / "attempts" / key
        folder.mkdir(exist_ok=True)
        attempt = 1
        while True:
            if self.cancel.is_set():
                raise CancelledError()
            path = folder / f"{attempt}.json"
            if path.exists():
                # A crash between writing the attempt and publishing the final result
                # must not rerun a completed episode or reset the retry budget.
                record = parse(path.read_bytes())
                row = record["result"]
                validate_result(row, case, run_hash)
                if row["attempt"] != attempt:
                    raise ValueError("Inconsistent attempt journal")
            else:
                self.ticks = self.count = self.latency = 0
                error = None
                try:
                    status = self.rollout(case, rates, debug_steps)
                except CancelledError:
                    raise
                except (SimulatorFault, PolicyError, ValueError, RuntimeError) as exc:
                    error = traceback.format_exc()
                    if isinstance(exc, SimulatorFault):
                        status = "simulator_fault"
                    elif isinstance(exc, PolicyError):
                        status = "policy_error"
                    else:
                        status = "invalid_config"
                row = result(case, run_hash, attempt, status, self.ticks, self.count, self.latency)
                descriptor = self.env.descriptor if self.env is not None else None
                record = dict(result=row, worker=descriptor, error=error, finished_ns=time.time_ns())
                publish(path, canonical(record) + "\n")
                if error:
                    self.close()
            if row["outcome"] != "simulator_fault" or attempt == MAX_ATTEMPTS:
                publish(final, canonical(row) + "\n")
                return row
            attempt += 1


def evaluate(cases, run, output, slots, cancel, *, debug_steps=None):
    """Process only scheduled cases. Joining the pool always drains and closes siblings."""
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.stat().st_mode & 0o077:
        raise ValueError("Use a dedicated private output directory with mode 0700")
    if not cases or not slots or len({row["episode_id"] for row in cases}) != len(cases):
        raise ValueError("Expected unique cases and at least one execution slot")
    if run["protocol"] != PROTOCOL or run["evaluation"] != "diagnostic" or run["mode"] != "sync":
        raise ValueError("Only diagnostic Sync runs are available")
    table = {row["episode_id"]: row for row in manifest("sync") if row["condition"] == "standard"}
    for case in cases:
        if (canonical(table.get(case["episode_id"])) != canonical(case)
                or run["suite_sha256"] != case["suite_sha256"] or run["suite"] != case["suite"]):
            raise ValueError("Unexpected or modified public standard case")
    run_hash = digest(run)
    rates = run["delivered_hz"]
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("episodes", "attempts", "workers"):
            (output / name).mkdir(exist_ok=True)
        pin(output / "run.json", run)
        pin(output / "plan.json", dict(debug_steps=debug_steps, cases=sorted(map(digest, cases))))

        def execute(index, slot):
            with closing(slot):
                return [slot.evaluate(case, run_hash, rates, debug_steps, output)
                        for case in cases[index::len(slots)]]

        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            jobs = [pool.submit(execute, i, slot) for i, slot in enumerate(slots)]
            try:
                rows = [row for job in jobs for row in job.result()]
            except BaseException:
                cancel.set()
                raise
        ordered = sorted(rows, key=lambda row: row["episode_id"])
        summary = "".join(canonical(row) + "\n" for row in ordered)
        destination = output / "results.jsonl"
        if destination.exists():
            if destination.read_text() != summary:
                raise ValueError("Existing result export differs from verified episodes")
        else:
            publish(destination, summary)
        return ordered
