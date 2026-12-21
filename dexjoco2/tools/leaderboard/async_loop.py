"""One measured policy channel per episode, independent of simulator throughput."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import signal
import threading
import time

from dexjoco2_common.leaderboard.bundle import CONTROL_HZ
from dexjoco2_common.leaderboard.protocol import ASYNC_SETTINGS, observation_header, validate_observation
from dexjoco2_common.leaderboard.timeline import Timeline

from .simulation import public_buffers


class Flight:
    """Serialize response timestamps and the fast simulator's boundary check under one lock."""

    def __init__(self, step, sent_ns):
        self.step, self.sent_ns = step, sent_ns
        self.condition = threading.Condition()
        self.parts = []
        self.end = self.error = None

    def measure(self, policy, header, buffers):
        try:
            for message, final in policy.responses(header, buffers):
                with self.condition:
                    stamp = time.monotonic_ns()
                    if message is not None:
                        self.parts.append((stamp, message))
                    if final:
                        policy.pause(True)
                        self.end = stamp
                        self.condition.notify_all()
        except BaseException as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def collect(self, step):
        # After this instant, an unseen part can only affect a later boundary.
        cutoff = None if step is None else self.sent_ns + (step - self.step) * 1_000_000_000 // CONTROL_HZ
        with self.condition:
            while self.end is None and self.error is None:
                if cutoff is None:
                    self.condition.wait()
                else:
                    remaining = cutoff - time.monotonic_ns()
                    if remaining < 0:
                        break
                    self.condition.wait((remaining + 1) / 1e9)
            if self.error is not None:
                raise self.error
            parts, self.parts = self.parts, []
            return parts, self.end


class AsyncLoop:
    def __init__(self, policy, origin):
        self.policy = policy
        self.origin = origin
        self.timeline = Timeline(policy.feedback, bool(policy.rates))
        self.history = deque(maxlen=ASYNC_SETTINGS["tactile_windows"])
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        self.flight = None

    def _collect(self, step):
        if self.flight is None:
            return
        parts, end = self.flight.collect(step)
        for stamp, message in parts:
            self.timeline.receive(stamp - self.origin, message["target_step"], message["revision"], message["actions"])
        if end is not None:
            self.policy.total_ns += end - self.flight.sent_ns
            self.policy.count += 1
            self.timeline.complete(end - self.origin)
            self.flight = None

    def action(self, step, obs):
        self._collect(step)
        action, send = self.timeline.advance()
        reset = self.policy.reset
        if self.policy.rates:
            # Retain only tactile frames. Dropped RGB and state observations never reach the policy.
            start = 1 + len(reset["cameras"])
            current = public_buffers(reset, obs)
            self.history.append(current[start:])
        if send:
            if self.policy.rates:
                buffers = current[:start] + [b for group in zip(*self.history, strict=True) for b in group]
            else:
                buffers = public_buffers(reset, obs)
            header = observation_header(reset, step, windows=len(self.history) or 1)
            validate_observation(reset, header, buffers)
            self.history.clear()
            sent_ns = time.monotonic_ns()
            self.timeline.request(step, sent_ns - self.origin)
            self.flight = Flight(step, sent_ns)
            self.pool.submit(self.flight.measure, self.policy, header, buffers)
        return action

    def finish(self, wall_ns):
        # Drain the last response for accounting only. The episode has already stopped.
        self._collect(None)
        return self.timeline.finish(wall_ns)

    def close(self):
        if self.flight is not None:
            # A simulator fault must not leave a blocked response reader or a reusable session.
            try:
                os.killpg(self.policy.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.pool.shutdown(wait=True)
