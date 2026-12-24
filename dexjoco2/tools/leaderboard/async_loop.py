"""One measured policy channel per episode, independent of simulator throughput."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from dexjoco2_common.leaderboard.bundle import CONTROL_HZ
from dexjoco2_common.leaderboard.protocol import ASYNC_SETTINGS, observation_header, validate_observation
from dexjoco2_common.leaderboard.timeline import Timeline
from tools.training.common.transforms import quaternion_to_rotation6d, rotation6d_to_quaternion

from .policy import PolicyError
from .simulation import public_buffers

# Allow fast final replies to finish so their model can be reused next episode.
FINAL_REPLY_GRACE_NS = 100_000_000


def blend_actions(old, new):
    """DexJoCo 1 overlap ramp, applied independently to each hand and wrist."""
    n = len(old)
    a = np.asarray(old, dtype=np.float64).reshape(n, -1, 31)
    b = np.asarray(new, dtype=np.float64).reshape(a.shape)
    weight = (np.arange(1, n + 1) / (n + 1))[:, None, None]
    result = (1 - weight) * a + weight * b

    # Project the two predicted matrix columns before following the shortest
    # arc on SO(3). Linear interpolation of the columns can collapse an axis.
    def wrists(rows):
        q = rotation6d_to_quaternion(rows[..., 25:31]).reshape(-1, 4)
        return Rotation.from_quat(q, scalar_first=True)

    start = wrists(a)
    delta = (start.inv() * wrists(b)).as_rotvec().reshape(n, -1, 3)
    rotation = start * Rotation.from_rotvec((weight * delta).reshape(-1, 3))
    result[..., 25:31] = quaternion_to_rotation6d(rotation.as_quat(scalar_first=True)).reshape(n, -1, 6)
    return result.reshape(n, -1).tolist()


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
                self.error_ns = time.monotonic_ns()
                self.condition.notify_all()

    def collect(self, step, *, terminal_ns=None):
        # After this instant, an unseen part can only affect a later boundary.
        cutoff = None if step is None else self.sent_ns + (step - self.step) * 1_000_000_000 // CONTROL_HZ
        if terminal_ns is not None:
            cutoff = terminal_ns + FINAL_REPLY_GRACE_NS
        with self.condition:
            while self.end is None and self.error is None:
                if cutoff is None:
                    self.condition.wait()
                else:
                    remaining = cutoff - time.monotonic_ns()
                    if remaining < 0:
                        break
                    self.condition.wait((remaining + 1) / 1e9)
            # An error after termination cannot overturn the task outcome.
            if self.error is not None and not (terminal_ns is not None and self.error_ns > terminal_ns
                                               and isinstance(self.error, PolicyError)):
                raise self.error
            parts, self.parts = self.parts, []
            if terminal_ns is not None and (self.end is None or self.end > cutoff):
                return [(t, part) for t, part in parts if t <= terminal_ns], None
            return parts, self.end


class AsyncLoop:
    def __init__(self, policy, origin):
        self.policy = policy
        self.origin = origin
        self.timeline = Timeline(policy.feedback, bool(policy.rates), blend=blend_actions)
        self.history = deque(maxlen=ASYNC_SETTINGS["tactile_windows"])
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        self.flight = None

    def _collect(self, step, *, terminal_ns=None):
        if self.flight is None:
            return
        parts, end = self.flight.collect(step, terminal_ns=terminal_ns)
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
        self._collect(None, terminal_ns=self.origin + wall_ns)
        if self.flight is not None:
            self.timeline.cancel()
        return self.timeline.finish(wall_ns)

    def close(self):
        if self.flight is not None:
            self.policy.abort()
        self.pool.shutdown(wait=True)
