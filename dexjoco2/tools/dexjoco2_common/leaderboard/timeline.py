"""Causal control-boundary decisions. This module has no wall-clock or simulator dependency."""

from collections import Counter
from functools import lru_cache
import heapq
import math

from .bundle import CONTROL_HZ, digest, load_catalog
from .protocol import ASYNC_SETTINGS, earliest_step, integer


@lru_cache(maxsize=1)
def max_steps():
    """Bound queued targets even when the policy emits sparse far-future chunks."""
    return CONTROL_HZ * max(task["limit_s"] for task in load_catalog()[0]["tasks"].values())


class Timeline:
    """Schedule at measured control boundaries. Timing-only replay needs no action math."""

    def __init__(self, feedback, tactile, *, blend=None):
        self.feedback = feedback
        self.tactile = tactile
        self.blend = blend
        self.requests = []
        self.steps = []
        self.pending = {}
        self.incoming = []
        self.last = None
        self.dropped_windows = 0
        self.age = 0
        self.limit = max_steps()

    def request(self, step, sent_ns):
        gap = step - self.requests[-1]["step"] if self.requests else 1
        windows = min(gap, ASYNC_SETTINGS["tactile_windows"]) if self.tactile else 1
        if self.tactile:
            self.dropped_windows += gap - windows
        self.requests.append(dict(step=step, sent_ns=sent_ns, windows=windows, parts=[]))
        return windows

    def receive(self, received_ns, target_step, revision, actions):
        request = self.requests[-1]
        source = request["step"]
        ready = earliest_step(source, received_ns - request["sent_ns"])
        # A sequence predicts the trajectory starting at the observation. A lone
        # command without a timestamp would always expire under the one-step delay.
        target = target_step
        if target is None:
            target = source if len(actions) > 1 else ready
        part = dict(received_ns=received_ns, ready_step=ready, target_step=target_step, start_step=target,
                    revision=revision, count=len(actions), blended=0, dropped=Counter())
        key = (len(self.requests) - 1, len(request["parts"]))
        request["parts"].append(part)
        heapq.heappush(self.incoming, (ready, key, target, actions))

    def complete(self, end_ns):
        request = self.requests[-1]
        request["end_ns"] = end_ns
        request["free_step"] = earliest_step(request["step"], end_ns - request["sent_ns"])
        # Measure the original span, before latency trimming. A streamed
        # refinement of a subrange must not shorten the plan.
        parts = request["parts"]
        request["stop_step"] = max(p["start_step"] + p["count"] for p in parts)
        request["horizon"] = request["stop_step"] - min(p["start_step"] for p in parts)

    def cancel(self):
        """Retain any streamed targets without inventing a completion timestamp."""
        self.requests[-1]["cancelled"] = True

    def _part(self, key):
        return self.requests[key[0]]["parts"][key[1]]

    def _merge(self, key, target, actions, start, stop):
        """Blend each continuous overlap with older observations, then append the tail."""
        part = self._part(key)
        index = start
        while index < stop:
            previous = self.pending.get(index)
            if previous is not None and previous[0][0] != key[0]:
                # Versions are local to one observation. A fresh prediction
                # always participates, even if both revisions default to zero.
                first = index
                old = []
                while index < stop and index in self.pending and self.pending[index][0][0] != key[0]:
                    old.append(self.pending[index][2])
                    index += 1
                part["blended"] += len(old)
                new = actions[first - target:index - target]
                merged = self.blend(old, new) if self.blend else new
                for i, action in zip(range(first, index), merged, strict=True):
                    self.pending[i] = (key, i - target, action)
                continue
            if previous is not None:
                other = self._part(previous[0])
                if other["revision"] >= part["revision"]:
                    part["dropped"]["lower_or_equal_revision"] += 1
                    index += 1
                    continue
                other["dropped"]["replaced"] += 1
            self.pending[index] = (key, index - target, actions[index - target])
            index += 1

    def _release(self, step):
        while self.incoming and self.incoming[0][0] <= step:
            ready, key, target, actions = heapq.heappop(self.incoming)
            if ready < step:
                raise ValueError("Unresolved response crossed a control boundary")
            end = target + len(actions)
            start, stop = max(ready, target), min(self.limit, end)
            dropped = self._part(key)["dropped"]
            if start > target:
                dropped["expired"] += min(start, end) - target
            if end > self.limit:
                dropped["episode_end"] += end - max(self.limit, target)
            self._merge(key, target, actions, start, stop)

    def _should_request(self, step):
        if not self.requests:
            return True
        request = self.requests[-1]
        if request.get("free_step", step + 1) > step:
            return False
        horizon = request["horizon"]
        if horizon == 1:
            return step + 1 >= request["stop_step"] or step + 1 not in self.pending
        # obs[step] precedes execution of action[step]. Count that action too,
        # as in DexJoCo 1's check immediately after the preceding env.step().
        # Neither an older plan's longer tail nor targets beyond a gap
        # should delay replanning on the latest observation.
        ratio = ASYNC_SETTINGS["replan_ratio"]
        remaining = min(len(self.pending), request["stop_step"] - step)
        if remaining / horizon < ratio:
            return True
        return any(i not in self.pending for i in range(step, step + math.ceil(ratio * horizon)))

    def advance(self):
        """Return a new target or hold the last one. None holds the native reset target."""
        step = len(self.steps)
        self._release(step)
        send = self._should_request(step)
        candidate = self.pending.pop(step, None)
        if candidate is None:
            self.steps.append(None)
        else:
            key, offset, self.last = candidate
            self.steps.append([*key, offset])
            self.age += step - self.requests[key[0]]["step"]
        return self.last, send

    def finish(self, wall_ns):
        for _, key, _, actions in self.incoming:
            self._part(key)["dropped"]["episode_end"] += len(actions)
        for key, _, _ in self.pending.values():
            self._part(key)["dropped"]["episode_end"] += 1
        drops = Counter()
        offered = blended = 0
        for request in self.requests:
            for part in request["parts"]:
                drops.update(part["dropped"])
                offered += part["count"]
                blended += part["blended"]
        trace = dict(feedback=self.feedback, tactile=self.tactile, requests=self.requests, steps=self.steps)
        timing = dict(wall_ns=wall_ns, trace_sha256=digest(trace),
                      latency_ns=[r["end_ns"] - r["sent_ns"] for r in self.requests if not r.get("cancelled")],
                      held_steps=self.steps.count(None), age_steps=self.age, offered=offered, blended=blended,
                      expired=drops["expired"], replaced=drops["replaced"] + drops["lower_or_equal_revision"],
                      unused=drops["episode_end"], dropped_windows=self.dropped_windows)
        if self.requests and self.requests[-1].get("cancelled"):
            timing["cancelled_ns"] = wall_ns - self.requests[-1]["sent_ns"]
        return trace, timing


def replay(trace, wall_ns):
    """Rebuild every dispatch, selection and discard using the measured timestamps alone."""
    if (not isinstance(trace, dict) or type(trace.get("feedback")) is not bool
            or type(trace.get("tactile")) is not bool or not isinstance(trace.get("steps"), list)
            or not 1 <= len(trace["steps"]) <= max_steps() or not isinstance(trace.get("requests"), list)):
        raise ValueError("Invalid Async trace")
    timeline = Timeline(trace["feedback"], trace["tactile"])
    previous = 0
    for step in range(len(trace["steps"])):
        _, send = timeline.advance()
        if send:
            if len(timeline.requests) >= len(trace["requests"]):
                raise ValueError("Missing inference request")
            req = trace["requests"][len(timeline.requests)]
            cancelled = req.get("cancelled") is True
            if (req["step"] != step or not integer(req["sent_ns"], previous)
                    or req["sent_ns"] > wall_ns or len(req["parts"]) > ASYNC_SETTINGS["max_parts"]
                    or (not cancelled and not req["parts"])):
                raise ValueError("Unexpected inference boundary")
            previous = req["sent_ns"]
            timeline.request(step, req["sent_ns"])
            for p in req["parts"]:
                if (not integer(p["received_ns"], previous) or not integer(p["revision"])
                        or not integer(p["count"], 1) or p["count"] > 1 << 20
                        or p["target_step"] is not None and not integer(p["target_step"], step)):
                    raise ValueError("Invalid response segment")
                previous = p["received_ns"]
                timeline.receive(p["received_ns"], p["target_step"], p["revision"], range(p["count"]))
            if cancelled:
                if len(timeline.requests) != len(trace["requests"]) or previous > wall_ns or req["sent_ns"] >= wall_ns:
                    raise ValueError("Invalid cancelled prediction")
                timeline.cancel()
                continue
            if not integer(req["end_ns"], previous):
                raise ValueError("Invalid response completion")
            previous = req["end_ns"]
            timeline.complete(req["end_ns"])
    _, timing = timeline.finish(wall_ns)
    if timing["trace_sha256"] != digest(trace):
        raise ValueError("Inconsistent action schedule")
    return timing
