"""Build a single causal observation window from native, timestamped measurements."""

import math

import numpy as np

from dexjoco2_common.leaderboard.bundle import CONTROL_HZ, HZ, RULES
from dexjoco2_common.leaderboard.protocol import deform_options, sample_ticks, validate_rates
from dexjoco2_common.tacmap_image import TACMAP_ENCODING, tacmap_image
from tools.training.common.sim.seed_trace import SimulatorFault

CYCLE = HZ // CONTROL_HZ


def check_clock(measured, expected):
    # PhysX can store dt as float32, accumulating a few microseconds per rollout.
    if not math.isclose(float(measured), expected, abs_tol=1e-5, rel_tol=0):
        raise SimulatorFault(f"Stale sensor clock: measured {measured}, expected {expected}")


class TactileWindow:
    """Sample each enabled stream at its own physical rate."""

    def __init__(self, rates, sides, *, deform=None):
        validate_rates(rates)
        self.rates = dict(rates)
        self.format = deform_options(rates, deform)
        deform = self.format.get("deform_format")
        self.gray = deform is not None and deform["encoding"] == TACMAP_ENCODING
        if deform and not self.gray and deform["encoding"] != "mm":
            raise ValueError("Unknown native deformation transform")
        self.codec = None
        if deform and deform["compression"] == "lz4":
            from numcodecs import LZ4
            self.codec = LZ4()
        self.n = len(sides)
        self.pending = {key: {} for key in rates}
        self.origin = None

    def encode_map(self, samples):
        if (samples.shape != (self.rates["deform_map"] // CONTROL_HZ, self.n, 5, *RULES["deform_shape_hw"])
                or samples.dtype != np.float32 or not np.isfinite(samples).all()
                or samples.min() < 0 or samples.max() > 15.0001):
            raise SimulatorFault("Malformed native deformation map")
        if self.gray:
            # Use the dataset transform per pad and time sample, before any LZ4 encoding.
            samples = tacmap_image(samples)
        if self.codec:
            # Compress once in the worker. The evaluator relays this frame unchanged.
            data = np.ascontiguousarray(samples, dtype=samples.dtype.newbyteorder("<"))
            return np.frombuffer(self.codec.encode(data), dtype=np.uint8)
        return samples

    def _capture(self, tick, fields, keys):
        expected = self.origin + tick / HZ
        check_clock(fields["contact_sim_time"], expected)
        for key in keys:
            if tick in self.pending[key]:
                raise SimulatorFault("Repeated tactile sample")
            if key == "deform_map":
                check_clock(fields["tactile_sim_time"], expected)
                samples = fields["tactile"]
            else:
                samples = fields["finger_wrench"]
            # The native sensor returns independent copies, including for cached contacts.
            self.pending[key][tick] = (samples[:self.n], fields["contact_report_fresh"][:self.n])

    def substep(self, tick, sensor):
        if tick % CYCLE == 0:
            return  # task.observe() supplies both boundary streams once.
        due = [k for k, hz in self.rates.items() if tick % (HZ // hz) == 0]
        if due:
            data = sensor.read() if "deform_map" in due else sensor.read_wrench()
            self._capture(tick, data, due)

    def boundary(self, tick, now, fields):
        if tick == 0:
            self.origin = now
            for pending in self.pending.values():
                pending.clear()
        if tick % CYCLE:
            # A terminal substep has no following policy observation.
            for pending in self.pending.values():
                pending.clear()
            return {}
        check_clock(now, self.origin + tick / HZ)
        result = {}
        if self.rates:
            self._capture(tick, fields, self.rates)
        for key, hz in self.rates.items():
            ticks = sample_ticks(tick // CYCLE, hz)
            pending = self.pending[key]
            if list(pending) != [t for t in ticks if t is not None]:
                raise SimulatorFault(f"Missing or out-of-order {key} substeps")
            for index, name in enumerate((key, key + "_fresh")):
                last = pending[tick][index]
                if len(ticks) == 1:
                    result[name] = last[None]
                else:
                    result[name] = np.stack([np.zeros_like(last) if t is None else pending[t][index]
                                             for t in ticks])
            pending.clear()
        if "deform_map" in result:
            result["deform_map"] = self.encode_map(result["deform_map"])
        return result
