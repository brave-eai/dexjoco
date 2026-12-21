"""Small model-side Sync server. No simulator, NumPy or LeRobot dependency."""

import math
import os
import random
import struct

from .bundle import PROTOCOL, RULES, canonical, parse
from .protocol import deform_options, end_message, observation_header, validate_payload, validate_rates
from .transport import Frames

HEADER_LIMIT = 1 << 20
BUFFER_LIMIT = 32 << 20


def hello(rates, *, deform=None):
    validate_rates(rates)
    return dict(protocol=PROTOCOL, type="hello", mode="sync", tactile_hz=rates,
                control_hz=RULES["control_hz"], action_frame=RULES["pose_frame"],
                per_side=RULES["per_side"], rotation=RULES["rotation"], **deform_options(rates, deform))


class Hold:
    def reset(self, message):
        self.dim = len(message["sides"]) * 31

    def act(self, header, buffers):
        return [list(struct.unpack(f"<{self.dim}f", buffers["proprioception"]))]


def serve(backend):
    """Pass a factory so that even model import-time output goes to stderr."""
    fd = os.dup(1)
    os.dup2(2, 1)
    channel = Frames(0, fd)

    def send(value):
        channel.within(60).send_bytes(canonical(value).encode())

    first = parse(channel.recv_bytes(HEADER_LIMIT))
    if first != hello(first["tactile_hz"], deform=first.get("deform_format")):
        raise ValueError("Incompatible policy handshake")
    codec = None
    if first.get("deform_format", {}).get("compression") == "lz4":
        from numcodecs import LZ4
        codec = LZ4()
    model = backend()
    if hasattr(model, "configure"):
        model.configure(first)
    send(dict(first, type="ready", feedback=bool(getattr(model, "feedback", False))))
    reset = None
    while True:
        try:
            request = parse(channel.within(math.inf).recv_bytes(HEADER_LIMIT))
        except EOFError:
            break
        if request["type"] == "reset" and reset is None:
            if any(request.get(k) != first.get(k) for k in ("tactile_hz", "deform_format")):
                raise ValueError("Sensor contract changed during a run")
            reset = request
            random.seed(reset["policy_seed"])
            model.reset(reset)
            send(dict(protocol=PROTOCOL, type="ready", session=reset["session"]))
        elif reset is not None and request == end_message(reset):
            if hasattr(model, "end"):
                model.end()
            send(request)
            reset = None
        elif reset is not None and request == observation_header(reset, request["step"]):
            channel.within(60)
            buffers = {}
            for spec in request["buffers"]:
                size = math.prod(spec["shape"]) * (4 if spec["dtype"] == "<f4" else 1)
                compressed = spec.get("wire_compression") == "lz4"
                limit = size + size // 255 + 20 if compressed else size
                data = channel.recv_bytes(min(limit, BUFFER_LIMIT))
                validate_payload(spec, data)
                if compressed:
                    data = codec.decode(data)
                if len(data) != size:
                    raise ValueError("Incomplete observation")
                buffers[spec["name"]] = data
            result = model.act(request, buffers)
            if isinstance(result, list):
                result = dict(protocol=PROTOCOL, type="action", session=reset["session"],
                              observation_step=request["step"], target_step=request["step"],
                              revision=0, actions=result)
            send(result)
        else:
            raise ValueError("Unexpected policy request")


if __name__ == "__main__":
    serve(Hold)
