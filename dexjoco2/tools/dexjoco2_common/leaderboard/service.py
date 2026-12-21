"""Model-side server for both boards. Uncompressed observations need only the standard library."""

from collections.abc import Iterator
import math
import os
import random
import struct

from .bundle import PROTOCOL, RULES, canonical, parse
from .sdk import Policy
from .protocol import (ASYNC, ASYNC_SETTINGS, deform_options, end_message, observation_header,
                       validate_payload, validate_rates, wire_blocks)
from .transport import Frames

HEADER_LIMIT = 1 << 20
BUFFER_LIMIT = 32 << 20


def hello(rates, *, deform=None, mode="sync"):
    validate_rates(rates)
    if mode not in RULES["modes"]:
        raise ValueError("Unknown execution mode")
    return dict(protocol=PROTOCOL, type="hello", mode=mode, tactile_hz=rates,
                **({"async_settings": dict(ASYNC_SETTINGS)} if mode == ASYNC else {}),
                control_hz=RULES["control_hz"], action_frame=RULES["pose_frame"],
                per_side=RULES["per_side"], rotation=RULES["rotation"], **deform_options(rates, deform))


class Hold:
    def reset(self, message):
        self.dim = len(message["sides"]) * 31

    def act(self, header, buffers):
        return [list(struct.unpack(f"<{self.dim}f", buffers["proprioception"]))]


def _cuda_barrier():
    """Wait for work in the selected device's primary CUDA context before handing back a reply."""
    if os.environ.get("DEXJOCO_POLICY_DEVICE") != "cuda:0":
        return None
    import ctypes
    cuda = ctypes.CDLL("libcuda.so.1")

    def check(status):
        if status:
            raise RuntimeError(f"CUDA driver returned {status}")

    check(cuda.cuInit(0))
    primary = ctypes.c_void_p()
    check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(primary), 0))
    if "DEXJOCO_TORCH_MEMORY_MIB" in os.environ:
        import torch
        limit = int(os.environ["DEXJOCO_TORCH_MEMORY_MIB"]) * 1024**2
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(limit / total, 0)

    def synchronize():
        check(cuda.cuCtxPushCurrent_v2(primary))
        try:
            check(cuda.cuCtxSynchronize())
        finally:
            check(cuda.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p())))

    return synchronize


def serve(backend):
    """Pass a factory so that even model import-time output goes to stderr."""
    fd = os.dup(1)
    os.dup2(2, 1)
    channel = Frames(0, fd)
    synchronize = _cuda_barrier()

    def send(value):
        if synchronize:
            synchronize()
        channel.within(60).send_bytes(canonical(value).encode())

    first = parse(channel.recv_bytes(HEADER_LIMIT))
    if first != hello(first["tactile_hz"], deform=first.get("deform_format"), mode=first["mode"]):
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
            if any(request.get(k) != first.get(k) for k in ("mode", "tactile_hz", "deform_format")):
                raise ValueError("Sensor contract changed during a run")
            reset = request
            random.seed(reset["policy_seed"])
            if isinstance(model, Policy):
                model.episode = reset
            model.reset(reset)
            send(dict(protocol=PROTOCOL, type="ready", session=reset["session"]))
        elif reset is not None and request == end_message(reset):
            if hasattr(model, "end"):
                model.end()
            send(request)
            reset = None
        elif reset is not None and request == observation_header(
                reset, request["step"], windows=request.get("tactile_windows", 1)):
            channel.within(60)
            def read(spec):
                size = math.prod(spec["shape"]) * (4 if spec["dtype"] == "<f4" else 1)
                compressed = spec.get("wire_compression") == "lz4"
                limit = size + size // 255 + 20 if compressed else size
                data = channel.recv_bytes(min(limit, BUFFER_LIMIT))
                validate_payload(spec, data)
                if compressed:
                    data = codec.decode(data)
                if len(data) != size:
                    raise ValueError("Incomplete observation")
                return data

            buffers = {s["name"]: b"".join(read(b) for b in wire_blocks(s)) for s in request["buffers"]}
            result = model.act(request, buffers)
            envelope = dict(protocol=PROTOCOL, session=reset["session"], observation_step=request["step"])

            def action(value):
                if isinstance(value, list):
                    target = None if reset["mode"] == ASYNC else request["step"]
                    return dict(envelope, type="action", target_step=target, revision=0, actions=value)
                return value

            if reset["mode"] == ASYNC and isinstance(result, Iterator):
                for part in result:
                    send(dict(action(part), type="action_part"))
                send(dict(envelope, type="complete"))
            else:
                send(action(result))
        else:
            raise ValueError("Unexpected policy request")


if __name__ == "__main__":
    serve(Hold)
