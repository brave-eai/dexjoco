"""Model-side server for both boards. Uncompressed observations need only the standard library."""

from collections.abc import Iterator
import math
import os
import random
import struct
import threading

from .bundle import PROTOCOL, RULES, canonical, parse
from .sdk import Policy
from .protocol import (ASYNC, ASYNC_SETTINGS, block_size, deform_options, end_message, observation_header,
                       validate_payload, validate_rates, wire_blocks, wire_limit)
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


def _read_block(channel, spec, codec):
    data = channel.recv_bytes(min(wire_limit(spec), BUFFER_LIMIT))
    validate_payload(spec, data)
    if spec.get("wire_compression") == "lz4":
        data = codec.decode(data)
        if len(data) != block_size(spec):
            raise ValueError("Incomplete observation")
    return data


class _Replies:
    """Serialize predictions and heartbeats on the same framed output pipe."""

    def __init__(self, channel):
        self.channel = channel
        self.synchronize = _cuda_barrier()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.heartbeat = None
        self.interval = float(os.environ.get("DEXJOCO_HEARTBEAT_INTERVAL_S", "0"))

    def _pulse(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                if self.heartbeat is not None:
                    # Do not synchronize CUDA on a liveness check.
                    self.channel.within(60).send_bytes(self.heartbeat)

    def begin(self, envelope):
        if self.interval:
            with self.lock:
                self.heartbeat = canonical(dict(envelope, type="heartbeat")).encode()

    def send(self, value):
        if self.synchronize:
            self.synchronize()
        data = canonical(value).encode()
        with self.lock:
            if value.get("type") != "action_part":
                self.heartbeat = None
            self.channel.within(60).send_bytes(data)


def serve(backend):
    """Pass a factory so that even model import-time output goes to stderr."""
    fd = os.dup(1)
    os.dup2(2, 1)
    channel = Frames(0, fd)
    replies = _Replies(channel)
    send = replies.send

    first = parse(channel.recv_bytes(HEADER_LIMIT))
    expected = hello(first["tactile_hz"], deform=first.get("deform_format"), mode=first["mode"])
    if canonical(first) != canonical(expected):
        raise ValueError("Incompatible policy handshake")
    codec = None
    if first.get("deform_format", {}).get("compression") == "lz4":
        from numcodecs import LZ4
        codec = LZ4()
    model = backend()
    if hasattr(model, "configure"):
        model.configure(first)
    if replies.interval:
        threading.Thread(target=replies._pulse, name="policy-heartbeat", daemon=True).start()
    send(dict(first, type="ready", feedback=bool(getattr(model, "feedback", False))))
    reset = None
    while True:
        try:
            request = parse(channel.within(math.inf).recv_bytes(HEADER_LIMIT))
        except EOFError:
            replies.stop.set()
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
            buffers = {s["name"]: b"".join(_read_block(channel, b, codec) for b in wire_blocks(s))
                       for s in request["buffers"]}
            envelope = dict(protocol=PROTOCOL, session=reset["session"], observation_step=request["step"])
            replies.begin(envelope)
            result = model.act(request, buffers)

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
