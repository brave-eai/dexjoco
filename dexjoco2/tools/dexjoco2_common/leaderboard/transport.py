"""Deadline-bound POSIX frames shared by policy pipes and Isaac connections."""

import math
import os
import select
import signal
import struct
import subprocess
import time
from concurrent.futures import CancelledError


class Frames:
    """Use the short multiprocessing.Connection wire format, without pickle."""

    def __init__(self, reader, writer=None, *, cancel=None):
        self.reader = reader
        self.writer = reader if writer is None else writer
        self.cancel = cancel
        self.aborted = False
        for fd in {self.reader, self.writer}:
            os.set_blocking(fd, False)
        self.deadline = math.inf

    def within(self, seconds):
        self.deadline = time.monotonic() + seconds
        return self

    def _transfer(self, fd, data, writing):
        poll = select.poll()
        poll.register(fd, select.POLLOUT if writing else select.POLLIN)
        view = memoryview(data).cast("B")
        while view:
            if self.aborted or (self.cancel is not None and self.cancel.is_set()):
                raise CancelledError()
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Frame send deadline" if writing else "Frame receive deadline")
            if not poll.poll(math.ceil(min(remaining, 0.1) * 1000)):
                continue
            try:
                count = os.write(fd, view) if writing else os.readv(fd, [view])
            except BlockingIOError:
                continue
            if not count:
                raise EOFError("Disconnected during frame transfer")
            view = view[count:]
        if time.monotonic() > self.deadline:
            raise TimeoutError("Frame exceeded deadline")

    def send_bytes(self, data):
        self._transfer(self.writer, struct.pack("!i", memoryview(data).nbytes), True)
        self._transfer(self.writer, data, True)

    def recv_bytes(self, maxlength):
        prefix = bytearray(4)
        self._transfer(self.reader, prefix, False)
        size, = struct.unpack("!i", prefix)
        if not 0 <= size <= maxlength:
            raise ValueError(f"Invalid frame length {size}, limit {maxlength}")
        data = bytearray(size)
        self._transfer(self.reader, data, False)
        return bytes(data)


def reap(process, grace):
    """Reap a new-session launcher and any helpers that outlive its leader."""
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=2)
