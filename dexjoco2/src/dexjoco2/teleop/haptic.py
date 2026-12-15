"""Direct SDK HapticFeedback output, with a wall-clock stale-data watchdog.

The UTC-corrected SharpaManusClient.out subscribes on 2045 and maps Newtons to
vibration tiers. No SDK Python imports or retargeting haptic relay are needed.
All ZeroMQ operations belong to the sender thread, including shutdown zeros.
"""
import threading
import time

import numpy as np

from dexjoco2.protocols.manus import load_proto
from dexjoco2.tasks.protocol import EpisodeTask
from dexjoco2.control.protocol import StepControl

DEFAULT_HAPTIC_ADDRESS = 'tcp://*:2045'


class HapticPublisher:
    def __init__(self, address=DEFAULT_HAPTIC_ADDRESS, hz=50, stale_timeout=.08):
        if not np.isfinite([hz, stale_timeout]).all() or hz <= 0 or stale_timeout <= 0:
            raise ValueError('Haptic rate and stale timeout must be positive and finite')
        self.address, self.period, self.stale_timeout = address, 1 / hz, stale_timeout
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._started = threading.Event()
        self._forces = np.zeros((2, 5), dtype=np.float32)
        self._updated = -float('inf')
        self._sent = self._forces.copy()
        self._sent_time = float('nan')
        self._frame_id = 0
        self.subscribers = 0
        self.error = ''
        self._thread = threading.Thread(target=self._send, name='manus-haptics', daemon=True)
        self._thread.start()
        if not self._started.wait(2):
            self.close()
            raise RuntimeError('Haptic publisher did not start')
        if self.error:
            self.close()
            raise RuntimeError(f'Haptic publisher: {self.error}')

    def update(self, forces):
        values = np.asarray(forces, dtype=np.float32)
        if values.shape != (2, 5) or not np.isfinite(values).all():
            raise ValueError('Expected finite right,left fingertip forces with shape (2,5)')
        if self.error:
            raise RuntimeError(f'Haptic publisher: {self.error}')
        with self._lock:
            self._forces = np.maximum(values, 0).copy()
            self._updated = time.monotonic()

    def zero(self):
        self.update(np.zeros((2, 5), dtype=np.float32))

    def snapshot(self):
        with self._lock:
            return self._sent.copy(), self._sent_time, self._frame_id

    def _send(self):
        import zmq
        pb = load_proto()
        context = zmq.Context()
        sock = context.socket(zmq.XPUB)
        sock.setsockopt(zmq.LINGER, 200)
        sock.setsockopt(zmq.SNDHWM, 5)
        sock.setsockopt(zmq.XPUB_VERBOSE, 1)
        sequence = 0

        def send(values):
            nonlocal sequence
            sequence += 1
            now = time.time_ns()
            message = pb.HapticFeedback()
            message.header.frame_id = str(sequence)
            message.header.stamp.sec = now // 1_000_000_000
            message.header.stamp.nanosec = now % 1_000_000_000
            message.right_force_mag.extend(values[0].tolist())
            message.left_force_mag.extend(values[1].tolist())
            sock.send(message.SerializeToString(), flags=zmq.NOBLOCK)
            with self._lock:
                self._sent = values.copy()
                self._sent_time = time.monotonic()
                self._frame_id = sequence

        try:
            sock.bind(self.address)
            self._started.set()
            while not self._stop.is_set():
                tick = time.monotonic()
                while sock.poll(0, zmq.POLLIN):
                    subscription = sock.recv()
                    self.subscribers = max(0, self.subscribers + (1 if subscription[0] else -1))
                with self._lock:
                    values = (self._forces.copy() if tick - self._updated <= self.stale_timeout
                              else np.zeros((2, 5), dtype=np.float32))
                send(values)
                self._stop.wait(max(0, self.period - (time.monotonic() - tick)))
            # Match the vendor bridge's zero burst, even if the last force was zero.
            for _ in range(5):
                send(np.zeros((2, 5), dtype=np.float32))
                time.sleep(self.period)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self._started.set()
            sock.close()
            context.term()

    def close(self):
        self._stop.set()
        self._thread.join(2)
        if self._thread.is_alive():
            raise RuntimeError('Haptic sender did not stop')


def add_haptic_arguments(parser):
    parser.add_argument('--no-haptics', action='store_true', help='Record forces without sending glove vibration commands.')
    parser.add_argument('--haptic-address', default=DEFAULT_HAPTIC_ADDRESS,
                        help='HapticFeedback PUB bind address; SDK client subscribes on 2045.')


class HapticFeedback:
    """Task contact feedback using a publisher owned by the application."""
    owns_task_end = False
    complete = False
    control: StepControl | None = None

    def __init__(self, session, task: EpisodeTask, publisher):
        self.session, self.task, self.publisher = session, task, publisher

    def process_requests(self) -> None:
        pass

    def after_step(self, rendered: bool = False) -> None:
        if self.publisher:
            following = self.session.enabled and self.session.runtime.world.is_playing()
            # Read only ten forces, not a full copy of the depth maps every tick.
            forces = self.task.tactile.feedback_forces() if following and self.task.tactile else np.zeros((2, 5))
            self.publisher.update(forces)

    def update(self) -> None:
        # Also clear on paused updates which performed no physics step.
        if self.publisher and not (self.session.enabled and self.session.runtime.world.is_playing()):
            self.publisher.zero()

    def zero(self):
        if self.publisher:
            self.publisher.zero()
