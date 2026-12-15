"""Run the unmodified Sharpa optimizer with exact per-hand input provenance."""
import argparse
import multiprocessing as mp
from pathlib import Path
import signal
import sys
import time


def validate_include(path):
    """Locate the native optimizer and the vendor hand protocol."""
    include = path.expanduser().resolve()
    for name in ('hand_retargeting_optimizer.so', 'proto_hand/sharpa_hand_pb2.py'):
        if not (include / name).is_file():
            raise ValueError(f'Missing Sharpa retargeting file: {include / name}')
    return include


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-dir', required=True, type=Path,
                        help='Path to the SDK retargeting_alg_release_V5.0/include directory')
    parser.add_argument('-mocap_address', default='tcp://localhost:2044')
    parser.add_argument('-hand_action_address', default='tcp://*:6668')
    parser.add_argument('-filter_alpha', type=float, default=1.0)
    args = parser.parse_args()
    if not 0 < args.filter_alpha <= 1:
        parser.error('filter_alpha must be in (0, 1]')
    try:
        include = validate_include(args.include_dir)
    except ValueError as exc:
        parser.error(str(exc))

    import zmq
    from google.protobuf.message import DecodeError
    from dexjoco2.teleop.retarget import TrackedRetargeter, SDKResultManager

    # The SDK ships loose modules. Spawned optimizer processes also import them by name.
    sys.path[:0] = [str(include), str(include / 'proto_hand')]
    from hand_retargeting_optimizer import init_hand_model
    import sharpa_hand_pb2 as pb

    mp.set_start_method('spawn', force=True)
    models = init_hand_model('WAVE')
    manager = SDKResultManager(models, args.filter_alpha)
    tracker = TrackedRetargeter(manager, models, pb, filter_alpha=args.filter_alpha)
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    context = zmq.Context()
    raw, actions = context.socket(zmq.SUB), context.socket(zmq.PUB)
    try:
        raw.setsockopt(zmq.CONFLATE, 1)
        raw.setsockopt(zmq.SUBSCRIBE, b'')
        raw.connect(args.mocap_address)
        actions.setsockopt(zmq.SNDHWM, 1)
        actions.bind(args.hand_action_address)
        manager.start()
        print(f'Tracked retargeting ready; session={tracker.session_id.hex()}', flush=True)
        while running:
            if raw.poll(1):
                payload = raw.recv()
                received = time.monotonic_ns()
                try:
                    tracker.ingest(payload, received)
                except (ValueError, DecodeError) as exc:
                    print(f'Rejected mocap packet: {exc}', flush=True)
            if tracker.poll():
                actions.send(tracker.payload())
    finally:
        manager.cleanup()
        raw.close(linger=0)
        actions.close(linger=0)
        context.term()


if __name__ == '__main__':
    main()
