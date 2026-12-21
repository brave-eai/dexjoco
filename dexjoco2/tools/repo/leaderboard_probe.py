"""Development probes for the Isaac transport, tactile windows and control loop."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
import json
import os
from multiprocessing import Pipe
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

from tools.dexjoco2_common.leaderboard.bundle import CONTROL_HZ, HZ
from tools.dexjoco2_common.leaderboard.protocol import earliest_step


def partial_frame():
    """Stop partway through a local response, then finish it after the deadline."""
    from dexjoco2_common.leaderboard.transport import Frames
    from tools.training.common.sim.envhub import IsaacProcessEnv

    timeout, stall = 0.2, 1.1
    reader, writer = Pipe(duplex=False)
    with reader, writer:
        client = SimpleNamespace(_frames=Frames(reader.fileno()))
        os.write(writer.fileno(), struct.pack("!i", 2) + b"a")
        timer = threading.Timer(stall, os.write, (writer.fileno(), b"b"))
        timer.start()
        start = time.monotonic()
        try:
            IsaacProcessEnv._recv_bytes(client, 1024, timeout)
            outcome = "received"
        except TimeoutError:
            outcome = "timeout"
        finally:
            elapsed = time.monotonic() - start
            timer.cancel()
            timer.join()
    return dict(deadline_s=timeout, stall_s=stall, elapsed_s=elapsed, outcome=outcome,
                deadline_enforced=outcome == "timeout" and elapsed < stall)


def delay_probe(steps_ns, latency_ns):
    """Compare naive receipt with simulated control boundaries for a fixed-delay policy."""
    delay = earliest_step(0, latency_ns)
    windows = max(0, len(steps_ns) - delay + 1)
    early = sum(sum(steps_ns[k:k + delay - 1]) >= latency_ns for k in range(windows)) if delay > 1 else 0
    return dict(latency_ns=latency_ns, delay_steps=delay, windows=windows, early_on_receipt=early)


def async_clock(args):
    """Compare the live scheduler with a paced 30 Hz loop and replay the same measured responses."""
    import numpy as np
    from dexjoco2_common.leaderboard.manifest import manifest
    from dexjoco2_common.leaderboard.protocol import ASYNC
    from tools.leaderboard.async_loop import AsyncLoop
    from tools.leaderboard.policy import PolicyClient, launch_command
    from dexjoco2_common.leaderboard.timeline import replay

    case = next(manifest(ASYNC, tasks=["insert_usb"]))
    obs = dict(agent_pos=np.asarray([0.] * 25 + [1., 0., 0., 0., 1., 0.], np.float32),
               pixels={k: np.zeros((480, 640, 3), np.uint8) for k in case["cameras"]})
    with tempfile.TemporaryDirectory(prefix="dex-clock-") as tmp:
        script = Path(tmp) / "delay.py"
        script.write_text(f"""import time
from dexjoco2_common.leaderboard.service import Hold, serve
class Delayed(Hold):
    def act(self, header, buffers):
        time.sleep({args.delay_ms} / 1000)
        return super().act(header, buffers)
serve(Delayed)
""")
        cmd = launch_command(sys.executable, script, None, trusted_local=args.trusted_local)
        for pace, period in (("fast", 0), ("realtime", 1 / CONTROL_HZ), ("slow", .055)):
            with closing(PolicyClient(cmd, {}, Path(tmp) / "policy.log", timeout=10,
                                      mode=ASYNC, cancel=None)) as policy:
                policy.start(case)
                origin = time.monotonic_ns()
                boundaries = []
                with closing(AsyncLoop(policy, origin)) as loop:
                    for step in range(args.steps):
                        boundaries.append(time.monotonic_ns() - origin)
                        loop.action(step, obs)
                        wait = (step + 1) * period - (time.monotonic_ns() - origin) / 1e9
                        if wait > 0:
                            time.sleep(wait)
                    wall = time.monotonic_ns() - origin
                    trace, timing = loop.finish(wall)
                policy.end()
            if replay(trace, wall) != timing:
                raise ValueError("Offline timing replay failed")
            # Independent oracle: first future control boundary covering the complete latency.
            steps = []
            actual = []
            for req in trace["requests"]:
                k = req["step"]
                elapsed = req["end_ns"] - req["sent_ns"]
                target = next((j for j in range(k+1, args.steps)
                               if (j-k)*1_000_000_000 >= elapsed*CONTROL_HZ), None)
                if target is not None:
                    steps.append(target)
                seen = next((j for j in range(k+1, args.steps) if boundaries[j] >= req["end_ns"]), None)
                if seen is not None:
                    actual.append(seen)
            applied = [i for i, decision in enumerate(trace["steps"]) if decision is not None]
            if applied != steps:
                raise ValueError("Measured scheduling disagrees with the control clock")
            yield dict(pace=pace, steps=args.steps, delay_ms=args.delay_ms, applied=applied,
                       first_wall_receipt=actual, replay_match=True, rtf=args.steps*1e9/(CONTROL_HZ*wall),
                       latency_ms=[n/1e6 for n in timing["latency_ns"]])


def profile(args, task, mode, modalities):
    import numpy as np
    from tools.training.common.policy_contract import read_contract
    from tools.training.common.sim.envhub import IsaacVectorEnv

    contract = read_contract(args.dataset / task, mode, task)
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(str(p) for p in (root / "tools", root / "src", root))
    with tempfile.TemporaryDirectory() as ipc_dir:
        options = dict(contract=contract, reset_episode=contract["source_episodes"][0],
                       initialization="task-default", ipc_dir=ipc_dir, devices=[args.device],
                       kit_args="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false",
                       timeout=120, max_steps=None, tactile_modalities=modalities,
                       worker_command=["env", f"PYTHONPATH={pythonpath}", str(args.sim_python)])
        env = IsaacVectorEnv(1, options)
        try:
            obs, _ = env.reset(seed=[2741])
            timings = []
            for index in range(30 + args.steps):
                start = time.perf_counter_ns()
                obs, _, done, cut, info = env.step(obs["agent_pos"].copy())
                elapsed = time.perf_counter_ns() - start
                if done.any() or cut.any() or info["metrics"]["executed_physics_steps"][0] != HZ // CONTROL_HZ:
                    raise RuntimeError(f"Unexpected termination or short step for {task} at {index}")
                if index >= 30:
                    timings.append(elapsed)
        finally:
            env.close()
    ms = np.array(timings) / 1e6
    hz = 1000 / float(ms.mean())
    return dict(task=task, modalities=modalities, warmup=30, step_ns=timings, mean_ms=float(ms.mean()),
                p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)),
                hz=hz, rtf=hz / CONTROL_HZ, delay_probe=delay_probe(timings, 80_000_000))


def tactile_profile(args, map_rate, deform):
    """Measure an unranked Sync loop, optionally including the sandboxed hold policy."""
    import numpy as np
    from dexjoco2_common.leaderboard.manifest import manifest
    from tools.leaderboard.policy import PolicyClient, launch_command
    from tools.leaderboard.simulation import open_worker, public_buffers
    from tools.training.common.sim.envhub import parse_sim_devices

    devices = parse_sim_devices(args.sim_devices)
    case = next(manifest("sync", tasks=[args.task]))
    rates = {"finger_wrench": args.finger_wrench}
    if map_rate:
        rates["deform_map"] = map_rate
    barrier = threading.Barrier(len(devices), timeout=240)
    cancel = threading.Event()

    def measure(slot):
        try:
            with tempfile.TemporaryDirectory(prefix="dex-tactile-") as directory:
                env = open_worker(case, rates, interpreter=args.sim_python, directory=Path(directory),
                                  socket_dir=directory, device=devices[slot], cancel=cancel, timeout=180,
                                  deform=deform)
                with closing(env), ExitStack() as stack:
                    obs, _ = env.reset(seed=case["physics_seed"])
                    fields = env.descriptor["effective"]
                    policy = None
                    if args.with_policy:
                        command = launch_command(sys.executable, None, None, trusted_local=False)
                        policy = PolicyClient(command, rates, Path(directory) / "policy.log",
                                              timeout=60, cancel=cancel, deform=deform)
                        stack.callback(policy.close)
                        policy.start(case)
                    samples = []
                    for i in range(args.steps + args.warmup):
                        if i == args.warmup:
                            barrier.wait()
                        start = time.perf_counter_ns()
                        buffers = public_buffers(fields, obs)
                        action = policy.action(i, buffers) if policy else obs["agent_pos"]
                        sent = time.perf_counter_ns()
                        obs, _, done, cut, info = env.step(action)
                        end = time.perf_counter_ns()
                        if done or cut or info["metrics"]["executed_physics_steps"] != HZ // CONTROL_HZ:
                            raise RuntimeError("Short step during tactile profile")
                        if i >= args.warmup:
                            samples.append((start, sent, end, sum(buf.nbytes for buf in buffers)))
                    if policy:
                        policy.end()
                    status = Path(f"/proc/{env._worker.pid}/status").read_text()
                    rss = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("VmHWM:"))
                    return samples, rss
        except BaseException:
            barrier.abort()
            cancel.set()
            raise

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        results = list(pool.map(measure, range(len(devices))))
    starts, sent, ends, sizes = np.asarray([span for samples, _ in results for span in samples]).T
    elapsed = int(ends.max() - starts.min())
    ms = (ends - starts) / 1e6
    return dict(task=args.task, devices=devices, tactile_hz=rates, warmup=args.warmup, steps_per_slot=args.steps,
                with_policy=args.with_policy, compress_deform=args.compress_deform, deform_format=deform,
                payload_bytes=float(sizes.mean()), peak_worker_rss_kib=[rss for _, rss in results],
                prepare_and_policy_ms=float(np.mean(sent - starts) / 1e6),
                aggregate_steps_s=1e9 * len(ms) / elapsed, mean_ms=float(np.mean(ms)),
                p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)))


def main():
    from tools.leaderboard.options import add_deform_arguments, deform_settings

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="probe", required=True)
    commands.add_parser("partial-frame")
    clock = commands.add_parser("async-clock", help="Calibrate Async timing without Isaac")
    clock.add_argument("--steps", type=int, default=30, choices=range(2, 301), metavar="2..300")
    clock.add_argument("--delay-ms", type=int, default=80, choices=range(1001), metavar="0..1000")
    clock.add_argument("--trusted-local", action="store_true", help="Only for local calibration without Bubblewrap")
    tactile = commands.add_parser("tactile", help="Unranked sensor and IPC benchmark")
    tactile.add_argument("--sim-python", type=Path, default=Path(sys.executable))
    tactile.add_argument("--sim-devices", default="cuda:0")
    tactile.add_argument("--task", default="assembly")
    tactile.add_argument("--finger-wrench", type=int, choices=(30, 60, 120), default=120)
    add_deform_arguments(tactile)
    tactile.add_argument("--with-policy", action="store_true", help="Include a sandboxed hold policy")
    tactile.add_argument("--warmup", type=int, choices=range(61), default=10, metavar="0..60")
    tactile.add_argument("--steps", type=int, choices=range(1, 121), default=60, metavar="1..120")
    perf = commands.add_parser("profile")
    perf.add_argument("--sim-python", type=Path, required=True)
    perf.add_argument("--dataset", type=Path, default=Path("datasets/lerobot"))
    perf.add_argument("--device", default="cuda:0")
    perf.add_argument("--steps", type=int, default=120, choices=range(1, 121), metavar="1..120")
    args = parser.parse_args()
    if args.probe == "partial-frame":
        print(json.dumps(partial_frame()))
    elif args.probe == "async-clock":
        for measurement in async_clock(args):
            print(json.dumps(measurement), flush=True)
    elif args.probe == "tactile":
        print(json.dumps(tactile_profile(args, *deform_settings(tactile, args))))
    else:
        both = ["finger_wrench", "deform_map"]
        for modalities in ([], ["finger_wrench"], both):
            print(json.dumps(profile(args, "insert_usb", "single_right", modalities)), flush=True)
        print(json.dumps(profile(args, "assembly", "bimanual", both)))


if __name__ == "__main__":
    main()
