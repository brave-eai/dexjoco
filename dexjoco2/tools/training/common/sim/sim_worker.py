"""One independent Isaac scene, connected through a shared Unix socket (also across Docker)."""

import argparse
import faulthandler
import json
import os
import select
import threading
import traceback
from contextlib import contextmanager
from io import BytesIO
from multiprocessing.connection import Client

import numpy as np

from tools.training.common.sim.seed_trace import SimulatorFault, stage


@contextmanager
def diagnose_wait(name):
    stage(name)
    faulthandler.dump_traceback_later(90, repeat=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def send_observation(connection, observation, **result):
    arrays = dict(observation)
    pixels = arrays.pop("pixels")
    arrays.update({f"pixels/{name}": image for name, image in pixels.items()})
    with BytesIO() as buffer:
        np.savez(buffer, **arrays)
        connection.send_bytes(json.dumps(result).encode())
        connection.send_bytes(buffer.getbuffer())


def is_simulator_fault(exc, env):
    """Retry bad live measurements, including tasks that pause on a physics error."""
    from dexjoco2.control.executor import ExecutionInterrupted
    from dexjoco2.simulation.poses import InvalidMeasuredPose

    if isinstance(exc, ExecutionInterrupted) and env is not None:
        return bool(getattr(env.native_task.state, "physics_error", False))
    return isinstance(exc, (SimulatorFault, InvalidMeasuredPose))


def run(connection, *, episode_reader=None, describe=None):
    """Handle parsed configuration or worker requests within this module."""
    env = writer = trace = None
    try:
        faulthandler.enable(all_threads=True)
        stage("connected")
        options = json.loads(connection.recv_bytes())
        os.environ["DEXJOCO2_SIM_DEVICE"] = options.pop("device")
        os.environ["DEXJOCO2_KIT_ARGS"] = " ".join(filter(None, (os.getenv("DEXJOCO2_KIT_ARGS"), options.pop("kit_args"))))
        cpus = options.pop("cpu_ids")
        if cpus:
            available = os.sched_getaffinity(0)
            selected = set(cpus) & available
            os.sched_setaffinity(0, selected or set(sorted(available)[:12]))
        from tools.training.common.sim.dexjoco_env import UnifiedEnv, read_episode

        with diagnose_wait("build_environment"):
            env = UnifiedEnv(episode_reader=episode_reader or read_episode, **options)
        env.leaderboard = describe is not None
        stage("ready")
        features = {"agent_pos": [env.observation_space["agent_pos"].shape, "float32"]}
        features.update(
            {
                f"pixels/{k}": [s.shape, s.dtype.name]
                for k, s in env.observation_space["pixels"].spaces.items()
            }
        )
        features.update({
            key: [space.shape, space.dtype.name] for key, space in env.observation_space.spaces.items()
            if key.startswith(("tactile.", "finger_wrench."))
        })
        connection.send_bytes(
            json.dumps(
                {
                    "observation": features,
                    "fps": env.episode.fps,
                    "action_dim": env.action_space.shape[0],
                    "episode_steps": env._max_episode_steps,
                    "task_description": env.task_description,
                    **({"effective": describe(env), "visual": env.randomization.metadata} if describe else {}),
                }
            ).encode()
        )
        horizon = env._max_episode_steps
        while True:
            request = json.loads(connection.recv_bytes())
            command = request["command"]
            if command == "close":
                break
            if command == "reset":
                if writer is not None:
                    raise RuntimeError("Reset before the recorded episode ended")
                if trace is not None:
                    trace.close()
                    trace = None
                if request.get("trace_path"):
                    from tools.training.common.sim.seed_trace import SeedTrace
                    trace = SeedTrace(request["trace_path"], request["seed"], env, options["reset_episode"],
                                      request["worker_log"])
                env.seed_trace = trace
                env.recording = bool(request.get("destination"))
                env._max_episode_steps = min(horizon, request.get("max_steps") or horizon)
                total, peak, succeeded = 0., float("-inf"), False
                with diagnose_wait("reset"):
                    observation, _ = env.reset(seed=request["seed"])
                stage("reset_complete")
                if trace is not None:
                    trace.write("reset_complete", recipe=env.reset_recipe, world_from_midpoint=env._policy_frame(),
                                active_sides=env.active_sides, horizon=env._max_episode_steps)
                if env.recording:
                    from tools.training.common.eval_recording import start_writer, terminal_metrics
                    writer = start_writer(env, request["destination"], request["seed"])
                stage("rollout")
                reset = env.episode.reset_metadata(env) if describe else {}
                send_observation(connection, observation, **reset)
            elif command == "step":
                if trace is not None:
                    trace.step += 1
                    trace.write("policy_action", action=request["action"])
                sample = env.recorded_sample if writer else None
                observation, reward, terminated, truncated, info = env.step(request["action"])
                if writer is not None:
                    from dexjoco2.data.samples import transition, terminal_sample
                    from dexjoco2.data.outcome import end_reason
                    total += reward
                    peak = max(peak, reward)
                    succeeded |= bool(info["is_success"])
                    if not writer.submit(*transition(sample, env.session)):
                        raise RuntimeError(writer.error or "Failed to write evaluation episode")
                    if info["is_success"] and writer.metadata["success_sim_time"] is None:
                        writer.metadata["success_sim_time"] = float(env.runtime.world.current_time)
                    if terminated or truncated:
                        state = env.native_task.state
                        reason = end_reason(state) if state.done or state.succeed else "time_limit"
                        writer.metadata["task_result"] = env.native_task.info()
                        # Publication precedes the final IPC response and trace event.
                        writer.metadata["evaluation_metrics"] = dict(
                            sum_reward=total, max_reward=peak, success=succeeded, metrics=terminal_metrics(info))
                        writer.finish(info["is_success"], end_reason=reason, keep_failed=True,
                                      final_observation=terminal_sample(env.recorded_sample[0], writer.schema))
                        writer.close()
                        if not writer.saved:
                            raise RuntimeError(writer.error or "Episode was not published")
                        writer = None
                if trace is not None:
                    trace.write("episode_end" if terminated or truncated else "transition",
                                reward=reward, success=info["is_success"], terminated=terminated,
                                truncated=truncated, physics_steps=info["executed_physics_steps"],
                                task_info=info if terminated or truncated else None)
                if terminated or truncated:
                    print(
                        "UNIFIED_EPISODE "
                        + json.dumps(
                            {
                                "pid": os.getpid(),
                                "control_steps": env._row,
                                "success": info["is_success"],
                                "terminated": terminated,
                                "truncated": truncated,
                                "task_terminated": info["task_terminated"],
                                "runner_step_limit_reached": info["runner_step_limit_reached"],
                            }
                        ),
                        flush=True,
                    )
                send_observation(
                    connection,
                    observation,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    success=info["is_success"],
                    executed_physics_steps=info["executed_physics_steps"],
                    task_terminated=info["task_terminated"],
                    runner_step_limit_reached=info["runner_step_limit_reached"],
                )
            else:
                raise ValueError(f"Unknown worker command {command}")
    except EOFError:
        pass
    except Exception as exc:
        failure = traceback.format_exc()
        if trace is not None:
            try:
                trace.write("exception", traceback=failure)
                failure += f"\nSeed trace: {trace.path}, control step {trace.step}"
            except Exception:
                traceback.print_exc()
        recoverable = is_simulator_fault(exc, env)
        connection.send_bytes(json.dumps({"error": failure, "simulator_fault": recoverable}).encode())
        raise
    finally:
        try:
            if writer is not None:
                writer.close()
            if trace is not None:
                trace.close()
            if env is not None:
                env.close()
        finally:
            from tools.training.common.sim.dexjoco_env import _close_app

            _close_app()


def _watch_parent(fd, finished, *, grace=8):
    """A disconnected docker exec launcher cannot signal a stalled Kit process."""
    poll = select.poll()
    poll.register(fd, 0)  # HUP, ERR or NVAL only, never consume requests.
    poll.poll()
    if not finished.wait(grace):
        os._exit(1)


def main(*, episode_reader=None, describe=None):
    """Parse this entry point and delegate execution to the shared native integration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--auth", required=True)
    args = parser.parse_args()
    with Client(args.socket, family="AF_UNIX", authkey=bytes.fromhex(args.auth)) as connection:
        finished = threading.Event()
        threading.Thread(target=_watch_parent, args=(connection.fileno(), finished), daemon=True).start()
        try:
            run(connection, episode_reader=episode_reader, describe=describe)
        finally:
            finished.set()


if __name__ == "__main__":
    main()
