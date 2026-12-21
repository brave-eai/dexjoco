"""Pilot 120 Hz wrench export from one extracted Raw Core episode by physical action replay."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import traceback

import numpy as np

from dexjoco2_common.leaderboard.bundle import CONTROL_HZ, HZ, RULES, canonical, parse
from tools.training.common.sim.dexjoco_env import _app, _close_app, read_episode
from .tactile import check_clock


def reference(core, episode):
    import zarr
    from tools.data.public_dataset.assemble_tactile import check_dense_array

    meta = parse((core / "contacts.json").read_bytes())
    if (episode.fps != CONTROL_HZ or episode.physics_hz != HZ
            or any(meta[key] != episode.metadata[key] for key in ("episode_id", "task_name", "frames", "data_fps"))):
        raise ValueError("Mismatched Raw contacts or unsupported timebase")
    for key in ("sides", "fingers", "wrench_components", "wrench_units", "wrench_frame", "wrench_origin"):
        if meta["conventions"][key] != RULES[key]:
            raise ValueError(f"Unexpected contact convention: {key}")
    arrays = {}
    for key, shape, dtype in (("finger_wrench", (2, 5, 6), "float32"),
                              ("contact_report_fresh", (2, 5), "bool"), ("contact_sim_time", (), "float64")):
        path = core / "contacts.zarr" / key
        check_dense_array(path, (episode.frames, *shape), dtype)
        arrays[key] = zarr.open_array(str(path), mode="r")[:]
    if (not np.isfinite(arrays["finger_wrench"]).all()
            or not np.allclose(arrays["contact_sim_time"], episode.data["sim_time"][:], atol=1e-6, rtol=0)):
        raise ValueError("Invalid reference wrench or boundary clocks")
    return arrays


def compare(episode, source, samples, completion):
    """Align by recorded physics ticks, including the original post-success tail."""
    ticks = np.asarray(episode.ticks, dtype=np.int64)
    times = samples["contact_sim_time"]
    if (not np.all(np.isfinite(samples["finger_wrench"])) or not np.all(np.isfinite(times))
            or not np.allclose(np.diff(times), 1 / HZ, atol=1e-7, rtol=0)):
        raise ValueError("Invalid or discontinuous replay measurements")
    rows = ticks[:-1][ticks[:-1] < len(times)]
    clock_error = times[rows] - times[0] - (source["contact_sim_time"][:len(rows)] - source["contact_sim_time"][0])
    errors = samples["finger_wrench"][rows].astype(np.float64) - source["finger_wrench"][:len(rows)]
    changed = samples["contact_report_fresh"][rows] != source["contact_report_fresh"][:len(rows)]
    reference_tick = round((episode.metadata["success_sim_time"] - source["contact_sim_time"][0]) * HZ)
    success = completion["success_sim_time"]
    replay_tick = None if success is None else round((success - times[0]) * HZ)
    clock_ok = bool(len(times) == ticks[-1] + 1 and np.all(np.abs(clock_error) <= 1e-5))
    # No force tolerance has been approved for training. Flag any difference for review.
    exact = bool(len(rows) == len(ticks) - 1 and not changed.any() and not errors.any())
    passed = bool(clock_ok and reference_tick == replay_tick and exact
                  and completion["replay_validation"]["passed"])
    return dict(status="matched" if passed else "not_reproduced", hz=HZ,
                samples=len(times), compared_boundaries=len(rows), clocks_match=clock_ok,
                max_clock_error_s=float(np.max(np.abs(clock_error))),
                source_success_tick=reference_tick, replay_success_tick=replay_tick,
                boundary_match=exact, freshness_mismatches=int(changed.sum()),
                max_abs_error=np.abs(errors).max(axis=(0, 1, 2)).tolist(),
                rmse=np.sqrt(np.mean(errors**2, axis=(0, 1, 2))).tolist(), completion=completion)


def replay(episode):
    from dexjoco2.replay.runner import ReplayRunner, ReplaySession
    from dexjoco2.tasks import TASK_MAPPING, create_task_config, load_task, load_task_config, scene_layout_factory
    from dexjoco2.tasks.common.replay_geometry import restore_replay_geometry

    samples = []

    class WrenchSession(ReplaySession):
        def capture(self, sensor):
            if len(samples) != self.tick:
                raise ValueError("Repeated or skipped physics tick")
            snapshot = sensor.read_wrench()
            check_clock(snapshot["contact_sim_time"], self.runtime.world.current_time)
            samples.append(snapshot)

        def advance(self, task, **kwargs):
            result = super().advance(task, **kwargs)
            self.capture(task.tactile)
            return result

    name = episode.metadata["task_name"]
    app = _app()
    from dexjoco2.simulation.runtime import SceneRuntime

    scene, environment = load_task(name)
    with ExitStack() as resources:
        runtime = SceneRuntime(app, scene, physics_hz=episode.physics_hz, render_hz=episode.fps,
                               tactile_device=os.environ["DEXJOCO2_SIM_DEVICE"], tactile_depth_enabled=False,
                               layout_factory=scene_layout_factory(scene), task_spec=TASK_MAPPING[name],
                               camera_resolution=tuple(episode.metadata["camera_configuration"]["resolution"]),
                               layout_recipe=episode.reset_recipe.get("layout")
                               if episode.reset_recipe.get("type") == "scene_layout" else None)
        resources.callback(runtime.world.clear_instance)
        resources.callback(runtime.world.stop)
        resources.callback(runtime.close)
        config = create_task_config(name, enable_tactile=True, tactile_method=RULES["tactile_method"])
        task = environment(runtime, config=config)
        resources.callback(task.close)
        if hasattr(task, "restore_replay_camera"):
            task.restore_replay_camera(episode.metadata)
        restore_replay_geometry(task, episode.metadata)
        episode.check_configuration(runtime, task)
        session = WrenchSession(runtime, episode.fps)
        session.restore_start(episode, task)
        session.capture(task.tactile)
        runner = ReplayRunner(episode, session, task, task_tolerances=load_task_config(name).REPLAY_TOLERANCES)
        while not runner.observe().final:
            runner.advance()
        return {k: np.stack([s[k] for s in samples]) for k in samples[0]}, runner.completion()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", required=True, type=Path, help="Raw core/<task>/<episode> directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the recording")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    core, output = args.core.resolve(), args.output.resolve()
    if output.is_relative_to(core):
        parser.error("Choose a separate output directory")
    episode = read_episode(core.parent.name, core)
    if not episode.success or episode.metadata["episode_id"] != core.name:
        parser.error("Expected a successful Core demonstration")
    source = reference(core, episode)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ["DEXJOCO2_SIM_DEVICE"] = args.device
    status = output / "report.json"
    try:
        samples, completion = replay(episode)
        report = compare(episode, source, samples, completion)
        name = "wrench.npz" if report["status"] == "matched" else "diagnostic.npz"
        report.update(task=core.parent.name, episode_id=core.name, file=name,
                      conventions={k: RULES[k] for k in ("sides", "fingers", "wrench_components",
                                                        "wrench_units", "wrench_frame", "wrench_origin")})
        np.savez_compressed(output / name, **samples, physics_tick=np.arange(report["samples"]),
                            control_ticks=episode.ticks)
        status.write_text(canonical(report) + "\n")
        print(f"WRENCH_REPLAY {report['status']} {status}", flush=True)
    except Exception:
        status.write_text(canonical(dict(status="error", error=traceback.format_exc())) + "\n")
        traceback.print_exc()
        raise
    finally:
        _close_app()
    if report["status"] != "matched":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
