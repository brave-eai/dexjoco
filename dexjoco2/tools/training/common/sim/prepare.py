"""Generate matching native env-server YAML and training/evaluation client configuration."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from tools.training.common.policy_contract import MODES, TACTILE_MODALITIES, read_contract, validate_tactile_metadata


# envhub.py launches sim_worker.py, which owns one DexJoCo2 scene.


def main():
    from tools.training.common.sim.envhub import parse_sim_devices

    """Parse this entry point and delegate execution to the shared native integration."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--control-mode", choices=MODES, required=True)
    parser.add_argument("--tactile-modalities", nargs="+", choices=TACTILE_MODALITIES, default=[])
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Server YAML; also writes <stem>.client.json",
    )

    parser.add_argument("--sim-python", required=True)
    parser.add_argument("--container", help="Name of a running DexJoCo2 simulation container")
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dexjoco-root", type=Path, required=True)

    parser.add_argument("--reset-episode", type=Path)
    parser.add_argument("--source-root", type=Path, help="Relocated original replay collection")
    parser.add_argument("--initialization", choices=("demo", "task-default"), default="task-default")

    parser.add_argument(
        "--sim-devices",
        required=True,
        help="Logical simulation GPUs, e.g. cuda:1,cuda:1",
    )
    parser.add_argument(
        "--ipc-dir",
        type=Path,
        required=True,
        help="Short absolute path, shared with Docker at the SAME path",
    )

    parser.add_argument("--endpoint", default="tcp/127.0.0.1:17448")
    parser.add_argument("--deployment", default="dexjoco2-unified")

    parser.add_argument("--max-envs", type=int, default=2)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Smoke-test cap, not a formal success-rate benchmark",
    )
    parser.add_argument("--timeout", type=float, default=600)

    parser.add_argument(
        "--kit-args",
        default="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false",
    )
    args = parser.parse_args()

    c = read_contract(args.dataset_root, args.control_mode, args.task)
    if args.max_envs < 1 or args.timeout <= 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Environment count, timeout and max-steps must be positive")
    episode = args.reset_episode or Path(c["source_episodes"][0])
    if args.source_root and not args.reset_episode:
        episode = args.source_root / episode.name
    episode = episode.expanduser().resolve()
    code = args.code_root.expanduser().resolve()
    dex = args.dexjoco_root.expanduser().resolve()
    if not (code / "sim_worker.py").is_file():
        parser.error("code-root must contain sim_worker.py")

    if not args.container and not (episode / "episode.zarr").is_dir():
        parser.error("Missing reset episode; use --source-root or --reset-episode")
    training_root = Path(__file__).resolve().parents[4]
    pythonpath = f"{training_root}:{dex / 'src'}:{dex}"
    sim_python = Path(args.sim_python).expanduser()
    if sim_python.parent != Path(".") and not sim_python.is_absolute():
        args.sim_python = str(sim_python.absolute())
    if args.container:
        command = [
            "docker",
            "exec",
            "-i",
            "--env",
            f"PYTHONPATH={pythonpath}",
            args.container,
            args.sim_python,
        ]
    else:
        # env command also propagates paths when sim Python differs from the host interpreter.
        command = ["env", f"PYTHONPATH={pythonpath}", args.sim_python]
    try:
        devices = parse_sim_devices(args.sim_devices)
    except ValueError as exc:
        parser.error(str(exc))
    ipc = args.ipc_dir.expanduser().resolve()
    if len(str(ipc).encode()) > 65:
        parser.error("ipc-dir too long for a Unix socket; use a short shared directory")

    options = {
        "worker_command": command,
        "ipc_dir": str(ipc),
        "contract": c,
        "reset_episode": str(episode),
        "initialization": args.initialization,
        "devices": devices,
        "max_steps": args.max_steps,
        "kit_args": args.kit_args,
        "timeout": args.timeout,
    }
    validate_tactile_metadata(c["tactile"], args.tactile_modalities)
    options["tactile_modalities"] = args.tactile_modalities

    hub = str(code) + ":envhub.py"

    server = {
        "deployment": args.deployment,
        "max_envs": args.max_envs,
        "max_sessions": 1,
        "request_timeout_s": args.timeout,
        "trust_remote_code": True,
        "sim": {
            "type": "envhub",
            "task": args.task,
            "fps": c["fps"],
            "kwargs": {"hub_path": hub, "make_env_kwargs": options},
        },
        "zenoh": {"listen_endpoints": [args.endpoint]},
    }

    client = {
        "type": "envhub",
        "task": args.task,
        "fps": c["fps"],
        "hub_path": hub,
        "trust_remote_code": True,
        "make_env_kwargs": options,
        "max_parallel_tasks": 1,
        "server": {
            "endpoint": args.endpoint,
            "deployment": args.deployment,
            "handshake_timeout_s": args.timeout,
            "encoding": "raw",
        },
    }

    target = args.output.expanduser().resolve()
    client_path = target.with_suffix(".client.json")

    if target.exists() or client_path.exists():
        raise FileExistsError("Choose a fresh config filename; existing configs are not overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(server, sort_keys=False))
    client_path.write_text(json.dumps(client, indent=2) + "\n")

    print(
        f"SERVER {target}\nCLIENT {client_path}\n{sys.executable} -m tools.training.common.sim.serve --config_path={target}"
    )


if __name__ == "__main__":
    main()
