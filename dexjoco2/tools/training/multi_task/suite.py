"""LeRobot EnvHub suite for the tasks in a merged DexJoCo recording."""
import os
from functools import partial
from pathlib import Path

from tools.training.common.policy_contract import merged_sources
from tools.training.common.sim.envhub import IsaacVectorEnv, parse_sim_devices, sim_settings as task_settings

ROOT = Path(__file__).resolve().parents[3]


def sim_settings(task, *, dataset, eval_tasks=None, **kwargs):
    source = merged_sources(dataset)
    descriptions = [task_settings(name, contract=source[name]) for name in (eval_tasks or source)]
    if any(row != descriptions[0] for row in descriptions):
        raise ValueError("Cannot combine different action semantics in one deployment")
    return descriptions[0]


def contracts(dataset, replay_root=None):
    for name, c in merged_sources(dataset).items():
        if replay_root:
            task_root = Path(replay_root).resolve() / name
            c["source_episodes"] = [str(task_root / Path(p).name) for p in c["source_episodes"]]
        yield c


def evaluation_args(parser):
    parser.add_argument("--sim-python", help="Isaac Python executable or launcher")
    parser.add_argument("--container", help="Running Isaac container or comma-separated container names")
    parser.add_argument("--ipc-dir")
    parser.add_argument("--sim-devices", type=parse_sim_devices, help="Simulator GPUs, e.g. cuda:1,cuda:2,cuda:3")
    parser.add_argument("--replay-root")
    parser.add_argument("--eval-tasks", help="Comma-separated task subset")


def evaluation_env(args, cfg, modalities):
    from lerobot.envs.configs import HubEnvConfig

    saved = cfg.env.make_env_kwargs if cfg.env is not None else {}
    sim_python = args.sim_python or saved.get("sim_python")
    if not sim_python:
        raise ValueError("Multi-task evaluation requires --sim-python")
    names = list(merged_sources(cfg.dataset.root))
    selected = (args.eval_tasks.split(",") if args.eval_tasks is not None else saved.get("eval_tasks")) or names
    selected = [name.strip() for name in selected]
    if len(set(selected)) != len(selected) or set(selected).difference(names):
        raise ValueError(f"Evaluation tasks must be unique and present in the dataset: {selected}")
    ipc_dir = str(Path(args.ipc_dir or saved.get("ipc_dir", ".mt-ipc")).expanduser().resolve())
    return HubEnvConfig(
        hub_path=str(Path(__file__).resolve().parent) + ":suite.py",
        task=",".join(selected),
        trust_remote_code=True,
        max_parallel_tasks=1,
        make_env_kwargs=dict(
            dataset=str(Path(cfg.dataset.root).resolve()), eval_tasks=selected, sim_python=sim_python,
            container=args.container or saved.get("container"), ipc_dir=ipc_dir,
            sim_devices=args.sim_devices or saved.get("sim_devices", ["cuda:0"]),
            replay_root=args.replay_root or saved.get("replay_root"),
            max_steps=cfg.eval.max_episode_steps, tactile_modalities=list(modalities),
        ),
    )


def start(name, n_envs, options):
    print(f"Starting randomized evaluation for {name}", flush=True)
    return IsaacVectorEnv(n_envs, options, defer_start=True)


def vector_env_fns(task, n_envs, *, dataset, sim_python, container, ipc_dir, sim_devices,
                   max_steps=None, tactile_modalities=(), replay_root=None, eval_tasks=None):
    pythonpath = os.pathsep.join(map(str, (ROOT / "src", ROOT)))
    interpreter = Path(sim_python).expanduser()
    interpreter = str(interpreter.absolute()) if interpreter.parent != Path(".") else sim_python
    environment = f"PYTHONPATH={pythonpath}"
    if container:
        commands = [
            ["docker", "exec", "-i", "--env", environment, name.strip(), interpreter]
            for name in container.split(",")
        ]
    else:
        commands = [["env", environment, interpreter]]
    result = {}
    for c in contracts(dataset, replay_root):
        name = c["task"]
        if eval_tasks is not None and name not in eval_tasks:
            continue
        options = dict(worker_commands=commands, ipc_dir=str(Path(ipc_dir).resolve()), contract=c,
                       reset_episode=c["source_episodes"][0], initialization="task-default",
                       max_steps=max_steps, devices=sim_devices, timeout=600, tactile_modalities=tactile_modalities,
                       worker_module="tools.training.multi_task.sim_worker",
                       kit_args="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false")
        result[name] = {0: partial(start, name, n_envs, options)}
    return result
