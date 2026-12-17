"""Convert extracted DexJoCo2 tasks to separate LeRobot datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from tools.data.public_dataset.archives import task_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from tools.training.dexjoco2lerobot import add_conversion_options
    add_conversion_options(parser)
    parser.add_argument("--input-root", type=Path, required=True, help="Extracted public dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Parent directory for per-task datasets")
    parser.add_argument("--tasks", nargs="+", type=task_name, default=["all"],
                        help="Task names, or all to convert every extracted task (default)")
    parser.add_argument("--jobs", type=int, default=1, help="Maximum concurrent conversions (default: 1)")
    parser.add_argument("--rgb-source", choices=("rgb_standard", "rgb_randomized", "both"))
    parser.add_argument("--parquet-compression", choices=("zstd", "snappy"), default="zstd")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    core = args.input_root / "core"
    if not core.is_dir():
        parser.error(f"Missing extracted task directory: {core}")
    available = sorted(p.name for p in core.iterdir() if p.is_dir() and not p.name.startswith("."))
    tasks = available if args.tasks == ["all"] else list(dict.fromkeys(args.tasks))
    if not tasks:
        parser.error(f"No tasks found in {core}")
    for task in tasks:
        if task not in available:
            parser.error(f"Task {task!r} not found in {core}")
        dest = args.output / task
        if dest.exists() or dest.is_symlink():
            parser.error(f"{dest} already exists. Use --tasks to select only missing tasks.")

    logs = args.output / ".logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "tools.training.dexjoco2lerobot", "--input-root", args.input_root,
               "--parquet-compression", args.parquet_compression]
    command.extend(["--format", args.format])
    if args.max_episodes is not None:
        command.extend(["--max-episodes", str(args.max_episodes)])
    if args.rgb_source:
        command.extend(["--rgb-source", args.rgb_source])

    def convert(task):
        log = logs / f"{task}.log"
        print(f"[{task}] Starting, log: {log}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run([*command, "--task", task, "--output", args.output / task],
                                    stdout=stream, stderr=subprocess.STDOUT)
        print(f"[{task}] {'Failed' if result.returncode else 'Done'}", flush=True)
        return result.returncode

    # Each converter has its own LeRobot writer and process-local settings.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failed = [task for task, code in zip(tasks, pool.map(convert, tasks)) if code]
    if failed:
        parser.exit(1, f"Failed tasks: {', '.join(failed)}. See {logs} for details.\n")


if __name__ == "__main__":
    main()
