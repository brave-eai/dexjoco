"""Download selected DexJoCo2 Raw recordings from Hugging Face or local archives."""
import argparse
from pathlib import Path
from tarfile import TarError

from .archives import PACKAGES
from .download import assemble_task, download, hub_source


def main():
    parser = argparse.ArgumentParser(prog="python -m tools.data.public_dataset", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Verify and extract selected task packages")
    source = fetch.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", type=Path, help="Release directory containing metadata and archives")
    source.add_argument("--repo-id", help="Hugging Face dataset ID, e.g. DexJoCo/DexJoCo2-Raw")
    fetch.add_argument("--revision", help="Hub branch, tag or commit")
    fetch.add_argument("--output", type=Path, required=True, help="Directory for extracted recordings")
    fetch.add_argument("--packages", nargs="+", choices=PACKAGES, required=True)
    fetch.add_argument("--tasks", nargs="+", help="Task IDs, defaulting to all tasks")
    fetch.add_argument("--assemble-tactile", action="store_true",
                       help="Combine core and tactile into separate replayable episodes")
    join = commands.add_parser("assemble", help="Combine already extracted core and tactile packages")
    join.add_argument("--root", type=Path, required=True, help="Existing download directory")
    join.add_argument("--tasks", nargs="+", required=True, help="Task IDs to assemble")
    args = parser.parse_args()
    try:
        if args.command == "assemble":
            for task in sorted(set(args.tasks)):
                assemble_task(args.root, task)
            return
        if args.local and args.revision:
            fetch.error("--revision requires --repo-id")
        if args.local and args.output.resolve().is_relative_to(args.local.resolve()):
            fetch.error("Choose an output directory outside the release")
        get = args.local.joinpath if args.local else hub_source(args.repo_id, args.revision)
        download(get, args.output, args.tasks, args.packages, assemble_tactile=args.assemble_tactile)
    except (ValueError, OSError, KeyError, TarError) as exc:
        parser.exit(1, f"{args.command} failed: {exc}\n")


if __name__ == "__main__":
    main()
