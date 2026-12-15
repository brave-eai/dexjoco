"""Watch a recorded USB insertion, or replay a local episode with the standard exporter."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from dexjoco2.paths import output_root
from dexjoco2.tasks import TASK_MAPPING


EXAMPLES = Path(__file__).resolve().parent


def bundled_episode():
    """Keep the input available for the replay report and offline inspection."""
    archive = EXAMPLES / 'data' / 'insert_usb.zip'
    directory = output_root() / 'insert_usb' / 'examples'
    source = directory / sha256(archive.read_bytes()).hexdigest()[:12]
    if not source.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as folder, ZipFile(archive) as demo:
            staging = Path(folder) / 'episode'
            demo.extractall(staging)
            staging.rename(source)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(TASK_MAPPING), default='insert_usb')
    parser.add_argument('--input', type=Path, help='Local episode directory or episode.zarr.')
    parser.add_argument('--replay-mode', choices=('state', 'action'), default='state',
                        help='Show recorded poses (default) or execute actions with physics.')
    parser.add_argument('--headless', action='store_true', help='Export videos without opening a window.')
    args = parser.parse_args()
    if args.input is None and args.task != 'insert_usb':
        parser.error('Only insert_usb is bundled. Provide --input for another task.')

    source = args.input or bundled_episode()
    print(f'Replay input: {source}', flush=True)
    # Run the same validation, camera export and reporting as a full replay.
    command = [sys.executable, str(EXAMPLES.parent / 'scripts' / 'replay_data.py'),
               '--task', args.task, '--input', str(source), '--replay-mode', args.replay_mode]
    if not args.headless:
        command.append('--gui')
    return subprocess.run(command).returncode


if __name__ == '__main__':
    sys.exit(main())
