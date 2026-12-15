"""Locations for external USD resources, writable outputs and vendor SDKs.

Resource bundles mirror the src checkout so authored relative USD references
resolve consistently. Importing this module requires no assets.
"""
import os
from pathlib import Path


def source_root() -> Path | None:
    """Return the adjacent source checkout, never an installed site-packages root."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / 'pyproject.toml').is_file() and (root / 'assets').is_dir() else None


def resource_root() -> Path:
    """Locate an explicit resource bundle or the source checkout's resources."""
    configured = os.environ.get('DEXJOCO2_RESOURCE_ROOT')
    root = Path(configured).expanduser().resolve() if configured else source_root()
    if root is None or not (root / 'assets').is_dir() or not (root / 'src/dexjoco2/tasks').is_dir():
        raise FileNotFoundError(
            'DexJoCo2 resources are missing. Set DEXJOCO2_RESOURCE_ROOT to a directory '
            'containing assets/ and src/dexjoco2/tasks/<task>/scene.usda (for example a Git LFS checkout).'
        )
    return root


def asset_root() -> Path:
    return resource_root() / 'assets'


def task_scene(task: str) -> Path:
    if not task or Path(task).name != task or task in ('.', '..'):
        raise ValueError(f'Invalid task directory: {task!r}')
    scene = resource_root() / 'src/dexjoco2/tasks' / task / 'scene.usda'
    if not scene.is_file():
        raise FileNotFoundError(f'Task scene is missing: {scene}')
    return scene


def output_root() -> Path:
    configured = os.environ.get('DEXJOCO2_OUTPUT_ROOT')
    return (Path(configured).expanduser().resolve() if configured
            else (source_root() or Path.cwd()) / 'outputs')


def sdk_root() -> Path:
    configured = os.environ.get('DEXJOCO2_SDK_ROOT')
    return (Path(configured).expanduser().resolve() if configured
            else resource_root() / 'third_party/sharpa-manus-sdk-1.2.0')
