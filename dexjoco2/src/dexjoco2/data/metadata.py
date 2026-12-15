"""One metadata document per episode; Zarr stores only its relative location."""
import json
import math
import numpy as np
from pathlib import Path


METADATA_REFERENCE = '../metadata.json'


def read_metadata(path):
    """Read the episode directory or its episode.zarr; no alternate metadata source."""
    path = Path(path)
    directory = path.parent if path.name == 'episode.zarr' else path
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    if not isinstance(metadata, dict):
        raise ValueError('Episode metadata must be an object')
    return metadata


def metadata_snapshot(value, path='$'):
    """Copy numeric runtime values into JSON types; reject unsupported/invalid data.

    This is serialization of the current format, not a schema conversion.
    Report the offending field instead of deferring a numpy TypeError to save.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in 'biuf':
            raise TypeError(f'{path}: metadata array must be numeric, got {value.dtype}')
        return metadata_snapshot(value.tolist(), path)
    if isinstance(value, np.generic):
        return metadata_snapshot(value.item(), path)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f'{path}: metadata number must be finite')
        return value
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f'{path}: metadata keys must be strings')
            result[key] = metadata_snapshot(item, f'{path}.{key}')
        return result
    if isinstance(value, (list, tuple)):
        return [metadata_snapshot(item, f'{path}[{index}]') for index, item in enumerate(value)]
    raise TypeError(f'{path}: unsupported metadata type {type(value).__name__}')


def write_metadata(directory, metadata):
    """Validate before opening the unpublished episode's metadata document."""
    encoded = json.dumps(metadata_snapshot(metadata), indent=2, allow_nan=False) + '\n'
    (Path(directory) / 'metadata.json').write_text(encoded, encoding='utf-8')
