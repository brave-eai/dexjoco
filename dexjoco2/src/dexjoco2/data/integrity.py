"""Validate the dense Zarr v2 storage written by EpisodeWriter."""
import numpy as np


def validate_storage(root, *, expected_shapes=None):
    """Check each stored chunk before a missing file can be read as its fill value."""
    stored = {}

    def check(path, array):
        if not hasattr(array, 'chunks'):
            return
        stored[path] = array.shape
        for index in np.ndindex(array.cdata_shape):
            # Zarr v2 scalar arrays also have a single chunk, named "0".
            key = array._chunk_key(index)
            location = f'{root.store.path}/{key}'
            if array.ndim and not path.startswith('final_observation/'):
                start = index[0] * array.chunks[0]
                stop = min(start + array.chunks[0], array.shape[0])
                location += f' rows [{start}, {stop})'
            if key not in array.chunk_store:
                raise ValueError(f'Missing Zarr chunk: {location}')
            try:
                values = array.blocks[index] if array.ndim else array[()]
            except Exception as exc:
                raise ValueError(f'Unreadable Zarr chunk: {location}: {exc}') from exc
            if path in ('data/observation/tactile', 'data/observation/finger_wrench'):
                if not np.isfinite(values).all():
                    raise ValueError(f'{location}: nonfinite sensor values')

    root.visititems(check)
    # A lost descriptor or stale append length can hide a whole array or its tail
    # from the chunk walk. Compare against the writer's in-memory expectations.
    if expected_shapes is not None:
        for path, shape in expected_shapes.items():
            if stored.get(path) != shape:
                raise ValueError(f'{root.store.path}/{path}: expected shape {shape}, got {stored.get(path)}')
