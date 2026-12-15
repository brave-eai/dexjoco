"""Explicit named-field paths and a lazy view of stored arrays."""
from collections.abc import Mapping

from .schema import COMMON_FIELDS, validate_fields


def field_path(name, *, final=False, schema=None):
    schema = COMMON_FIELDS if schema is None else schema
    if name not in schema:
        raise ValueError(f'Undeclared episode field: {name}')
    spec = schema[name]
    if final and not spec.final:
        raise ValueError(f'{name}: not allowed in final observation')
    relative = f'{spec.group}/{name}' if spec.group else name
    if final:
        return 'final_observation/' + relative
    return relative if relative.startswith('diagnostics/') else 'data/' + relative


def feature_metadata(name, array, schema):
    return dict(path=field_path(name, schema=schema), dtype=array.dtype.name,
                shape=list(array.shape[1:]), units=schema[name].units,
                final_path=field_path(name, final=True, schema=schema) if schema[name].final else None)


def validate_feature_metadata(metadata, data, schema):
    """Check supplied descriptions without requiring optional descriptive metadata."""
    if 'features' not in metadata:
        return
    features = metadata['features']
    if not isinstance(features, Mapping):
        raise ValueError('features must be a mapping')
    for name, description in features.items():
        if name not in data or not isinstance(description, Mapping):
            raise ValueError(f'Invalid feature declaration: {name}')
        for key, value in feature_metadata(name, data[name], schema).items():
            if key in description and description[key] != value:
                raise ValueError(f'features.{name}.{key} contradicts the stored field')


class EpisodeFields(Mapping):
    """Read stored fields only; derived times, flags and cameras belong to ReplayEpisode."""
    def __init__(self, root, *, schema, final=False):
        self._arrays = {}
        prefixes = ('final_observation',) if final else ('data', 'diagnostics')
        for prefix in prefixes:
            if prefix not in root:
                continue
            def collect(path, item, prefix=prefix):
                if prefix == 'data' and path.startswith('depths/'):
                    return
                if not hasattr(item, 'shape'):
                    return
                name = path.rsplit('/', 1)[-1]
                actual = prefix + '/' + path
                if actual != field_path(name, final=final, schema=schema) or name in self._arrays:
                    raise ValueError(f'Misplaced or duplicate episode field: {actual}')
                self._arrays[name] = item
            root[prefix].visititems(collect)
        validate_fields(self._arrays, schema, final=final, batched=not final)

    def __getitem__(self, name):
        return self._arrays[name]

    def __iter__(self):
        return iter(self._arrays)

    def __len__(self):
        return len(self._arrays)

    def arrays(self):
        return self._arrays.items()
