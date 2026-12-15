"""Load the two precomputed TacMap-LI tables; no runtime hull construction."""
import hashlib
import json
import warnings

import numpy as np

from dexjoco2.paths import asset_root


def load_finger_limits(pad_paths, resolution_step):
    """Load full-resolution metre tables once per sensor, then subsample.

    Source geometry is checked by the offline generator's --check command.
    Runtime checks payload integrity and warns about changed sampling maps;
    it never rebuilds bounds or traverses hand meshes, including after Reset.
    """
    if type(resolution_step) is not int or resolution_step <= 0 or 240 % resolution_step:
        raise ValueError('resolution_step must be a positive divisor of 240')
    assets = asset_root()
    directory = assets / 'robots/hands/tacmap_li'
    manifest_file = directory / 'manifest.json'
    manifest_bytes = manifest_file.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest['method'] != 'tacmap_li' or manifest['units'] != 'm'
            or manifest['shape'] != [240, 240] or manifest['anchor_fraction'] != .5):
        raise ValueError('Invalid TacMap-LI asset metadata')
    source_warnings = []
    for relative, expected in manifest['source_sha256'].items():
        if '/tactilesensor_map/' in relative:
            if hashlib.sha256((assets / relative).read_bytes()).hexdigest() != expected:
                message = f'TacMap-LI sampling map changed: {relative}; regenerate offline bounds.'
                source_warnings.append(message)
                warnings.warn(message, UserWarning, stacklevel=2)
    tables = {}
    for family in ('TH', '4F'):
        record = manifest['families'][family]
        table = np.load(directory / f'{family}_limits.npy', allow_pickle=False)
        if (table.shape != (240, 240) or table.dtype != np.dtype('float32')
                or not np.isfinite(table).all() or np.any(table < 0)
                or hashlib.sha256(table.tobytes()).hexdigest() != record['limits_sha256']):
            raise ValueError(f'Corrupt TacMap-LI distance table: {family}')
        tables[family] = table[::resolution_step, ::resolution_step].copy().ravel()
    limits, records = [], []
    for path in pad_paths:
        name = path.rsplit('/', 1)[-1]
        family = 'TH' if name in ('right_thumb_elastomer', 'left_thumb_elastomer') else '4F'
        family_record = manifest['families'][family]
        if name not in {entry['pad'] for entry in family_record['shared_pads']}:
            raise ValueError(f'No precomputed TacMap-LI table for pad {path}')
        sampled = tables[family]
        limits.append(sampled)
        records.append(dict(pad_path=path, family=family, padding_mm=family_record['padding_mm'],
                            min_length_mm=float(sampled[sampled > 0].min() * 1000) if np.any(sampled > 0) else 0.,
                            max_length_mm=float(sampled.max() * 1000),
                            limits_sha256=hashlib.sha256(sampled.tobytes()).hexdigest()))
    return np.stack(limits), dict(anchor_fraction=manifest['anchor_fraction'],
        clearance_mm=manifest['clearance_mm'], envelope=manifest['envelope'], pads=records,
        asset='robots/hands/tacmap_li', manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        source_warnings=source_warnings)
