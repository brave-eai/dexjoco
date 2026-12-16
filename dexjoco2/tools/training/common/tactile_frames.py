"""Lossless random access to physical-depth frames, shared by all DDP ranks and episode subsets."""

import fcntl
import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tools.training.common.policy_contract import FINGERS, TACTILE_SHAPE, tactile_keys

SIDES = ("right", "left")
HAND_SHAPE = (len(FINGERS), *TACTILE_SHAPE)
FLAT = "observation.tactile"


def source_signature(root):
    files = [root / "meta/info.json"]
    files.extend(root / name for name in ("sources.json", "provenance/conversion_report.json", "provenance.json")
                 if (root / name).is_file())
    return {
        "metadata_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "parquet": [[str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns]
                    for p in sorted((root / "data").rglob("*.parquet"))],
    }


def sensor_values(column, shape):
    """Validate list dimensions before exposing the Arrow float buffer as a frame batch."""
    count = len(column)
    if isinstance(column, pa.ExtensionArray):
        column = column.storage
    for size in shape:
        if column.null_count or not np.all(column.value_lengths().to_numpy() == size):
            raise ValueError(f"Malformed tactile array; expected dimensions {shape}")
        column = column.flatten()
    if column.type != pa.float32() or column.null_count:
        raise ValueError("Tactile samples must be float32")
    return column.to_numpy().reshape(count, *shape)


class HandFrames:
    def __init__(self, root, side):
        self.side = side
        self.keys = tactile_keys([side])
        self.file = None
        root = Path(root).resolve()
        signature = source_signature(root)
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
        self.directory = root.parent / ".tactile_frames" / f"{root.name}_{side}_{digest}"
        info = json.loads((root / "meta/info.json").read_text())
        features = info["features"]
        if FLAT in features:
            flat = True
            report = json.loads((root / "provenance/conversion_report.json").read_text())
            if (features[FLAT]["shape"] != [2 * int(np.prod(HAND_SHAPE))]
                    or features[FLAT]["dtype"] != "float32" or not report.get("passed")
                    or report.get("selected_sides") != list(SIDES) or report.get("tactile_units") != "mm"
                    or "flattened in C order" not in report.get("array_storage", "")):
                raise ValueError("Expected bilateral C-order float32 depth maps in mm")
        else:
            flat = False
            for key in self.keys:
                feature = features.get(key, {})
                if feature.get("dtype") != "float32" or tuple(feature.get("shape", ())) != TACTILE_SHAPE:
                    raise ValueError(f"Missing or invalid depth feature {key}")
        expected = {"format": f"{side}-tactile-zlib-v1", "dtype": "<f4", "shape": list(HAND_SHAPE),
                    "units": "mm", "side_index": SIDES.index(side), "keys": self.keys,
                    "frames": info["total_frames"], "source_signature": signature}
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        with self.directory.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.directory.exists():
                self._build(root, flat, expected)
            manifest = json.loads((self.directory / "manifest.json").read_text())
            if any(manifest.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Tactile cache differs from dataset; move stale cache {self.directory}")
            index = self.directory / "offsets.npy"
            if hashlib.sha256(index.read_bytes()).hexdigest() != manifest["index_sha256"]:
                raise ValueError("Invalid tactile offsets checksum")
            self.offsets = np.load(index, allow_pickle=False)
            if (self.offsets.dtype != np.uint64 or self.offsets.shape != (expected["frames"] + 1,)
                    or self.offsets[0] != 0 or not np.all(self.offsets[1:] > self.offsets[:-1])
                    or self.offsets[-1] != (self.directory / "frames.bin").stat().st_size):
                raise ValueError("Invalid tactile frame offsets or data size")

    def _build(self, root, flat, manifest):
        offsets = [0]
        with tempfile.TemporaryDirectory(dir=self.directory.parent) as staging:
            temp = Path(staging)
            with (temp / "frames.bin").open("wb") as stream:
                for relative, _, _ in manifest["source_signature"]["parquet"]:
                    parquet = pq.ParquetFile(root / relative)
                    columns = [FLAT] if flat else self.keys
                    for batch in parquet.iter_batches(batch_size=8, columns=["index", *columns], use_threads=False):
                        start = len(offsets) - 1
                        if not np.array_equal(batch.column("index").to_numpy(), np.arange(start, start + len(batch))):
                            raise ValueError(f"Noncontiguous frame indices in {relative}")
                        if flat:
                            values = sensor_values(batch.column(FLAT), (2 * int(np.prod(HAND_SHAPE)),))
                            frames = values.reshape(-1, 2, *HAND_SHAPE)[:, manifest["side_index"]]
                        else:
                            frames = np.stack([sensor_values(batch.column(k), TACTILE_SHAPE) for k in columns], axis=1)
                        if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 15.0001:
                            raise ValueError(f"Tactile depths outside the sensor range in {relative}")
                        for frame in frames:
                            data = zlib.compress(frame.astype("<f4", copy=False).tobytes(), level=1)
                            stream.write(data)
                            offsets.append(offsets[-1] + len(data))
                    print(f"TACTILE_CACHE {self.side} {len(offsets)-1}/{manifest['frames']}", flush=True)
            if len(offsets) != manifest["frames"] + 1 or source_signature(root) != manifest["source_signature"]:
                raise ValueError("Incomplete frames or dataset changed during cache construction")
            index = temp / "offsets.npy"
            np.save(index, np.asarray(offsets, dtype=np.uint64))
            info = dict(manifest, compressed_bytes=offsets[-1], index_sha256=hashlib.sha256(index.read_bytes()).hexdigest())
            (temp / "manifest.json").write_text(json.dumps(info))
            temp.rename(self.directory)

    def __getstate__(self):
        return dict(self.__dict__, file=None)

    def read(self, index):
        if not 0 <= index < len(self.offsets) - 1:
            raise IndexError(index)
        if self.file is None:
            self.file = (self.directory / "frames.bin").open("rb")
        start, stop = map(int, self.offsets[index:index + 2])
        # pread never shares a seek cursor between forked data loader workers.
        raw = zlib.decompress(os.pread(self.file.fileno(), stop - start, start))
        return np.frombuffer(raw, dtype="<f4").reshape(HAND_SHAPE).copy()
