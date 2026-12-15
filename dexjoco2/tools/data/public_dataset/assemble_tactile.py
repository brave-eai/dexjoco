"""Join extracted Core and Tactile files into a separate native episode directory."""
import argparse
from itertools import product
import json
from pathlib import Path
import shutil
import tempfile
from uuid import UUID


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_array(source, feature, frames):
    """Check dense chunk presence before a reader could substitute zero fill."""
    descriptor = read(source / ".zarray")
    dims = descriptor["shape"]
    chunks = descriptor["chunks"]
    types = {"float32": "<f4", "float64": "<f8", "bool": "|b1"}
    if dims != [frames, *feature["shape"]] or descriptor["dtype"] != types[feature["dtype"]]:
        raise ValueError(f"Unexpected array layout in {source}")
    if len(chunks) != len(dims) or any(c < 1 for c in chunks):
        raise ValueError(f"Invalid chunk shape in {source}")
    for idx in product(*(range((n + c - 1) // c) for n, c in zip(dims, chunks))):
        part = source / ".".join(map(str, idx))
        if not part.is_file() or part.stat().st_size == 0:
            raise ValueError(f"Missing or empty chunk at {part}")


def assemble(core, tactile, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    meta = read(core / "metadata.json")
    contacts = read(core / "contacts.json")
    maps = read(tactile / "maps.json")
    uid = str(UUID(meta["episode_id"]))
    for item in (contacts, maps):
        for key in ("task_name", "episode_id", "frames", "data_fps"):
            if item[key] != meta[key]:
                raise ValueError(f"Mismatched {key} for {uid}")
    if core.name != uid or tactile.name != uid or meta["tactile"] is not None:
        raise ValueError("Expected matching UUID directories and a Core episode without maps")
    arrays = {"tactile": tactile / "maps.zarr"}
    for name in ("finger_wrench", "contact_report_fresh", "contact_sim_time", "tactile_sim_time"):
        arrays[name] = core / "contacts.zarr" / name
    if set(maps["features"]) != set(arrays):
        raise ValueError("Incomplete tactile feature descriptions")
    if core.resolve() in output.resolve().parents or tactile.resolve() in output.resolve().parents:
        raise ValueError("Choose a destination outside both inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        dest = Path(work) / "episode"
        dest.mkdir()
        root = dest / "episode.zarr"
        shutil.copytree(core / "episode.zarr", root)
        for name, source in arrays.items():
            feature = maps["features"][name]
            check_array(source, feature, meta["frames"])
            if feature["path"] != f"data/observation/{name}":
                raise ValueError(f"Unexpected destination for {name}")
            shutil.copytree(source, root / "data" / "observation" / name)
        meta["features"].update(maps["features"])
        meta["tactile"] = maps["tactile"]
        meta["quality"].update(maps["quality"])
        (dest / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    parser.add_argument("tactile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assemble(args.core, args.tactile, args.output)
