"""Task archives and the SHA-256 manifest. Downloading locally needs only Python and zstd."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from uuid import UUID

PACKAGES = ("core", "tactile", "teleop", "rgb_standard", "rgb_randomized")
MANIFEST = "metadata/checksums.sha256"
INDEX = {"metadata/episodes.parquet", "metadata/tasks.json", "metadata/statistics.json"}
FILES = INDEX | {"README.md", "assemble_tactile.py"}


def task_name(name):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"Invalid task name {name!r}")
    return name


def uuid_text(value):
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError(f"Invalid UUID {value!r}")
    return value


def archive(package, task):
    ext = ".tar" if package.startswith("rgb_") else ".tar.zst"
    return f"{package}/{task_name(task)}{ext}"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def parse_manifest(path):
    hashes = {}
    tasks = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        checksum, _, name = line.partition("  ")
        if not re.fullmatch("[0-9a-f]{64}", checksum) or name in hashes:
            raise ValueError(f"Invalid or duplicate checksum for {name!r}")
        if name not in FILES:
            package, _, filename = name.partition("/")
            task = filename.partition(".")[0]
            if package not in PACKAGES or name != archive(package, task):
                raise ValueError(f"Unexpected archive name {name!r}")
            tasks.add(task)
        hashes[name] = checksum
    if not tasks or set(hashes) != FILES | {archive(p, t) for t in tasks for p in PACKAGES}:
        raise ValueError("Incomplete dataset manifest")
    return hashes, tasks


@contextmanager
def tar_stream(path, *, compressed):
    """Stream tar entries without creating a second, uncompressed archive."""
    with path.open("rb") as raw:
        if not compressed:
            with tarfile.open(fileobj=raw, mode="r|") as tar:
                yield tar
            return
        with subprocess.Popen(["zstd", "-q", "-dc"], stdin=raw, stdout=subprocess.PIPE) as process:
            with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=1024 * 1024) as tar:
                yield tar
            # Let zstd check the frame trailer after tar reaches its end marker.
            while process.stdout.read(1024 * 1024):
                pass
        if process.returncode:
            raise ValueError(f"zstd failed for {path}")


def extract(path, dest, package, task):
    """Only write ordinary files into a fresh, private staging directory."""
    folder = dest / package / task_name(task)
    folder.mkdir(parents=True)
    ids = set()
    with tar_stream(path, compressed=archive(package, task).endswith(".zst")) as tar:
        for member in tar:
            parts = member.name.split("/")
            if (not member.isfile() or member.issparse() or member.size < 0 or member.pax_headers
                    or len(parts) < 4 or parts[:2] != [package, task]
                    or any(p in ("", ".", "..") or "\\" in p or ":" in p for p in parts)
                    or member.uid or member.gid or member.uname or member.gname or member.mtime):
                raise ValueError(f"Unsafe or non-public tar entry {member.name!r}")
            ids.add(uuid_text(parts[2]))
            target = folder.joinpath(*parts[2:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    if not ids:
        raise ValueError(f"Empty archive {path}")
    return ids
