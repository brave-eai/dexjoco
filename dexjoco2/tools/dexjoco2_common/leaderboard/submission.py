"""Export and independently recompute one public submission without simulator dependencies."""

import hashlib
import re
from urllib.parse import urlsplit
import zipfile
import zlib

from .bundle import canonical, digest, parse
from .manifest import Suite
from .scoring import score, validate_run


LIMITS = {"submission.json": 16384, "run.json": 65536, "environment.json": 65536,
          "results.jsonl": 128 << 20, "metrics.json": 1 << 20}
LINKS = ("paper", "code", "checkpoint")


def _text(value, limit=256):
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable() and value == value.strip()


def _metadata(data):
    if not isinstance(data, dict) or data.keys() - {"method", "team", "organization", *LINKS}:
        raise ValueError("Unexpected submission fields")
    for key in ("method", "team"):
        if not _text(data.get(key)):
            raise ValueError(f"Missing or invalid {key}")
    if "organization" in data and not _text(data["organization"]):
        raise ValueError("Invalid organization")
    for key in LINKS:
        if key in data:
            value = data[key]
            if not _text(value, 2048) or " " in value:
                raise ValueError(f"Invalid {key} link")
            url = urlsplit(value)
            if url.scheme not in ("https", "http") or not url.hostname or url.username is not None:
                raise ValueError(f"Expected a public HTTP(S) link for {key}")


def _environment(env, run):
    if not isinstance(env, dict) or digest(env) != run.get("environment_sha256"):
        raise ValueError("Missing or mismatched execution environment")
    fields = {"evaluator_sha256", "policy_packages_sha256", "evaluator_python", "policy_python",
              "sim_python", "architecture", "cpu", "driver", "slots", "torch_memory_mib"}
    if env.keys() != fields or not all(_text(env[k]) for k in fields - {"slots", "torch_memory_mib"}):
        raise ValueError("Invalid environment fields")
    for field in ("evaluator_sha256", "policy_packages_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", env[field]):
            raise ValueError(f"Invalid {field}")
    if not isinstance(env["slots"], list) or not env["slots"]:
        raise ValueError("Missing device slots")
    for slot in env["slots"]:
        if (not isinstance(slot, dict) or slot.keys() != {"sim", "policy", "shared"}
                or not _text(slot["sim"]) or not _text(slot["policy"]) or type(slot["shared"]) is not bool
                or slot["shared"] and slot["sim"] != slot["policy"]):
            raise ValueError("Invalid device slot")
    limit = env["torch_memory_mib"]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Invalid allocator limit")


def _read(path):
    with path.open("rb") as stream:
        content = stream.read(LIMITS[path.name] + 1)
    if len(content) > LIMITS[path.name]:
        raise ValueError(f"Oversize {path.name}")
    return content


def _rows(data):
    for line in data.splitlines():
        if len(line) > 65536:
            raise ValueError("Oversize result row")
        yield parse(line)


def _shards(folders, run, env, rows):
    size = 0
    for folder in folders:
        for name, expected in (("run.json", run), ("environment.json", env)):
            if canonical(parse(_read(folder / name))) != canonical(expected):
                raise ValueError(f"Shard mismatch in {name}")
        raw = _read(folder / "results.jsonl")
        size += len(raw)
        if size > LIMITS["results.jsonl"]:
            raise ValueError("Oversize results")
        for row in _rows(raw):
            rows.append(row)
            yield row


def _json(data):
    return (canonical(data) + "\n").encode()


def export(folders, metadata, destination):
    """Merge complete pairs from one or more compatible runs and allowlist public files."""
    _metadata(metadata)
    run = parse(_read(folders[0] / "run.json"))
    validate_run(run, Suite())
    env = parse(_read(folders[0] / "environment.json"))
    _environment(env, run)
    rows = []
    metrics = score(run, _shards(folders, run, env, rows))
    data = b"".join(_json(row) for row in sorted(rows, key=lambda r: r["episode_id"]))
    submission = dict(metadata, results_sha256=hashlib.sha256(data).hexdigest(), run_sha256=digest(run))
    files = {"run.json": _json(run), "results.jsonl": data, "metrics.json": _json(metrics),
             "environment.json": _json(env), "submission.json": _json(submission)}
    if any(len(content) > LIMITS[name] for name, content in files.items()):
        raise ValueError("Submission exceeds the size limits")
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return dict(output=str(destination), episodes=metrics["episodes"], mode=run["mode"],
                isolation=run["isolation"], verification="community",
                eligible=metrics["eligible"], mean=metrics["mean"], std=metrics["std"])


def _contents(path):
    """Read bounded entries directly, never extract paths or execute submitted code."""
    if path.stat().st_size > sum(LIMITS.values()) + (1 << 20):
        raise ValueError("Oversize submission")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) != len(LIMITS) or {e.orig_filename for e in entries} != set(LIMITS):
                raise ValueError("Expected exactly the five public submission files")
            files = {}
            for entry in entries:
                if (entry.file_size > LIMITS[entry.filename] or entry.flag_bits & 1
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError(f"Invalid archive entry: {entry.filename}")
                files[entry.filename] = archive.read(entry)
            return files
    except (zipfile.BadZipFile, NotImplementedError, EOFError, zlib.error) as exc:
        raise ValueError("Malformed submission archive") from exc


def validate(path):
    files = _contents(path)
    submission = parse(files["submission.json"])
    run = parse(files["run.json"])
    env = parse(files["environment.json"])
    data = files["results.jsonl"]
    validate_run(run, Suite())
    _environment(env, run)
    if (not isinstance(submission, dict) or submission.get("run_sha256") != digest(run)
            or submission.get("results_sha256") != hashlib.sha256(data).hexdigest()):
        raise ValueError("Submission fingerprints differ")
    _metadata({k: v for k, v in submission.items() if k not in ("results_sha256", "run_sha256")})
    metrics = score(run, _rows(data))
    if canonical(metrics) != canonical(parse(files["metrics.json"])):
        raise ValueError("Submitted metrics differ from recomputed results")
    return dict(submission=submission, environment=env, metrics=metrics,
                isolation=run["isolation"], verification="community")
