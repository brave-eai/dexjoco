"""Export and independently recompute one public submission without simulator dependencies."""

import hashlib
from urllib.parse import urlsplit
import zipfile
import zlib

from .bundle import canonical, digest, is_digest, parse
from .manifest import Suite, TIERS
from .scoring import MODEL_FIELDS, score, validate_run


LIMITS = {"submission.json": 16384, "run.json": 65536, "environment.json": 65536,
          "results.jsonl": 128 << 20, "metrics.json": 1 << 20}
LINKS = ("paper", "code", "checkpoint", "project_url")
REQUIRED = ("team", "access")
OPTIONAL = ("organization", "comparison_id", "comparison_type", "comparison_notes", *LINKS)
CHOICES = {"access": ("open", "closed"),
           "comparison_type": ("modality", "frequency", "other")}


def _text(value, limit=256):
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable() and value == value.strip()


def _metadata(data):
    if not isinstance(data, dict) or data.keys() - {*REQUIRED, *OPTIONAL}:
        raise ValueError("Unexpected submission fields")
    for key in REQUIRED:
        if not _text(data.get(key)):
            raise ValueError(f"Missing or invalid {key}")
    for key, choices in CHOICES.items():
        if key in data and data[key] not in choices:
            raise ValueError(f"Invalid {key}")
    for key in ("organization", "comparison_id", "comparison_notes"):
        if key in data and not _text(data[key], 2048 if key == "comparison_notes" else 256):
            raise ValueError(f"Invalid {key}")
    if data["access"] == "open" and "code" not in data:
        raise ValueError("Open systems require a public code link")
    if ("comparison_type" in data or "comparison_notes" in data) and "comparison_id" not in data:
        raise ValueError("Comparison details require comparison_id")
    for key in LINKS:
        if key in data:
            value = data[key]
            if not _text(value, 2048) or " " in value:
                raise ValueError(f"Invalid {key} link")
            url = urlsplit(value)
            if url.scheme not in ("https", "http") or not url.hostname or url.username is not None:
                raise ValueError(f"Expected a public HTTP(S) link for {key}")


def _validate_run(run, env):
    validate_run(run, Suite())
    if not TIERS[run["evaluation"]]["ranked"]:
        raise ValueError("Quick is for local scoring only. Submit Core or Full.")
    if not isinstance(env, dict) or digest(env) != run.get("environment_sha256"):
        raise ValueError("Missing or mismatched execution environment")
    fields = {"evaluator_sha256", "policy_packages_sha256", "evaluator_python", "policy_python",
              "sim_python", "architecture", "cpu", "driver", "slots", "torch_memory_mib"}
    if env.keys() != fields or not all(_text(env[k]) for k in fields - {"slots", "torch_memory_mib"}):
        raise ValueError("Invalid environment fields")
    for field in ("evaluator_sha256", "policy_packages_sha256"):
        if not is_digest(env[field]):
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


def _summary(metrics):
    run = metrics["run"]
    fields = (*MODEL_FIELDS, "evaluation", "mode", "isolation", "delivered_hz", "used_hz", "deform_format")
    return dict(evaluation_source="community", **{k: run[k] for k in fields if k in run},
                **{k: metrics[k] for k in ("eligible", "view", "input")},
                **{k: metrics["results"][k] for k in ("episodes", "mean", "std")})


def export(folders, metadata, destination):
    """Merge complete pairs from one or more compatible runs and allowlist public files."""
    _metadata(metadata)
    run = parse(_read(folders[0] / "run.json"))
    env = parse(_read(folders[0] / "environment.json"))
    _validate_run(run, env)
    rows = []
    metrics = score(run, _shards(folders, run, env, rows))
    data = b"".join(_json(row) for row in sorted(rows, key=lambda r: r["episode_id"]))
    submission = dict(metadata, **{k: run[k] for k in MODEL_FIELDS},
                      results_sha256=hashlib.sha256(data).hexdigest(), run_sha256=digest(run))
    files = {"run.json": _json(run), "results.jsonl": data, "metrics.json": _json(metrics),
             "environment.json": _json(env), "submission.json": _json(submission)}
    if any(len(content) > LIMITS[name] for name, content in files.items()):
        raise ValueError("Submission exceeds the size limits")
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return dict(output=str(destination), **_summary(metrics))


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
    _validate_run(run, env)
    if (not isinstance(submission, dict) or submission.get("run_sha256") != digest(run)
            or submission.get("results_sha256") != hashlib.sha256(data).hexdigest()):
        raise ValueError("Submission fingerprints differ")
    if any(submission.get(k) != run[k] for k in MODEL_FIELDS):
        raise ValueError("Submission model differs from the evaluated model")
    _metadata({k: v for k, v in submission.items() if k not in (*MODEL_FIELDS, "results_sha256", "run_sha256")})
    metrics = score(run, _rows(data))
    if canonical(metrics) != canonical(parse(files["metrics.json"])):
        raise ValueError("Submitted metrics differ from recomputed results")
    return dict(submission=submission, environment=env, metrics=metrics, **_summary(metrics))


def rank(archives, view="overall"):
    """Select one result per model and execution mode within the requested view."""
    def by_score(row):
        return row["mean"], row["results_sha256"], row["model_version"]

    def by_tier(row):
        return row["evaluation"] == "full", by_score(row)

    models = {}
    for path in archives:
        checked = validate(path)
        if not checked["eligible"] or view not in ("overall", checked["view"]):
            continue
        data = checked["submission"]
        team, model = (" ".join(data[k].casefold().split()) for k in ("team", "model_name"))
        configs = models.setdefault((checked["mode"], team, model), {})
        row = {k: data[k] for k in (*REQUIRED, "results_sha256")}
        row.update(_summary(checked["metrics"]))
        # Lossless wire compression does not change the model's observations.
        key = (row["model_version"], canonical(row["delivered_hz"]), canonical(row["used_hz"]),
               row.get("deform_format", {}).get("encoding"))
        if key not in configs or by_tier(row) > by_tier(configs[key]):
            configs[key] = row

    boards = {}
    for (mode, *_), configs in sorted(models.items()):
        boards.setdefault(mode, []).append(max(configs.values(), key=by_score))
    for rows in boards.values():
        rows.sort(key=lambda r: -r["mean"])
        for index, row in enumerate(rows):
            row["rank"] = (rows[index - 1]["rank"] if index and row["mean"] == rows[index - 1]["mean"]
                           else index + 1)
    return boards
