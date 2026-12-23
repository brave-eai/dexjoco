"""Export and independently recompute one public submission without simulator dependencies."""

from contextlib import contextmanager
import hashlib
from itertools import tee
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit
import zipfile
import zlib

from .bundle import canonical, digest, is_digest, parse
from .manifest import Suite, TIERS, expected_cases
from .scoring import MODEL_FIELDS, score, validate_run
from .trajectories import block_size, check_metadata, decode, identity, local_block


LIMITS = {"submission.json": 16384, "run.json": 65536, "environment.json": 65536,
          "results.jsonl": 128 << 20, "metrics.json": 1 << 20,
          "replay.jsonl": 512 << 20, "trajectories.bin": 2 << 30}
MAX_REPLAY_LINE = 2 << 20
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


def _shards(folders, run, env, rows, sources):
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
            sources[row["episode_id"]] = folder
            yield row


def _json(data):
    return (canonical(data) + "\n").encode()


def _summary(metrics):
    run = metrics["run"]
    fields = (*MODEL_FIELDS, "evaluation", "mode", "isolation", "delivered_hz", "used_hz", "deform_format",
              "async_settings")
    return dict(evaluation_source="community", **{k: run[k] for k in fields if k in run},
                **{k: metrics[k] for k in ("eligible", "view", "input")},
                **{k: metrics["results"][k] for k in ("episodes", "mean", "std")})


def _write_replay(archive, run, rows, sources):
    cases = expected_cases(run["mode"], Suite(), run["evaluation"])
    pairs = {}
    offset = 0
    fingerprint = hashlib.sha256()
    with tempfile.TemporaryFile() as index:
        with archive.open("trajectories.bin", "w", force_zip64=True) as stream:
            for row in rows:
                case = cases[row["episode_id"]]
                path = sources[row["episode_id"]] / "attempts" / row["case_sha256"] / f"{row['attempt']}.json"
                if not path.is_file() or path.stat().st_size > 32 << 20:
                    raise ValueError(f"Missing or oversize final attempt for {row['episode_id']}")
                record = parse(path.read_bytes())
                if canonical(record["result"]) != canonical(row) or "replay" not in record:
                    raise ValueError(f"Missing or mismatched replay for {row['episode_id']}")
                meta = dict(record["replay"], **identity(case, row, offset))
                ack = record["reset"]
                if (ack["seed"] != case["physics_seed"] or digest(meta["recipe"]) != meta["recipe_sha256"]
                        or any(meta[k] != ack[k] for k in ("recipe_sha256", "judgement_sha256"))):
                    raise ValueError("Replay does not match the reset journal")
                # Standard and Randomized share one physical recipe, keyed by pair_id.
                if case["condition"] == "randomized":
                    del meta["recipe"]
                check_metadata(meta, case, row, offset, pairs)
                block = local_block(record)
                decode(case, meta, block)
                line = _json(meta)
                offset += len(block)
                if (len(line) > MAX_REPLAY_LINE or index.tell() + len(line) > LIMITS["replay.jsonl"]
                        or offset > LIMITS["trajectories.bin"]):
                    raise ValueError("Replay exceeds the submission size limits")
                fingerprint.update(line)
                index.write(line)
                stream.write(block)
        index.seek(0)
        with archive.open("replay.jsonl", "w") as output:
            while chunk := index.read(1 << 20):
                output.write(chunk)
    return fingerprint.hexdigest()


def export(folders, metadata, destination):
    """Merge complete pairs from one or more compatible runs and allowlist public files."""
    _metadata(metadata)
    run = parse(_read(folders[0] / "run.json"))
    env = parse(_read(folders[0] / "environment.json"))
    _validate_run(run, env)
    rows, sources = [], {}
    metrics = score(run, _shards(folders, run, env, rows, sources))
    rows.sort(key=lambda r: r["episode_id"])
    data = b"".join(map(_json, rows))
    submission = dict(metadata, **{k: run[k] for k in MODEL_FIELDS},
                      results_sha256=hashlib.sha256(data).hexdigest(), run_sha256=digest(run))
    files = {"run.json": _json(run), "results.jsonl": data, "metrics.json": _json(metrics),
             "environment.json": _json(env)}
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    # A missing trace or interrupted export must not leave a seemingly finished ZIP.
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        tmp = Path(folder) / "submission.zip"
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            submission["replay_sha256"] = _write_replay(archive, run, rows, sources)
            files["submission.json"] = _json(submission)
            for name, content in files.items():
                if len(content) > LIMITS[name]:
                    raise ValueError("Submission exceeds the size limits")
                archive.writestr(name, content)
        os.link(tmp, destination)
    return dict(output=str(destination), size_bytes=destination.stat().st_size, **_summary(metrics))


@contextmanager
def _contents(path):
    """Read bounded entries directly, never extract paths or execute submitted code."""
    if path.stat().st_size > sum(LIMITS.values()) + (1 << 20):
        raise ValueError("Oversize submission")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) != len(LIMITS) or {e.orig_filename for e in entries} != set(LIMITS):
                raise ValueError("Expected exactly the seven public submission files")
            files = {}
            for entry in entries:
                if (entry.file_size > LIMITS[entry.filename] or entry.flag_bits & 1
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError(f"Invalid archive entry: {entry.filename}")
                if entry.filename not in ("replay.jsonl", "trajectories.bin"):
                    files[entry.filename] = archive.read(entry)
            yield files, archive
    except (zipfile.BadZipFile, NotImplementedError, EOFError, zlib.error) as exc:
        raise ValueError("Malformed submission archive") from exc


def _verify_replay(archive, run, rows, expected):
    cases = expected_cases(run["mode"], Suite(), run["evaluation"])
    pairs = {}
    fingerprint = hashlib.sha256()
    with archive.open("replay.jsonl") as index, archive.open("trajectories.bin") as stream:
        for row in sorted(rows, key=lambda r: r["episode_id"]):
            case = cases[row["episode_id"]]
            line = index.readline(MAX_REPLAY_LINE + 1)
            if not line or len(line) > MAX_REPLAY_LINE:
                raise ValueError("Missing or oversized replay row")
            fingerprint.update(line)
            meta = parse(line)
            check_metadata(meta, case, row, stream.tell(), pairs)
            decode(case, meta, stream.read(block_size(case, meta)))
        if index.read(1) or stream.read(1) or fingerprint.hexdigest() != expected:
            raise ValueError("Unexpected replay data or fingerprint mismatch")


def validate(path):
    with _contents(path) as (files, archive):
        return _validate(files, archive)


def _validate(files, archive):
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
    generated = (*MODEL_FIELDS, "results_sha256", "run_sha256", "replay_sha256")
    _metadata({k: v for k, v in submission.items() if k not in generated})
    scoring_rows, rows = tee(_rows(data))
    metrics = score(run, scoring_rows)
    if canonical(metrics) != canonical(parse(files["metrics.json"])):
        raise ValueError("Submitted metrics differ from recomputed results")
    _verify_replay(archive, run, rows, submission.get("replay_sha256"))
    return dict(submission=submission, environment=env, metrics=metrics, **_summary(metrics))


def rank(archives, view="overall"):
    """Rank cold starts separately from runs that reuse a policy across episodes."""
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
        board = checked["mode"]
        if checked.get("async_settings", {}).get("reset") == "new_process":
            board += "_new_process"
        configs = models.setdefault((board, team, model), {})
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
