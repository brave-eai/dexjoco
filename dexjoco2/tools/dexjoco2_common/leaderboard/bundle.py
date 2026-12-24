"""Pinned leaderboard resources. Loading the published suite only needs the standard library."""

import gzip
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).with_name("resources")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse(data):
    return json.loads(data, object_pairs_hook=_unique)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and not set(value).difference("0123456789abcdef")


RULES = parse((DATA / "rules.json").read_bytes())
PROTOCOL = RULES["protocol"]
HZ = RULES["physics_hz"]
CONTROL_HZ = RULES["control_hz"]


def time_limit(ticks):
    """Ceiling of max(1.5 * mean, longest), using integer physics ticks."""
    if not ticks or any(type(n) is not int or n <= 0 for n in ticks):
        raise ValueError("Expected positive integer demonstration lengths")
    denominator = 2 * len(ticks) * HZ
    numerator = max(3 * sum(ticks), 2 * len(ticks) * max(ticks))
    return (numerator + denominator - 1) // denominator


def load_fixtures(catalog):
    fixtures = parse(gzip.decompress((DATA / "fixtures.json.gz").read_bytes()))
    if fixtures.keys() != catalog["tasks"].keys():
        raise ValueError("Unexpected initialization fixture set")
    for task, fixture in fixtures.items():
        if digest(fixture) != catalog["tasks"][task]["fixture_sha256"]:
            raise ValueError(f"{task}: initialization fixture mismatch")
    return fixtures


def load_catalog():
    catalog = parse((DATA / "catalog.json").read_bytes())
    variants = parse((DATA / "instructions.json").read_bytes())
    tasks = catalog["tasks"]
    if len(tasks) != 18 or tasks.keys() != variants.keys():
        raise ValueError("Expected the same 18 tasks in the catalog and instruction bank")
    for name, task in tasks.items():
        ticks = task["human_ticks"]
        if len(ticks) != 100 or task["limit_s"] != time_limit(ticks):
            raise ValueError(f"{name}: invalid human timing reference")
        texts = [task["instruction"], *variants[name]]
        if (len(texts) != 11 or any(not isinstance(s, str) or not s.strip() for s in texts)
                or len({s.strip().casefold() for s in texts}) != 11):
            raise ValueError(f"{name}: expected a canonical instruction and ten distinct variants")
        task["variants"] = variants[name]
    fingerprint = digest([RULES, catalog])
    if fingerprint != (DATA / "suite.sha256").read_text().strip():
        raise ValueError("Leaderboard rules or catalog differ from the pinned fingerprint.")
    return catalog, fingerprint
