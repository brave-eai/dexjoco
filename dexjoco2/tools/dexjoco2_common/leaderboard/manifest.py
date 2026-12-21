"""Deterministic paired leaderboard cases. Only the evaluator sees this manifest."""

from dataclasses import dataclass

from .bundle import HZ, RULES, PROTOCOL, canonical, digest, load_catalog, parse

PUBLIC = tuple(RULES["public_seeds"])
PAIRS = RULES["pairs_per_seed"]
CONDITIONS = tuple(RULES["conditions"])


@dataclass(frozen=True)
class Suite:
    """Private verification uses separately supplied seeds, never the public namespace."""

    seeds: tuple[int, ...] = PUBLIC

    def __post_init__(self):
        if (not isinstance(self.seeds, tuple) or len(self.seeds) != len(PUBLIC)
                or any(type(s) is not int or not 0 <= s < 2**32 for s in self.seeds)
                or len(set(self.seeds)) != len(self.seeds)
                or (self.seeds != PUBLIC and set(self.seeds).intersection(PUBLIC))):
            raise ValueError("Use the public suite or three distinct non-public uint32 seeds")

    @property
    def name(self):
        return "public" if self.seeds == PUBLIC else "private-" + digest(self.seeds)[:16]

    @classmethod
    def from_file(cls, path):
        if path is None:
            return cls()
        seeds = parse(path.read_bytes())
        if not isinstance(seeds, list) or seeds == list(PUBLIC):
            raise ValueError("Expected a private seed array")
        return cls(tuple(seeds))


def _seed(*parts):
    return int(digest([PROTOCOL, RULES["generator"], *parts])[:8], 16)


def _pairs(name, suite):
    """Assign the shuffled ten-item cycle to three independently permuted blocks."""
    key = (suite.name, name)
    cycle = sorted(range(1, 11), key=lambda i: _seed("cycle", *key, i))
    for block, seed in enumerate(suite.seeds):
        language = [_seed("language", *key, seed, i) for i in range(PAIRS)]
        order = sorted(range(PAIRS), key=language.__getitem__)
        variants = {i: cycle[(block * PAIRS + j) % len(cycle)] for j, i in enumerate(order)}
        for i in range(PAIRS):
            yield seed, i, language[i], variants[i]


def manifest(mode, *, suite=Suite(), tasks=None, shard=0, shards=1):
    """Shards own whole pairs. Subsets use the same case identities as a full run."""
    catalog, fingerprint = load_catalog()
    table = catalog["tasks"]
    selected = tuple(table if tasks is None else tasks)
    if not selected or len(set(selected)) != len(selected) or set(selected) - table.keys():
        raise ValueError("Select one or more distinct leaderboard tasks")
    if mode not in RULES["modes"] or not 0 <= shard < shards:
        raise ValueError("Invalid execution mode or shard")
    for name in selected:
        task = table[name]
        for seed, i, language, variant in _pairs(name, suite):
            key = (suite.name, name, seed, i)
            if _seed("shard", *key) % shards != shard:
                continue
            pair = f"{PROTOCOL}/{suite.name}/{name}/{seed}/{i:02d}"
            for condition in CONDITIONS:
                randomized = condition == "randomized"
                yield {
                    "protocol": PROTOCOL, "suite_sha256": fingerprint, "suite": suite.name,
                    "mode": mode, "pair_id": pair, "episode_id": f"{pair}/{condition}/{mode}",
                    "task": name, "seed": seed, "pair_index": i, "condition": condition,
                    "physics_seed": _seed("physics", *key), "policy_seed": _seed("policy", *key),
                    "visual_seed": _seed("visual", *key) if randomized else None,
                    "language_seed": language if randomized else None,
                    "instruction_id": variant if randomized else 0,
                    "instruction": task["variants"][variant - 1] if randomized else task["instruction"],
                    "initialization": RULES["initialization"], "fixture_sha256": task["fixture_sha256"],
                    "operation_mode": task["operation_mode"], "cameras": list(task["cameras"]),
                    "limit_ticks": HZ * task["limit_s"],
                }


def expected_cases(mode, suite):
    return {row["episode_id"]: row for row in manifest(mode, suite=suite)}


def match_cases(rows, mode, suite):
    """Join untrusted, unordered rows to the complete official set exactly once."""
    remaining = expected_cases(mode, suite)
    for row in rows:
        key = row.get("episode_id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in remaining:
            raise ValueError(f"Unexpected or duplicate episode: {key!r}")
        yield row, remaining.pop(key)
    if remaining:
        raise ValueError(f"Missing {len(remaining)} episodes, including {next(iter(remaining))}")


def validate_manifest(rows, mode, *, suite=Suite()):
    for row, case in match_cases(rows, mode, suite):
        if canonical(row) != canonical(case):
            raise ValueError(f"Modified case: {case['episode_id']}")
