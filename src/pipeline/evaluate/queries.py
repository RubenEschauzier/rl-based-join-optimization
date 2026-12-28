"""The fixed block of queries that every method plans: sampled once from a split, with exact single-pattern counts.

Patterns are in ProcessQuery.deconstruct_to_triple_pattern order, as in labels/: bit i of a sub-query's mask is
pattern i of that order. Kept and failed queries are two blocks, planned and reported separately.
"""
import json
import random
from pathlib import Path

from src.baselines.enumeration import connected_subgraphs


def term_variables(pattern):
    """The variables of a pattern, from its terms: a literal may contain a question mark."""
    s, p, o = pattern.split(" ", 2)
    o = o[:-2] if o.endswith(" .") else o
    return [t for t in (s, p, o) if t.startswith("?")]


class Query:
    def __init__(self, key, patterns, sizes):
        self.key, self.patterns, self.sizes, self.n = key, list(patterns), list(sizes), len(patterns)
        names = {}
        self.vm = [sum({1 << names.setdefault(v, len(names)) for v in term_variables(p)}) for p in self.patterns]
        self.nb = [sum(1 << j for j in range(self.n) if j != i and self.vm[i] & self.vm[j]) for i in range(self.n)]
        self.full = (1 << self.n) - 1

    def subqueries(self):
        """The connected sub-queries of 2+ patterns."""
        return [m for m in connected_subgraphs(self.n, self.nb) if m & (m - 1)]


def sample(directory, n, seed, counts):
    """n random distinct queries of 2+ patterns from a split's raw/ directory, as JSON records."""
    from src.datastructures.query import ProcessQuery
    files = sorted(Path(directory).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no queries in {directory}")
    keys = list(dict.fromkeys(r["query"] for f in files for r in json.loads(f.read_text())))
    random.Random(seed).shuffle(keys)
    out, missing = [], []
    for key in keys:
        if len(out) == n:
            break
        patterns = ProcessQuery.deconstruct_to_triple_pattern(key)[0]
        if len(patterns) < 2:
            continue
        missing += [p for p in patterns if p not in counts]
        out.append({"key": key, "patterns": patterns, "sizes": [counts.get(p) for p in patterns]})
    if missing:
        raise KeyError(f"{len(missing)} patterns without a count in stats/tp_cardinalities.json, e.g. {missing[0]}")
    return out


def split_directory(root, split, block):
    return Path(root) / "splits" / ("failed" if block == "failed" else "") / f"dataset_{split}" / "raw"


def load_block(path):
    return [Query(r["key"], r["patterns"], r["sizes"]) for r in json.loads(Path(path).read_text())]
