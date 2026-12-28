"""Estimates on demand: a planner asks for sub-queries, the estimator is called for those without an estimate yet.

An estimator has `id` (the model behind it) and `estimate([(key, patterns, masks)]) -> [[rows or None]]`; optionally
`ms`, its own time for the last call.
"""
import json
import math
from pathlib import Path

import numpy as np

MAX_ROWS = math.expm1(40.0)            # as pivot_bandit.MAX_LOG
MISSING_ROWS = 1e6                     # a sub-query without an estimate (a count that timed out)


class NeedEstimates(Exception):
    def __init__(self, masks):
        super().__init__(f"{len(masks)} sub-queries without an estimate")
        self.masks = masks


class EstimateStore:
    """Estimates of one model on disk, a JSON line per call and query. Another model's file is refused."""

    def __init__(self, path, name):
        self.path, self.rows = Path(path), {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            text = self.path.read_bytes()
            whole = text[:text.rfind(b"\n") + 1]                    # an interrupted run may leave half a line
            if len(whole) < len(text):
                with open(self.path, "r+b") as f:
                    f.truncate(len(whole))
            lines = [json.loads(line) for line in whole.decode().splitlines()]
            if lines and lines[0]["id"] != name:
                raise ValueError(f"{path} holds estimates of {lines[0]['id']}, not of {name}")
            for r in lines[1:]:
                self.rows.setdefault(r["key"], {}).update({int(m): v for m, v in r["rows"].items()})
            if lines:
                return
        self.path.write_text(json.dumps({"id": name}) + "\n")

    def add(self, found):
        """found: [(key, {mask: rows})]"""
        with open(self.path, "a") as f:
            for key, rows in found:
                self.rows.setdefault(key, {}).update(rows)
                f.write(json.dumps({"key": key, "rows": rows}) + "\n")


class Context:
    """A query for pivot_online.BatchedPlanner, search_ladder.exact_dp and tree_cost. `fetch` takes missing estimates
    from `source(masks) -> {mask: rows}`; without a source it raises NeedEstimates."""

    def __init__(self, query, known=None, source=None):
        self.key, self.patterns, self.sizes, self.n = query.key, query.patterns, query.sizes, query.n
        self.nb, self.vm, self.full, self.source = query.nb, query.vm, query.full, source
        self.P = {1 << i: float(s) for i, s in enumerate(query.sizes)}
        self.missing = set()
        self._add(known or {})

    def _add(self, rows):
        for m, v in rows.items():
            if not m & (m - 1):                                      # single patterns: always their exact count
                continue
            if v is None or not math.isfinite(v):
                self.missing.add(m)
                v = MISSING_ROWS
            self.P[m] = min(max(float(v), 0.0), MAX_ROWS)

    @property
    def R(self):
        return {m: np.array([v]) for m, v in self.P.items()}

    def fetch(self, masks):
        todo = list(dict.fromkeys(m for m in masks if m not in self.P))
        if not todo:
            return
        if self.source is None:
            raise NeedEstimates(todo)
        self._add(self.source(todo))


def ask(estimator, wanted):
    """wanted [(query, masks)] -> [{mask: rows}], checked for completeness."""
    answers = estimator.estimate([(q.key, q.patterns, list(masks)) for q, masks in wanted])
    if len(answers) != len(wanted) or any(len(a) != len(m) for a, (_, m) in zip(answers, wanted)):
        raise RuntimeError(f"{estimator.id}: the number of estimates differs from the number of sub-queries asked")
    return [dict(zip(masks, map(lambda v: None if v is None else float(v), a))) for a, (_, masks) in zip(answers, wanted)]


class TrueCounts:
    """Exact counts from QLever as an estimator; None for a count that timed out."""

    def __init__(self, endpoints, timeout_s=15):
        self.endpoints, self.timeout_s, self.id = endpoints, timeout_s, f"true counts, {timeout_s} s"

    def estimate(self, batch):
        from src.supervised_value_estimation.amortized_dp.online import true_cardinalities as tc
        tasks = [((i, m), tc.count_query(patterns, m)) for i, (_, patterns, masks) in enumerate(batch) for m in masks]
        rows = tc.count_subsets(tasks, self.endpoints, self.timeout_s)
        return [[rows[i, m] for m in masks] for i, (_, _, masks) in enumerate(batch)]
