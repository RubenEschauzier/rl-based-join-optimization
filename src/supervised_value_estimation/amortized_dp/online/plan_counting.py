"""Counting a plan's joins with ONE forced execution, and a per-query timeout tightened on successful executions.

PlanTask: the plan is executed forced (COUNT(*) over runtime_tree.bushy_sparql, application/qlever-results+json) and
every join's result size is read from QLever's runtime tree (runtime_tree.parse_bushy_execution). Checked on
2026-11-20 (work: runtime_count_check.py, 583 executed validation plans against the count memo): 4,924 of 4,961 join
sizes equal the true count; 36 joins were "optimized out" (QLever skips an operand whose sibling is empty: no rows,
counted as subsets instead), and one lazily materialized join reported 1.03e9 rows for 1.10e9 (its consumer stopped
early; a lazily materialized size is a lower bound, nearly always exact). One execution costs about a tenth of the
endpoint time per count of counting each subset on its own.
A failed execution (memory, timeout) still reports the joins it completed (strict: status completed); its other
joins are counted as subsets (the fallback, merge_plan_result), so only a join that fails both ways stays failed.
QLever's single cached result is evicted before each execution (true_cardinalities.eviction_query), so the measured
time is never a cache hit.

QueryTimeouts: per query, the timeout of its next executions is min(default_s, max(min_s, multiplier x the fastest
SUCCESSFUL execution of the query so far)); a failed execution never tightens it (as train_online._timeout for
latencies). A plan slower than `multiplier` x the best plan of its query is known to be worse than it without
running it to the end.
"""
from __future__ import annotations

import math
import time

from src.supervised_value_estimation.amortized_dp import bushy
from src.supervised_value_estimation.amortized_dp.online.runtime_tree import bushy_sparql, parse_bushy_execution

HEADERS = {"Accept": "application/qlever-results+json", "Content-Type": "application/sparql-query"}


def error_kind(status, text):
    text = text.lower()
    if "allocate" in text or "memory" in text:
        return "memory"
    if status == 429 or "timeout" in text or "timed out" in text:
        return "timeout"
    return f"http_{status}"


class PlanTask:
    """One forced execution of `tree` (bushy.Tree over `patterns`). run(...) -> {"ok", "rows" {mask: rows},
    "seconds", "timeout_s", "error", "read" {pattern index: rows its scan read (num-elements-read)}, "steps" {(operand
    mask, operand mask) smaller first: ms of that join's step (runtime_tree.parse_bushy_execution)}}; reads and steps only
    from a successful execution (a failed one stops its lazy scans early)."""

    def __init__(self, tree, patterns, timeout_s=None):
        self.tree, self.patterns = tree, list(patterns)
        self.masks = bushy.internal_masks(tree)
        self.timeout_s = timeout_s
        self.query = bushy_sparql(tree, self.patterns).replace("SELECT * WHERE", "SELECT (COUNT(*) AS ?count) WHERE", 1)

    def run(self, session, endpoint, timeout_s):
        from src.supervised_value_estimation.amortized_dp.online.true_cardinalities import eviction_query
        timeout = max(1, int(math.ceil(self.timeout_s if self.timeout_s is not None else timeout_s)))
        dummies = session.__dict__.setdefault("_eviction_dummy", {})
        if endpoint not in dummies:
            dummies[endpoint] = eviction_query(session, endpoint)
        session.post(endpoint, data=dummies[endpoint], timeout=60,
                     headers={**HEADERS, "Accept": "application/sparql-results+json"}).raise_for_status()
        start = time.perf_counter()
        response = session.post(endpoint, params={"timeout": f"{timeout}s"}, data=self.query, headers=HEADERS,
                                timeout=timeout + 60)
        seconds = time.perf_counter() - start
        ok = response.status_code == 200
        try:
            body = response.json()
        except ValueError:
            body = {}
        info = body.get("runtimeInformation") or {}
        tree = info.get("query_execution_tree", info) if isinstance(info, dict) else {}
        parsed = parse_bushy_execution(tree or {}, self.masks, self.patterns, strict=not ok) if tree else {}
        rows = parsed.get("rows", {})
        return {"ok": ok, "rows": {m: r for m, r in rows.items() if m in self.masks}, "seconds": seconds,
                "timeout_s": timeout, "error": None if ok else error_kind(response.status_code, response.text),
                "read": dict(parsed.get("scan_read", {})) if ok else {},
                "steps": dict(parsed.get("steps", {})) if ok and parsed.get("aligned") else {}}


class QueryTimeouts:
    def __init__(self, default_s, min_s=1.0, multiplier=3.0):
        self.default_s, self.min_s, self.multiplier = float(default_s), float(min_s), float(multiplier)
        self.best: dict[str, float] = {}

    def timeout(self, key):
        best = self.best.get(key)
        if best is None:
            return self.default_s
        return min(self.default_s, max(self.min_s, self.multiplier * best))

    def update(self, key, seconds, ok):
        """Records one execution; only a successful one can tighten the query's timeout."""
        if ok and seconds is not None:
            self.best[key] = min(self.best.get(key, math.inf), float(seconds))


def merge_plan_result(table, task, result):
    """Puts one execution's join sizes into a query's counts {mask: rows or None}: reported sizes overwrite unknown or
    failed entries. Returns the plan's joins that are still unknown: after a successful execution the joins QLever
    skipped (optimized out), after a failed one (or none at all) the joins it did not finish. The trainer counts
    them as subsets (QLever's own plan, the fixed count timeout): the FALLBACK, so that only a join that fails both
    ways stays failed (a censored count)."""
    rows = (result or {}).get("rows", {})
    for m, r in rows.items():
        if table.get(m) is None:
            table[m] = r
    return [m for m in task.masks if m not in rows and m not in table]


def plan_latency_keys(tree, var_masks):
    """work_function.latency_key of every join of a plan (as harvest_latency keys its step times)."""
    from src.supervised_value_estimation.amortized_dp.work_function import latency_key, mask_variables
    keys = []

    def visit(node):
        if bushy.is_leaf(node):
            return 1 << node, None
        (ma, ja), (mb, jb) = visit(node[0]), visit(node[1])
        jv = mask_variables(ma, var_masks) & mask_variables(mb, var_masks)
        keys.append(latency_key(ma, mb, ja is not None and ja != jv, jb is not None and jb != jv))
        return ma | mb, jv
    visit(tree)
    return keys


def harvest_latency(table, task, result, var_masks):
    """Puts the step times of one successful execution of task.tree into table {latency_key: [ms, ...]}: per join
    its two operands and whether each is sorted first (a join result whose join variables differ from this join's,
    work_function's sort rule). -> the number of times taken."""
    from src.supervised_value_estimation.amortized_dp.work_function import latency_key, mask_variables
    if not result or not result.get("ok") or not result.get("steps"):
        return 0
    steps, taken = result["steps"], 0

    def visit(node):
        """-> (mask, join variables of its own join or None for a pattern)."""
        if bushy.is_leaf(node):
            return 1 << node, None
        (ma, ja), (mb, jb) = visit(node[0]), visit(node[1])
        jv = mask_variables(ma, var_masks) & mask_variables(mb, var_masks)
        ms = steps.get((min(ma, mb), max(ma, mb)))
        if ms is not None:
            nonlocal taken
            table.setdefault(latency_key(ma, mb, ja is not None and ja != jv, jb is not None and jb != jv), []).append(float(ms))
            taken += 1
        return ma | mb, jv
    visit(task.tree)
    return taken


def harvest_reads(table, task, result, sizes, lazy_rows):
    """Puts a successful execution's rows read into a query's reads {(other operand mask, pattern): rows}: in a plan
    every pattern is a leaf directly under one join, so a lazily read pattern's num-elements-read is its read against
    the join's other operand (what a ReadTask of that split measures). Returns how many reads it took."""
    if not result or not result.get("ok"):
        return 0
    taken = 0
    for a, b in bushy.tree_to_merges(task.tree):
        for m, other in ((a, b), (b, a)):
            if not m & (m - 1):
                p = m.bit_length() - 1
                if sizes[p] >= lazy_rows and p in result.get("read", {}) and table.get((other, p)) is None:
                    table[(other, p)] = result["read"][p]
                    taken += 1
    return taken
