"""The generator's failed queries in the forest-value trainer (train_forest_value.py): queries whose result QLever
could not count with its own plan (memory or timeout), split like the workload (failed/dataset_{train,val,test}).

- Mixing: a share `online.failed.fraction` of each round's new queries comes from the failed training split
  (new_query_split).
- The whole query's own count (its root mask) is not sent for a failed query unless online.failed.count_root: it
  failed with QLever's plan, and a subset count is QLever's plan of that subset. Every plan of the query shares that
  count, so it is a common offset of its plans' costs (it cancels in the regret).
- Retirement (online.retire_after k, any query): a query whose counted plans ALL had a failed count (besides the
  root, which every plan shares) in k of its executions is not drawn again, neither as a revisit nor as a new query;
  it stays in the training window until it ages out (Retirement).
- Validation (online.validation.failed, reported apart from the main validation): C_out of the counted plans as in
  the main validation, and SAVED: the planner's whole plan forced (runtime_tree.bushy_sparql) and counted once,
  next to GNCE's plan (forced_tasks).
"""
from __future__ import annotations

import json

from src.supervised_value_estimation.amortized_dp import bushy
from src.supervised_value_estimation.amortized_dp.online.runtime_tree import bushy_sparql


def root_mask(n):
    return (1 << n) - 1


def new_query_split(n_new, fraction):
    """(new queries from the workload, new queries from the failed split) of a round."""
    n_failed = min(n_new, max(0, int(round(float(fraction) * n_new))))
    return n_new - n_failed, n_failed


def all_plans_failed(n, trees, counts):
    """Whether every plan in trees has a failed (None) or missing count of a join other than the whole query."""
    root = root_mask(n)
    return bool(trees) and all(any(counts.get(m) is None for m in bushy.internal_masks(t) if m != root) for t in trees)


class Retirement:
    """Queries retired after `limit` executions in which all their counted plans failed (limit 0: never)."""

    def __init__(self, limit):
        self.limit = int(limit)
        self.strikes: dict[str, int] = {}
        self.retired: set[str] = set()

    def update(self, key, n, trees, counts):
        """Records one execution of the query (its plans this round); True if it is retired now."""
        if self.limit <= 0 or key in self.retired or not all_plans_failed(n, trees, counts):
            return False
        self.strikes[key] = self.strikes.get(key, 0) + 1
        if self.strikes[key] >= self.limit:
            self.retired.add(key)
            return True
        return False

    def __contains__(self, key):
        return key in self.retired


def forced_count_query(tree, patterns):
    """COUNT(*) of the whole query with the join order of `tree` forced."""
    return bushy_sparql(tree, patterns).replace("SELECT * WHERE", "SELECT (COUNT(*) AS ?count) WHERE", 1)


def plan_id(tree):
    return json.dumps(bushy.to_json(bushy.canonical(tree)))


def forced_tasks(queries, plans, names, known):
    """Count tasks [((query key, plan id), sparql)] of the plans `names` of each query that are not in `known`
    {(query key, plan id): count or None}; a plan shared by several planners is counted once."""
    tasks = {}
    for q in queries:
        for name in names:
            tree = plans[q.key].get(name)
            if tree is None:
                continue
            task = (q.key, plan_id(tree))
            if task not in known and task not in tasks:
                tasks[task] = forced_count_query(tree, q.patterns)
    return list(tasks.items())


def saved_summary(queries, plans, names, known, reference):
    """Per planner: queries whose forced plan counted, and against `reference` (both / only it / only reference)."""
    ok = {name: {q.key: known.get((q.key, plan_id(plans[q.key][name]))) is not None for q in queries}
          for name in names if all(name in plans[q.key] for q in queries)}
    out = {}
    for name, table in ok.items():
        row = {"saved": sum(table.values()), "of": len(table)}
        if reference in ok and name != reference:
            ref = ok[reference]
            row |= {"both": sum(table[k] and ref[k] for k in table), "only_this": sum(table[k] and not ref[k] for k in table),
                    "only_reference": sum(ref[k] and not table[k] for k in table)}
        out[name] = row
    return out
