"""p-error as FICE reports it (arXiv 2607.28311, appendix H; after Han et al., PVLDB 15(4)):

    p-error = C_out(chosen plan) / C_out(best plan),  C_out = sum of the results of all joins, true cardinalities

The final result counts, single patterns cost nothing, and the best plan is over all bushy plans without cross products.
The chosen plan's C_out comes from the true counts, or from its execution when a count is missing. The best plan needs
the counts of every connected sub-query. One whose count timed out is left out of the search for the best plan (it is
nearly always large); such queries are marked, so results can be given without them too. Every sub-query counts as at
least 1 row, as in FICE's code.
"""
import json

import numpy as np


def rows(counts, m):
    v = counts.get(m)
    return None if v is None else max(float(v), 1.0)


def best_cout(q, counts):
    """-> (lowest C_out, number of timed-out counts); None if a sub-query was never counted or no plan is left."""
    from src.baselines.enumeration import csg_cmp_pairs
    subqueries = q.subqueries()
    if any(m not in counts for m in subqueries):
        return None
    best = {1 << i: 0.0 for i in range(q.n)}
    for a, b in csg_cmp_pairs(q.n, q.nb):
        size = rows(counts, a | b)
        if size is not None and a in best and b in best:
            best[a | b] = min(best.get(a | b, np.inf), best[a] + best[b] + size)
    if q.full not in best:
        return None
    return best[q.full], sum(counts[m] is None for m in subqueries)


def plan_cout(tree, counts, executed=None):
    """tree: JSON, or "native" (only from its execution)."""
    from src.supervised_value_estimation.amortized_dp import bushy
    if tree != "native":
        sizes = [rows(counts, m) for m in bushy.internal_masks(bushy.from_json(json.loads(tree)))]
        if None not in sizes:
            return sum(sizes)
    return None if executed is None else max(float(executed), 1.0)


def p_error(cout, best):
    return None if cout is None else cout / best


def summary(errors):
    if not errors:
        return "0 queries"
    e = np.maximum(np.array(errors), 1.0)
    return (f"{len(e)} queries: geomean {np.exp(np.mean(np.log(e))):.3f}, p50 {np.quantile(e, .5):.2f}, "
            f"p90 {np.quantile(e, .9):.2f}, p99 {np.quantile(e, .99):.2f}, max {e.max():.4g}")
