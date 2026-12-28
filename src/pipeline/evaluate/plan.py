"""Plans of every query under one method's estimates, with the planners shared by all methods.

greedy, beam-<k> and dp (exact, bushy, no cross products), all on QLever's cost. Estimates are asked for as the
planners need them and stored, so a rerun, another beam width or other cost weights only ask what is new. dp needs
every connected sub-query: queries with more than `dp_max` of them get no dp plan.

Two ways to ask, with the same plans as result:
  direct   one query at a time, a call per planner step
  rounds   for estimators that are slow to start (G-CARE loads its graph every call): all queries advance to their next
           missing estimates, and one call answers them together. A planner that misses estimates starts over with them.
"""
import time

import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb
from src.pipeline.evaluate.estimates import Context, NeedEstimates, ask


def run_planner(name, c):
    """-> (estimated cost, tree)"""
    from src.supervised_value_estimation.amortized_dp import search_ladder
    from src.supervised_value_estimation.amortized_dp.online.pivot_online import BatchedPlanner
    if name == "dp":
        return search_ladder.exact_dp(c)
    p = BatchedPlanner(c)
    state = p.greedy(p.start()) if name == "greedy" else p.beam(int(name.removeprefix("beam-")))[0]
    return state[0], state[2][c.full]


def plan_query(q, c, planners, dp_max):
    from src.supervised_value_estimation.amortized_dp.search_ladder import canon
    out = {"key": q.key, "n": q.n, "patterns": q.patterns, "cost": {}, "tree": {}}
    if "dp" in planners:
        subqueries = q.subqueries()
        out["subqueries"] = len(subqueries)
        if len(subqueries) <= dp_max:
            c.fetch(subqueries)
        else:
            planners = [p for p in planners if p != "dp"]
    for name in planners:
        cost, tree = run_planner(name, c)
        out["cost"][name], out["tree"][name] = float(cost), canon(tree)
    out["missing"] = len(c.missing)
    return out


def plan_direct(queries, estimator, store, planners, dp_max):
    for q in queries:
        def source(masks):
            rows = ask(estimator, [(q, masks)])[0]
            store.add([(q.key, rows)])
            return rows
        yield plan_query(q, Context(q, store.rows.get(q.key), source), planners, dp_max)


def chunks(wanted, size):
    """Splits [(query, masks)] into calls of about `size` sub-queries: each is stored when it returns."""
    part, n = [], 0
    for q, masks in wanted:
        part.append((q, masks))
        n += len(masks)
        if n >= size:
            yield part
            part, n = [], 0
    if part:
        yield part


def plan_rounds(queries, estimator, store, planners, dp_max, chunk=20000, log=print):
    waiting, number = list(queries), 0
    while waiting:
        wanted = []
        for q in waiting:
            try:
                yield plan_query(q, Context(q, store.rows.get(q.key)), planners, dp_max)
            except NeedEstimates as need:
                wanted.append((q, need.masks))
        if wanted:
            number += 1
            log(f"round {number}: {len(wanted)} queries, {sum(len(m) for _, m in wanted)} sub-queries")
            for part in chunks(wanted, chunk):
                store.add([(q.key, rows) for (q, _), rows in zip(part, ask(estimator, part))])
        waiting = [q for q, _ in wanted]


def set_cost(weights):
    from src.supervised_value_estimation.amortized_dp.search_ladder import set_cost as ladder_cost
    return ladder_cost(weights)


def time_query(q, estimator, planner):
    """Planning one query from nothing: no stored estimates, one call per planner step. The estimator's part is its own
    time (`ms`) when it reports it; a worker's protocol counts for neither part."""
    calls = []

    def source(masks):
        start = time.perf_counter()
        rows = ask(estimator, [(q, masks)])[0]
        wall = 1e3 * (time.perf_counter() - start)
        own = getattr(estimator, "ms", None)
        calls.append((len(masks), wall if own is None else own, wall))
        return rows
    start = time.perf_counter()
    c = Context(q, source=source)
    if planner == "dp":
        c.fetch(q.subqueries())
    run_planner(planner, c)
    total = 1e3 * (time.perf_counter() - start)
    search, estimate = total - sum(w for _, _, w in calls), sum(ms for _, ms, _ in calls)
    return {"key": q.key, "n": q.n, "planner": planner, "total_ms": search + estimate, "search_ms": search,
            "estimate_ms": estimate, "calls": [[k, ms] for k, ms, _ in calls]}
