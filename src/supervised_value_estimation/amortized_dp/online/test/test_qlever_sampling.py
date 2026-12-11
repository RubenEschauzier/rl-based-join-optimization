"""Tests of the QLever-cost run additions (2026-11-23): the heuristic beam, reads from plan executions, sampled labels."""
import math
import random

from src.supervised_value_estimation.amortized_dp import bushy
from src.supervised_value_estimation.amortized_dp.online import plan_sampling
from src.supervised_value_estimation.amortized_dp.online.plan_counting import harvest_reads
from src.supervised_value_estimation.amortized_dp.work_function import (QLeverCost, heuristic_beam_plan, plan_work,
                                                                        variable_masks)

PATTERNS = ["?a <p0> ?b .", "?b <p1> ?c .", "?c <p2> ?d .", "?d <p3> ?e .", "?b <p4> ?f ."]


def neighbours(patterns):
    vs = [set(p.split()[0::2]) for p in patterns]
    return [sum(1 << j for j in range(len(patterns)) if j != i and vs[i] & vs[j]) for i in range(len(patterns))]


def random_logcards(n, rng):
    return {m: math.log1p(rng.choice([0, 3, 50, 10 ** 4, 10 ** 6, 10 ** 8]) * rng.random()) for m in range(1, 1 << n)}


def test_heuristic_with_only_result_rows_is_the_estimator_beam():
    rng = random.Random(0)
    nb = neighbours(PATTERNS)
    for _ in range(20):
        lc = random_logcards(len(PATTERNS), rng)
        sizes = [int(math.expm1(lc[1 << i])) for i in range(len(PATTERNS))]
        est = lambda ms: [lc[m] for m in ms]
        for w in (1, 8):
            ours = heuristic_beam_plan(len(PATTERNS), nb, est, sizes, variable_masks(PATTERNS), w,
                                       QLeverCost(out=1.0, read=0.0, sort=0.0, lazy_rows=10 ** 18))
            ref, _ = bushy.estimator_beam_plan(len(PATTERNS), nb, est, w)
            cost = lambda t: sum(math.expm1(lc[m]) + 1 for m in bushy.internal_masks(t))
            assert math.isclose(cost(ours), cost(ref), rel_tol=1e-9)


def test_heuristic_beam_cost_matches_plan_work():
    """The beam's chosen plan costs, by plan_work with the same estimates and analytic reads, no more than any
    enumerated left-deep alternative's when the width covers every forest (exact DP for 4 patterns)."""
    rng = random.Random(1)
    pats = PATTERNS[:4]
    nb = neighbours(pats)
    from src.supervised_value_estimation.amortized_dp.work_function import expected_rows_read
    for _ in range(10):
        lc = random_logcards(len(pats), rng)
        sizes = [int(math.expm1(lc[1 << i])) for i in range(len(pats))]
        rows = {m: (sizes[m.bit_length() - 1] if not m & (m - 1) else math.expm1(lc[m])) for m in lc}
        cost = QLeverCost(read=2.0, sort=0.5, lazy_rows=1000)

        class Reads(dict):
            def get(self, k, default=None):
                return expected_rows_read(sizes[k[1]], rows[k[0]], 31_250)
        work = lambda t: plan_work(t, rows, sizes, variable_masks(pats), Reads(), cost)[0]
        best = heuristic_beam_plan(len(pats), nb, lambda ms: [lc[m] for m in ms], sizes, variable_masks(pats), 1000, cost)
        for order in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 2, 3], [2, 1, 0, 3]):
            assert work(best) <= work(bushy.tree_from_order(order)) * (1 + 1e-9)


def test_harvest_reads_maps_each_lazy_leaf_to_its_join_partner():
    tree = ((0, 1), 2)
    task = type("T", (), {"tree": tree})()
    table = {}
    n = harvest_reads(table, task, {"ok": True, "read": {0: 500, 1: 7, 2: 900}}, [2_000_000, 10, 5_000_000], 1_000_000)
    assert n == 2 and table == {(0b010, 0): 500, (0b011, 2): 900}
    assert harvest_reads({}, task, {"ok": False, "read": {0: 1}}, [2_000_000, 10, 5_000_000], 1_000_000) == 0


def test_placement_samples_the_explosion_and_scales_the_joins_above():
    tree = ((0, 1), (2, 3))
    est = {0b0011: 1e9, 0b1100: 1e3, 0b1111: 1e10}
    size = lambda m: 1e7 if not m & (m - 1) else est[m]
    s = plan_sampling.placement(tree, size, budget=3e6, keep=1000)
    assert s and all(m & (m - 1) == 0 or m == 0b0011 for m in s)          # samplers sit below / at the big join
    assert plan_sampling.scale_of(0b1111, s) >= 1e9 / 3e6
    q = plan_sampling.sampled_sparql(tree, PATTERNS[:4], s)
    assert q.startswith("SELECT (COUNT(*) AS ?count)") and "RAND() <" in q


def test_combine_trusts_only_agreeing_repeats():
    s = {0b0011: 64}
    reps = [{"rows": {0b0011: 1000, 0b0111: 100, 0b1111: 3}}, {"rows": {0b0011: 1000, 0b0111: 120, 0b1111: 5}}]
    exact, trusted, n = plan_sampling.combine(s, reps, min_rows=10, agree=1.5)
    assert exact == {0b0011: 1000} and n == 2
    assert set(trusted) == {0b0111} and math.isclose(trusted[0b0111], math.sqrt(100 * 120) * 64)


def test_latency_keys_of_a_plan_match_its_harvested_step_times():
    from src.supervised_value_estimation.amortized_dp.online.plan_counting import harvest_latency, plan_latency_keys
    tree = ((0, 1), (2, (3, 4)))
    vm = variable_masks(PATTERNS)
    steps = {(min(a, b), max(a, b)): 10.0 * (i + 1) for i, (a, b) in enumerate(bushy.tree_to_merges(tree))}
    table = {}
    n = harvest_latency(table, type("T", (), {"tree": tree})(), {"ok": True, "steps": steps}, vm)
    assert n == 4 and set(table) == set(plan_latency_keys(tree, vm))
    assert sorted(v[0] for v in table.values()) == sorted(steps.values())
    assert harvest_latency({}, type("T", (), {"tree": tree})(), {"ok": False, "steps": steps}, vm) == 0


def test_measured_latency_replaces_the_formula_in_the_targets():
    import torch
    from src.supervised_value_estimation.amortized_dp import forest_value as fv
    from src.supervised_value_estimation.amortized_dp.online.plan_counting import plan_latency_keys
    pats = PATTERNS[:4]
    nb = neighbours(pats)
    tree = ((0, 1), (2, 3))
    counts = {m: 1000 + m for m in range(1, 16)}
    sizes = [2_000_000, 50, 3_000_000, 70]
    cost = QLeverCost(read=2.0, sort=0.5, lazy_rows=1_000_000)
    reads = {(other, p): 777 for other in range(1, 16) for p in (0, 2)}
    base = fv.build_query_data(4, nb, pats, {}, [tree], counts, 10 ** 9, sizes=sizes, reads=reads, cost=cost)
    keys = plan_latency_keys(tree, variable_masks(pats))
    lat = {k: 2.0 for k in keys}                         # cheaper than any formula cost: the stitched best plan
    part = fv.build_query_data(4, nb, pats, {}, [tree], counts, 10 ** 9, sizes=sizes, reads=reads, cost=cost, latency=lat)
    measured = ~torch.isnan(part["node_lat_true"])
    assert int(measured.sum()) == 3
    assert torch.allclose(part["node_join_true"][measured], torch.full((3,), math.log(2.0), dtype=part["node_join_true"].dtype))
    assert torch.isnan(base["node_lat_true"]).all()
    full = int(part["state_forest"][0])                  # the start forest: G = the 3 measured joins
    assert math.isclose(float(part["g_true"][full]), math.log(3 * 2.0), rel_tol=1e-6)
    assert float(base["g_true"][full]) > math.log(1000)


def test_latency_head_starts_as_the_formula():
    import torch
    from src.supervised_value_estimation.amortized_dp import forest_value as fv
    c = dict(out=1.0, read=2.81, sort=0.48, lazy_rows=1_000_000)
    a, b = fv.ForestPlanner(16, 8, 2, 1, 8, cost=c), fv.ForestPlanner(16, 8, 2, 1, 8, cost=c, latency_hidden=8)
    g = torch.Generator().manual_seed(0)
    M = 5
    args = [torch.rand(M, generator=g) * 10 for _ in range(3)] + [torch.rand(M, generator=g) > 0.5 for _ in range(2)] \
        + [torch.rand(M, generator=g) * 5 for _ in range(2)] + [torch.rand(M, generator=g) > 0.5 for _ in range(2)]
    pa, pb = torch.randn(M, 16, generator=g), torch.randn(M, 16, generator=g)
    assert torch.allclose(fv.join_cost(a, *args, pa, pb), fv.join_cost(b, *args, pa, pb))
    torch.nn.init.normal_(b.latency.mlp[-1].weight)
    swapped = [args[0], args[2], args[1], args[4], args[3], args[6], args[5], args[8], args[7]]
    assert torch.allclose(fv.join_cost(b, *args, pa, pb), fv.join_cost(b, *swapped, pb, pa), atol=1e-5)   # symmetric
