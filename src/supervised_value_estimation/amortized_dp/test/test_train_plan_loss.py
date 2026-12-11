import json
import math

import pytest
import torch

from src.supervised_value_estimation.amortized_dp import bushy, soft_dp
from src.supervised_value_estimation.amortized_dp.latency_rank import latency_pairs, pair_loss
from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import query_loss

DEVICE = "cpu"
CHAIN4 = [0b0010, 0b0101, 0b1010, 0b0100]          # patterns 0-1-2-3 in a chain


def _family(counts):
    s = soft_dp.SubsetStructure(CHAIN4, DEVICE, family=list(counts))
    return s, s.masks.tolist()


def _estimates(masks, values):
    return torch.tensor([values.get(m, 0.0) for m in masks], dtype=torch.float32, requires_grad=True)


def test_empty_subset_with_negative_estimate_has_no_l1():
    counts = {0b0011: 0, 0b0111: 0, 0b1111: 0}
    family = _family(counts)
    est = _estimates(family[1], {0b0011: -2.0, 0b0111: -0.5, 0b1111: -1.0})
    l1, n, _, _ = query_loss(est, None, family, counts, 0.5, DEVICE, bound=10)
    assert n == 3 and float(l1) == 0.0


def test_empty_subset_with_positive_estimate_is_penalised():
    counts = {0b0011: 0, 0b0111: 0, 0b1111: 0}
    family = _family(counts)
    est = _estimates(family[1], {0b0011: 1.5})
    l1, _, _, _ = query_loss(est, None, family, counts, 0.5, DEVICE, bound=10)
    assert math.isclose(float(l1), 1.5, rel_tol=1e-6)


def test_failed_count_is_right_censored():
    counts = {0b0011: 100, 0b0111: None, 0b1111: 50}
    family = _family(counts)
    bound = 1000
    above = _estimates(family[1], {0b0011: math.log1p(100), 0b0111: 9.0, 0b1111: math.log1p(50)})
    below = _estimates(family[1], {0b0011: math.log1p(100), 0b0111: 2.0, 0b1111: math.log1p(50)})
    l1_above, _, _, _ = query_loss(above, None, family, counts, 0.5, DEVICE, bound)
    l1_below, _, _, _ = query_loss(below, None, family, counts, 0.5, DEVICE, bound)
    assert float(l1_above) < 1e-5
    assert math.isclose(float(l1_below), math.log1p(bound) - 2.0, rel_tol=1e-5)
    # an explicit lower bound (an imputed count) replaces the query's bound
    l1_fv, _, _, _ = query_loss(below, None, family, counts, 0.5, DEVICE, bound, failed_values={0b0111: 20})
    assert math.isclose(float(l1_fv), math.log1p(20) - 2.0, rel_tol=1e-5)


def test_plan_loss_ignores_negative_estimates_and_has_gradient():
    counts = {0b0011: 10, 0b0110: 1000, 0b1100: 10, 0b0111: 50, 0b1110: 2000, 0b1111: 40}
    family = _family(counts)
    est = _estimates(family[1], {0b0011: -3.0, 0b0110: 5.0, 0b1100: 2.0, 0b0111: 3.0, 0b1110: 6.0, 0b1111: 3.0})
    _, _, plan, floor = query_loss(est, None, family, counts, 0.5, DEVICE, bound=10_000)
    assert plan is not None and float(plan) >= floor - 1e-6
    plan.backward()
    g = est.grad
    assert torch.isfinite(g).all() and float(g.abs().sum()) > 0
    assert float(g[family[1].index(0b0011)]) == 0.0        # clamped below 0: no plan gradient (and no L1 here)


# --- Stage 2: plan_log_prob, latency pairs -----------------------------------------------------------------------
STAR4 = [0b1110, 0b0001, 0b0001, 0b0001]           # pattern 0 joins 1, 2, 3
CYCLE4 = [0b1010, 0b0101, 0b1010, 0b0101]          # 0-1-2-3-0


def _all_trees(mask, nb):
    """Every bushy tree over the connected set `mask` whose joins are between connected, adjacent parts."""
    bits = [i for i in range(len(nb)) if mask >> i & 1]
    if len(bits) == 1:
        return [bits[0]]
    allowed = soft_dp.connected_masks(nb, DEVICE)
    out, low = [], mask & -mask
    sub = (mask - 1) & mask
    while sub:
        if sub & low and allowed[sub] and allowed[mask ^ sub]:
            out += [(a, b) for a in _all_trees(sub, nb) for b in _all_trees(mask ^ sub, nb)]
        sub = (sub - 1) & mask
    return out


@pytest.mark.parametrize("nb", [CHAIN4, STAR4, CYCLE4])
@pytest.mark.parametrize("tau", [0.25, 1.0])
def test_plan_log_prob_sums_to_one_and_has_gradient(nb, tau):
    s = soft_dp.SubsetStructure(nb, DEVICE)
    torch.manual_seed(0)
    logcard = (torch.rand(len(s), dtype=torch.float64) * 8).requires_grad_()
    _, log_p = soft_dp.soft_dp(s, logcard, tau)
    trees = _all_trees(15, nb)
    assert len({json.dumps(bushy.canonical(t)) for t in trees}) == len(trees)
    lps = torch.stack([soft_dp.plan_log_prob(s, log_p, t) for t in trees])
    assert abs(float(torch.exp(lps).sum()) - 1.0) < 1e-5
    lps[0].backward()
    assert float(logcard.grad.abs().sum()) > 0


def test_plan_log_prob_outside_family_is_minus_inf():
    s = soft_dp.SubsetStructure(CHAIN4, DEVICE, family=[0b0011, 0b0111, 0b1111])
    _, log_p = soft_dp.soft_dp(s, torch.ones(len(s)), 0.5)
    assert math.isclose(float(soft_dp.plan_log_prob(s, log_p, (((0, 1), 2), 3))), 0.0, abs_tol=1e-6)
    assert float(soft_dp.plan_log_prob(s, log_p, ((0, 1), (2, 3)))) == float("-inf")


def test_latency_pair_filter():
    plans = {"a": ([1.0], False), "b": ([1.2], False), "c": ([1.3], False), "d": ([30.0], True),
             "e": ([0.05, 0.05, 0.05], False), "f": ([0.10], False), "g": ([0.07, 0.07, 0.07], False)}
    pairs, repeat = latency_pairs(plans)
    got = {(f, s): w for f, s, w in pairs}
    assert ("a", "b") not in got                       # ratio 1.2 < 1.25
    assert ("a", "c") in got and math.isclose(got[("a", "c")], math.log(1.3))
    assert all(got[(f, "d")] == 3.0 for f in "abcefg")   # finished vs timed out
    assert ("e", "g") not in got                       # ratio 1.4 but gap 20 ms < 30 ms
    assert ("e", "f") not in got and repeat == {"f"}   # 50 ms gap below 0.2 s: f needs 3 runs
    assert all(w <= 3.0 for w in got.values())


def test_pair_loss_prefers_fast_plan():
    w = torch.tensor([1.0, 3.0])
    good = pair_loss(torch.tensor([0.0, 0.0]), torch.tensor([-5.0, -5.0]), w)
    bad = pair_loss(torch.tensor([-5.0, -5.0]), torch.tensor([0.0, 0.0]), w)
    assert float(good) < float(bad)
    assert float(good) > 0                              # label smoothing: never exactly 0


def test_latency_pairs_short_timeout_is_a_lower_bound():
    plans = {"a": ([1.0], False), "b": ([2.0], True), "c": ([1.1], True), "d": ([], True)}
    got = {(f, s): w for f, s, w in latency_pairs(plans)[0]}
    assert math.isclose(got[("a", "b")], math.log(2.0))   # cut off at 2 s: at least 2x slower
    assert ("a", "c") not in got                          # cut off at 1.1 s: ratio not proven
    assert got[("a", "d")] == 3.0                         # no timeout given: the cap
