import math
import random

import pytest

import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb
from src.supervised_value_estimation.amortized_dp import bushy, search_ladder as sl
from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import neighbour_masks_of


def random_query(n, rng):
    """A connected BGP of n patterns: each new pattern shares a variable with an earlier one (random shapes)."""
    pats, nv = [], 1
    for i in range(n):
        a = f"?v{rng.randrange(nv)}" if i else "?v0"
        if rng.random() < 0.5 or nv < 2:
            b = f"?v{nv}"
            nv += 1
        else:
            b = f"?v{rng.randrange(nv)}"
        pats.append(f"{a} <http://p/{i}> {b} .")
    return pats


def random_ctx(n, rng):
    pats = random_query(n, rng)
    nb = neighbour_masks_of(pats)
    sizes = [int(10 ** rng.uniform(0, 7.5)) for _ in range(n)]
    cards = {m: 10 ** rng.uniform(0, 8) for m in sl.connected_masks(n, nb) if m & (m - 1)}
    return sl.CardCtx(pats, nb, sizes, cards)


def brute_force(c):
    best = [math.inf]

    def rec(forest, trees):
        if len(forest) == 1:
            best[0] = min(best[0], float(pb.tree_cost(c, trees[forest[0]])[0]))
            return
        for x, y in bushy.candidate_merges(forest, c.nb):
            t = dict(trees)
            t[x | y] = (t.pop(x), t.pop(y))
            rec(tuple(sorted([m for m in forest if m not in (x, y)] + [x | y])), t)
    rec(tuple(1 << i for i in range(c.n)), {1 << i: i for i in range(c.n)})
    return best[0]


@pytest.mark.parametrize("cost", ["yago", "watdiv"])
def test_dp_matches_brute_force(cost):
    sl.set_cost(cost)
    rng = random.Random(0)
    for _ in range(40):
        c = random_ctx(rng.randint(2, 6), rng)
        v, tree = sl.exact_dp(c)
        assert v == pytest.approx(brute_force(c), rel=1e-9)
        assert float(pb.tree_cost(c, tree)[0]) == pytest.approx(v, rel=1e-9)


def test_dp_lower_bounds_the_ladder():
    sl.set_cost("yago")
    rng = random.Random(1)
    for _ in range(20):
        c = random_ctx(rng.randint(4, 10), rng)
        r = sl.ladder(c, [2, 8], dp_max_csg=10 ** 6, dp_budget_s=None)
        assert r["dp_status"] == "ok"
        for name, v in r["cost"].items():
            assert r["cost"]["dp"] <= v * (1 + 1e-9), name


def test_shape():
    star = ["?x <p1> ?a .", "?x <p2> ?b .", "?x <p3> <c> ."]
    chain = ["?a <p1> ?b .", "?b <p2> ?c .", "?c <p3> <c> ."]
    tree = ["?a <p1> ?b .", "?b <p2> ?c .", "?b <p3> ?d .", "?d <p4> ?e .", "?a <p5> ?f ."]
    cyc = ["?a <p1> ?b .", "?b <p2> ?c .", "?c <p3> ?a ."]
    assert [sl.shape(q) for q in (star, chain, tree, cyc)] == ["star", "chain", "tree", "cyclic"]


def test_fully_counted():
    pats = ["?a <p1> ?b .", "?b <p2> ?c .", "?c <p3> ?d ."]
    q = type("Q", (), {"n": 3, "neighbour_masks": neighbour_masks_of(pats), "patterns": pats})()
    assert sorted(sl.multi_masks(q)) == [0b011, 0b110, 0b111]
    assert sl.fully_counted(q, {0b011: 5.0, 0b110: None, 0b111: 2.0})
    assert not sl.fully_counted(q, {0b011: 5.0, 0b111: 2.0})
