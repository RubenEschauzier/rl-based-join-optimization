import itertools
import random

import numpy as np
import pytest

from src.supervised_value_estimation.amortized_dp import cardinality_bounds as cb
from src.baselines.enumeration import connected_subgraphs


def _graph(seed, n_ent=40, n_pred=4, n_triples=300):
    rng = np.random.default_rng(seed)
    # skewed: a few hubs per predicate
    w = rng.pareto(1.2, n_ent) + 0.05
    w /= w.sum()
    t = {(int(rng.choice(n_ent, p=w)), int(rng.integers(n_pred)), int(rng.choice(n_ent, p=w))) for _ in range(n_triples)}
    s, p, o = map(np.array, zip(*sorted(t)))
    return s, p, o


def _names(n_pred):
    return [f"<p{i}>" for i in range(n_pred)]


def _query(rng, n_pat, n_pred, n_ent, n_var):
    pats = []
    while len(pats) < n_pat:
        vs = [f"?v{rng.randrange(n_var)}" for _ in range(2)]
        if rng.random() < 0.25:
            vs[rng.randrange(2)] = f"<e{rng.randrange(n_ent)}>"
        p = f"{vs[0]} <p{rng.randrange(n_pred)}> {vs[1]} ."
        if p not in pats:
            pats.append(p)
    return pats


def _neighbours(pats):
    vs = [{t for t in p.rstrip(" .").split()[::2] if t.startswith("?")} for p in pats]
    return [sum(1 << j for j in range(len(pats)) if j != i and vs[i] & vs[j]) for i in range(len(pats))]


def _count(pats, triples):
    """Brute-force number of solution mappings (set semantics)."""
    sols = [{}]
    for p in pats:
        a, pr, b = p.rstrip(" .").split()
        pid = int(pr[2:-1])
        new = []
        for sol in sols:
            for (s, q, o) in triples:
                if q != pid:
                    continue
                cur = dict(sol)
                ok = True
                for term, val in ((a, s), (b, o)):
                    if term.startswith("?"):
                        if cur.setdefault(term, val) != val:
                            ok = False
                    elif int(term[2:-1]) != val:
                        ok = False
                if ok:
                    new.append(cur)
        sols = new
    return len({tuple(sorted(s.items())) for s in sols})


@pytest.mark.parametrize("seed", range(6))
def test_bounds_are_sound_and_seq_is_tighter(seed):
    s, p, o = _graph(seed)
    triples = list(zip(s.tolist(), p.tolist(), o.tolist()))
    stats = cb.DegreeStats.from_triples(s, p, o, _names(4), breakpoints=6)   # coarse: exercises interpolation
    rng = random.Random(seed)
    for _ in range(8):
        pats = _query(rng, rng.randint(2, 5), 4, 40, 4)
        nb = _neighbours(pats)
        hood = [m for m in connected_subgraphs(len(pats), nb)]
        if (1 << len(pats)) - 1 not in hood:
            continue
        sizes = [_count([q], triples) for q in pats]
        bl = cb.bounds(pats, sizes, hood, stats, "linf")
        bs = cb.bounds(pats, sizes, hood, stats, "seq")
        for m in hood:
            sub = [pats[i] for i in range(len(pats)) if m >> i & 1]
            true = _count(sub, triples)
            assert bs[m] >= true - 1e-9, (sub, true, bs[m])
            assert bl[m] >= true - 1e-9, (sub, true, bl[m])
            assert bs[m] <= bl[m] * (1 + 1e-9) + 1e-9


def test_prefix_ub_dominates_exact_prefix():
    s, p, o = _graph(3, n_triples=500)
    full = cb.DegreeStats.from_triples(s, p, o, _names(4), breakpoints=10_000)
    coarse = cb.DegreeStats.from_triples(s, p, o, _names(4), breakpoints=4)
    for seq in range(8):
        for x in np.linspace(0, 45, 91):
            assert coarse.prefix_ub(seq, x) >= full.prefix_ub(seq, x) - 1e-9
    # full resolution is exact at integers
    deg = np.sort(np.bincount(s[p == 0]))[::-1]
    deg = deg[deg > 0]
    for k in range(len(deg) + 2):
        assert full.prefix_ub(0, k) == pytest.approx(deg[:k].sum())


def test_save_load(tmp_path):
    s, p, o = _graph(1)
    st = cb.DegreeStats.from_triples(s, p, o, _names(4))
    st.save(tmp_path / "d.npz")
    st2 = cb.DegreeStats.load(tmp_path / "d.npz")
    assert st2.names == st.names
    for seq in range(8):
        for x in (0.5, 3, 17.2, 100):
            assert st2.prefix_ub(seq, x) == st.prefix_ub(seq, x)
