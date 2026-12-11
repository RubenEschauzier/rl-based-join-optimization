"""Stage 1 exactness: every statistic of build() against brute-force enumeration on a small graph
with a hub (degree 10+) and leaves."""
import itertools
from collections import defaultdict

import numpy as np
import pytest

from src.quotient_encoder.build import build
from src.random_query_generation.statistics_based_generation.graph import DataGraph


def _graph():
    rng = np.random.default_rng(3)
    triples = set()
    hub = 0
    for leaf in range(1, 11):                     # hub -p0-> 10 leaves, 5 leaves -p1-> hub
        triples.add((hub, 0, leaf))
        if leaf <= 5:
            triples.add((leaf, 1, hub))
    for _ in range(25):                           # random rest over 20 entities, 3 predicates
        s, o = rng.integers(0, 20, size=2)
        triples.add((int(s), int(rng.integers(0, 3)), int(o)))
    triples.add((19, 2, 18))                      # entity 19 / 18 exist
    s, p, o = (np.array(c, dtype=np.int64) for c in zip(*sorted(triples)))
    return DataGraph.from_arrays(s, p + 100, o), sorted(triples)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    graph, triples = _graph()
    out = tmp_path_factory.mktemp("quotient")
    build(graph, out, chunk_edges=7, pair_chunk=11)           # tiny chunks: exercise the chunk joins
    q = dict(np.load(out / "quotient_graph.npz"))
    inc = dict(np.load(out / "entity_incidence.npz"))
    pairs = np.load(out / "pred_pairs.npz")["stats"]
    return graph, triples, q, inc, pairs


def _degrees(graph, triples):
    P = graph.n_predicates
    deg = defaultdict(int)                        # (entity, feature) -> degree
    for s, p, o in triples:
        deg[(s, p)] += 1
        deg[(o, P + p)] += 1
    return deg


def _close(a, b, rtol=2e-3):
    return np.allclose(a, b, rtol=rtol, atol=1e-6)


def test_conservation(built):
    graph, triples, q, _, _ = built
    assert round(np.expm1(q["triple_x"][:, 0].astype(np.float64)).sum()) == len(triples)


def test_quotient_triples_exact(built):
    graph, triples, q, _, _ = built
    sup = q["entity_super"]
    by_t = defaultdict(list)
    for s, p, o in triples:
        by_t[(sup[s], p, sup[o])].append((s, o))
    assert len(by_t) == len(q["t_s"])
    for k in range(len(q["t_s"])):
        edges = by_t[(q["t_s"][k], q["t_p"][k], q["t_o"][k])]
        ds = defaultdict(int)
        do = defaultdict(int)
        for s, o in edges:
            ds[s] += 1
            do[o] += 1
        expect = [len(edges), len(ds), len(do), sum(v * v for v in ds.values()), sum(v * v for v in do.values()),
                  max(ds.values()), max(do.values()), sum(v ** 3 for v in ds.values()), sum(v ** 3 for v in do.values())]
        assert _close(np.expm1(q["triple_x"][k].astype(np.float64)), expect)


def test_supernodes_split_hub_and_share_cs(built):
    graph, triples, q, _, _ = built
    deg = _degrees(graph, triples)
    cs = defaultdict(set)
    for (e, f) in deg:
        cs[e].add(f)
    sup = q["entity_super"]
    tot = np.diff(graph.out_ptr) + np.diff(graph.in_ptr)
    bucket = np.floor(np.log2(1.0 + tot)).astype(int) // 2
    for a, b in itertools.combinations(range(graph.n_entities), 2):
        same = cs[a] == cs[b] and bucket[a] == bucket[b]
        assert (sup[a] == sup[b]) == same


def test_super_feature_moments(built):
    graph, triples, q, _, _ = built
    deg = _degrees(graph, triples)
    sup = q["entity_super"]
    ptr, f, m = q["super_feat_ptr"], q["super_feat_f"], q["super_feat_m"]
    for s in range(len(ptr) - 1):
        ents = np.flatnonzero(sup == s)
        for r in range(ptr[s], ptr[s + 1]):
            d = np.array([deg[(int(e), int(f[r]))] for e in ents], dtype=np.float64)
            assert (d > 0).all()
            assert _close(np.expm1(m[r].astype(np.float64)), [d.mean(), (d ** 2).mean(), (d ** 3).mean(), d.max()])


def test_incidence_exact(built):
    graph, triples, q, inc, _ = built
    P = graph.n_predicates
    deg = _degrees(graph, triples)
    sup = q["entity_super"]
    tot = np.diff(graph.out_ptr) + np.diff(graph.in_ptr)
    rows = defaultdict(list)                      # (e, f, s) -> neighbours' (d_rev, tot)
    for s, p, o in triples:
        rows[(s, p, sup[o])].append((deg[(o, P + p)], tot[o]))
        rows[(o, P + p, sup[s])].append((deg[(s, p)], tot[s]))
    ptr = inc["ptr"]
    assert ptr[-1] == len(rows)
    for e in range(graph.n_entities):
        for r in range(ptr[e], ptr[e + 1]):
            vals = rows[(e, int(inc["feat"][r]), int(inc["super_id"][r]))]
            d = np.array([v[0] for v in vals], dtype=np.float64)
            expect = [len(d), d.sum(), (d ** 2).sum(), (d ** 3).sum(), d.max(), max(v[1] for v in vals)]
            assert _close(np.expm1(inc["moments"][r].astype(np.float64)), expect, rtol=5e-3)   # float16


def test_hub_moment_is_two_pattern_join(built):
    """For C p ?v: sum d_rev over C's p-neighbours is |C p ?v . ?w p ?v|, sum d_rev^2 the 3-pattern version."""
    graph, triples, q, inc, _ = built
    P = graph.n_predicates
    by_po = defaultdict(list)
    for s, p, o in triples:
        by_po[(p, o)].append(s)
    hub = 0
    for p in range(P):
        objs = [o for s, pp, o in triples if s == hub and pp == p]
        if not objs:
            continue
        two = sum(len(by_po[(p, o)]) for o in objs)
        three = sum(len(by_po[(p, o)]) ** 2 for o in objs)
        sel = [r for r in range(inc["ptr"][hub], inc["ptr"][hub + 1]) if inc["feat"][r] == p]
        mom = np.expm1(inc["moments"][sel].astype(np.float64))
        assert _close(mom[:, 1].sum(), two, rtol=5e-3) and _close(mom[:, 2].sum(), three, rtol=5e-3)


def test_pred_pairs_exact(built):
    graph, triples, q, _, pairs = built
    P = graph.n_predicates
    F = 2 * P
    # brute force joins: pattern ends at x by feature (incident triples)
    at = defaultdict(list)                        # (x, f) -> incident triples
    for t in triples:
        s, p, o = t
        at[(s, p)].append(t)
        at[(o, P + p)].append(t)
    xs = {x for (x, _) in at}
    for f1 in range(F):
        for f2 in range(F):
            join2 = sum(len(at[(x, f1)]) * len(at[(x, f2)]) for x in xs)
            keys = sum(1 for x in xs if at[(x, f1)] and at[(x, f2)])
            join3 = sum(1 for x in xs for _ in itertools.product(at[(x, f1)], at[(x, f1)], at[(x, f2)]))
            got = np.expm1(pairs[f1, f2].astype(np.float64))
            assert _close(got[0], join2) and _close(got[1], keys) and _close(got[4], join3)
            if keys:
                assert _close(got[2], max(len(at[(x, f1)]) for x in xs if at[(x, f2)]))
