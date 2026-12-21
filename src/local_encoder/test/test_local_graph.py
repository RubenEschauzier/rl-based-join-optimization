"""Local graph extraction against brute-force enumeration on a toy graph."""
import dataclasses
from collections import defaultdict

import numpy as np
import pytest

from src.local_encoder.graph import GraphView, feature_degree, open_graph
from src.local_encoder.local_graph import (CENTRE, COLLAPSED, HUB, LIGHT, OUTER, centres_of, entity_moments,
                                           extract_local_graphs, hub_mask, local_graph_sizes)
from src.random_query_generation.statistics_based_generation.graph import DataGraph
from src.random_query_generation.statistics_based_generation.graph_build import build_graph_dir

D = 5
LITERAL = 29


def _triples():
    rng = np.random.default_rng(7)
    t = set()
    for leaf in range(1, 13):                     # hub 0: 12 out-edges, 4 in-edges
        t.add((0, 0, leaf))
        if leaf <= 4:
            t.add((leaf, 1, 0))
    for leaf in range(13, 21):                    # hub 21: 8 in-edges
        t.add((leaf, 2, 21))
    t.add((3, 2, 3))                              # self-loop
    t.add((4, 0, 5))                              # 4 -> 5 by two predicates
    t.add((4, 1, 5))
    t.add((6, 3, LITERAL))
    t.add((7, 3, LITERAL))
    for _ in range(40):
        s, o = rng.integers(1, 29, size=2)
        t.add((int(s), int(rng.integers(0, 4)), int(o)))
    return sorted(t)


@pytest.fixture(scope="module")
def toy():
    triples = _triples()
    s, p, o = (np.array(c, dtype=np.int64) for c in zip(*triples))
    g = GraphView.from_graph(DataGraph.from_arrays(s, p + 10, o))
    g.is_literal = np.zeros(g.n_entities, dtype=bool)
    g.is_literal[LITERAL] = True
    P = g.n_predicates
    adj = defaultdict(list)                        # u -> [(f, v)]
    for a, b, c in triples:
        adj[a].append((b, c))
        adj[c].append((P + b, a))
    return g, adj


def _df(adj, u, f):
    return sum(1 for ff, _ in adj[u] if ff == f)


def _moments_of(g, adj, u):
    P = g.n_predicates
    out = {}
    for f in {f for f, _ in adj[u]}:
        d = np.array([_df(adj, v, (f + P) % (2 * P)) for ff, v in adj[u] if ff == f], dtype=np.float64)
        dd = [g.deg[v] for ff, v in adj[u] if ff == f]
        out[(u, f)] = np.array([len(d), d.sum(), (d ** 2).sum(), (d ** 3).sum(), d.max(), max(dd)])
    return out


def _brute(g, adj, e, n_max=None):
    P, deg = g.n_predicates, g.deg
    df = lambda u, f: _df(adj, u, f)
    rev = lambda f: (f + P) % (2 * P)
    nodes = {e: CENTRE}
    nbrs = sorted({v for _, v in adj[e] if v != e})
    light = [v for v in nbrs if deg[v] <= D]
    collapsed = set()
    if n_max is not None:
        size = deg[e] + sum(deg[v] for v in light)
        for v in sorted(light, key=lambda v: (-deg[v], v)):
            if size <= n_max:
                break
            collapsed.add(v)
            size -= deg[v]
    for v in nbrs:
        nodes[v] = HUB if deg[v] > D else (COLLAPSED if v in collapsed else LIGHT)
    owners = [e] + [v for v in light if v not in collapsed]
    edges, moments = {}, {}
    for u in owners:
        for f, v in adj[u]:
            nodes.setdefault(v, OUTER)
            edges[(u, f, v)] = (df(u, f), df(v, rev(f)))
        moments.update(_moments_of(g, adj, u))
    return nodes, edges, moments


def _local_graph(batch, i):
    """Local graph i by entity id: nodes {id: role}, edges {(u, f, v): (d_f, d_rev)}, moments {(u, f): row}."""
    ids = batch.node_id.tolist()
    nodes = {ids[k]: batch.node_role[k] for k in np.flatnonzero(batch.node_graph == i)}
    edges = {(ids[batch.edge_src[k]], batch.edge_feat[k], ids[batch.edge_dst[k]]):
                 (batch.edge_df[k], batch.edge_drev[k])
             for k in np.flatnonzero(batch.node_graph[batch.edge_src] == i)}
    moments = {(ids[batch.mom_node[k]], batch.mom_feat[k]): batch.mom[k]
               for k in np.flatnonzero(batch.node_graph[batch.mom_node] == i)}
    return nodes, edges, moments


def _check(batch, i, expected):
    nodes, edges, moments = _local_graph(batch, i)
    e_nodes, e_edges, e_moments = expected
    assert nodes == e_nodes
    assert edges == e_edges
    assert moments.keys() == e_moments.keys()
    for k in moments:
        np.testing.assert_allclose(moments[k], e_moments[k])
    assert batch.graph_edges[i] == len(e_edges)


def test_hubs_and_centres(toy):
    g, _ = toy
    assert set(np.flatnonzero(hub_mask(g, D))) == {u for u in range(g.n_entities) if g.deg[u] > D}
    c = centres_of(g, D)
    assert LITERAL not in c and not (g.deg[c] > D).any()


def test_feature_degree(toy):
    g, adj = toy
    u = np.repeat(np.arange(g.n_entities), g.n_features)
    f = np.tile(np.arange(g.n_features), g.n_entities)
    expected = [sum(1 for ff, _ in adj[a] if ff == b) for a, b in zip(u, f)]
    assert feature_degree(g, u, f).tolist() == expected


@pytest.mark.parametrize("batch_size", [1, 4, 100])
def test_extract_matches_brute_force(toy, batch_size):
    g, adj = toy
    centres = centres_of(g, D)
    for a in range(0, len(centres), batch_size):
        chunk = centres[a:a + batch_size]
        batch = extract_local_graphs(g, chunk, D, block=np.arange(g.n_entities) % 3)
        assert (batch.node_id[batch.centre] == chunk).all()
        assert (batch.node_block == batch.node_id % 3).all()
        for i, e in enumerate(chunk):
            _check(batch, i, _brute(g, adj, int(e)))


def test_expanded_nodes_hold_all_edges(toy):
    g, _ = toy
    batch = extract_local_graphs(g, centres_of(g, D), D)
    count = np.bincount(batch.edge_src, minlength=len(batch.node_id))
    expanded = np.isin(batch.node_role, [CENTRE, LIGHT])
    assert (count[expanded] == batch.node_deg[expanded]).all()
    assert (count[~expanded] == 0).all()


@pytest.mark.parametrize("n_max", [1, 6, 12, 20])
def test_truncation(toy, n_max):
    g, adj = toy
    centres = centres_of(g, D)
    batch = extract_local_graphs(g, centres, D, n_max=n_max)
    for i, e in enumerate(centres):
        _check(batch, i, _brute(g, adj, int(e), n_max=n_max))
        assert batch.graph_edges[i] <= max(n_max, g.deg[e])


def test_local_graph_sizes_and_bound(toy):
    g, adj = toy
    sizes = local_graph_sizes(g, D, chunk_edges=7)
    for e in range(g.n_entities):
        assert sizes[e] == g.deg[e] + sum(g.deg[v] for _, v in adj[e] if g.deg[v] <= D)
    centres = centres_of(g, D)
    batch = extract_local_graphs(g, centres, D)
    assert (batch.graph_mass_bound == sizes[centres]).all()
    assert (batch.graph_edges <= batch.graph_mass_bound).all()


def test_memory_mapped_graph(tmp_path):
    lines = [f"<http://x/{s}> <http://x/p{p}> " + ('"literal"' if o == LITERAL else f"<http://x/{o}>") + " ."
             for s, p, o in _triples()]
    (tmp_path / "toy.nt").write_text("\n".join(lines) + "\n")
    build_graph_dir(tmp_path / "toy.nt", tmp_path / "graph", log=lambda _: None)
    mapped = open_graph(tmp_path / "graph")
    assert isinstance(mapped.out_ptr, np.memmap) and mapped.is_literal.sum() == 1
    in_memory = dataclasses.replace(mapped, **{name: np.array(getattr(mapped, name)) for name in (
        "out_ptr", "out_p", "out_o", "in_ptr", "in_p", "in_s")})
    a, b = (extract_local_graphs(g, centres_of(g, D), D, n_max=12) for g in (mapped, in_memory))
    for field in dataclasses.fields(a):
        np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name))


def test_edgeless_and_empty_input():
    g = GraphView.from_graph(DataGraph.from_arrays(*(np.array(c) for c in ([0, 3], [0, 0], [1, 4]))))
    assert g.deg[2] == 0
    batch = extract_local_graphs(g, [2, 0], D, n_max=1)
    assert batch.node_id.tolist() == [2, 0, 1]
    assert batch.graph_edges.tolist() == [0, 1]
    assert len(extract_local_graphs(g, [2], D).mom) == 0
    assert len(extract_local_graphs(g, [], D).node_id) == 0
    assert entity_moments(g, np.array([2]))[2].shape == (0, 6)


def test_entity_moments(toy):
    g, adj = toy
    everyone = np.arange(g.n_entities)
    ent, f, m = entity_moments(g, everyone[::-1], chunk_edges=9)          # hubs and the literal included
    expected = {}
    for e in everyone:
        expected.update(_moments_of(g, adj, int(e)))
    got = {k: row for k, row in zip(zip(ent.tolist(), f.tolist()), m)}
    assert got.keys() == expected.keys()
    for k in got:
        np.testing.assert_allclose(got[k], expected[k])
