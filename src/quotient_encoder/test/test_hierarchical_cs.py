"""Hierarchical characteristic sets: an unbounded budget gives the (set, bucket) supernodes; merges follow the
subset lattice; a budget is respected; build() accepts the result."""
import numpy as np

from src.quotient_encoder.build import build, entity_feature_degrees, supernodes
from src.quotient_encoder.hierarchical_cs import hierarchical_cs, merge
from src.quotient_encoder.test.test_build import _graph


def _same_partition(a, b):
    return len(np.unique(a)) == len(np.unique(np.stack([a, b], 1), axis=0)) == len(np.unique(b))


def test_unbounded_budget_is_the_cs_partition():
    graph, _ = _graph()
    keys, degree = entity_feature_degrees(graph)
    cs_super, _, _ = supernodes(graph, keys, degree)
    assert _same_partition(hierarchical_cs(graph, budget=10_000), cs_super)


def test_merges_one_feature_away_into_the_larger():
    features = [(0, 1), (0, 1, 2), (0, 1, 3), (5,)]
    counts = [{0: 10}, {0: 1}, {0: 3}, {1: 1}]
    node, pairs = merge(features, counts, np.ones(6, dtype=np.int64), budget=3)
    assert pairs == 3 and node[1] == 0 and node[2] == 2 and node[3] == 3
    node, pairs = merge(features, counts, np.ones(6, dtype=np.int64), budget=2)
    assert pairs == 2 and node[1] == node[2] == 0 and node[3] == 3


def test_budget_and_build(tmp_path):
    graph, _ = _graph()
    colour = hierarchical_cs(graph, budget=5)
    assert len(np.unique(colour)) <= 5
    build(graph, tmp_path, chunk_edges=7, pair_chunk=11, entity_super=colour)
    q = np.load(tmp_path / "quotient_graph.npz")
    assert np.expm1(q["triple_x"][:, 0]).round().sum() == graph.n_triples
