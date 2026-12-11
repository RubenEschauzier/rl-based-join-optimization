"""Quasi-stable colouring: run to stability it is an equitable partition (on log1p counts, hence on counts);
a budget is respected; build() accepts the colouring."""
from collections import Counter

import numpy as np

from src.quotient_encoder.build import build
from src.quotient_encoder.colouring import quasi_stable_colouring
from src.quotient_encoder.test.test_build import _graph


def _profile(graph, colour, entity):
    P = graph.n_predicates
    profile = Counter()
    for k in range(graph.out_ptr[entity], graph.out_ptr[entity + 1]):
        profile[(int(graph.out_p[k]), int(colour[graph.out_o[k]]))] += 1
    for k in range(graph.in_ptr[entity], graph.in_ptr[entity + 1]):
        profile[(P + int(graph.in_p[k]), int(colour[graph.in_s[k]]))] += 1
    return profile


def test_runs_to_an_equitable_partition():
    graph, _ = _graph()
    colour, history = quasi_stable_colouring(graph, colours=10_000)
    assert history[-1][1] == 0.0                                 # stopped because every colour was stable
    for c in np.unique(colour):
        members = np.flatnonzero(colour == c)
        profiles = [_profile(graph, colour, int(m)) for m in members]
        assert all(p == profiles[0] for p in profiles), c


def test_budget_and_build(tmp_path):
    graph, _ = _graph()
    colour, _ = quasi_stable_colouring(graph, colours=5)
    assert len(np.unique(colour)) == 5
    build(graph, tmp_path, chunk_edges=7, pair_chunk=11, entity_super=colour)
    q = np.load(tmp_path / "quotient_graph.npz")
    assert len(q["super_x"]) == 5
    assert np.expm1(q["triple_x"][:, 0]).round().sum() == graph.n_triples
