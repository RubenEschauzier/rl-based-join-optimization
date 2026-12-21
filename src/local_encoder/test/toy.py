"""Toy graph with two hubs, a self-loop, a literal and neighbours reached by several predicates."""
from collections import defaultdict

import numpy as np
import pytest

from src.local_encoder.graph import GraphView
from src.random_query_generation.statistics_based_generation.graph import DataGraph

D = 5
LITERAL = 29


def toy_triples():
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
    triples = toy_triples()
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
