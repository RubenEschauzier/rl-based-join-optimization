"""A toy knowledge graph, random connected queries on it, and exact match counts, for the G2 tests of the gcare
adapter (test_gcare.py). Numeric IRIs (<http://example.com/N>), as the anonymised YAGO."""
import random

import numpy as np
import pandas as pd

from src.random_query_generation.statistics_based_generation.graph import IRI_PREFIX, DataGraph

TYPE = 1000                      # predicate numbers 1000 (rdf:type), 1001.. (others)


def iri(n):
    return f"<{IRI_PREFIX}{n}>"


def toy_graph(n_entities=2000, n_triples=10000, n_predicates=5, n_classes=20, typed_share=0.6, seed=0):
    """Uniform random edges over `n_predicates` predicates, plus rdf:type triples: entities 0..n_classes-1 are the
    classes, a `typed_share` of the others get one to three of them. Returns (DataGraph, triples DataFrame)."""
    rng = np.random.default_rng(seed)
    s = rng.integers(n_classes, n_entities, n_triples)
    o = rng.integers(n_classes, n_entities, n_triples)
    p = rng.integers(1, n_predicates + 1, n_triples) + TYPE
    typed = rng.choice(np.arange(n_classes, n_entities), int(typed_share * (n_entities - n_classes)), replace=False)
    ts, to = [], []
    for e in typed:
        for c in rng.choice(n_classes, rng.integers(1, 4), replace=False):
            ts.append(e), to.append(c)
    s = np.concatenate([s, ts]).astype(np.int64)
    o = np.concatenate([o, to]).astype(np.int64)
    p = np.concatenate([p, np.full(len(ts), TYPE)]).astype(np.int64)
    triples = pd.DataFrame({"s": s, "p": p, "o": o}).drop_duplicates(ignore_index=True)
    graph = DataGraph.from_arrays(triples.s.to_numpy(), triples.p.to_numpy(), triples.o.to_numpy())
    return graph, triples


def random_query(triples, size, rng, p_constant=0.15, p_class_constant=0.8):
    """A connected query of `size` distinct patterns from a random walk over the triples (so it has a match): each
    entity becomes a variable, or stays a constant with p_constant (a class object of rdf:type: p_class_constant).
    Every pattern keeps at least one variable. Returns [(s, p, o)] terms."""
    by_node = {}
    for row in triples.itertuples(index=False):
        by_node.setdefault(row.s, []).append(row)
        by_node.setdefault(row.o, []).append(row)
    nodes = list(by_node)
    while True:
        walk, seen = [], set()
        node = rng.choice(nodes)
        visited = [node]
        for _ in range(size * 4):
            row = rng.choice(by_node[node])
            if row not in seen:
                seen.add(row)
                walk.append(row)
            if len(walk) == size:
                break
            node = rng.choice(visited + [row.s, row.o])
            if node not in visited:
                visited.append(node)
        if len(walk) == size:
            break
    term = {}
    for row in walk:
        for e, is_class in ((row.s, False), (row.o, row.p == TYPE)):
            if e not in term:
                keep = rng.random() < (p_class_constant if is_class else p_constant)
                term[e] = iri(e) if keep else f"?v{len(term)}"
    pats = []
    for row in walk:
        s, o = term[row.s], term[row.o]
        if not s.startswith("?") and not o.startswith("?"):
            o = f"?w{len(pats)}"                    # keep a variable in every pattern (a fresh one)
        pats.append((s, iri(row.p), o))
    return pats


def exact_count(triples, patterns):
    """Number of homomorphic matches (SPARQL bag semantics on a duplicate-free graph), by joins."""
    tables = []
    for s, p, o in patterns:
        t = triples[triples.p == int(p[len(IRI_PREFIX) + 1:-1])]
        cols = {}
        for col, term in (("s", s), ("o", o)):
            if term.startswith("?"):
                cols.setdefault(term, []).append(col)
            else:
                t = t[t[col] == int(term[len(IRI_PREFIX) + 1:-1])]
        for var, cs in cols.items():
            if len(cs) == 2:
                t = t[t.s == t.o]
        tables.append(pd.DataFrame({var: t[cs[0]].to_numpy() for var, cs in cols.items()}))
    # Patterns joined through a constant only share no variable: the count is the product over the components of
    # the variable-sharing graph (never materialise their cross product).
    total, rest = 1, tables
    while rest:
        result, rest = rest[0], rest[1:]
        while True:
            i = next((i for i, t in enumerate(rest) if set(t.columns) & set(result.columns)), None)
            if i is None:
                break
            t = rest.pop(i)
            result = result.merge(t, on=list(set(t.columns) & set(result.columns)))
            if len(result) > 5_000_000:
                raise ValueError("exact_count: intermediate result too large for a toy query")
        total *= len(result)
    return total


def random_queries(triples, n, sizes=(2, 6), seed=0):
    rng = random.Random(seed)
    return [random_query(triples, rng.randint(*sizes), rng) for _ in range(n)]
