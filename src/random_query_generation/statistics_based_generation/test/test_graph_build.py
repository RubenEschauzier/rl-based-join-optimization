"""The streaming build (graph_build.py) against the in-memory build (graph.py) on a small dump."""
import numpy as np
import pytest

from src.random_query_generation.statistics_based_generation import graph_build
from src.random_query_generation.statistics_based_generation.estimation import predicate_pools
from src.random_query_generation.statistics_based_generation.graph import (DataGraph, encode_ntriples,
                                                                           load_graph, load_graph_dir)


def _dump(path, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    lines = []
    for _ in range(n):
        s = f"<http://x.org/e{rng.integers(400)}>"
        p = f"<http://x.org/p{rng.integers(12)}>"
        r = rng.random()
        if r < 0.5:
            o = f"<http://x.org/e{rng.integers(400)}>"
        elif r < 0.7:
            o = f'"label with spaces {rng.integers(50)}"@en'
        elif r < 0.9:
            o = f'"{rng.integers(1000)}"^^<http://www.w3.org/2001/XMLSchema#integer>'
        else:
            o = f"_:b{rng.integers(30)}"
        lines.append(f"{s} {p} {o} .")
    lines += lines[:200]                                   # duplicate triples, dropped by both builds
    path.write_text("\n".join(lines) + "\n")


def _term_triples(graph):
    """Every triple of the graph as term strings, sorted."""
    subjects = np.repeat(np.arange(graph.n_entities), np.diff(graph.out_ptr))
    return sorted((graph.iri(s), graph.predicate_iri(p), graph.iri(o))
                  for s, p, o in zip(subjects, graph.out_p, graph.out_o))


@pytest.fixture
def built(tmp_path, monkeypatch):
    nt = tmp_path / "g.nt"
    _dump(nt)
    monkeypatch.setattr(graph_build, "CHUNK_BYTES", 4096)      # many chunks per range
    out = tmp_path / "cache" / "graph"
    graph_build.build_graph_dir(nt, out, workers=2, ranges=5, entity_buckets=3, log=lambda m: None)
    (s, p, o), (entity_terms, predicate_terms) = encode_ntriples(nt)
    reference = DataGraph.from_arrays(s, p, o)
    reference.entity_terms, reference.predicate_terms = entity_terms, predicate_terms
    return nt, out, load_graph_dir(out), reference


def test_same_triples_as_terms(built):
    _, _, graph, reference = built
    assert graph.n_triples == reference.n_triples
    assert _term_triples(graph) == _term_triples(reference)


def test_csr_invariants(built):
    _, _, graph, _ = built
    for e in range(graph.n_entities):
        preds, objects = graph.out_edges(e)
        assert np.all(np.diff(preds.astype(np.int64) * 10**9 + objects) > 0)     # sorted by (p, o), distinct
        preds, subjects = graph.in_edges(e)
        assert np.all(np.diff(preds.astype(np.int64) * 10**9 + subjects) > 0)
    in_triples = sorted(zip(graph.in_s, graph.in_p, np.repeat(np.arange(graph.n_entities), np.diff(graph.in_ptr))))
    out_triples = sorted(zip(np.repeat(np.arange(graph.n_entities), np.diff(graph.out_ptr)), graph.out_p, graph.out_o))
    assert in_triples == out_triples


def test_pools_equal_the_scan(built):
    _, _, graph, _ = built
    ptr, subjects, objects = graph.pools
    graph.pools = None
    ref_ptr, ref_subjects, ref_objects = predicate_pools(graph)
    assert np.array_equal(ptr, ref_ptr)
    assert np.array_equal(subjects, ref_subjects) and np.array_equal(objects, ref_objects)


def test_literal_flags(built):
    _, _, graph, _ = built
    flags = np.array([graph.iri(e).startswith('"') for e in range(graph.n_entities)])
    assert np.array_equal(np.asarray(graph.is_literal), flags)


def test_load_graph_uses_the_directory(built, tmp_path):
    nt, out, graph, _ = built
    again = load_graph(nt, out.parent)
    assert isinstance(again.out_p, np.memmap) and again.n_triples == graph.n_triples


def test_refuses_to_overwrite(built):
    nt, out, _, _ = built
    with pytest.raises(FileExistsError):
        graph_build.build_graph_dir(nt, out, workers=1, log=lambda m: None)


def _one_shot_statistics(graph, strata_quantiles=(0.5, 0.9)):
    """statistics.compute_statistics as it was before the chunked version (the reference)."""
    import scipy.sparse as sp
    from src.random_query_generation.statistics_based_generation.statistics import ROLES, _quantile_cuts
    n_entities, n_predicates = graph.n_entities, graph.n_predicates
    subjects = np.repeat(np.arange(n_entities), np.diff(graph.out_ptr))
    objects = np.repeat(np.arange(n_entities), np.diff(graph.in_ptr))
    ones = np.ones(graph.n_triples, dtype=np.float64)
    a = sp.csr_matrix((ones, (subjects, graph.out_p)), shape=(n_entities, n_predicates))
    b = sp.csr_matrix((ones, (objects, graph.in_p)), shape=(n_entities, n_predicates))
    counts = np.asarray(a.sum(axis=0)).ravel()
    ds, do = np.asarray((a > 0).sum(axis=0)).ravel(), np.asarray((b > 0).sum(axis=0)).ravel()
    joins = {"SS": (a.T @ a).toarray(), "SO": (a.T @ b).toarray(), "OO": (b.T @ b).toarray()}
    joins["OS"] = joins["SO"].T.copy()
    strata = {"subject": _quantile_cuts(a, strata_quantiles), "object": _quantile_cuts(b, strata_quantiles)}
    degree = np.diff(graph.out_ptr) + np.diff(graph.in_ptr)
    return counts, ds, do, joins, strata, degree


@pytest.mark.parametrize("chunk", [37, 10**9])
def test_chunked_statistics_equal_one_shot(built, tmp_path, chunk):
    from src.random_query_generation.statistics_based_generation.statistics import (ROLES, Statistics,
                                                                                    compute_statistics)
    _, _, graph, _ = built
    counts, ds, do, joins, strata, degree = _one_shot_statistics(graph)
    st = compute_statistics(graph, chunk_triples=chunk)
    assert np.array_equal(st.counts, counts)
    assert np.array_equal(st.distinct_subjects, ds) and np.array_equal(st.distinct_objects, do)
    for role in ROLES:
        assert np.array_equal(st.joins[role], joins[role])
    for side in ("subject", "object"):
        assert np.allclose(st.strata[side], strata[side])
    assert np.array_equal(st.degree, degree)
    assert np.array_equal(st.seed_cdf, np.cumsum(degree.astype(np.float64)))
    st.save_dir(tmp_path / "statistics")
    mapped = Statistics.load_dir(tmp_path / "statistics")
    assert np.array_equal(mapped.lifts["SO"], st.lifts["SO"]) and isinstance(mapped.seed_cdf, np.memmap)
