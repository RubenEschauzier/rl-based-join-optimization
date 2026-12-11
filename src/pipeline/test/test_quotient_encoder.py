"""Build stage 4 on toy data: the hll_scalar featuriser's layout, and the steps qf_hcs, qf_build and
featurise_scalar through the runner. The checks against the real YAGO outputs are in test_quotient_encoder_yago.py."""
import base64
import json
import pickle

import numpy as np
import pytest
import rdflib
import torch
import yaml
from datasketch import HyperLogLog

from src.datastructures.query import ProcessQuery
from src.pipeline import prepare
from src.pipeline.config import load_config
from src.pipeline.runner import Runner
from src.quotient_encoder.build import build
from src.quotient_encoder.hierarchical_cs import hierarchical_cs
from src.quotient_encoder.test.test_build import _graph
from src.query_featurizers.featurize_predicate_edges_tp_hll import (QueryToEdgePredicateGraphHll,
                                                                    QueryToEdgePredicateGraphHllScalar)

E = "http://example.com/"
QUERIES = [  # (query, y)
    (f"SELECT * WHERE {{ ?a <{E}100> <{E}1> . ?a <{E}101> ?b . ?b <{E}102> ?c . }}", 4),
    (f"SELECT * WHERE {{ <{E}0> <{E}100> ?x . ?x <{E}101> ?y . ?y <{E}102> \"lit\" . }}", 7),
    (f"SELECT * WHERE {{ ?x <{E}100> ?y . ?y <{E}100> ?z . <{E}5> <{E}101> ?x . }}", 0),
]


def _sketch(values):
    h = HyperLogLog(p=12)
    for v in values:
        h.update(str(v).encode())
    return base64.b64encode(pickle.dumps(h)).decode()


def _stats(queries):
    """Statistics for every term, pattern and predicate of the queries (made up, deterministic)."""
    occ, tp, mult, hll = {}, {}, {}, {}
    for q in queries:
        _, patterns = ProcessQuery.deconstruct_to_triple_pattern(q)
        for s, p, o in patterns:
            tp[f"{s.n3()} {p.n3()} {o.n3()} ."] = 10 + len(tp)
            for t in (s, p, o):
                if not isinstance(t, rdflib.term.Variable):
                    occ[t.n3()] = 100 + len(occ)
            mult[p.n3()] = [1.5 + len(mult), 2.0]
            n = int(str(p)[len(E):])
            hll[f"<{p}>"] = {"domain": _sketch(range(n, n + 50)), "range": _sketch(range(n + 20, n + 90))}
    return {"occurrences.json": occ, "tp_cardinalities.json": tp, "multiplicities.json": mult,
            "hll_sketches.json": hll}


def _json_query(q, y):
    tp_str, tp_rdflib = ProcessQuery.deconstruct_to_triple_pattern(q)
    return {"query": q, "cardinality": y, "triple_patterns": tp_str, "rdflib_patterns": tp_rdflib, "type": "t"}


def test_scalar_layout_matches_hll_outside_the_slot():
    stats = _stats([q for q, _ in QUERIES])
    kwargs = dict(term_occurrences=stats["occurrences.json"], tp_cardinalities=stats["tp_cardinalities.json"],
                  predicate_multiplicities=stats["multiplicities.json"], loaded_hll_json=stats["hll_sketches.json"])
    # rdf2vec covers every IRI but entity 5: hll_scalar flags it as embeddable anyway
    iris = {str(t) for q, _ in QUERIES for tp in ProcessQuery.deconstruct_to_triple_pattern(q)[1] for t in tp
            if isinstance(t, rdflib.term.URIRef)} - {f"{E}5"}
    vectors = {iri: list(np.random.default_rng(len(iri)).normal(size=128)) for iri in iris}
    hll = QueryToEdgePredicateGraphHll(vectors, None, **kwargs)
    scalar = QueryToEdgePredicateGraphHllScalar(None, **kwargs)
    a0 = 2 + 2 + 1 + 3                                      # count, flag, 2 multiplicities, flag, 3 kind flags
    for q, y in QUERIES:
        ref, got = hll.transform_undirected(_json_query(q, y)), scalar.transform_undirected(_json_query(q, y))
        assert got.x.shape == ref.x.shape == (ref.x.shape[0], a0 + 128)
        assert got.edge_attr.shape == ref.edge_attr.shape == (ref.edge_attr.shape[0], a0 + 128 + 2)
        assert torch.equal(got.edge_index, ref.edge_index) and torch.equal(got.y, ref.y)
        assert got.id_to_term == ref.id_to_term
        assert not got.x[:, a0:].any() and not got.edge_attr[:, a0:a0 + 128].any()
        assert torch.equal(got.edge_attr[:, a0 + 128:], ref.edge_attr[:, a0 + 128:])
        assert torch.equal(got.x[:, :a0 - 3], ref.x[:, :a0 - 3])
        assert torch.equal(got.edge_attr[:, :a0], ref.edge_attr[:, :a0])
        for term, node in got.id_to_term.items():
            flags = got.x[node, a0 - 3:a0].tolist()
            if term.startswith("?"):
                assert flags == [1.0, 0.0, 0.0]
            elif term.startswith('"'):
                assert flags == [0.0, 1.0, 0.0] == ref.x[node, a0 - 3:a0].tolist()
            else:
                assert flags == [0.0, 0.0, 1.0]
                assert ref.x[node, a0 - 3:a0].tolist() == ([0.0, 1.0, 0.0] if term == f"<{E}5>" else flags)


def _toy_root(tmp_path):
    """A pipeline root whose splits, stats and external test exist (as stages 2 and 3 leave them), and a config
    over the toy graph of the quotient encoder's tests."""
    graph, triples = _graph()
    nt = tmp_path / "toy.nt"
    nt.write_text("".join(f"<{E}{s}> <{E}{p + 100}> <{E}{o}> .\n" for s, p, o in triples))
    root = tmp_path / "root"
    records = [{"query": q, "y": y, "type": "t"} for q, y in QUERIES]
    for split, part in (("dataset_train", records[:2]), ("dataset_val", records[2:]), ("dataset_test", records[:1])):
        (root / "splits" / split / "raw").mkdir(parents=True)
        (root / "splits" / split / "raw" / "statistics_based_t.json").write_text(json.dumps(part))
    (root / "splits" / "failed" / "dataset_train" / "raw").mkdir(parents=True)     # not featurised
    ext = [dict(records[1], y=None, count_failure="timeout"), records[2]]
    (root / "external_test" / "wd").mkdir(parents=True)
    (root / "external_test" / "wd" / "queries.json").write_text(json.dumps(ext))
    (root / "stats").mkdir()
    for name, values in _stats([q for q, _ in QUERIES]).items():
        (root / "stats" / name).write_text(json.dumps(values))
    config = {"dataset": "toy", "root": str(root), "methods": ["ours"],
              "graph": {"nt": str(nt), "cache": str(tmp_path / "graph_cache")},
              "external_test": [{"name": "wd", "source": str(tmp_path / "unused.txt")}], "ours": {"hcs_fraction": 0.5}}
    path = tmp_path / "toy.yaml"
    path.write_text(yaml.safe_dump(config))
    return graph, root, path


def test_qf_steps_on_toy_graph(tmp_path):
    graph, root, path = _toy_root(tmp_path)
    runner = Runner(load_config(path), prepare.build_registry(), echo=False)
    for name in ("splits", "external_test", "stats", "labels"):            # their outputs are in place
        runner._write_marker(runner.registry[name], 0.0)
    for name in ("qf_hcs", "qf_build", "featurise_scalar"):
        runner._run_step(runner.registry[name], "test")

    # colouring and index: what the quotient encoder's own functions give on the same graph
    colour = np.load(root / "methods/ours/hcs/entity_colour.npy")
    assert np.array_equal(colour, hierarchical_cs(graph, fraction=0.5).astype(np.int32))
    assert (tmp_path / "graph_cache" / "graph.npz").exists()
    build(graph, tmp_path / "direct", entity_super=colour)
    for f in ("quotient_graph.npz", "entity_incidence.npz", "pred_pairs.npz"):
        got, expected = np.load(root / "methods/ours/index" / f), np.load(tmp_path / "direct" / f)
        assert set(got.files) == set(expected.files)
        assert all(np.array_equal(got[k], expected[k]) for k in got.files), f

    # features: every split and the external test; the flagged external query kept with y = -1
    from src.datastructures.query_cardinality_dataset import QueryCardinalityDataset
    features = root / "methods/ours/features"
    assert sorted(p.name for p in features.iterdir()) == ["dataset_test", "dataset_train", "dataset_val",
                                                          "external_wd"]
    ext = QueryCardinalityDataset(root=str(features / "external_wd"), featurizer=None, load_mappings=False)
    assert ext._data.y.tolist() == [-1.0, 0.0] and not ext._data.x[:, 8:136].any()
    train = QueryCardinalityDataset(root=str(features / "dataset_train"), featurizer=None, load_mappings=False)
    assert len(train) == 2 and train._data.x.shape[1] == 136

    # done: nothing reruns; a new budget reruns the colouring and the build
    assert all(r is None for _, r in runner.status())
    config = yaml.safe_load(path.read_text())
    config["ours"]["hcs_fraction"] = 0.3
    path.write_text(yaml.safe_dump(config))
    plan = dict((s.name, r) for s, r in Runner(load_config(path), prepare.build_registry(), echo=False).status())
    assert plan["qf_hcs"] == "inputs changed" and plan["qf_build"] == "inputs changed"
    assert plan["featurise_scalar"] is None


def test_missing_statistic_fails_the_featurise_step(tmp_path):
    _, root, path = _toy_root(tmp_path)
    occ = json.loads((root / "stats/occurrences.json").read_text())
    occ.pop(f"<{E}5>")
    (root / "stats/occurrences.json").write_text(json.dumps(occ))
    runner = Runner(load_config(path), prepare.build_registry(), echo=False)
    with pytest.raises(Exception, match="command exited"):
        runner._run_step(runner.registry["featurise_scalar"], "test")
    assert "statistics missing" in (root / "logs/featurise_scalar.log").read_text()
    assert not (root / ".done/featurise_scalar").exists()
