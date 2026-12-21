"""Spec tests 2 and 3 on the local YAGO graph (~30 s, ~6 GB RAM):

    LOCAL_GRAPH_YAGO=1 python -m pytest -q src/local_encoder/test/test_yago.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.local_encoder.graph import open_graph, ranges
from src.local_encoder.hub_rows import hub_rows
from src.local_encoder.local_graph import (CENTRE, LIGHT, centres_of, entity_moments, extract_local_graphs, hub_mask,
                                           local_graph_sizes)

GRAPH = Path("data/statistics_based_generation/yago/graph.npz")
MEASURED = Path("paper/results/hub_budget/yago.json")
INCIDENCE = Path("data/quotient_encoder/yago_hcs10/entity_incidence.npz")
QUOTIENT = Path("data/quotient_encoder/yago_hcs10/quotient_graph.npz")

pytestmark = pytest.mark.skipif(os.environ.get("LOCAL_GRAPH_YAGO") != "1" or not GRAPH.exists(),
                                reason="set LOCAL_GRAPH_YAGO=1 (needs the local YAGO graph)")


@pytest.fixture(scope="module")
def g():
    return open_graph(GRAPH)


@pytest.fixture(scope="module")
def measured():
    return json.loads(MEASURED.read_text())


def test_hub_sets(g, measured):
    assert measured["entities"] == g.n_entities
    for row in measured["rows"]:
        assert int(hub_mask(g, row["threshold"]).sum()) == row["hubs"], row["threshold"]


@pytest.mark.parametrize("D", [256, 1024, 4096])
def test_local_graph_sizes(g, measured, D):
    row = next(r for r in measured["rows"] if r["threshold"] == D)
    centres = centres_of(g, D)
    sizes = local_graph_sizes(g, D)[centres]
    assert len(centres) == row["centres"]
    assert int(sizes.sum()) == int(row["ego_sum"])
    assert int(sizes.max()) == row["ego_max"]
    for n_max, share in row["fit_share"].items():
        assert int((sizes <= int(n_max)).sum()) == round(share * row["centres"]), n_max


def test_extracted_local_graphs(g):
    D = 1024
    rng = np.random.default_rng(0)
    centres = centres_of(g, D)
    sizes = local_graph_sizes(g, D)
    sample = np.r_[rng.choice(centres, 2000, replace=False), centres[np.argsort(sizes[centres])[-20:]]]
    for a in range(0, len(sample), 256):
        chunk = sample[a:a + 256]
        batch = extract_local_graphs(g, chunk, D)
        assert (batch.graph_mass_bound == sizes[chunk]).all()
        assert (batch.graph_edges <= batch.graph_mass_bound).all()
        count = np.bincount(batch.edge_src, minlength=len(batch.node_id))
        expanded = np.isin(batch.node_role, [CENTRE, LIGHT])
        assert (count[expanded] == batch.node_deg[expanded]).all()
        rows = np.flatnonzero(batch.node_role[batch.mom_node] == CENTRE)
        key = batch.node_id[batch.mom_node[rows]] * g.n_features + batch.mom_feat[rows]
        order = np.argsort(key)
        ent, f, m = entity_moments(g, chunk)
        assert np.array_equal(key[order], ent * g.n_features + f)
        np.testing.assert_allclose(batch.mom[rows][order], m)


def test_moments_match_incidence(g):
    inc = np.load(INCIDENCE)
    ptr, feat = inc["ptr"], inc["feat"]
    rng = np.random.default_rng(1)
    entities = np.unique(np.r_[rng.choice(g.n_entities, 3000, replace=False), np.argsort(g.deg)[-100:]])
    idx, owner = ranges(ptr[entities], ptr[entities + 1] - ptr[entities])
    F = g.n_features
    keys, inverse = np.unique(entities[owner] * F + feat[idx].astype(np.int64), return_inverse=True)
    lin = np.expm1(inc["moments"][idx].astype(np.float64))
    expected = np.zeros((len(keys), 6))
    for c in range(4):
        expected[:, c] = np.bincount(inverse, weights=lin[:, c], minlength=len(keys))
    for c in (4, 5):
        np.maximum.at(expected[:, c], inverse, lin[:, c])

    ent, f, m = entity_moments(g, entities)
    assert np.array_equal(ent * F + f, keys)
    # The incidence rows are log1p in float16, so off by up to ~0.016 in log space.
    err = np.abs(np.log1p(m) - np.log1p(expected))
    assert err.max() < 0.02, err.max(axis=0)


def test_hub_rows_match_incidence(g):
    inc = np.load(INCIDENCE)
    ptr = inc["ptr"]
    rows = hub_rows(g, 1024, np.load(QUOTIENT)["entity_super"], r_max=10 ** 9)
    idx, _ = ranges(ptr[rows.entity], ptr[rows.entity + 1] - ptr[rows.entity])
    np.testing.assert_array_equal(np.diff(rows.ptr), ptr[rows.entity + 1] - ptr[rows.entity])
    np.testing.assert_array_equal(rows.feat, inc["feat"][idx])
    np.testing.assert_array_equal(rows.block, inc["super_id"][idx])
    np.testing.assert_allclose(np.log1p(rows.moments), inc["moments"][idx], atol=0.02)
