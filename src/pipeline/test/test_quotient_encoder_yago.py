"""Build stage 4's closing tests on the real YAGO data:

1. hll_scalar features of E8f's validation queries match E8f's (hll_contextual_attention) in columns 0:8 and are
   zero in the embedding slot 8:136; edge columns 136: match.
2. QF's loss at step 0 (the qf_hcs10 model, seed 0, one fixed batch) is the same on both feature sets.
3. qf_hcs and qf_build through the pipeline give data/quotient_encoder/yago_hcs10.

Columns 5:8 are the kind flags (variable / no embedding / embedding). E8f sets the IRI flag from rdf2vec coverage,
hll_scalar marks every IRI as embeddable (QF embeds every graph entity), so they differ on the IRIs rdf2vec never
walked. Test 1 checks that those IRIs are the only difference; test 2 compares the losses with and without that
difference.

Reads the local YAGO files (statistics, E8f's processed validation split and its raw queries, the HCS10 index and
the parsed graph) and loads the 1.1 GB graph, so it only runs when PIPELINE_YAGO_LOCAL=1:

    PIPELINE_YAGO_LOCAL=1 .venv/bin/python -m pytest src/pipeline/test/test_quotient_encoder_yago.py -s
"""
import os
import random

import numpy as np
import pytest
import torch
import yaml

from src.pipeline import prepare
from src.pipeline.config import REPO, load_config
from src.pipeline.runner import Runner

pytestmark = pytest.mark.skipif(os.environ.get("PIPELINE_YAGO_LOCAL") != "1",
                                reason="reads the local YAGO data: set PIPELINE_YAGO_LOCAL=1")

DATASET = REPO / "data/generated_queries/statistics_based_yago_fast_uncapped"
STATS = REPO / "data/term_occurrences/statistics_based_yago_fast_uncapped"
E8F_VAL = DATASET / "hll_contextual_attention/dataset_val"
LABELS_VAL = DATASET / "subquery_labels/subquery_labels_val.json"
HCS10 = REPO / "data/quotient_encoder/yago_hcs10"
QF_CONFIG = REPO / "experiments/experiment_configs/quotient_encoder/qf_hcs10_yago_fast_uncapped.yaml"
GRAPH_CACHE = REPO / "data/statistics_based_generation/yago"
FLAGS = slice(5, 8)
NO_EMBEDDING, EMBEDDING = [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def _dataset(root, load_mappings=True):
    from src.datastructures.query_cardinality_dataset import QueryCardinalityDataset
    return QueryCardinalityDataset(root=str(root), featurizer=None, load_mappings=load_mappings)


@pytest.fixture(scope="module")
def features(tmp_path_factory):
    """E8f's validation split featurised with hll_scalar, as featurise_scalar does it."""
    from prepare_pretraining_data import make_featurizer
    from src.datastructures.post_process_data import filter_failed_cardinality_queries
    from src.datastructures.prepare_feature_data import read_queries
    from src.datastructures.query_cardinality_dataset import QueryCardinalityDataset
    raw = DATASET / "dataset_val" / "raw"
    root = tmp_path_factory.mktemp("scalar") / "dataset_val"
    root.mkdir()
    os.symlink(raw, root / "raw")
    featurizer = make_featurizer(read_queries(str(raw)), STATS, features="hll_scalar")
    QueryCardinalityDataset(root=str(root), featurizer=featurizer, post_processor=filter_failed_cardinality_queries,
                            load_mappings=True)
    return root


def _flags_as_scalar(e8f):
    """E8f's features with the flag of the IRIs rdf2vec never walked set as hll_scalar sets it."""
    nodes, edges = _rdf2vec_gaps(e8f)
    e8f._data.x[nodes, FLAGS] = torch.tensor(EMBEDDING)
    e8f._data.edge_attr[edges, FLAGS] = torch.tensor(EMBEDDING)
    return e8f


def _rdf2vec_gaps(e8f):
    """Node rows of E8f that are IRIs flagged "no embedding", and such edge rows (predicates)."""
    nodes = torch.zeros(len(e8f._data.x), dtype=torch.bool)
    start = 0
    for i, mapping in enumerate(e8f.data_mappings):
        n = int(e8f.slices["x"][i + 1] - e8f.slices["x"][i])
        for term, node in mapping.items():
            if term.startswith("<") and e8f._data.x[start + node, FLAGS].tolist() == NO_EMBEDDING:
                nodes[start + node] = True
        start += n
    edges = (e8f._data.edge_attr[:, FLAGS] == torch.tensor(NO_EMBEDDING)).all(1)
    return nodes, edges


def test_scalar_features_match_e8f(features):
    scalar, e8f = _dataset(features), _dataset(E8F_VAL)
    xs, xe, es, ee = scalar._data.x, e8f._data.x, scalar._data.edge_attr, e8f._data.edge_attr
    assert len(scalar) == len(e8f) == 5864
    assert scalar.data_mappings == e8f.data_mappings
    assert all(scalar[i].query == e8f[i].query for i in range(0, len(e8f), 97))
    assert torch.equal(scalar._data.edge_index, e8f._data.edge_index) and torch.equal(scalar._data.y, e8f._data.y)
    assert xs.shape == xe.shape == (xe.shape[0], 136) and es.shape == ee.shape == (ee.shape[0], 138)
    assert not xs[:, 8:136].any() and not es[:, 8:136].any()
    assert torch.equal(xs[:, :5], xe[:, :5]) and torch.equal(es[:, :5], ee[:, :5])
    assert torch.equal(es[:, 136:], ee[:, 136:])
    # the flags: equal except on the IRIs rdf2vec never walked
    nodes, edges = _rdf2vec_gaps(e8f)
    assert torch.equal(xs[~nodes, FLAGS], xe[~nodes, FLAGS]) and torch.equal(es[~edges, FLAGS], ee[~edges, FLAGS])
    assert (xs[nodes, FLAGS] == torch.tensor(EMBEDDING)).all() and (es[edges, FLAGS] == torch.tensor(EMBEDDING)).all()
    constants = sum(1 for m in e8f.data_mappings for t in m if not t.startswith("?"))
    print(f"\nflags differ on {int(nodes.sum())} of {constants} constant nodes, {int(edges.sum())} of "
          f"{len(ee)} edge rows (IRIs without an rdf2vec vector)")


def _step0_loss(model, dataset, ids, device, indices):
    from torch_geometric.loader import DataLoader
    from src.datastructures.subquery_training import censored_l1
    from src.quotient_encoder.data import NumericTerms, QuotientExamples
    from src.quotient_encoder.pretrain import cardinality
    examples = QuotientExamples(dataset, str(LABELS_VAL), include_full=True, censored=True, **ids)
    batch = next(iter(DataLoader(torch.utils.data.Subset(examples, indices), batch_size=len(indices))))
    batch = batch.to(device)
    with torch.no_grad():
        return float(censored_l1(cardinality(model(batch)), batch.y.view(-1), batch.censor.view(-1)))


def test_qf_step0_loss_equal(features):
    from src.quotient_encoder.data import NumericTerms, QuotientExamples
    from src.quotient_encoder.pretrain import build_model
    with open(QF_CONFIG) as f:
        cfg = yaml.safe_load(f)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device).eval()
    ids = dict(terms=NumericTerms(model.encoder.predicate_iris, model.encoder.n_entities))
    # the batch: 32 full validation queries and 96 sub-queries, fixed by seed 0
    probe = QuotientExamples(_dataset(E8F_VAL), str(LABELS_VAL), include_full=True, censored=True, **ids)
    rng = np.random.default_rng(0)
    indices = (sorted(rng.choice(probe.n_full, 32, replace=False).tolist())
               + sorted((probe.n_full + rng.choice(probe.n_sub, 96, replace=False)).tolist()))
    # QuotientExamples drops a dataset's node mappings: a fresh load for each
    loss_scalar = _step0_loss(model, _dataset(features), ids, device, indices)
    loss_e8f = _step0_loss(model, _dataset(E8F_VAL), ids, device, indices)
    loss_e8f_flags = _step0_loss(model, _flags_as_scalar(_dataset(E8F_VAL)), ids, device, indices)
    print(f"\nstep-0 loss: hll_scalar {loss_scalar:.6f}, E8f {loss_e8f:.6f}, "
          f"E8f with hll_scalar's flags {loss_e8f_flags:.6f}")
    assert loss_scalar == pytest.approx(loss_e8f_flags, rel=1e-6)


def test_index_equals_hcs10(tmp_path):
    config = {"dataset": "yago", "root": str(tmp_path / "root"), "methods": ["ours"],
              "graph": {"nt": "data/qlever/qlever_yago/yago.nt", "cache": str(GRAPH_CACHE)},
              "ours": {"hcs_fraction": 0.1}}
    path = tmp_path / "yago.yaml"
    path.write_text(yaml.safe_dump(config))
    runner = Runner(load_config(path), prepare.build_registry(), echo=True)
    runner._run_step(runner.registry["qf_hcs"], "test")
    runner._run_step(runner.registry["qf_build"], "test")
    ours = tmp_path / "root/methods/ours"
    colour, expected = np.load(ours / "hcs/entity_colour.npy"), np.load(HCS10 / "entity_colour.npy")
    assert colour.dtype == expected.dtype and np.array_equal(colour, expected)
    for name in ("quotient_graph.npz", "entity_incidence.npz", "pred_pairs.npz"):
        got, ref = np.load(ours / "index" / name), np.load(HCS10 / name)
        assert set(got.files) == set(ref.files), name
        for key in got.files:
            assert np.array_equal(got[key], ref[key]), (name, key)
    print(f"\n{len(np.unique(colour)):,} supernodes; colouring and index equal to {HCS10}")
