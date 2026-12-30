"""Entity inputs, hub and literal heads, and the estimator with the local encoder, on the toy graph."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.datastructures.subquery_training import EXACT, RIGHT, censored_l1
from src.local_encoder.entities import LocalGraphCollate, entity_inputs
from src.local_encoder.hub_rows import hub_rows, write_hub_rows
from src.local_encoder.inputs import local_inputs
from src.local_encoder.local_graph import extract_local_graphs
from src.local_encoder.model import LocalHubEncoder
from src.local_encoder.test.toy import D, LITERAL, toy, toy_triples  # noqa: F401 (toy is a fixture)
from src.quotient_encoder.build import build
from src.quotient_encoder.joint_model import JointQuotientEstimator
from src.quotient_encoder.test.test_model import D as HIDDEN, _decoder, _query
from src.random_query_generation.statistics_based_generation.graph import DataGraph

HUBS = [0, 21]


@pytest.fixture(scope="module")
def setup(toy, tmp_path_factory):
    g, adj = toy
    s, p, o = (np.array(c, dtype=np.int64) for c in zip(*toy_triples()))
    directory = tmp_path_factory.mktemp("index")
    build(DataGraph.from_arrays(s, p + 10, o), directory)
    torch.manual_seed(0)
    encoder = LocalHubEncoder(directory, hidden=HIDDEN, layers=2)
    block = encoder.entity_super.numpy()
    return g, adj, directory, encoder, block, hub_rows(g, 3, block)


def _inputs(setup, entities, D=D, **kw):
    g, _, _, _, block, hubs = setup
    return entity_inputs(g, entities, D, block, hubs, **kw)


def _encode(setup, entities, **kw):
    encoder = setup[3]
    return encoder.encode_inputs(_inputs(setup, entities, **kw), *encoder.encode_quotient())


@torch.no_grad()
@pytest.mark.parametrize("threshold", [3, D, 1000])
def test_every_entity_type(setup, threshold):
    """z of all entities at once = z(e) of single local graphs, the hub head, and a literal pooled by hand."""
    g, adj, _, encoder, block, hubs = setup
    H_S, H_R = encoder.encode_quotient()
    z = _encode(setup, np.arange(g.n_entities), D=threshold)

    def state(e):
        is_hub = g.deg[e] > threshold
        batch = extract_local_graphs(g, [] if is_hub else [e], threshold)
        return encoder.local(local_inputs(g, batch, block, hubs, hub_entities=[e] if is_hub else []), H_S, H_R)[0]

    for e in range(g.n_entities):
        if g.deg[e] > threshold or not g.is_literal[e]:
            torch.testing.assert_close(z[e], state(e), atol=1e-5, rtol=1e-5)
    edges = adj[LITERAL]
    assert len(edges) == 2 and g.deg[LITERAL] <= threshold
    m = encoder.literal_head.message(torch.stack([torch.cat([state(s), H_R[f - g.n_predicates]]) for f, s in edges]))
    pooled = torch.cat([m.sum(0).sign() * m.sum(0).abs().log1p(), m.max(0).values])
    torch.testing.assert_close(z[LITERAL], encoder.literal_head.out(pooled), atol=1e-5, rtol=1e-5)


@torch.no_grad()
@pytest.mark.parametrize("entities", [[LITERAL], HUBS, [5], [0, 5, LITERAL], []])
def test_independent_of_the_batch(setup, entities):
    everything = _encode(setup, np.arange(setup[0].n_entities))
    torch.testing.assert_close(_encode(setup, entities), everything[entities], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("threshold", [3, D, 1000])
def test_moments_are_exact(setup, threshold):
    g, adj, _, encoder, _, _ = setup
    x = _inputs(setup, np.arange(g.n_entities), D=threshold)
    e, f = (a.reshape(-1) for a in np.divmod(np.arange(g.n_entities * g.n_features), g.n_features))
    got = torch.expm1(encoder.qc_moments((x.moment_to, x.moment_feat, None, x.moment), torch.as_tensor(e),
                                         torch.as_tensor(f)))
    for entity, feature, row in zip(e, f, got):
        neighbours = [v for ff, v in adj[entity] if ff == feature]
        d = np.array([sum(ff == g.reverse(feature) for ff, _ in adj[v]) for v in neighbours], dtype=float)
        expected = ([len(d), d.sum(), (d ** 2).sum(), (d ** 3).sum(), d.max(), g.deg[neighbours].max()]
                    if len(d) else [0] * 6)
        np.testing.assert_allclose(row.numpy(), expected, rtol=1e-4, atol=1e-6)


def test_sampled_subjects(toy, setup):
    g = toy[0]
    literals = np.flatnonzero(g.is_literal)
    full = _inputs(setup, literals)
    seen = set()
    for seed in range(20):
        x = _inputs(setup, literals, max_subjects=1, rng=np.random.default_rng(seed))
        assert len(x.subject) == len(literals) == 1 and len(x.local.centre) == 1
        assert x.subject_weight.sum() == len(full.subject) == 2
        seen.add(int(x.local.node_id[x.local.expanded[x.local.centre]]))
    assert len(seen) == 2                                              # every subject gets drawn
    x = _inputs(setup, literals, max_subjects=2, rng=np.random.default_rng(0))
    assert torch.equal(x.subject, full.subject) and torch.equal(x.subject_weight, full.subject_weight)


def _examples():
    return [_query([(0, 0, 1), (1, 3, 2)], [0, -1, LITERAL], seed=1),   # a hub and a literal
            _query([(0, 2, 1), (2, 1, 1)], [5, -1, -2], seed=2),        # a light entity and one outside the graph
            _query([(0, 0, 1)], [-1, -1], seed=3)]                      # no constants


def _estimator(setup, tmp_path):
    torch.manual_seed(0)
    return JointQuotientEstimator(LocalHubEncoder(setup[2], hidden=HIDDEN, layers=2, checkpoint=True), _decoder(tmp_path),
                                  embed_slice=(8, 8 + HIDDEN), pred_pairs_path=setup[2] / "pred_pairs.npz")


@pytest.mark.parametrize("num_workers", [0, 2])
def test_estimator_trains(setup, tmp_path, num_workers):
    g, _, _, _, block, hubs = setup
    model = _estimator(setup, tmp_path)
    collate = LocalGraphCollate(g, block, hubs, (4, 8), n_max=20, max_subjects=1)
    batch, = DataLoader(_examples(), batch_size=3, collate_fn=collate, num_workers=num_workers)
    batch = batch.clone().to("cpu")
    censored_l1(model(batch)[0]["output"].view(-1), torch.tensor([5.0, 300.0, 2.0]),
                torch.tensor([EXACT, RIGHT, EXACT])).backward()
    for name, parameter in model.encoder.named_parameters():
        assert parameter.grad is not None, name
    for module in ("gnn", "local.layer1", "local.layer2", "local.summariser", "local.hub_head", "literal_head"):
        assert any(p.grad.abs().sum() > 0 for p in model.encoder.get_submodule(module).parameters()), module


def test_batches_without_constants(setup, tmp_path):
    g, _, _, _, block, hubs = setup
    model = _estimator(setup, tmp_path)
    batch = LocalGraphCollate(g, block, hubs, (D, D))([_examples()[2]])
    assert len(batch.entity_inputs.entity) == 0
    model(batch)[0]["output"].sum().backward()


def test_random_thresholds(setup, monkeypatch):
    import src.local_encoder.entities as module
    g, _, _, _, block, hubs = setup
    seen = []
    monkeypatch.setattr(module, "entity_inputs", lambda g, ids, D, *_: seen.append(D))
    collate = LocalGraphCollate(g, block, hubs, (64, 4096))
    torch.manual_seed(0)
    for _ in range(400):
        collate([_examples()[0]])
    assert 64 <= min(seen) < 80 and 3300 < max(seen) <= 4096
    assert 400 < np.median(seen) < 650                                 # log-uniform: the median is 512


def test_statistics_only(setup):
    """Without a GNN the estimator reads the same exact moments, and its constants all get one vector."""
    from src.local_encoder.statistics_only import MomentsCollate, StatisticsOnlyEncoder
    g, _, directory, full, block, hubs = setup
    encoder = StatisticsOnlyEncoder(directory, hidden=HIDDEN)
    queries = [_query([(0, 0, 1), (1, 1, 2)], [0, -1, 21]), _query([(0, 2, 1)], [3, -1])]
    batch = MomentsCollate(g, hubs, D)(queries)
    ids = batch.entity_inputs.entity
    rows = encoder.batch_rows(batch, ids)
    x = _inputs(setup, ids.numpy())
    expected = full.aggregate_moments((x.moment_to, x.moment_feat, None, x.moment))
    for a, b in zip(encoder.aggregate_moments(rows), expected):
        torch.testing.assert_close(a, b)
    H_S, H_R = encoder.encode_quotient()
    z = encoder.encode_batch(batch, ids, H_S, H_R, rows)
    assert z.shape == (len(ids), HIDDEN) and torch.equal(z, z[:1].expand_as(z))
    assert not any("gnn" in name for name, _ in encoder.named_parameters())


def test_neighbourhood_only(setup, tmp_path):
    """Without the block graph: no block reaches the inputs, moments stay exact, tables = encoder, all parameters train."""
    from src.local_encoder.neighbourhood_only import NeighbourhoodEncoder
    from src.local_encoder.validation import ConstantTables
    g, _, directory, full, block, hubs = setup
    torch.manual_seed(0)
    encoder = NeighbourhoodEncoder(directory, hidden=HIDDEN, codes=dict(M_train=[2, 4], M_eval=4, commitment=0.25))
    one = encoder.entity_blocks
    rows = hub_rows(g, 3, one)
    assert len(rows.feat) < len(hubs.feat) and not rows.block.any()
    written = write_hub_rows(g, 3, one, tmp_path / "hub_rows.npz", workers=2, chunk_edges=5)
    for name, values in vars(rows).items():
        np.testing.assert_array_equal(getattr(written, name), values, err_msg=name)
    everything = np.arange(g.n_entities)
    x, with_blocks = entity_inputs(g, everything, D, one, rows), _inputs(setup, everything)
    assert not any(t.any() for t in (x.local.node_block, x.local.summary_block, x.local.row_block))
    for a, b in zip(encoder.aggregate_moments((x.moment_to, x.moment_feat, None, x.moment)),
                    full.aggregate_moments((with_blocks.moment_to, with_blocks.moment_feat, None, with_blocks.moment))):
        torch.testing.assert_close(a, b)
    encoder.eval()
    with torch.no_grad():
        tables = ConstantTables(g, everything, D, one, rows).tables(encoder)
        torch.testing.assert_close(tables["H_V"][torch.as_tensor(everything)],
                                   encoder.encode_inputs(x, *encoder.encode_quotient()), atol=1e-5, rtol=1e-5)
    encoder.train()
    model = JointQuotientEstimator(encoder, _decoder(tmp_path), embed_slice=(8, 8 + HIDDEN),
                                   pred_pairs_path=directory / "pred_pairs.npz")
    batch = LocalGraphCollate(g, one, rows, (4, 8))(_examples())
    (model(batch)[0]["output"].sum() + encoder.aux_loss).backward()
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
    assert not any("gnn" in name for name, _ in encoder.named_parameters())
