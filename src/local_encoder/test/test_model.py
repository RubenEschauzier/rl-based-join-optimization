"""Spec test 1 (local forward = whole-graph forward), hub rows and hashed ids on the toy graph."""
import dataclasses

import numpy as np
import pytest
import torch

from src.local_encoder.graph import edges_at, feature_degree
from src.local_encoder.hub_rows import OTHER, BlockRows, block_rows, hub_rows
from src.local_encoder.inputs import local_inputs
from src.local_encoder.local_graph import COLLAPSED, centres_of, entity_moments, extract_local_graphs, hub_mask
from src.local_encoder.model import HubSummariser, LocalEncoder, hashed_ids
from src.local_encoder.test.toy import D, toy  # noqa: F401 (toy is a fixture)

HIDDEN, BLOCKS = 16, 4


@pytest.fixture(scope="module")
def setup(toy):
    g, _ = toy
    torch.manual_seed(0)
    block = np.random.default_rng(0).integers(0, BLOCKS, g.n_entities)
    return g, block, torch.randn(BLOCKS, HIDDEN), torch.randn(g.n_predicates, HIDDEN)


def _encoder(g, hashed_id_dim=0):
    torch.manual_seed(1)
    return LocalEncoder(g.n_features, HIDDEN, hashed_id_dim)


def _encode(encoder, setup, centres, hash_seed=0, n_max=None, r_max=4096, stored_D=D, hub_entities=()):
    g, block, H_S, H_R = setup
    batch = extract_local_graphs(g, centres, D, n_max)
    x = local_inputs(g, batch, block, hub_rows(g, stored_D, block, r_max), r_max, hub_entities)
    return encoder(x, H_S, H_R, hash_seed)


def _whole_graph(encoder, setup, hash_seed, r_max):
    """Both layers over every node, with the hubs' layer-1 states replaced by their summaries."""
    g, block, H_S, H_R = setup
    everyone, hubs = np.arange(g.n_entities), np.flatnonzero(hub_mask(g, D))
    to, feat, v = edges_at(g, everyone)
    edge_x = np.log1p(np.stack([feature_degree(g, to, feat), feature_degree(g, v, g.reverse(feat))], 1))
    mom_to, mom_feat, mom = entity_moments(g, everyone)
    row_to, row_feat, row_block, row_mom = block_rows(g, hubs, block, r_max).select(hubs)
    index = lambda a: torch.as_tensor(np.asarray(a, dtype=np.int64))
    real = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
    to, feat, v, edge_x = index(to), index(feat), index(v), real(edge_x)

    h0 = encoder.node_states(index(everyone), index(block), real(np.log1p(g.deg)), torch.as_tensor(hub_mask(g, D)),
                             H_S, hash_seed)
    h1 = encoder.layer1(h0, h0[v], to, feat, edge_x, H_R, (index(mom_to), index(mom_feat), real(np.log1p(mom))))
    h1[index(hubs)] = encoder.summariser(index(block[hubs]), index(row_to), index(row_feat), index(row_block),
                                         real(np.log1p(row_mom)), H_S, H_R)
    return encoder.layer2(h1, h1[v], to, feat, edge_x, H_R)


@pytest.mark.parametrize("hashed_id_dim", [0, 8])
@pytest.mark.parametrize("batch_size", [1, 7, 100])
@pytest.mark.parametrize("r_max", [2, 4096])
def test_local_equals_whole_graph(setup, hashed_id_dim, batch_size, r_max):
    g = setup[0]
    encoder = _encoder(g, hashed_id_dim)
    centres = centres_of(g, D)
    with torch.no_grad():
        whole = _whole_graph(encoder, setup, 3, r_max)[centres]
        local = torch.cat([_encode(encoder, setup, centres[a:a + batch_size], hash_seed=3, r_max=r_max)
                           for a in range(0, len(centres), batch_size)])
        assert whole.std(0).max() > 0.01
        torch.testing.assert_close(local, whole, atol=1e-5, rtol=1e-5)


def test_hashed_ids(setup):
    ids = torch.arange(4000)
    r = hashed_ids(ids, 16, seed=5)
    assert torch.equal(r, hashed_ids(ids, 16, seed=5)) and not torch.equal(r, hashed_ids(ids, 16, seed=6))
    assert torch.allclose(r.abs(), torch.tensor(0.25))
    gram = r[:500] @ r[:500].T
    assert torch.allclose(gram.diagonal(), torch.ones(500)) and abs((gram.sum() - 500) / (500 * 499)) < 0.01
    assert r.mean(0).abs().max() < 0.02

    # splitmix64 in unsigned arithmetic
    def mix(x):
        mask = 2 ** 64 - 1
        x = (x + 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)
    expected = [[((mix((e + mix(5)) % 2 ** 64) >> b) & 1) * 2 - 1 for b in range(64)] for e in range(50)]
    assert (hashed_ids(ids[:50], 64, 5) * 8).int().tolist() == expected

    centres = centres_of(setup[0], D)
    with torch.no_grad():
        encoder = _encoder(setup[0], 8)
        a, b, c = (_encode(encoder, setup, centres, hash_seed=s) for s in (1, 1, 2))
    assert torch.equal(a, b) and not torch.allclose(a, c)


def test_block_rows(toy, setup):
    g, adj = toy
    block = setup[1]
    rows = block_rows(g, np.arange(g.n_entities), block, chunk_edges=9)
    expected = {}
    for e in range(g.n_entities):
        for f, v in adj[e]:
            drev = sum(1 for ff, _ in adj[v] if ff == g.reverse(f))
            expected.setdefault((e, f, int(block[v])), []).append((drev, int(g.deg[v])))
    pos, feat, row_block, mom = rows.select(np.arange(g.n_entities))
    assert list(zip(pos.tolist(), feat.tolist(), row_block.tolist())) == sorted(expected)
    for key, row in zip(sorted(expected), mom):
        d, deg = np.array(expected[key], dtype=float).T
        np.testing.assert_allclose(row, [len(d), d.sum(), (d ** 2).sum(), (d ** 3).sum(), d.max(), deg.max()])


def test_capped_rows_keep_totals(setup):
    g, block = setup[:2]
    full, capped = (block_rows(g, np.arange(g.n_entities), block, r_max) for r_max in (4096, 2))
    for e in range(g.n_entities):
        (_, f, _, m), (_, cf, cb, cm) = full.select([e]), capped.select([e])
        kept = cb != OTHER
        assert kept.sum() == min(2, len(f))
        np.testing.assert_array_equal(np.sort(cm[kept, 0])[::-1], np.sort(m[:, 0])[::-1][:2])
        assert len(np.unique(cf[~kept])) == (~kept).sum()
        for feature in np.unique(f):
            np.testing.assert_allclose(cm[cf == feature, :4].sum(0), m[f == feature, :4].sum(0))
            np.testing.assert_array_equal(cm[cf == feature, 4:].max(0), m[f == feature, 4:].max(0))


def test_hub_rows_file(setup, tmp_path):
    g, block = setup[:2]
    rows = hub_rows(g, D, block)
    rows.save(tmp_path / "hub_rows.npz")
    loaded = BlockRows.load(tmp_path / "hub_rows.npz")
    for field in dataclasses.fields(rows):
        np.testing.assert_array_equal(getattr(loaded, field.name), getattr(rows, field.name))
    with pytest.raises(KeyError):
        loaded.select([1])


def test_rows_of_a_smaller_threshold_serve_a_larger_one(setup):
    encoder, centres = _encoder(setup[0]), centres_of(setup[0], D)
    with torch.no_grad():
        assert torch.equal(_encode(encoder, setup, centres), _encode(encoder, setup, centres, stored_D=2))


def test_truncated_graphs_and_gradients(setup):
    g = setup[0]
    centres = centres_of(g, D)
    assert (extract_local_graphs(g, centres, D, 6).node_role == COLLAPSED).any()
    encoder = _encoder(g, 8)
    z = _encode(encoder, setup, centres, n_max=6, r_max=2, hub_entities=[0])
    assert z.shape == (len(centres) + 1, HIDDEN) and z.isfinite().all()
    (z * torch.randn_like(z)).sum().backward()
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("chunk", [1, 7, 40])
def test_chunked_summaries(setup, monkeypatch, chunk):
    """The summaries and every gradient are those of all rows at once."""
    encoder, centres = _encoder(setup[0]).double(), centres_of(setup[0], D)
    g, block, *H = setup
    x = local_inputs(g, extract_local_graphs(g, centres, D), block, hub_rows(g, D, block, 4096), 4096)
    assert len(x.summary_block) > 1 and len(x.row_to) > 40 and (x.row_to.diff() >= 0).all()

    def run():
        encoder.zero_grad()
        H_S, H_R = (h.double().requires_grad_() for h in H)
        out = encoder.summariser(x.summary_block, x.row_to, x.row_feat, x.row_block, x.row_mom.double(), H_S, H_R)
        (out * torch.arange(out.numel()).view_as(out).cos()).sum().backward()
        return [out.detach(), H_S.grad, H_R.grad, *(p.grad.clone() for p in encoder.summariser.parameters())]

    whole, calls = run(), []
    monkeypatch.setattr(HubSummariser, "MAX_ROWS", 0)
    monkeypatch.setattr(HubSummariser, "ROW_CHUNK", chunk)
    encoder.summariser.read_in.register_forward_hook(lambda *_: calls.append(1))
    for a, b in zip(run(), whole):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    assert len(calls) > 1           # several chunks
