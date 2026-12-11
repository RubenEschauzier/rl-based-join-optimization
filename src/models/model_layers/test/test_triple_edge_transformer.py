import torch

from src.models.model_layers.dual_stream_triple_edge_transformer import DualStreamTripleEdgeTransformer
from src.models.model_layers.triple_edge_transformer import TripleEdgeTransformer

F, E = 6, 5


def query(n_terms, patterns, seed):
    """x, edge_index, edge_attr of a query graph as the featurizer makes it: per pattern (s, o) a forward edge
    o -> s and a reverse edge s -> o (edge_attr's last column -1)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_terms, F, generator=g)
    ei, ea = [], []
    for s, o in patterns:
        e = torch.randn(E, generator=g)
        ei += [(o, s), (s, o)]
        ea += [torch.cat((e, torch.tensor([1.]))), torch.cat((e, torch.tensor([-1.])))]
    return x, torch.tensor(ei).T, torch.stack(ea)


def batch_of(graphs):
    xs, eis, eas, bs, off = [], [], [], [], 0
    for g, (x, ei, ea) in enumerate(graphs):
        xs.append(x)
        eis.append(ei + off)
        eas.append(ea)
        bs.append(torch.full((x.shape[0],), g))
        off += x.shape[0]
    return torch.cat(xs), torch.cat(eis, 1), torch.cat(eas), torch.cat(bs)


def layer(**kw):
    torch.manual_seed(0)
    return TripleEdgeTransformer(F, E, 16, 8, num_layers=3, **kw).eval()


GRAPHS = [query(4, [(0, 1), (1, 2), (2, 3)], 1), query(3, [(0, 1), (0, 2)], 2),
          query(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)], 3), query(2, [(0, 1)], 4)]


def pooled(out, b):
    return torch.zeros(int(b.max()) + 1, out.shape[1]).index_add_(0, b, out)


def test_alone_equals_in_batch_and_chunks():
    full = layer()
    x, ei, ea, b = batch_of(GRAPHS)
    together = full(x, ei, ea, b)
    chunked = layer(max_pairs=30)(x, ei, ea, b)          # one or two graphs a chunk
    assert torch.allclose(together, chunked, atol=1e-5)
    start = 0
    for g in GRAPHS:
        alone = full(*g)
        assert torch.allclose(alone, together[start:start + g[0].shape[0]], atol=1e-5)
        start += g[0].shape[0]


def test_term_permutation_invariant_pooled():
    m = layer()
    x, ei, ea = GRAPHS[2]
    perm = torch.tensor([3, 0, 4, 1, 2])                 # new id of old term v: perm[v]
    xp = torch.empty_like(x)
    xp[perm] = x
    a = m(x, ei, ea).sum(0)
    p = m(xp, perm[ei], ea).sum(0)
    assert torch.allclose(a, p, atol=1e-5)


def test_triple_direction_matters():
    m = layer()
    x, ei, ea = query(3, [(0, 1), (1, 2)], 5)
    flipped = ea.clone()
    flipped[:, -1] = -flipped[:, -1]                     # every pattern reversed
    assert not torch.allclose(m(x, ei, ea).sum(0), m(x, ei, flipped).sum(0), atol=1e-4)


def test_model_factory_config_builds_and_trains():
    from src.models.model_instantiator import ModelFactory
    model = ModelFactory("experiments/model_configs/pretrain_model/triple_edge_transformer_hll.yaml").load_gine_conv()
    g = torch.Generator().manual_seed(0)
    graphs = []
    for k in range(3):
        x = torch.randn(4, 136, generator=g)
        ei = torch.tensor([[1, 0, 2, 1, 3, 2], [0, 1, 1, 2, 2, 3]])
        ea = torch.cat((torch.randn(6, 137, generator=g), torch.tensor([[1.], [-1.]] * 3)), 1)
        graphs.append((x, ei, ea))
    x, ei, ea, b = batch_of(graphs)
    out = model.forward(x, ei, ea, b)
    card = next(h["output"] for h in out if h["output_type"] == "cardinality")
    assert card.shape == (3, 1)
    card.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_dual_stream_alone_equals_batch_chunks_and_buckets():
    torch.manual_seed(0)
    m = DualStreamTripleEdgeTransformer(F, E, hidden_channels=16, pair_channels=8, out_channels=8, num_layers=3).eval()
    # 40 mixed-size graphs (2..10 nodes) to trigger internal node-count bucketing (>32 graphs, n_min*2 < n_max)
    many = [query(2 + (i % 9), [(j, j + 1) for j in range(1 + (i % 9))], 10 + i) for i in range(40)]
    x, ei, ea, b = batch_of(many)
    bucketed = m(x, ei, ea, b)
    chunked = DualStreamTripleEdgeTransformer(F, E, hidden_channels=16, pair_channels=8, out_channels=8,
                                              num_layers=3, max_pairs=80).eval()
    chunked.load_state_dict(m.state_dict())
    assert torch.allclose(bucketed, chunked(x, ei, ea, b), atol=1e-5)
    start = 0
    for g in many[:8]:
        alone = m(*g)
        assert torch.allclose(alone, bucketed[start:start + g[0].shape[0]], atol=1e-5)
        start += g[0].shape[0]


def test_dual_stream_permutation_direction_and_factory():
    from src.models.model_instantiator import ModelFactory

    torch.manual_seed(0)
    m = DualStreamTripleEdgeTransformer(F, E, hidden_channels=16, pair_channels=8, out_channels=8, num_layers=3).eval()
    x, ei, ea = GRAPHS[2]
    perm = torch.tensor([3, 0, 4, 1, 2])
    xp = torch.empty_like(x)
    xp[perm] = x
    assert torch.allclose(m(x, ei, ea).sum(0), m(xp, perm[ei], ea).sum(0), atol=1e-5)

    x2, ei2, ea2 = query(3, [(0, 1), (1, 2)], 5)
    flipped = ea2.clone()
    flipped[:, -1] = -flipped[:, -1]
    assert not torch.allclose(m(x2, ei2, ea2).sum(0), m(x2, ei2, flipped).sum(0), atol=1e-4)

    model = ModelFactory("experiments/model_configs/pretrain_model/dual_stream_triple_edge_transformer_hll.yaml").load_gine_conv()
    g = torch.Generator().manual_seed(0)
    graphs = [
        (torch.randn(4, 136, generator=g),
         torch.tensor([[1, 0, 2, 1, 3, 2], [0, 1, 1, 2, 2, 3]]),
         torch.cat((torch.randn(6, 137, generator=g), torch.tensor([[1.], [-1.]] * 3)), 1))
        for _ in range(3)
    ]
    bx, bei, bea, bb = batch_of(graphs)
    card = next(h["output"] for h in model.forward(bx, bei, bea, bb) if h["output_type"] == "cardinality")
    assert card.shape == (3, 1)
    card.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
