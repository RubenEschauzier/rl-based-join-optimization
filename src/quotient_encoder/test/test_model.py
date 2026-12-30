"""Stage 2/3: gradients reach every part, materialised tables reproduce the online forward,
pattern pairs and graph ids are right."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch_geometric.data import Batch, Data

from src.datastructures.subquery_training import EXACT, RIGHT, censored_l1
from src.models.model_instantiator import ModelFactory
from src.quotient_encoder.build import build
from src.quotient_encoder.data import GraphDictionary, NumericTerms, graph_ids
from src.quotient_encoder.joint_model import JointQuotientEstimator, pattern_pairs
from src.quotient_encoder.model import QuotientFactorEncoder, QuotientFactorGNN, heaviest_triples
from src.quotient_encoder.test.test_build import _graph

D = 16


def _decoder(tmp_path, pair_stat_dim=7, in_channels=8 + D + 3, edge_dim=8 + D + 1):
    config = {"model": {"type": "GINEConv", "embedding": {"layers": [
        {"type": "DualStreamTripleEdgeTransformer", "in_channels": in_channels, "edge_dim": edge_dim,
         "hidden_channels": 16, "pair_channels": 4, "out_channels": 12, "num_layers": 2,
         "pair_stat_dim": pair_stat_dim, "id": "dstet_1"},
        {"type": "SumAggregation", "id": "sum_agg"}]},
        "heads": [{"estimation_type": "cardinality", "layers": [
            {"type": "Linear", "in_features": 12, "out_features": 1, "id": "lin"}]}]},
        "weight_location": {"directory": "", "chkp": True}}
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(config))
    return ModelFactory(str(path)).load_gine_conv()


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    graph, _ = _graph()
    out = tmp_path_factory.mktemp("qidx")
    build(graph, out)
    return out


def _query(patterns, node_ids, n_scalar_x=8, n_tail_x=3, seed=0):
    """patterns: (s, p, o) over local node ids; node_ids: graph entity id per node (-1 variable)."""
    g = torch.Generator().manual_seed(seed)
    n = len(node_ids)
    x = torch.randn(n, n_scalar_x + D + n_tail_x, generator=g)
    src, dst, attr, pred = [], [], [], []
    for s, p, o in patterns:
        a = torch.randn(8 + D + 1, generator=g).tolist()
        src += [s, o]
        dst += [o, s]
        attr += [a + [1.0], a + [-1.0]]
        pred += [p, p]
    return Data(x=x, edge_index=torch.tensor([src, dst]), edge_attr=torch.tensor(attr),
                node_entity_id=torch.tensor(node_ids), edge_pred_id=torch.tensor(pred),
                y=torch.tensor([5.0]), censor=torch.tensor([EXACT]))


def _batch():
    # hub 0 pinned as a constant, a repeated predicate on the variable (the hub-exponentiation shape),
    # plus a chain with a constant object and a non-graph constant (-2)
    q1 = _query([(0, 0, 1), (1, 1, 2), (1, 1, 3)], [0, -1, -1, -1], seed=1)
    q2 = _query([(0, 2, 1), (1, 0, 2), (3, 1, 2)], [-1, -1, 7, -2], seed=2)
    return Batch.from_data_list([q1, q2])


def _model(index, tmp_path, **kw):
    torch.manual_seed(0)
    encoder = QuotientFactorEncoder(index, hidden=D, layers=2, super_feature_moments=True,
                                    checkpoint=kw.pop("checkpoint", False))
    return JointQuotientEstimator(encoder, _decoder(tmp_path), embed_slice=(8, 8 + D),
                                  pred_pairs_path=index / "pred_pairs.npz", **kw)


def test_gradients_reach_every_part(index, tmp_path):
    model = _model(index, tmp_path, checkpoint=True)
    model.train()
    batch = _batch()
    pred = model(batch)[0]["output"].view(-1)
    censored_l1(pred, torch.tensor([5.0, 300.0]), torch.tensor([EXACT, RIGHT])).backward()
    groups = {"quotient gnn": model.encoder.gnn.to_T, "super feature moments": model.encoder.gnn.sf_msg,
              "entity read-in": model.encoder.read_in, "pair_stat_in": model.pair_layer.pair_stat_in,
              "qc edge": model.qc_subject, "dstet": model.pair_layer.triple_h}
    for name, module in groups.items():
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads), name


def test_super_feature_chunks(index, monkeypatch):
    """Chunks give the same states and gradients, also with a supernode larger than a chunk and one without rows."""
    torch.manual_seed(0)
    gnn = QuotientFactorEncoder(index, hidden=D, layers=1).gnn.double().train()
    owner = torch.tensor([0] * 2 + [1] * 9 + [2] + [4] * 3 + [5] * 4)      # 3 and 6 have no rows
    feature = torch.arange(len(owner)) % gnn.feature_emb.num_embeddings
    moments = torch.randn(len(owner), 4, dtype=torch.double)
    weight = torch.randn(7, D, dtype=torch.double)

    def run(chunk):
        monkeypatch.setattr(QuotientFactorGNN, "FEATURE_CHUNK", chunk)
        gnn.zero_grad()
        out = gnn._super_features(feature, moments, owner, 7)
        (out * weight).sum().backward()
        return [out.detach()] + [p.grad.clone() for m in (gnn.feature_emb, gnn.sf_msg, gnn.sf_out)
                                 for p in m.parameters()]

    whole = run(100)
    for chunk in (1, 2, 4, 18):
        for a, b in zip(run(chunk), whole):
            assert torch.allclose(a, b, atol=1e-12)
    gnn.eval()
    assert torch.allclose(gnn._super_features(feature, moments, owner, 7), whole[0], atol=1e-12)


def test_heaviest_triples():
    t_p = np.array([0, 0, 0, 1, 1, 2, 0])
    count = np.array([9, 7, 8, 2, 1, 3, 7], dtype=np.float32)
    assert heaviest_triples(t_p, count, 5, per_predicate=1).tolist() == [0, 1, 2, 3, 5]    # the tie goes to row 1
    assert heaviest_triples(t_p, count, 3, per_predicate=1).tolist() == [0, 3, 5]
    assert heaviest_triples(t_p, count, 3, per_predicate=0).tolist() == [0, 1, 2]
    assert heaviest_triples(t_p, count, 99).tolist() == list(range(7))


def test_max_triples(index, tmp_path):
    full = QuotientFactorEncoder(index, hidden=D, layers=2)
    n = len(full.t_s)
    assert len(QuotientFactorEncoder(index, hidden=D, layers=2, max_triples=n).t_s) == n
    capped = QuotientFactorEncoder(index, hidden=D, layers=2, max_triples=n - 2)
    keep = torch.as_tensor(heaviest_triples(full.t_p.numpy(), full.triple_x[:, 0].numpy(), n - 2))
    assert len(keep) == n - 2
    for name in ("triple_x", "t_s", "t_p", "t_o"):
        assert torch.equal(getattr(capped, name), getattr(full, name)[keep]), name
    for name in ("super_x", "pred_x", "super_feat_m"):
        assert torch.equal(getattr(capped, name), getattr(full, name)), name
    H_S, H_R = capped.encode_quotient()
    assert H_S.shape == (len(full.super_x), D) and H_R.shape == (len(full.pred_x), D)


def test_materialized_tables_match_online(index, tmp_path):
    model = _model(index, tmp_path)
    model.eval()
    batch = _batch()
    with torch.no_grad():
        online = model(batch)[0]["output"]
        out = model.encoder.materialize(tmp_path / "tables", chunk_size=7, dtype=np.float32)
        tables = {"H_V": torch.as_tensor(np.load(out / "H_V.npy")), "H_R": torch.as_tensor(np.load(out / "H_R.npy"))}
        offline = model(batch, tables=tables)[0]["output"]
    assert torch.allclose(online, offline, atol=1e-5)


def test_qc_moments_are_exact_join_sizes(index, tmp_path):
    """qc moments of (hub, p0 out): count = hub's p0 out-degree, sum d_rev = |hub p0 ?v . ?w p0 ?v|."""
    graph, triples = _graph()
    model = _model(index, tmp_path)
    enc = model.encoder
    rows = enc._rows(torch.tensor([0]))
    m = torch.expm1(enc.qc_moments(rows, torch.tensor([0, 0]), torch.tensor([0, 2]))).double()
    objs = [o for s, p, o in triples if s == 0 and p == 0]
    join = sum(sum(1 for s, p, o in triples if p == 0 and o == v) for v in objs)
    assert m[0, 0].item() == pytest.approx(len(objs), rel=5e-3)
    assert m[0, 1].item() == pytest.approx(join, rel=5e-3)
    hub_p2 = [o for s, p, o in triples if s == 0 and p == 2]
    assert m[1, 0].item() == pytest.approx(len(hub_p2), rel=5e-3, abs=1e-6)    # zeros when there is no row


def test_pattern_pairs():
    q = _query([(0, 0, 1), (1, 1, 2), (3, 2, 1)], [5, -1, -1, -1])
    P = 3
    a, b, f1, f2 = pattern_pairs(q.edge_index, q.edge_attr, q.edge_pred_id, q.node_entity_id, P)
    got = sorted(zip(a.tolist(), b.tolist(), f1.tolist(), f2.tolist()))
    # at variable 1: (0 p0 1) -> 1 is object of p0 (P + 0); (1 p1 2) -> subject of p1 (1); (3 p2 1) -> object (P + 2)
    ends = {0: P + 0, 2: 1, 3: P + 2}
    expect = sorted((u, v, ends[u], ends[v]) for u in ends for v in ends if u != v)
    assert got == expect                              # constant node 0 is never a meeting point



def test_pattern_pairs_of_subqueries():
    # planning keeps the full query's pairs: a sub-query's pairs are those whose two patterns it holds
    patterns = [(0, 0, 1), (1, 1, 2), (3, 2, 1), (2, 0, 4), (4, 1, 1)]
    q = _query(patterns, [5, -1, -1, -1, -1])
    P = 3
    a, b, f1, f2, e1, e2 = pattern_pairs(q.edge_index, q.edge_attr, q.edge_pred_id, q.node_entity_id, P,
                                         with_edges=True)
    assert (q.edge_index[0, e1] == a).all() and (q.edge_index[0, e2] == b).all()
    full = list(zip(a.tolist(), b.tolist(), f1.tolist(), f2.tolist(), (e1 // 2).tolist(), (e2 // 2).tolist()))
    for mask in range(1, 2 ** len(patterns)):
        members = [j for j in range(len(patterns)) if mask >> j & 1]
        edges = torch.tensor([2 * j + k for j in members for k in (0, 1)])
        sa, sb, sf1, sf2 = pattern_pairs(q.edge_index[:, edges], q.edge_attr[edges], q.edge_pred_id[edges],
                                         q.node_entity_id, P)
        kept = sorted(r[:4] for r in full if r[4] in members and r[5] in members)
        assert sorted(zip(sa.tolist(), sb.tolist(), sf1.tolist(), sf2.tolist())) == kept

def test_graph_ids():
    q = SimpleNamespace(term_to_id={"<http://example.com/12>": 0, "?v0": 1, '"lit"': 2},
                        triple_patterns=["<http://example.com/12> <http://example.com/1300> ?v0 .",
                                         '?v0 <http://example.com/77> "lit" .'])
    node_ids, node_off, pred, pred_off = graph_ids([q], NumericTerms(np.array([77, 1300]), n_entities=100))
    assert node_ids.tolist() == [12, -1, -2] and pred.tolist() == [1, 0]


def test_pair_context_needs_pair_stat_dim(tmp_path):
    decoder = _decoder(tmp_path, pair_stat_dim=0)
    layer = decoder.embedding_model.module_0 if hasattr(decoder.embedding_model, "module_0") else None
    from src.models.model_layers.dual_stream_triple_edge_transformer import DualStreamTripleEdgeTransformer
    layer = [m for m in decoder.modules() if isinstance(m, DualStreamTripleEdgeTransformer)][0]
    q = Batch.from_data_list([_query([(0, 0, 1)], [-1, -1])])
    layer.set_pair_context(torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, 7))
    with pytest.raises(ValueError):
        layer(q.x, q.edge_index, q.edge_attr, q.batch)


def test_scatter_max_matches_autograd():
    from src.quotient_encoder.model import ScatterMax
    torch.manual_seed(0)
    src = torch.randn(50, 6, requires_grad=True)
    index = torch.randint(0, 9, (50,))
    index[index == 4] = 5                        # an output row with no source
    w = torch.randn(10, 6)
    (ScatterMax.apply(src, index, 10) * w).sum().backward()
    ours = src.grad.clone()
    src.grad = None
    ref = torch.zeros(10, 6).scatter_reduce(0, index[:, None].expand(-1, 6), src, "amax", include_self=False)
    (ref * w).sum().backward()
    assert torch.allclose(ScatterMax.apply(src.detach(), index, 10), ref.detach())
    assert torch.allclose(ours, src.grad)


@pytest.mark.parametrize("shuffled", [False, True])
def test_transform_moments_matches_per_pair_reference(shuffled):
    from src.quotient_encoder.model import transform_moments
    rng = np.random.default_rng(3)
    counts = rng.integers(0, 6, 300)
    ptr = np.r_[0, np.cumsum(counts)]
    feat = rng.integers(0, 4, ptr[-1]).astype(np.int16)
    if not shuffled:                                         # build order: sorted by feature within an entity
        for e in range(300):
            feat[ptr[e]:ptr[e + 1]].sort()
    n = rng.integers(1, 20, ptr[-1]).astype(np.float64)
    trivial = rng.random(ptr[-1]) < 0.3
    s1 = np.where(trivial, n, n * rng.integers(1, 300, ptr[-1]))
    mt = rng.choice([5.0, 50.0, 5000.0], ptr[-1], p=[0.6, 0.35, 0.05])
    lin = np.stack([n, s1, s1 * 3, s1 * 9, s1 / n, mt], 1)
    moments = np.log1p(lin).astype(np.float16)

    out, stats = transform_moments(ptr, feat, moments, "heavy_light")
    back = np.expm1(moments[:, 1:].astype(np.float64))
    for e in range(300):
        rows = np.arange(ptr[e], ptr[e + 1])
        for f in np.unique(feat[rows]):
            r = rows[feat[rows] == f]
            exact = (back[r, 0].sum() >= 256 or back[r, 4].max() > 1024
                     or bool(np.all(moments[r, 1] == moments[r, 0])))
            assert np.array_equal(out[r, 0], moments[r, 0])
            if exact:
                assert np.array_equal(out[r], moments[r])
            else:
                lin2 = np.expm1(out[r, 1:].astype(np.float64))
                logs = np.log2(lin2[lin2 > 0])
                assert np.allclose(logs, np.round(logs), atol=0.02)   # powers of two, up to fp16
                ratio = lin2 / np.maximum(back[r], 1e-9)
                assert np.all((ratio > 0.70) & (ratio < 1.42))        # within one half log2 step
    assert 0 < stats["rows_changed"] < 1

    count_only, _ = transform_moments(ptr, feat, moments, "count_only")
    assert np.array_equal(count_only[:, 0], moments[:, 0]) and not count_only[:, 1:].any()
    coarse, _ = transform_moments(ptr, feat, moments, "coarse")
    assert np.array_equal(coarse[:, 0], moments[:, 0]) and not np.array_equal(coarse, moments)
    assert transform_moments(ptr, feat, moments, "none")[0] is moments


def test_graph_dictionary(tmp_path):
    from src.random_query_generation.statistics_based_generation.graph import load_graph_dir
    from src.random_query_generation.statistics_based_generation.graph_build import build_graph_dir
    rng = np.random.default_rng(0)
    lines = {f'<http://x/s{a}> <http://x/p{b}> {o} .' for a, b, c in rng.integers(0, [300, 5, 300], (600, 3))
             for o in (f"<http://x/s{c}>", f'"caf\u00e9 {c}"@fr', f'"\\u5F20\\U0001F1E8 {c}"')}
    (tmp_path / "g.nt").write_text("\n".join(sorted(lines)) + "\n")
    build_graph_dir(tmp_path / "g.nt", tmp_path / "graph", workers=1)
    graph = load_graph_dir(tmp_path / "graph")
    terms = GraphDictionary(graph)
    assert [terms.entity(graph.iri(e)) for e in range(graph.n_entities)] == list(range(graph.n_entities))
    assert terms.entity("<http://x/absent>") is None and terms.entity('"\u5f20"') is None
    escaped = [e for e in range(graph.n_entities) if graph.iri(e).startswith('"\\u5F20')]
    assert escaped and all(terms.entity(graph.iri(e).replace("\\u5F20\\U0001F1E8", "\u5f20\U0001f1e8")) == e for e in escaped)
    assert [terms.predicate(graph.predicate_iri(p)) for p in range(5)] == list(range(5))
    assert terms.predicate("?p") is None
