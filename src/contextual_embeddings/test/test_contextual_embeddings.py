import numpy as np
import rdflib
import torch

from src.contextual_embeddings.inference import FrozenContextualizer
from src.contextual_embeddings.model import Contextualizer, collate
from src.query_featurizers.featurize_predicate_edges_tp_hll import QueryToEdgePredicateGraphHll
from src.query_featurizers.featurize_predicate_edges_tp_hll_contextual import QueryToEdgePredicateGraphHllContextual

E = "http://example.com/"
TERMS = ["<unk>", E + "1", E + "2", E + "3", E + "100", E + "101"]     # entities 1-3, predicates 100-101
INSTANCES = [
    {"nodes": [1, -1, 2], "edges": [(1, 0, 0), (1, 2, 1)], "empty": 0, "replaced": [0, 0], "kind": "positive"},
    {"nodes": [-1, 3, -1, 9], "edges": [(0, 1, 0), (0, 2, 1), (2, 3, 0)], "empty": 1, "replaced": [1, 0, 0],
     "kind": "near_miss_constant"},
]
ENTITY_TOKEN = {1: 1, 2: 2, 3: 3}                 # entity 9 is unknown -> token 0
PREDICATE_TOKEN = np.array([4, 5])


def _model():
    torch.manual_seed(0)
    return Contextualizer(torch.randn(len(TERMS), 8), hidden=6, layers=2)


def test_collate_and_forward_shapes():
    batch = collate(INSTANCES, ENTITY_TOKEN, PREDICATE_TOKEN)
    assert batch["node_token"].tolist() == [1, 0, 2, 0, 3, 0, 0]
    assert batch["node_is_variable"].tolist() == [False, True, False, True, False, True, False]
    assert batch["edge_index"].shape == (2, 10) and batch["edge_direction"].tolist()[:2] == [1.0, -1.0]
    nodes, arm_logits, empty_logits = _model()(batch)
    assert nodes.shape == (7, 8) and arm_logits.shape == (5,) and empty_logits.shape == (2,)


def test_context_changes_a_constants_vector():
    model = _model().eval()
    q1 = collate([INSTANCES[0]], ENTITY_TOKEN, PREDICATE_TOKEN)
    q2 = collate([{**INSTANCES[0], "edges": [(1, 0, 1), (1, 2, 1)]}], ENTITY_TOKEN, PREDICATE_TOKEN)
    with torch.no_grad():
        a, b = model(q1)[0], model(q2)[0]
    assert not torch.allclose(a[0], b[0])             # entity 1, different predicate next to it


def test_frozen_contextualizer_round_trip(tmp_path):
    model = _model()
    torch.save({"state_dict": model.state_dict(), "hidden": 6, "layers": 2, "terms": TERMS}, tmp_path / "c.pt")
    frozen = FrozenContextualizer(tmp_path / "c.pt")
    x, y, p = rdflib.Variable("x"), rdflib.URIRef(E + "1"), rdflib.URIRef(E + "100")
    nodes, predicates = frozen.embed_query([(x, p, y)])
    batch = collate([{"nodes": [-1, 1], "edges": [(0, 1, 0)], "empty": 0, "replaced": [0]}], ENTITY_TOKEN,
                    PREDICATE_TOKEN)
    with torch.no_grad():
        expected = model.eval()(batch)[0]
    assert np.allclose(nodes[x], expected[0].numpy(), atol=1e-6) and np.allclose(nodes[y], expected[1].numpy(), atol=1e-6)
    assert np.allclose(predicates[p], model.table.weight[4].detach().numpy())


class _Env:
    def cardinality_term(self, term):
        return 5

    def cardinality_pattern(self, pattern):
        return 7


class _FixedContext:
    dim = 3

    def embed_query(self, patterns):
        nodes = {t: np.full(3, 0.5 + i) for i, t in enumerate({t for s, _, o in patterns for t in (s, o)})}
        return nodes, {p: np.full(3, -2.0) for _, p, _ in patterns}


def test_contextual_featurizer_only_swaps_the_embedding_slot():
    vectors = {E + "1": [1.0, 1.0, 1.0], E + "100": [3.0, 3.0, 3.0]}
    x, c, p = rdflib.Variable("x"), rdflib.URIRef(E + "1"), rdflib.URIRef(E + "100")
    query = {"query": "q", "cardinality": 2.0, "triple_patterns": ["?x <p> <c> ."], "rdflib_patterns": [(x, p, c)],
             "type": "t"}
    base = QueryToEdgePredicateGraphHll(vectors, _Env()).transform_undirected(query)
    contextual = QueryToEdgePredicateGraphHllContextual(vectors, _Env(), contextualizer=_FixedContext()).transform_undirected(query)
    assert base.x.shape == contextual.x.shape and base.edge_attr.shape == contextual.edge_attr.shape
    assert torch.equal(base.x[:, :-3], contextual.x[:, :-3])
    assert torch.equal(base.edge_attr[:, :-5], contextual.edge_attr[:, :-5])
    assert torch.equal(base.edge_attr[:, -2:], contextual.edge_attr[:, -2:])
    assert torch.equal(contextual.edge_attr[:, -5:-2], torch.full((2, 3), -2.0))
    assert not torch.equal(base.x[:, -3:], contextual.x[:, -3:])


def test_profiles_count_neighbour_types_exactly(tmp_path):
    from src.contextual_embeddings.profiles import ProfileTable, build
    from src.random_query_generation.statistics_based_generation.graph import DataGraph
    # entity 0 -p0-> 1, 0 -p0-> 2, 1 -p1-> 3 : entity 1 has {p0 in, p1 out}, entity 2 has {p0 in}
    graph = DataGraph.from_arrays(np.array([0, 0, 1]), np.array([10, 10, 11]), np.array([1, 2, 3]))
    build(graph, tmp_path)
    table = ProfileTable(tmp_path)
    assert table.n_types == 4 and table.n_features == 4               # 4 distinct predicate sets, 2 predicates x 2 directions
    feature, type_, count = table.rows(0)                             # entity 0: two outgoing p0 neighbours of different types
    assert list(feature) == [0, 0] and sorted(count.tolist()) == [1, 1] and len(set(type_.tolist())) == 2
    neighbour_types = {tuple(np.flatnonzero(table.type_features[t])) for t in type_}
    assert neighbour_types == {(1, 2), (2,)}                          # {p1 out, p0 in} and {p0 in}


def test_contextualizer_with_profiles_round_trip(tmp_path):
    from src.contextual_embeddings.profiles import ProfileTable, build
    from src.random_query_generation.statistics_based_generation.graph import DataGraph
    graph = DataGraph.from_arrays(np.array([1, 1, 2]), np.array([100, 101, 100]), np.array([2, 3, 3]))
    build(graph, tmp_path / "profiles")
    table = ProfileTable(tmp_path / "profiles")
    torch.manual_seed(0)
    model = Contextualizer(torch.randn(len(TERMS), 8), hidden=6, layers=2, profile_types=table.type_features,
                           profile_hidden=5)
    batch = collate(INSTANCES[:1], ENTITY_TOKEN, PREDICATE_TOKEN, profiles=table)
    assert batch["profile"]["node"].tolist() and set(batch["profile"]["node"].tolist()) <= {0, 2}   # constants only
    nodes, _, _ = model(batch)
    assert nodes.shape == (3, 8)
    torch.save({"state_dict": model.state_dict(), "hidden": 6, "layers": 2, "terms": TERMS,
                "profiles_directory": str(tmp_path / "profiles"), "profile_hidden": 5}, tmp_path / "c.pt")
    frozen = FrozenContextualizer(tmp_path / "c.pt")
    x, c1, c2 = rdflib.Variable("x"), rdflib.URIRef(E + "1"), rdflib.URIRef(E + "2")
    out, _ = frozen.embed_query([(x, rdflib.URIRef(E + "100"), c1), (x, rdflib.URIRef(E + "101"), c2)])
    expected = model.eval()(collate([{"nodes": [-1, 1, 2], "edges": [(0, 1, 0), (0, 2, 1)], "empty": 0,
                                      "replaced": [0, 0]}], ENTITY_TOKEN, PREDICATE_TOKEN, profiles=table))[0]
    assert np.allclose(out[c1], expected[1].detach().numpy(), atol=1e-5)


def test_graph_terms_of_a_dictionary_encoded_graph(tmp_path):
    """Real IRIs and literals: keys without brackets / in quoted form, and back to graph ids."""
    from src.contextual_embeddings.vocabulary import GraphTerms
    from src.random_query_generation.statistics_based_generation.graph import load_graph
    path = tmp_path / "g.nt"
    path.write_text('<http://x.org/User0>\t<http://x.org/name>\t"deaf gauntlets" .\n'
                    '<http://x.org/User0>\t<http://x.org/follows>\t<http://x.org/User1> .\n')
    graph = load_graph(path, tmp_path / "cache")
    terms = GraphTerms(tmp_path / "cache")
    keys = {terms.entity(i) for i in range(graph.n_entities)}
    assert keys == {"http://x.org/User0", "http://x.org/User1", '"deaf gauntlets"'}
    assert sorted(terms.predicate_terms()) == ["http://x.org/follows", "http://x.org/name"]
    ids = terms.entity_ids(keys | {"http://x.org/nobody"})
    assert set(ids) == keys and all(terms.entity(i) == k for k, i in ids.items())


def test_vocabulary_finds_literals_under_their_rdf2vec_key(tmp_path):
    """Literals are keyed in quoted N3 form, rdf2vec stores their lexical form."""
    import json
    from src.contextual_embeddings import vocabulary as vocab
    queries = tmp_path / "queries"
    queries.mkdir()
    (queries / "q.json").write_text(json.dumps([{"x": ['"deaf gauntlets"', '"6"^^<http://www.w3.org/2001/XMLSchema#integer>',
                                                       "http://x.org/User0", '"missing"']}]))
    rdf2vec = {"deaf gauntlets": [1.0, 1.0], "6": [2.0, 2.0], "http://x.org/User0": [3.0, 3.0], "other": [0.0, 0.0]}
    (tmp_path / "model.json").write_text(json.dumps(rdf2vec))
    terms, vectors = vocab.build([], [], str(queries), str(tmp_path / "model.json"), tmp_path / "vocab")
    row = {t: vectors[i].tolist() for i, t in enumerate(terms)}
    assert row['"deaf gauntlets"'] == [1.0, 1.0]
    assert row['"6"^^<http://www.w3.org/2001/XMLSchema#integer>'] == [2.0, 2.0]
    assert row["http://x.org/User0"] == [3.0, 3.0]
    assert row['"missing"'] not in ([0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0])


def test_contextual_concat_featurizer_appends_the_contextual_block():
    from src.query_featurizers.featurize_predicate_edges_tp_hll_contextual import \
        QueryToEdgePredicateGraphHllContextualConcat
    vectors = {E + "1": [1.0, 1.0, 1.0], E + "2": [2.0, 2.0, 2.0], E + "100": [3.0, 3.0, 3.0]}
    x, c, d, p = rdflib.Variable("x"), rdflib.URIRef(E + "1"), rdflib.URIRef(E + "2"), rdflib.URIRef(E + "100")
    patterns = [(x, p, c), (d, p, x)]
    query = {"query": "q", "cardinality": 2.0, "triple_patterns": ["?x <p> <c> .", "<d> <p> ?x ."],
             "rdflib_patterns": patterns, "type": "t"}
    context = _FixedContext()
    nodes, _ = context.embed_query(patterns)
    base = QueryToEdgePredicateGraphHll(vectors, _Env()).transform_undirected(query)
    concat = QueryToEdgePredicateGraphHllContextualConcat(vectors, _Env(), contextualizer=context).transform_undirected(query)
    assert concat.x.shape == (base.x.shape[0], base.x.shape[1] + 3)
    assert torch.equal(concat.x[:, :-3], base.x) and torch.equal(concat.edge_attr, base.edge_attr)
    for row, term in enumerate([x, c, d]):                       # node order of get_node_features
        assert torch.equal(concat.x[row, -3:], torch.as_tensor(nodes[term], dtype=torch.float))


def test_context_slice_norms_the_block_and_drops_it_per_query():
    from src.models.model_layers.context_slice import ContextSlice
    torch.manual_seed(0)
    x = torch.randn(6, 5) * 10
    batch = torch.tensor([0, 0, 1, 1, 1, 2])
    layer = ContextSlice(2, 5, norm=True, p=0.5).eval()
    out = layer(x, batch)
    assert torch.equal(out[:, :2], x[:, :2])
    assert torch.allclose(out[:, 2:].mean(1), torch.zeros(6), atol=1e-5)
    layer.train()
    dropped = set()
    for _ in range(20):
        out = layer(x, batch)
        zero = (out[:, 2:] == 0).all(1)
        for g in range(3):
            assert zero[batch == g].all() or not zero[batch == g].any()          # whole query or nothing
            dropped.add(bool(zero[batch == g].all()))
        assert torch.equal(out[:, :2], x[:, :2])
    assert dropped == {True, False}
    raw = ContextSlice(2, 5, norm=False, p=0.0).train()
    assert torch.equal(raw(x, batch), x)


def test_extended_checkpoint_keeps_old_terms_and_adds_new_ones(tmp_path):
    """New query terms get their rdf2vec row (else random at rdf2vec scale); old terms embed exactly as before."""
    import json
    from src.contextual_embeddings import vocabulary as vocab
    model = _model()
    torch.save({"state_dict": model.state_dict(), "hidden": 6, "layers": 2, "terms": TERMS}, tmp_path / "c.pt")
    queries = tmp_path / "failed"
    queries.mkdir()
    (queries / "q.json").write_text(json.dumps([{"x": [E + "1", E + "7", '"lit"', E + "8"]}]))
    rdf2vec = {E + "7": [float(i) for i in range(8)], "lit": [9.0] * 8, E + "1": [5.0] * 8}
    (tmp_path / "model.json").write_text(json.dumps(rdf2vec))
    added, found = vocab.extend_checkpoint(tmp_path / "c.pt", queries, tmp_path / "model.json", tmp_path / "e.pt")
    assert (added, found) == (3, 2)                   # E1 known; E7 and "lit" from rdf2vec, E8 random
    before, after = FrozenContextualizer(tmp_path / "c.pt"), FrozenContextualizer(tmp_path / "e.pt")
    table = after.model.table.weight
    assert torch.equal(table[:len(TERMS)], model.table.weight.detach())
    assert table[after.token(rdflib.URIRef(E + "7"))].tolist() == rdf2vec[E + "7"]
    assert table[after.token(rdflib.Literal("lit"))].tolist() == [9.0] * 8
    assert after.token(rdflib.URIRef(E + "8")) > 0 and before.token(rdflib.URIRef(E + "8")) == 0
    x, p = rdflib.Variable("x"), rdflib.URIRef(E + "100")
    old_query = [(x, p, rdflib.URIRef(E + "1")), (x, rdflib.URIRef(E + "101"), rdflib.URIRef(E + "2"))]
    a, b = before.embed_query(old_query)[0], after.embed_query(old_query)[0]
    assert all(np.array_equal(a[t], b[t]) for t in a)
