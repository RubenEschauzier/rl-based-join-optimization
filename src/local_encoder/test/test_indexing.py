"""The indexing pass and planning from the stored index, against the encoder reading the graph."""
import shutil

import numpy as np
import pytest
import torch

from src.local_encoder.build_index import build_index
from src.local_encoder.entities import LocalGraphCollate, entity_inputs
from src.local_encoder.graph import GraphView, feature_degree
from src.local_encoder.hub_rows import BlockRows
from src.local_encoder.indexing import Rank, StoredIndex, index_entities
from src.local_encoder.inputs import local_inputs
from src.local_encoder.local_graph import centres_of, extract_local_graphs
from src.local_encoder.model import LocalHubEncoder
from src.local_encoder.test.test_build_index import random_graph
from src.local_encoder.validation import ConstantTables
from src.quotient_encoder.joint_model import JointQuotientEstimator
from src.quotient_encoder.test.test_model import D as HIDDEN, _decoder, _query

D = 9


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """A graph whose last entities (in-edges only) are literals, one of them a hub, and its index files."""
    from src.random_query_generation.statistics_based_generation.graph import DataGraph
    base = random_graph()
    s = np.repeat(np.arange(base.n_entities), np.diff(base.out_ptr))
    n, rng = base.n_entities, np.random.default_rng(5)
    literal_s, literal_o = rng.integers(0, n, 150), n + np.r_[np.zeros(30, int), rng.integers(1, 60, 120)]
    graph = DataGraph.from_arrays(np.r_[s, literal_s, 0], np.r_[base.out_p, np.full(151, 8)],
                                  np.r_[base.out_o, literal_o, n + 60])
    directory = tmp_path_factory.mktemp("local")
    graph.save(directory / "graph.npz")
    build_index(directory / "graph.npz", directory / "index", [30], D, D_min=5, workers=2, chunk_edges=300)
    g = GraphView.from_graph(graph)
    g.is_literal = np.arange(g.n_entities) >= n
    assert g.deg[n] > D
    return g, directory / "index"


def _encoder(blocks, codes):
    torch.manual_seed(0)
    encoder = LocalHubEncoder(blocks, hidden=HIDDEN, layers=2, codes=codes)
    if codes:                                       # codebooks without training
        torch.nn.init.normal_(encoder.codes.codebook)
        torch.nn.init.normal_(encoder.literal_codes.codebook)
    return encoder.eval()


@torch.no_grad()
def test_shared_graphs_give_the_same_states(setup):
    g, index = setup
    encoder, hubs = _encoder(index / "blocks_30", None), BlockRows.load(index / "blocks_30" / "hub_rows.npz")
    H_S, H_R = encoder.encode_quotient()
    centres = centres_of(g, D)
    batches = [extract_local_graphs(g, centres, D, shared=shared) for shared in (False, True)]
    assert len(batches[1].edge_src) < len(batches[0].edge_src) / 2
    z = [encoder.local(local_inputs(g, b, encoder.entity_blocks, hubs), H_S, H_R) for b in batches]
    torch.testing.assert_close(z[1], z[0], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        extract_local_graphs(g, centres[::-1], D, shared=True)


@torch.no_grad()
@pytest.mark.parametrize("codes", [None, {"M_train": [2, 4], "M_eval": 3, "commitment": 0.25, "literal_codewords": 300}])
def test_planning_from_the_index(setup, tmp_path, codes):
    g, index = setup
    blocks = index / "blocks_30"
    encoder, hubs = _encoder(blocks, codes), BlockRows.load(blocks / "hub_rows.npz")
    options = dict(D=D, workers=2, per_item=50, max_edges=400, literals_per_item=17)
    meta = index_entities(encoder, g, hubs, tmp_path / "a", **options)
    index_entities(encoder, g, hubs, tmp_path / "b", **options)
    for file in ("entity.npy", "literal.npy"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()    # deterministic
    assert meta["n_coded"] == (~g.is_literal | (g.deg > D)).sum()
    if codes:
        assert np.load(tmp_path / "a" / "entity.npy").shape == (meta["n_coded"], 3)

    # Every entity, read back, is what the encoder gives when it reads the graph.
    shutil.copytree(index / "moments", tmp_path / "moments")
    stored = StoredIndex(tmp_path / "a", tmp_path / "moments", lambda e, f: feature_degree(g, e, f))
    everything = np.arange(g.n_entities)
    live = encoder.encode_inputs(entity_inputs(g, everything, D, encoder.entity_blocks, hubs), *encoder.encode_quotient())
    # float16 vectors without codes
    torch.testing.assert_close(stored[torch.as_tensor(everything)], live, atol=5e-3, rtol=5e-3)

    # The whole estimator gives the same output without entity inputs.
    model = JointQuotientEstimator(encoder, _decoder(tmp_path), embed_slice=(8, 8 + HIDDEN),
                                   pred_pairs_path=blocks / "pred_pairs.npz").eval()
    literal = int(np.flatnonzero(g.is_literal & (g.deg == 2))[0])
    examples = [_query([(0, 0, 1), (1, 7, 2)], [0, -1, literal], seed=1),
                _query([(0, 2, 1), (2, 1, 1)], [5, -1, -2], seed=2), _query([(0, 0, 1)], [-1, -1], seed=3)]
    batch = LocalGraphCollate(g, encoder.entity_blocks, hubs, (D, D))(examples)
    expected = model(batch)[0]["output"]
    del batch.entity_inputs
    torch.testing.assert_close(model(batch, tables=stored.tables())[0]["output"], expected, atol=5e-3, rtol=5e-3)


@torch.no_grad()
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("codes", [None, {"M_train": [2, 4], "M_eval": 3, "commitment": 0.25, "literal_codewords": 300}])
def test_constant_tables(setup, tmp_path, codes, workers):
    """Hubs, light entities and literals get the states and moments of the batch path, and so does the estimator."""
    g, index = setup
    blocks = index / "blocks_30"
    encoder, hubs = _encoder(blocks, codes), BlockRows.load(blocks / "hub_rows.npz")
    entities = np.random.default_rng(3).permutation(g.n_entities)[:g.n_entities // 2]
    entities = np.union1d(entities, [0, 5, *np.flatnonzero(g.is_literal)])
    constants = ConstantTables(g, entities, D, encoder.entity_blocks, hubs, workers=workers, max_edges=400)
    assert len(constants.graphs) > 3
    encoder.train()
    tables = constants.tables(encoder)
    assert encoder.training
    encoder.eval()
    x, (H_S, H_R) = entity_inputs(g, entities, D, encoder.entity_blocks, hubs), encoder.encode_quotient()
    torch.testing.assert_close(tables["H_V"][x.entity], encoder.encode_inputs(x, H_S, H_R), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(tables["H_R"], H_R)

    model = JointQuotientEstimator(encoder, _decoder(tmp_path), embed_slice=(8, 8 + HIDDEN),
                                   pred_pairs_path=blocks / "pred_pairs.npz").eval()
    literal = int(np.flatnonzero(g.is_literal & (g.deg == 2))[0])
    examples = [_query([(0, 0, 1), (1, 7, 2)], [0, -1, literal], seed=1),
                _query([(0, 2, 1), (2, 1, 1)], [5, -1, -2], seed=2), _query([(0, 0, 1)], [-1, -1], seed=3)]
    batch = LocalGraphCollate(g, encoder.entity_blocks, hubs, (D, D))(examples)
    expected = model(batch)[0]["output"]
    del batch.entity_inputs
    torch.testing.assert_close(model(batch, tables=tables)[0]["output"], expected, atol=1e-5, rtol=1e-5)
    with pytest.raises(KeyError):
        tables["H_V"][torch.as_tensor([g.n_entities + 5])]


@torch.no_grad()
def test_saved_graphs(setup, tmp_path, monkeypatch):
    """The saved graphs give identical tables, also for new weights, and are replaced when a source or D changes."""
    g, index = setup
    blocks = index / "blocks_30"
    encoder, hubs = _encoder(blocks, None), BlockRows.load(blocks / "hub_rows.npz")
    source = tmp_path / "source"
    source.write_text("a")

    def constants(D=D, directory=tmp_path / "graphs"):
        return ConstantTables(g, np.arange(g.n_entities), D, encoder.entity_blocks, hubs, max_edges=400,
                              directory=directory, sources=[source])

    first = constants()
    assert not first.file.exists()
    fresh = first.tables(encoder)["H_V"].values
    assert first.file.exists()
    with monkeypatch.context() as m:                                # nothing is extracted any more
        m.setattr("src.local_encoder.validation.extract_local_graphs", None)
        again = constants()
        assert torch.equal(again.tables(encoder)["H_V"].values, fresh)
        for p in encoder.parameters():
            p.mul_(1.1)
        changed = again.tables(encoder)["H_V"].values
    assert not torch.equal(changed, fresh)
    assert torch.equal(changed, constants(directory=None).tables(encoder)["H_V"].values)

    assert not constants(D=D + 1).file.exists()
    source.write_text("ab")
    other = constants()
    assert not other.file.exists()
    items = other.file.write(other.graphs[i] for i in range(len(other.graphs)))
    next(items)
    items.close()                                                   # interrupted
    assert not other.file.exists() and not first.file.exists()
    assert torch.equal(other.tables(encoder)["H_V"].values, changed) and other.file.exists()


def test_rank(tmp_path):
    coded = np.random.default_rng(0).random(1000) < 0.3
    Rank.write(tmp_path, coded)
    entities = np.random.default_rng(1).permutation(1000)
    got, position = Rank(tmp_path)(entities)
    np.testing.assert_array_equal(got, coded[entities])
    expected = np.where(coded, np.cumsum(coded), np.cumsum(~coded)) - 1
    np.testing.assert_array_equal(position, expected[entities])
