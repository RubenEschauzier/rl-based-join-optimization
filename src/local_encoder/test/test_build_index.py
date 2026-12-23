"""The bounded-memory pass against the in-memory build, a set-based merge, and moments read from the graph."""
import numpy as np
import pytest

from src.local_encoder.blocks import nested_blocks, scan_cells
from src.local_encoder.build_index import build_index
from src.local_encoder.graph import GraphView, feature_degree
from src.local_encoder.hub_rows import BlockRows, hub_rows
from src.local_encoder.local_graph import entity_moments
from src.local_encoder.moment_store import MomentStore, RowTable
from src.quotient_encoder.build import build
from src.quotient_encoder.hierarchical_cs import characteristic_sets
from src.random_query_generation.statistics_based_generation.graph import DataGraph

BUDGETS = [12, 25, 60]
D, D_MIN = 9, 5


def random_graph(n=400, triples=1500, predicates=7, seed=0):
    rng = np.random.default_rng(seed)
    s = np.r_[rng.integers(0, n, triples), np.zeros(300, int), rng.integers(0, n, 300)]    # entities 0 and 1 are hubs
    o = np.r_[(n * rng.random(triples) ** 2).astype(int), rng.integers(0, n, 300), np.ones(300, int)]
    p = np.minimum(rng.geometric(0.35, len(s)) - 1, predicates - 1)
    # The last triple is a component of its own, with a predicate that meets no other.
    return DataGraph.from_arrays(np.r_[s, n - 1, n], np.r_[p, 0, predicates] + 10, np.r_[o, n - 1, n + 1])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    graph = random_graph()
    directory = tmp_path_factory.mktemp("index")
    graph.save(directory / "graph.npz")
    # A chunk of 50 edges is smaller than the hubs, so the path for large nodes runs too.
    build_index(directory / "graph.npz", directory / "out", BUDGETS, D, D_MIN, r_max=20, workers=3, chunk_edges=50)
    return graph, GraphView.from_graph(graph), directory / "out"


def merge_with_sets(features, buckets, count, frequency, budget):
    """hierarchical_cs.merge by exhaustive search, ties to the lowest id. Returns the node of every set."""
    node = {i: [frozenset(f), set(b), c] for i, (f, b, c) in enumerate(zip(features, buckets, count))}
    owner, retired = np.arange(len(features)), set()
    while sum(len(b) for _, b, _ in node.values()) > budget:
        a = min((i for i in node if (i, node[i][2]) not in retired), key=lambda i: (node[i][2], i))
        fa = node[a][0]
        near = [j for j in node if len(node[j][0] ^ fa) == 1]
        if near:
            b = max(near, key=lambda j: (node[j][2], -j))
            node[b][1] |= node[a][1]
            node[b][2] += node[a][2]
            owner[owner == a] = b
            del node[a]
        elif not fa:                                    # out of the queue until a set merges into it
            retired.add((a, node[a][2]))
        else:
            node[a][0] = fa - {min(fa, key=lambda f: (frequency[f], f))}
    return owner


@pytest.mark.parametrize("seed", range(6))
def test_merge(seed):
    graph = random_graph(n=250, triples=600, predicates=9, seed=seed)
    cells, _ = scan_cells(GraphView.from_graph(graph), workers=1)
    cs, bucket, features, frequency = characteristic_sets(graph)
    assert [tuple(cells.set_feat[a:b]) for a, b in zip(cells.set_ptr[:-1], cells.set_ptr[1:])] == features
    n_cells = len(cells.members)
    budgets = [n_cells // 2, n_cells // 5, 12]
    buckets = [set(cells.cell_bucket[cells.cell_set == c]) for c in range(len(features))]
    for budget, block in nested_blocks(cells, budgets).items():
        node = merge_with_sets(features, buckets, np.bincount(cs), frequency, budget)
        expected = np.unique(node[cells.cell_set] * 64 + cells.cell_bucket, return_inverse=True)[1]
        np.testing.assert_array_equal(block, expected)
        assert block.max() < budget


def test_blocks_are_nested(built):
    _, g, out = built
    fine_to_coarse = [np.load(out / f"blocks_{b}" / "entity_super.npy") for b in sorted(BUDGETS, reverse=True)]
    for fine, coarse in zip(fine_to_coarse, fine_to_coarse[1:]):
        assert len(np.unique(np.stack([fine, coarse]), axis=1).T) == fine.max() + 1
    bucket = np.floor(np.log2(1 + g.deg)) // 2
    assert len(np.unique(np.stack([fine_to_coarse[-1], bucket]), axis=1).T) == fine_to_coarse[-1].max() + 1


@pytest.mark.parametrize("budget", BUDGETS)
def test_quotient_equals_the_in_memory_build(built, tmp_path, budget):
    graph, g, out = built
    block = np.load(out / f"blocks_{budget}" / "entity_super.npy")
    build(graph, tmp_path, entity_super=block)
    expected, got = np.load(tmp_path / "quotient_graph.npz"), np.load(out / f"blocks_{budget}" / "quotient_graph.npz")
    assert set(expected.files) - set(got.files) == {"entity_super"}
    for name in got.files:
        assert got[name].dtype == expected[name].dtype, name
        np.testing.assert_allclose(got[name], expected[name], rtol=1e-6, err_msg=name)


def test_pairs_equal_the_dense_table(built, tmp_path):
    from src.quotient_encoder.model import predicate_pairs
    import torch
    graph, g, out = built
    build(graph, tmp_path)
    dense, sparse = (predicate_pairs(path / "pred_pairs.npz") for path in (tmp_path, out / f"blocks_{BUDGETS[0]}"))
    f1, f2 = (torch.as_tensor(a.reshape(-1)) for a in np.indices((g.n_features,) * 2))
    assert (dense(f1, f2) == 0).all(1).any()                    # pairs that never occur read as zero
    torch.testing.assert_close(sparse(f1, f2), dense(f1, f2), rtol=1e-6, atol=0)


@pytest.mark.parametrize("budget", BUDGETS)
def test_hub_rows(built, budget):
    _, g, out = built
    got = BlockRows.load(out / f"blocks_{budget}" / "hub_rows.npz")
    expected = hub_rows(g, D_MIN, np.load(out / f"blocks_{budget}" / "entity_super.npy"), r_max=20)
    for name, values in vars(expected).items():
        np.testing.assert_array_equal(getattr(got, name), values, err_msg=name)


def test_stored_moments(built):
    _, g, out = built
    store = MomentStore(out / "moments")
    e, f, expected = entity_moments(g, np.arange(g.n_entities))
    shuffled = np.random.default_rng(0).permutation(len(e))
    got = store.moments(e[shuffled], f[shuffled], expected[shuffled, 0])
    np.testing.assert_allclose(got, expected[shuffled], rtol=1e-6)
    empty = np.setdiff1d(np.arange(g.n_entities * g.n_features), e * g.n_features + f)
    e, f = np.divmod(empty, g.n_features)
    assert (feature_degree(g, e, f) == 0).all() and (store.moments(e, f, np.zeros(len(e))) == 0).all()


def test_row_table_offsets(tmp_path, monkeypatch):
    counts = np.random.default_rng(0).choice([0, 1, 3, 254, 255, 256, 70000], size=1000, p=[.4, .3, .2, .03, .03, .03, .01])
    RowTable.write_offsets(tmp_path, "light", counts)
    for column in ("feature", "sums", "max"):
        np.save(tmp_path / f"light.{column}.npy", np.zeros(0))
    entities = np.random.default_rng(1).permutation(1000)[:300]
    rows, owner = RowTable(tmp_path, "light").rows(entities)
    ends = np.cumsum(counts)
    expected = [np.arange(ends[e] - counts[e], ends[e]) for e in entities]
    np.testing.assert_array_equal(rows, np.concatenate(expected))
    np.testing.assert_array_equal(owner, np.repeat(np.arange(300), counts[entities]))


def test_finished_stages_are_skipped(built, capsys):
    out = built[2]
    build_index(out.parent / "graph.npz", out, BUDGETS, D, D_MIN, r_max=20, workers=1)
    assert capsys.readouterr().out.count("done before") == 3 + 1 + 2 * len(BUDGETS)
    with pytest.raises(ValueError, match="was built with"):
        build_index(out.parent / "graph.npz", out, BUDGETS, D + 1, D_MIN, r_max=20)
