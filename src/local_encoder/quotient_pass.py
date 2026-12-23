"""The quotient graph of a block assignment and the predicate-pair statistics, as in src/quotient_encoder/build.py
(same columns, same row order) but with memory bounded by the output and one chunk of edges per worker."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.local_encoder.blocks import Cells
from src.local_encoder.graph import GraphView, edges_at, ranges
from src.local_encoder.passes import DiskGroupBy, feature_rows, group, log, over_nodes

TRIPLE_SIDES = ("subject", "object")


def _powers(c):
    c = c.astype(np.float64)
    return np.stack([np.ones_like(c), c, c ** 2, c ** 3], 1), c[:, None]


def _quotient_rows(g, block, n_blocks, sides, features, i, a, b):
    F, P, own = g.n_features, g.n_predicates, block[a:b].astype(np.int64)
    owner, f, d = feature_rows(g, a, b)
    features.write(i, own[owner] * F + f, *_powers(d))
    pos, f, v = edges_at(g, np.arange(a, b))
    key, c = np.unique((pos * F + f) * n_blocks + block[v], return_counts=True)
    row, other = np.divmod(key, n_blocks)
    pos, f = np.divmod(row, F)
    outgoing = f < P
    subject, obj = np.where(outgoing, own[pos], other), np.where(outgoing, other, own[pos])
    key = (subject * P + f % P) * n_blocks + obj
    for side, rows in zip(sides, (outgoing, ~outgoing)):
        side.write(i, key[rows], *_powers(c[rows]))


def quotient_graph(g: GraphView, cells: Cells, block_of_cell, block, directory, workers, **chunk):
    """Writes directory/quotient_graph.npz; block is the block of every entity (stored next to it)."""
    directory = Path(directory)
    S, P, F = int(block_of_cell.max()) + 1, g.n_predicates, g.n_features
    features, *sides = [DiskGroupBy(directory / "runs" / name) for name in ("features", *TRIPLE_SIDES)]
    for _ in over_nodes(_quotient_rows, (g, block, S, sides, features), g.deg, workers, **chunk):
        pass

    def per_block(values):
        return np.bincount(block_of_cell, weights=values, minlength=S)

    members = per_block(cells.members)
    deg_max = np.zeros(S)
    np.maximum.at(deg_max, block_of_cell, cells.deg_max.astype(np.float64))
    set_size = per_block(np.diff(cells.set_ptr)[cells.cell_set] * cells.members)
    super_x = np.stack([members, per_block(cells.deg_sum) / members, deg_max, set_size / members], 1)

    key, sums, highest = features.merge(workers)
    feat_block, feat = np.divmod(key, F)
    super_feat_m = np.concatenate([sums[:, 1:] / members[feat_block, None], highest], 1)

    out, incoming = slice(0, P), slice(P, None)
    pred_x = np.stack([cells.feature_edges[out], cells.feature_entities[out], cells.feature_entities[incoming],
                       cells.feature_max[out], cells.feature_max[incoming]], 1)

    (key, s_sums, s_max), (o_key, o_sums, o_max) = (side.merge(workers) for side in sides)
    if not (np.array_equal(key, o_key) and np.array_equal(s_sums[:, 1], o_sums[:, 1])):
        raise AssertionError("quotient triple counts differ between subject and object side")
    n_triples = int(s_sums[:, 1].sum())
    if n_triples != len(g.out_p):
        raise AssertionError(f"the quotient holds {n_triples:,} of {len(g.out_p):,} triples")
    triple_x = np.stack([s_sums[:, 1], s_sums[:, 0], o_sums[:, 0], s_sums[:, 2], o_sums[:, 2], s_max[:, 0], o_max[:, 0],
                         s_sums[:, 3], o_sums[:, 3]], 1)
    subject, t_o = np.divmod(key, S)
    t_s, t_p = np.divmod(subject, P)

    def log1p(a):
        return np.log1p(a).astype(np.float32)

    np.savez(directory / "quotient_graph.npz", super_x=log1p(super_x),
             super_feat_ptr=np.r_[0, np.cumsum(np.bincount(feat_block, minlength=S))],
             super_feat_f=feat.astype(np.int16), super_feat_m=log1p(super_feat_m), pred_x=log1p(pred_x),
             triple_x=log1p(triple_x), t_s=t_s.astype(np.int32), t_p=t_p.astype(np.int32), t_o=t_o.astype(np.int32),
             predicate_iris=np.asarray(g.predicate_iris), n_entities=np.int64(g.n_entities), n_predicates=np.int64(P))
    (directory / "runs").rmdir()
    log(f"{S:,} blocks, {len(key):,} quotient triples, {len(feat):,} (block, feature) rows")
    return {"blocks": S, "quotient_triples": len(key), "block_feature_rows": len(feat)}


def _pair_rows(g, pairs, chunk_pairs, i, a, b):
    owner, f, d = feature_rows(g, a, b)
    last = np.searchsorted(owner, owner, side="right")
    partners = last - np.arange(len(owner))             # rows j >= i of the same entity: features f_i <= f_j
    ends = np.cumsum(partners)
    parts, low = [], 0
    while low < len(owner):
        done = ends[low - 1] if low else 0
        high = max(low + 1, int(np.searchsorted(ends, done + chunk_pairs, side="right")))
        second, first = ranges(np.arange(low, high), partners[low:high])
        first += low
        d1, d2 = d[first].astype(np.float64), d[second].astype(np.float64)
        product = d1 * d2
        parts.append(group(f[first] * g.n_features + f[second],
                           np.stack([product, np.ones_like(d1), d1 * product, d2 * product, product ** 2], 1),
                           np.stack([d1, d2], 1)))
        low = high
    if parts:
        pairs.write(i, *(np.concatenate(column) for column in zip(*parts)))


def predicate_pairs(g: GraphView, path, workers, chunk_pairs=5_000_000, **chunk):
    """Sparse pred_pairs: key = f1 * F + f2 (sorted) for f1 <= f2, and the seven statistics of build.py. The pair
    (f2, f1) has the same statistics with its columns swapped (model.PredicatePairs)."""
    path = Path(path)
    pairs = DiskGroupBy(path.with_name("pair_runs"))
    for _ in over_nodes(_pair_rows, (g, pairs, chunk_pairs), g.deg, workers, **chunk):
        pass
    key, sums, highest = pairs.merge(workers)
    stats = np.concatenate([sums[:, :2], highest, sums[:, 2:4], sums[:, 4:] / np.maximum(sums[:, :1], 1)], 1)
    np.savez(path, key=key, stats=np.log1p(stats).astype(np.float32), n_features=np.int64(g.n_features))
    log(f"{len(key):,} predicate pairs of {g.n_features * (g.n_features + 1) // 2:,}")
    return {"predicate_pairs": len(key)}
