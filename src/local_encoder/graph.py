"""Read-only view of the data graph for local graph extraction (features f as in src/quotient_encoder/build.py)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.random_query_generation.statistics_based_generation.graph import DataGraph, load_graph_dir


@dataclass
class GraphView:
    """The CSRs of a DataGraph, in memory or memory-mapped, plus total degrees."""
    out_ptr: np.ndarray
    out_p: np.ndarray
    out_o: np.ndarray
    in_ptr: np.ndarray
    in_p: np.ndarray
    in_s: np.ndarray
    is_literal: np.ndarray
    deg: np.ndarray
    n_predicates: int
    predicate_iris: np.ndarray = None

    @property
    def n_entities(self):
        return len(self.deg)

    @property
    def n_features(self):
        return 2 * self.n_predicates

    def reverse(self, f):
        """The same predicate in the other direction."""
        return (f + self.n_predicates) % self.n_features

    @classmethod
    def from_graph(cls, graph):
        deg = (np.diff(graph.out_ptr) + np.diff(graph.in_ptr)).astype(np.int64)
        # Only graphs loaded from a graph/ directory have literal flags.
        literal = np.zeros(len(deg), dtype=bool) if graph.is_literal is None else np.asarray(graph.is_literal, bool)
        return cls(graph.out_ptr, graph.out_p, graph.out_o, graph.in_ptr, graph.in_p, graph.in_s,
                   literal, deg, int(graph.n_predicates), graph.predicate_iris)


def open_graph(path):
    """Open a graph.npz or a memory-mapped graph/ directory."""
    path = Path(path)
    return GraphView.from_graph(load_graph_dir(path) if path.is_dir() else DataGraph.load(path))


def ranges(starts, lengths):
    """Concatenated arange(starts[i], starts[i] + lengths[i]), and the i of every element."""
    owner = np.repeat(np.arange(len(lengths)), lengths)
    offset = starts - (np.cumsum(lengths) - lengths)
    return offset[owner] + np.arange(len(owner)), owner


def edge_chunks(deg, chunk_edges):
    """Consecutive slices (a, b) of deg with at most chunk_edges edges each, or a single node."""
    ends = np.cumsum(deg)
    a = 0
    while a < len(deg):
        done = ends[a - 1] if a else 0
        b = max(a + 1, int(np.searchsorted(ends, done + chunk_edges, side="right")))
        yield a, b
        a = b


def edges_at(g: GraphView, nodes):
    """All edges at the given nodes as (position in nodes, feature, neighbour), sorted by (position, feature)."""
    out_idx, out_pos = ranges(g.out_ptr[nodes], g.out_ptr[nodes + 1] - g.out_ptr[nodes])
    in_idx, in_pos = ranges(g.in_ptr[nodes], g.in_ptr[nodes + 1] - g.in_ptr[nodes])
    pos = np.concatenate([out_pos, in_pos])
    f = np.concatenate([g.out_p[out_idx].astype(np.int64), g.in_p[in_idx].astype(np.int64) + g.n_predicates])
    v = np.concatenate([g.out_o[out_idx], g.in_s[in_idx]]).astype(np.int64)
    order = np.argsort(pos, kind="stable")
    return pos[order], f[order], v[order]


def feature_degree(g: GraphView, u, f):
    """d_f(u) for arrays u and f."""
    degree = np.zeros(len(u), dtype=np.int64)
    incoming = f >= g.n_predicates
    for rows, ptr, predicates in ((np.flatnonzero(~incoming), g.out_ptr, g.out_p),
                                  (np.flatnonzero(incoming), g.in_ptr, g.in_p)):
        nodes, p = u[rows], f[rows] % g.n_predicates
        start, end = ptr[nodes], ptr[nodes + 1]
        first = _lower_bound(predicates, start, end, p)
        degree[rows] = _lower_bound(predicates, first, end, p + 1) - first
    return degree


def _lower_bound(keys, lo, hi, target):
    """Per i, the first position in the sorted slice keys[lo[i]:hi[i]] with key >= target[i]."""
    lo, hi = lo.copy(), hi.copy()
    active = np.flatnonzero(lo < hi)
    while len(active):
        mid = (lo[active] + hi[active]) // 2
        below = keys[mid] < target[active]
        lo[active] = np.where(below, mid + 1, lo[active])
        hi[active] = np.where(below, hi[active], mid)
        active = active[lo[active] < hi[active]]
    return lo
