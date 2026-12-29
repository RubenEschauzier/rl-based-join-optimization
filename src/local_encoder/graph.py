"""Read-only view of the data graph for local graph extraction (features f as in src/quotient_encoder/build.py)."""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from functools import lru_cache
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


@lru_cache(maxsize=None)
def _compiled_feature_degree(ptr_type, key_type):
    """feature_degree.c for these array types, or None without a working gcc. Compiled once per process."""
    try:
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "feature_degree.so"
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", f"-DPTR={ptr_type}_t", f"-DKEY={key_type}_t", "-o",
                            library, Path(__file__).with_name("feature_degree.c")], check=True, capture_output=True)
            function = ctypes.CDLL(str(library)).feature_degree
    except (OSError, subprocess.CalledProcessError) as error:
        warnings.warn(f"feature_degree.c did not compile, using the slower numpy version: {error}")
        return None
    function.restype = None
    return function


def feature_degree(g: GraphView, u, f):
    """d_f(u) for arrays u and f."""
    graph = [g.out_ptr, g.out_p, g.in_ptr, g.in_p]
    ptr_type, key_type = g.out_ptr.dtype, g.out_p.dtype
    supported = (ptr_type == g.in_ptr.dtype and key_type == g.in_p.dtype and ptr_type.kind == key_type.kind == "i"
                 and all(a.flags.c_contiguous for a in graph))
    compiled = _compiled_feature_degree(ptr_type.name, key_type.name) if supported else None
    if compiled is None:
        return _feature_degree_numpy(g, u, f)
    u, f = np.ascontiguousarray(u, dtype=np.int64), np.ascontiguousarray(f, dtype=np.int64)
    if u.shape != f.shape:
        raise ValueError(f"{u.shape} nodes for {f.shape} features")
    if len(u) and (u.min() < 0 or u.max() >= g.n_entities or f.min() < 0 or f.max() >= g.n_features):
        raise IndexError("node or feature outside the graph")
    degree = np.empty(len(u), dtype=np.int64)
    out_ptr, out_p, in_ptr, in_p, u_, f_, degree_ = (a.ctypes.data_as(ctypes.c_void_p) for a in (*graph, u, f, degree))
    compiled(ctypes.c_int64(len(u)), u_, f_, ctypes.c_int64(g.n_predicates), out_ptr, out_p, in_ptr, in_p, degree_)
    return degree


def _feature_degree_numpy(g: GraphView, u, f):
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
