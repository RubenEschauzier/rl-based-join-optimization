"""Quotient blocks for a list of budgets: hierarchical characteristic sets at the scale of WDBench.

Same procedure as src/quotient_encoder/hierarchical_cs.py (which breaks ties between equally large merge targets by
iteration order; here the lowest set id wins). One merge run is recorded at every budget, so the blocks are nested: a
block of a smaller budget is a union of blocks of a larger one. An entity is stored by its cell, its exact
(characteristic set, degree bucket) pair, and a budget is a map from cells to blocks.
"""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.local_encoder.graph import GraphView, ranges
from src.local_encoder.passes import feature_rows, group, log, over_nodes, parallel


@dataclass
class Cells:
    set_ptr: np.ndarray         # [sets + 1] features of every characteristic set
    set_feat: np.ndarray
    cell_set: np.ndarray        # [cells] sorted by (set, bucket)
    cell_bucket: np.ndarray
    members: np.ndarray         # [cells] entities
    deg_sum: np.ndarray         # [cells] over the members' total degrees
    deg_max: np.ndarray
    feature_entities: np.ndarray    # [F] entities having the feature
    feature_edges: np.ndarray       # [F] sum of d_f
    feature_max: np.ndarray         # [F] max of d_f

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(**f)


def feature_hashes(F, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, np.iinfo(np.int64).max, size=F, dtype=np.int64).astype(np.uint64) for _ in range(2)]


def degree_bucket(deg):
    return np.floor(np.log2(1.0 + deg)).astype(np.int64) // 2


def _signatures(g, hashes, a, b):
    owner, f, d = feature_rows(g, a, b)
    signatures = []
    for h in hashes:
        signature = np.zeros(b - a, dtype=np.uint64)
        first = np.flatnonzero(np.r_[True, np.diff(owner) != 0]) if len(owner) else np.zeros(0, int)
        if len(first):
            signature[owner[first]] = np.add.reduceat(h[f], first)
        signatures.append(signature)
    return signatures, f, d


def _scan(g, hashes, _, a, b):
    (sig, check), f, d = _signatures(g, hashes, a, b)
    F, deg = g.n_features, g.deg[a:b]
    sets, first = np.unique(sig, return_index=True)
    if (check != check[first][np.searchsorted(sets, sig)]).any():
        raise RuntimeError("two characteristic sets share a 64-bit signature: change the seed")
    key = np.searchsorted(sets, sig) * 64 + degree_bucket(deg)
    cells, total, highest = group(key, np.stack([np.ones_like(deg), deg], 1), deg[:, None])
    f_max = np.zeros(F, dtype=np.int64)
    np.maximum.at(f_max, f, d)
    return (sets, check[first], a + first, sets[cells // 64], cells % 64, total, highest[:, 0],
            np.bincount(f, minlength=F), np.bincount(f, weights=d, minlength=F).astype(np.int64), f_max)


def scan_cells(g: GraphView, workers, **chunk):
    """The cells of the graph, and the signature of every set (sorted; set id = position)."""
    F, hashes = g.n_features, feature_hashes(g.n_features)
    set_parts, cell_parts = [], []
    totals = [np.zeros(F, np.int64) for _ in range(3)]

    def compact():
        sig, check, example = (np.concatenate(c) for c in zip(*set_parts))
        order = np.lexsort((example, sig))
        sig, check, example = sig[order], check[order], example[order]
        new = np.r_[True, sig[1:] != sig[:-1]] if len(sig) else np.zeros(0, bool)
        if (~new[1:] & (check[1:] != check[:-1])).any():
            raise RuntimeError("two characteristic sets share a 64-bit signature: change the seed")
        set_parts[:] = [(sig[new], check[new], example[new])]
        sig, bucket, total, highest = (np.concatenate(c) for c in zip(*cell_parts))
        order = np.lexsort((bucket, sig))
        sig, bucket, total, highest = sig[order], bucket[order], total[order], highest[order]
        first = np.flatnonzero(np.r_[True, (sig[1:] != sig[:-1]) | (bucket[1:] != bucket[:-1])])
        cell_parts[:] = [(sig[first], bucket[first], np.add.reduceat(total, first, axis=0),
                          np.maximum.reduceat(highest, first))]

    for _, part in over_nodes(_scan, (g, hashes), g.deg, workers, **chunk):
        set_parts.append(part[:3])
        cell_parts.append(part[3:7])
        totals[0] += part[7]
        totals[1] += part[8]
        np.maximum(totals[2], part[9], out=totals[2])
        if sum(len(p[0]) for p in cell_parts[1:]) > max(len(cell_parts[0][0]), 5_000_000):
            compact()
    compact()
    (sig, _, example), (cell_sig, bucket, total, highest) = set_parts[0], cell_parts[0]
    feats = [f for _, f in sorted(over_nodes(_set_features, (g, example), g.deg[example], workers, **chunk),
                                  key=lambda part: part[0])]
    size = np.concatenate([n for n, _ in feats])
    cells = Cells(np.r_[0, np.cumsum(size)], np.concatenate([f for _, f in feats]).astype(np.int32),
                  np.searchsorted(sig, cell_sig), bucket, total[:, 0], total[:, 1], highest, *totals)
    return cells, sig


def _set_features(g, example, _, a, b):
    """(set sizes, features) of the sets a..b-1, read from one member each."""
    nodes = example[a:b]
    parts = []
    for ptr, predicates, offset in ((g.out_ptr, g.out_p, 0), (g.in_ptr, g.in_p, g.n_predicates)):
        index, owner = ranges(ptr[nodes], ptr[nodes + 1] - ptr[nodes])
        parts.append(np.unique(owner * g.n_features + predicates[index].astype(np.int64) + offset))
    key = np.sort(np.concatenate(parts))
    return np.bincount(key // g.n_features, minlength=b - a), key % g.n_features


def _write_cells(g, hashes, sig, cell_key, path, _, a, b):
    (own, _), _, _ = _signatures(g, hashes, a, b)
    key = np.searchsorted(sig, own) * 64 + degree_bucket(g.deg[a:b])
    np.load(path, mmap_mode="r+")[a:b] = np.searchsorted(cell_key, key)


def write_entity_cells(g: GraphView, cells: Cells, sig, path, workers, **chunk):
    """The cell of every entity, as an int32 .npy."""
    np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=(g.n_entities,)).flush()
    shared = (g, feature_hashes(g.n_features), sig, cells.cell_set * 64 + cells.cell_bucket, str(path))
    for _ in over_nodes(_write_cells, shared, g.deg, workers, **chunk):
        pass


def nested_blocks(cells: Cells, budgets):
    """{budget: block of every cell}, at most `budget` blocks each."""
    budgets = sorted(set(budgets), reverse=True)
    n = len(cells.set_ptr) - 1
    if cells.set_ptr[-1] >= 2 ** 31 or cells.cell_bucket.max(initial=0) >= 32:
        raise ValueError("too many set features or degree buckets for the merge kernel")
    ptr = np.ascontiguousarray(cells.set_ptr, dtype=np.int64)
    count = np.bincount(cells.cell_set, weights=cells.members, minlength=n).astype(np.int64)
    mask = np.bincount(cells.cell_set, weights=2.0 ** cells.cell_bucket, minlength=n).astype(np.uint32)
    roots = np.empty((len(budgets), n), dtype=np.int32)
    blocks, steps = np.zeros(len(budgets), np.int64), ctypes.c_int64(0)
    arrays = [ptr, cells.set_feat.astype(np.int32), feature_hashes(len(cells.feature_entities))[0],
              cells.feature_entities.astype(np.int64), count, mask]

    def pointer(a):
        return a.ctypes.data_as(ctypes.c_void_p)

    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "block_merge.so"
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", library, Path(__file__).with_name("block_merge.c")],
                       check=True)
        merge = ctypes.CDLL(str(library)).merge_sets
        merge.restype = ctypes.c_int64
        reached = merge(ctypes.c_int64(n), *map(pointer, arrays), ctypes.c_int64(len(budgets)),
                        pointer(np.array(budgets, dtype=np.int64)), pointer(roots), pointer(blocks),
                        ctypes.byref(steps))
    if reached != len(budgets):
        raise RuntimeError("out of memory" if reached < 0 else f"budget {budgets[reached]} cannot be reached")
    log(f"{n:,} characteristic sets, {len(cells.members):,} cells -> "
        + ", ".join(f"{b:,}" for b in blocks) + f" blocks in {steps.value:,} steps")
    return {budget: np.unique(root[cells.cell_set].astype(np.int64) * 64 + cells.cell_bucket,
                              return_inverse=True)[1].astype(np.int32)
            for budget, root in zip(budgets, roots)}


def _map(cell_of_entity, block_of_cell, path, a, b):
    np.load(path, mmap_mode="r+")[a:b] = block_of_cell[cell_of_entity[a:b]]


def write_entity_blocks(cell_of_entity, block_of_cell, path, workers, chunk=10_000_000):
    """The block of every entity, as an int32 .npy."""
    n = len(cell_of_entity)
    np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=(n,)).flush()
    jobs = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]
    for _ in parallel(_map, (cell_of_entity, block_of_cell, str(path)), jobs, workers):
        pass
