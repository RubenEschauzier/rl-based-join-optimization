"""Bounded-memory passes over the data graph: worker processes over entity ranges, and a group-by on disk."""
from __future__ import annotations

import multiprocessing
import shutil
import time
from pathlib import Path

import numpy as np

from src.local_encoder.graph import GraphView, edge_chunks

CHUNK_EDGES = 8_000_000

_context = None         # what the forked workers share: (function, shared arguments)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _call(job):
    function, shared = _context
    return function(*shared, *job)


def parallel(function, shared, jobs, workers):
    """function(*shared, *job) for every job, in job order. shared reaches the workers by fork, not by pickling."""
    global _context
    jobs = list(jobs)
    if workers <= 1:
        yield from (function(*shared, *job) for job in jobs)
        return
    _context = (function, shared)
    try:
        with multiprocessing.get_context("fork").Pool(min(workers, max(len(jobs), 1))) as pool:
            yield from pool.imap(_call, jobs)
    finally:
        _context = None


def over_nodes(function, shared, deg, workers, chunk_edges=CHUNK_EDGES):
    """function(*shared, i, a, b) for slices (a, b) of deg, yielded as (i, result). Nodes with more than chunk_edges
    edges run first and one at a time, so that at most one of them is in memory."""
    jobs = [(i, a, b) for i, (a, b) in enumerate(edge_chunks(deg, chunk_edges))]
    large = [j for j in jobs if j[2] - j[1] == 1 and deg[j[1]] > chunk_edges]
    skip = {j[0] for j in large}
    rest = [j for j in jobs if j[0] not in skip]
    for chosen, n in ((large, 1), (rest, workers)):
        for job, result in zip(chosen, parallel(function, shared, chosen, n)):
            yield job[0], result


def feature_rows(g: GraphView, a, b):
    """(entity - a, feature, d_f(entity)) of the entities a..b-1, sorted by (entity, feature)."""
    parts = []
    for ptr, predicates, offset in ((g.out_ptr, g.out_p, 0), (g.in_ptr, g.in_p, g.n_predicates)):
        p = np.asarray(predicates[ptr[a]:ptr[b]]).astype(np.int64)
        owner = np.repeat(np.arange(b - a), np.diff(ptr[a:b + 1]))
        first = np.flatnonzero(np.r_[True, (np.diff(owner) != 0) | (np.diff(p) != 0)]) if len(p) else np.zeros(0, int)
        parts.append((owner[first], p[first] + offset, np.diff(first, append=len(p))))
    owner, f, d = (np.concatenate(column) for column in zip(*parts))
    order = np.argsort(owner, kind="stable")
    return owner[order], f[order], d[order]


def group(keys, sums, maxima):
    """Sorted distinct keys with the per-key sums and maxima of the given columns ([n, a] and [n, b])."""
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    first = np.flatnonzero(np.r_[True, np.diff(keys) != 0]) if len(keys) else np.zeros(0, np.int64)
    if len(first) == 0:
        return keys, sums[:0], maxima[:0]
    return keys[first], np.add.reduceat(sums[order], first, axis=0), np.maximum.reduceat(maxima[order], first, axis=0)


class DiskGroupBy:
    """Group-by whose input does not fit in memory: workers write grouped, sorted runs; merge() reads all runs one key
    range at a time."""

    def __init__(self, directory):
        self.directory = Path(directory)
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True)

    def write(self, name, keys, sums, maxima):
        for part, values in zip(("key", "sum", "max"), group(keys, sums, maxima)):
            np.save(self.directory / f"{name}.{part}.npy", values)

    def merge(self, workers, rows=20_000_000):
        """(keys, sums, maxima) over all runs; the runs are deleted."""
        runs = [str(p)[:-len(".key.npy")] for p in sorted(self.directory.glob("*.key.npy"))]
        lengths = np.array([len(np.load(f"{r}.key.npy", mmap_mode="r")) for r in runs])
        step = max(int(lengths.sum() // 1_000_000), 1)
        sample = np.sort(np.concatenate([np.load(f"{r}.key.npy", mmap_mode="r")[::step] for r in runs]))
        n_parts = int(lengths.sum() // rows) + 1
        cuts = np.unique(sample[(np.arange(1, n_parts) * len(sample)) // n_parts]) if len(sample) else sample
        bounds = [None, *cuts.tolist(), None]
        parts = list(parallel(_merge_range, (runs,), zip(bounds[:-1], bounds[1:]), max(workers // 4, 1)))
        shutil.rmtree(self.directory)
        return tuple(np.concatenate(column) for column in zip(*parts))


def _merge_range(runs, low, high):
    parts = []
    for run in runs:
        keys = np.load(f"{run}.key.npy", mmap_mode="r")
        a = 0 if low is None else np.searchsorted(keys, low)
        b = len(keys) if high is None else np.searchsorted(keys, high)
        parts.append((np.asarray(keys[a:b]), *(np.load(f"{run}.{part}.npy", mmap_mode="r")[a:b]
                                               for part in ("sum", "max"))))
    return group(*(np.concatenate(column) for column in zip(*parts)))
