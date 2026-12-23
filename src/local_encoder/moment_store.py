"""Exact fan-out moments on disk, so that planning reads no graph (paper/LOCAL_HUB_ENCODER_SPEC.md, sections 1.1, 5).

The moments of an (entity e, feature f) row (local_graph.group_moments) are assembled from
- hubs: e's edges to hubs as (f, hub), with every hub's degree per feature;
- light: S1, S2, S3 and max d_rev over the light neighbours, unless all their d_rev are 1 (then the count gives them);
- degree: the largest total degree among the neighbours, for rows without a hub (with one, it is a hub's degree).
The count d_f(e) is not stored: it is the cardinality of the single pattern, which the triple store knows.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from src.local_encoder.graph import GraphView, edges_at, feature_degree, ranges
from src.local_encoder.local_graph import group_moments, hub_mask
from src.local_encoder.passes import feature_rows, log, over_nodes

TABLES = {"hubs": {"feature": np.uint16, "hub": np.uint32},
          "light": {"feature": np.uint16, "sums": (np.float32, 3), "max": np.uint16},
          "degree": {"feature": np.uint16, "max": np.uint16}}
GROUP = 64              # entities per stored row offset
MANY = 255              # row count of entities whose true count is in `many`


def _dtype(spec):
    return spec if isinstance(spec, tuple) else (spec, 1)


class RowTable:
    """Rows per entity at ~1.1 bytes per entity: a one-byte count, a row offset per GROUP entities, and the true
    counts of the few entities with MANY rows or more."""

    def __init__(self, directory, name):
        def load(part):
            return np.load(Path(directory) / f"{name}.{part}.npy", mmap_mode="r")
        self.count, self.start, self.many, self.many_extra = map(load, ("count", "start", "many", "many_extra"))
        self.columns = {column: load(column) for column in TABLES[name]}

    def rows(self, entities):
        """(rows, position in entities) of all rows of the given entities."""
        entities = np.asarray(entities, dtype=np.int64)
        first = entities - entities % GROUP
        window = first[:, None] + np.arange(GROUP)
        before = window < entities[:, None]
        starts = self.start[entities // GROUP] + (self.count[np.where(before, window, 0)].astype(np.int64) * before).sum(1)
        at = np.searchsorted(self.many, entities)
        starts += self.many_extra[at] - self.many_extra[np.searchsorted(self.many, first)]
        counts = self.count[entities].astype(np.int64)
        has_many = counts == MANY
        counts[has_many] += self.many_extra[at[has_many] + 1] - self.many_extra[at[has_many]]
        return ranges(starts, counts)

    @staticmethod
    def write_offsets(directory, name, counts):
        counts = np.asarray(counts, dtype=np.int64)
        many = np.flatnonzero(counts >= MANY)
        for part, values in {
            "count": np.minimum(counts, MANY).astype(np.uint8),
            "start": np.r_[0, np.cumsum(np.add.reduceat(counts, np.arange(0, len(counts), GROUP)))[:-1]],
            "many": many, "many_extra": np.r_[0, np.cumsum(counts[many] - MANY)],
        }.items():
            np.save(Path(directory) / f"{name}.{part}.npy", values)


def _moment_rows(g, D, hubs, parts, i, a, b):
    pos, f, v = edges_at(g, np.arange(a, b))
    drev, deg = feature_degree(g, v, g.reverse(f)), g.deg[v]
    is_hub = deg > D
    rows = {"hubs": (pos[is_hub], {"feature": f[is_hub], "hub": np.searchsorted(hubs, v[is_hub])})}
    if len(pos):
        light = np.flatnonzero(~is_hub)
        if len(light):
            first, _, m = group_moments(pos[light], f[light], drev[light], deg[light])
            keep = m[:, 1] != m[:, 0]
            at = light[first[keep]]
            rows["light"] = pos[at], {"feature": f[at], "sums": m[keep, 1:4], "max": m[keep, 4]}
        first, _, m = group_moments(pos, f, drev, deg)
        keep = m[:, 5] <= D
        at = first[keep]
        rows["degree"] = pos[at], {"feature": f[at], "max": m[keep, 5]}
    counts = {}
    for name, (owner, columns) in rows.items():
        counts[name] = np.bincount(owner, minlength=b - a).astype(np.int32)
        for column, values in columns.items():
            values.astype(_dtype(TABLES[name][column])[0]).tofile(f"{parts}/{name}.{column}.{i}")
    return a, b, counts


def write_moments(g: GraphView, D, directory, workers, **chunk):
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    if g.n_features > 2 ** 16 or D >= 2 ** 16:
        raise ValueError("features and light degrees are stored in 16 bits")
    parts = directory / "parts"
    parts.mkdir(parents=True)
    hubs = np.flatnonzero(hub_mask(g, D))
    counts = {name: np.zeros(g.n_entities, dtype=np.int32) for name in TABLES}
    jobs = 0
    for i, (a, b, part) in over_nodes(_moment_rows, (g, D, hubs, parts), g.deg, workers, **chunk):
        jobs = max(jobs, i + 1)
        for name, values in part.items():
            counts[name][a:b] = values
    summary = {}
    for name, columns in TABLES.items():
        RowTable.write_offsets(directory, name, counts[name])
        n = int(counts[name].sum(dtype=np.int64))
        for column, spec in columns.items():
            dtype, width = _dtype(spec)
            with open(directory / f"{name}.{column}.npy", "wb") as out:
                np.lib.format.write_array_header_1_0(out, {
                    "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)), "fortran_order": False,
                    "shape": (n,) if width == 1 else (n, width)})
                for i in range(jobs):
                    part = parts / f"{name}.{column}.{i}"
                    if part.exists():
                        with open(part, "rb") as f:
                            shutil.copyfileobj(f, out, 1 << 24)
                        part.unlink()
        summary[f"{name}_rows"] = n
    parts.rmdir()

    keys, degrees = [], []
    for rank, hub in enumerate(hubs):
        _, f, d = feature_rows(g, hub, hub + 1)
        keys.append(rank * g.n_features + f)
        degrees.append(d)
    np.savez(directory / "hub_degrees.npz", D=D, n_features=g.n_features, hub=hubs, total=g.deg[hubs],
             key=np.concatenate([np.zeros(0, np.int64), *keys]),
             degree=np.concatenate([np.zeros(0, np.int64), *degrees]))
    summary["gb"] = sum(p.stat().st_size for p in directory.iterdir()) / 1e9
    log("moments at D = {}: {}".format(D, ", ".join(f"{k} {v:,.4g}" for k, v in summary.items())))
    return summary


class MomentStore:
    def __init__(self, directory):
        self.tables = {name: RowTable(directory, name) for name in TABLES}
        with np.load(Path(directory) / "hub_degrees.npz") as f:
            self.D, self.n_features = int(f["D"]), int(f["n_features"])
            self.hub, self.hub_total, self.key, self.degree = f["hub"], f["total"], f["key"], f["degree"]

    def _match(self, name, entities, features):
        """(rows, request) of the table's rows of the requested (entity, feature) pairs."""
        table = self.tables[name]
        rows, request = table.rows(entities)
        keep = table.columns["feature"][rows] == features[request]
        return rows[keep], request[keep]

    def moments(self, entities, features, counts):
        """[n, 6] moments, columns as in group_moments; counts are the d_f(e) of the requests."""
        entities, features = np.asarray(entities, np.int64), np.asarray(features, np.int64)
        n, F = len(entities), self.n_features
        rows, to = self._match("hubs", entities, features)
        hub = self.tables["hubs"].columns["hub"][rows].astype(np.int64)
        drev = self.degree[np.searchsorted(self.key, hub * F + (features[to] + F // 2) % F)].astype(np.float64)
        out = np.zeros((n, 6))
        for k in range(4):
            out[:, k] = np.bincount(to, weights=drev ** k, minlength=n)
        np.maximum.at(out[:, 4], to, drev)
        np.maximum.at(out[:, 5], to, self.hub_total[hub].astype(np.float64))

        light = np.asarray(counts, dtype=np.float64) - out[:, 0]
        if (light < 0).any():
            raise ValueError("a count is smaller than the number of hub neighbours")
        sums, highest = np.repeat(light[:, None], 3, axis=1), (light > 0).astype(np.float64)
        rows, to = self._match("light", entities, features)
        sums[to], highest[to] = (self.tables["light"].columns[c][rows] for c in ("sums", "max"))
        out[:, 0] = counts
        out[:, 1:4] += sums
        out[:, 4] = np.maximum(out[:, 4], highest)
        rows, to = self._match("degree", entities, features)
        out[to, 5] = self.tables["degree"].columns["max"][rows]
        return out
