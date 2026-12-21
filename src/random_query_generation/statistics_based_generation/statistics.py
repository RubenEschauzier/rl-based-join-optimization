"""Exact data statistics that steer generation (no optimizer, no model).

Per predicate p:  count |p|, distinct subjects V_s(p), distinct objects V_o(p).

Per predicate pair and join role, the EXACT size of the two-pattern join with fresh variables
(the join variable at the given positions, the other ends free), from entity x predicate count
matrices A[e, p] = #(e, p, ?) and B[e, p] = #(?, p, e):

    SS[p1, p2] = sum_e A[e,p1] A[e,p2]   (?x p1 ?a . ?x p2 ?b)
    SO[p1, p2] = sum_e A[e,p1] B[e,p2]   (?x p1 ?a . ?b p2 ?x)
    OO[p1, p2] = sum_e B[e,p1] B[e,p2]   (?a p1 ?x . ?b p2 ?x)

and its LIFT against the textbook independence (uniformity) estimate
|p1| |p2| / max(V(p1.x), V(p2.x)) -- the containment assumption most optimizers make. Lift
>> 1: the predicates co-occur on the join entity far more than uniformity says (correlation);
lift << 1: far less (anti-correlation). This is a property of the data, used to steer which
predicates a query combines (JOB's point: correlations are what makes estimation hard).

Per predicate and role, the frequency strata of constants: for a subject constant c of p the
pattern (c p ?) matches A[c, p] triples; quantiles of those counts over all c split constants
into tail (rare, very selective), middle and head (frequent) strata. Same for object constants.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROLES = ("SS", "SO", "OS", "OO")      # join role: positions of the shared entity in (pattern1, pattern2)
STRATA = ("tail", "middle", "head")


class Statistics:
    def __init__(self, counts, distinct_subjects, distinct_objects, joins, lifts, strata, degree, seed_cdf=None):
        self.counts = counts                          # (P,)
        self.distinct_subjects = distinct_subjects    # (P,)
        self.distinct_objects = distinct_objects      # (P,)
        self.joins = joins                            # {role: (P, P) exact join sizes}
        self.lifts = lifts                            # {role: (P, P)}
        self.strata = strata                          # {"subject"|"object": (P, 2) quantile cut points}
        self.degree = degree                          # (E,) total degree per entity
        self._seed_cdf = seed_cdf                     # (E,) cumulative degree (float64), shared by instantiators

    @property
    def seed_cdf(self):
        """Cumulative degree over entities: the instantiators' degree-weighted seed draw. Built once and shared
        (each instantiator used to build its own: 8 shapes x 8 bytes per entity)."""
        if self._seed_cdf is None:
            self._seed_cdf = np.cumsum(self.degree, dtype=np.float64)
        return self._seed_cdf

    def lift(self, role, p1, p2):
        return float(self.lifts[role][p1, p2])

    def stratum(self, role, predicate, frequency):
        """'tail' / 'middle' / 'head' of a constant whose pattern matches `frequency` triples."""
        low, high = self.strata[role][predicate]
        return "tail" if frequency <= low else ("middle" if frequency <= high else "head")

    def save(self, directory):
        directory = Path(directory)
        np.savez(directory / "statistics.npz", counts=self.counts, distinct_subjects=self.distinct_subjects,
                 distinct_objects=self.distinct_objects, degree=self.degree,
                 strata_subject=self.strata["subject"], strata_object=self.strata["object"],
                 **{f"join_{r}": self.joins[r] for r in ROLES}, **{f"lift_{r}": self.lifts[r] for r in ROLES})

    def save_dir(self, directory):
        """As separate .npy files in `directory`, for load_dir to map (PIPELINE_SPEC 4.1)."""
        directory = Path(directory)
        partial = directory.with_name(directory.name + ".partial")
        partial.mkdir(parents=True, exist_ok=True)
        arrays = {"counts": self.counts, "distinct_subjects": self.distinct_subjects,
                  "distinct_objects": self.distinct_objects, "degree": self.degree, "seed_cdf": self.seed_cdf,
                  "strata_subject": self.strata["subject"], "strata_object": self.strata["object"],
                  **{f"join_{r}": self.joins[r] for r in ROLES}, **{f"lift_{r}": self.lifts[r] for r in ROLES}}
        for name, array in arrays.items():
            np.save(partial / f"{name}.npy", array)
        partial.rename(directory)

    @classmethod
    def load_dir(cls, directory):
        directory = Path(directory)
        a = {f.stem: np.load(f, mmap_mode="r") for f in directory.glob("*.npy")}
        return cls(a["counts"], a["distinct_subjects"], a["distinct_objects"], {r: a[f"join_{r}"] for r in ROLES},
                   {r: a[f"lift_{r}"] for r in ROLES}, {"subject": a["strata_subject"], "object": a["strata_object"]},
                   a["degree"], a["seed_cdf"])

    @classmethod
    def load(cls, directory):
        data = np.load(Path(directory) / "statistics.npz")
        return cls(data["counts"], data["distinct_subjects"], data["distinct_objects"],
                   {r: data[f"join_{r}"] for r in ROLES}, {r: data[f"lift_{r}"] for r in ROLES},
                   {"subject": data["strata_subject"], "object": data["strata_object"]}, data["degree"])


def _quantile_cuts(matrix, quantiles):
    """Per column (predicate), quantiles of the nonzero entries."""
    matrix = matrix.tocsc()
    cuts = np.zeros((matrix.shape[1], len(quantiles)))
    for p in range(matrix.shape[1]):
        values = matrix.data[matrix.indptr[p]:matrix.indptr[p + 1]]
        if len(values):
            cuts[p] = np.quantile(values, quantiles)
    return cuts


def _quantiles_from_histogram(p, values, multiplicity, n_predicates, quantiles):
    """np.quantile's (linear) quantiles per predicate, from (predicate, value, multiplicity) sorted by
    (predicate, value): the same numbers as over the expanded values, without expanding them."""
    cuts = np.zeros((n_predicates, len(quantiles)))
    starts = np.searchsorted(p, np.arange(n_predicates + 1))
    for q in range(n_predicates):
        a, b = starts[q], starts[q + 1]
        if a == b:
            continue
        v, cum = values[a:b].astype(np.float64), np.cumsum(multiplicity[a:b])
        n = cum[-1]
        for j, quantile in enumerate(quantiles):
            h = (n - 1) * quantile
            lo = int(np.floor(h))
            at = lambda k: v[np.searchsorted(cum, k, side="right")]      # the k-th smallest (0-based)
            low = at(lo)
            cuts[q, j] = low + (h - lo) * (at(min(lo + 1, n - 1)) - low)
    return cuts


class _Histogram:
    """(predicate, value) -> multiplicity, merged a chunk at a time."""

    def __init__(self):
        self.keys, self.counts = np.zeros(0, np.int64), np.zeros(0, np.int64)

    def add(self, predicates, values):
        # old keys carry their multiplicity, new keys count once each
        merged = np.concatenate([self.keys, predicates.astype(np.int64) << 40 | values.astype(np.int64)])
        weights = np.concatenate([self.counts, np.ones(len(values), np.int64)])
        order = np.argsort(merged, kind="stable")
        merged, weights = merged[order], weights[order]
        new = np.ones(len(merged), dtype=bool)
        new[1:] = merged[1:] != merged[:-1]
        self.keys, self.counts = merged[new], np.add.reduceat(weights, np.flatnonzero(new)) if len(merged) else weights

    def columns(self):
        return self.keys >> 40, self.keys & ((1 << 40) - 1), self.counts


def compute_statistics(graph, strata_quantiles=(0.5, 0.9), chunk_triples=50_000_000):
    """Over entity ranges of at most ~chunk_triples triples each way: no array has one entry per triple of the
    whole graph (PIPELINE_SPEC 4.1). The same numbers as the one-shot computation."""
    start = time.perf_counter()
    n_entities, n_predicates = graph.n_entities, graph.n_predicates
    counts = np.zeros(n_predicates)
    distinct_subjects = np.zeros(n_predicates, dtype=np.int64)
    distinct_objects = np.zeros(n_predicates, dtype=np.int64)
    joins = {role: np.zeros((n_predicates, n_predicates)) for role in ("SS", "SO", "OO")}
    histograms = {"subject": _Histogram(), "object": _Histogram()}
    degree = np.zeros(n_entities, dtype=np.int64)
    out_ptr, in_ptr = graph.out_ptr, graph.in_ptr
    a = 0
    while a < n_entities:
        b = min(int(np.searchsorted(out_ptr, out_ptr[a] + chunk_triples, side="right")) - 1,
                int(np.searchsorted(in_ptr, in_ptr[a] + chunk_triples, side="right")) - 1, n_entities)
        b = max(b, a + 1)
        out_deg = np.diff(np.asarray(out_ptr[a:b + 1]))
        in_deg = np.diff(np.asarray(in_ptr[a:b + 1]))
        degree[a:b] = out_deg + in_deg
        rows_a = np.repeat(np.arange(b - a), out_deg)
        rows_b = np.repeat(np.arange(b - a), in_deg)
        ma = sp.csr_matrix((np.ones(len(rows_a)), (rows_a, np.asarray(graph.out_p[out_ptr[a]:out_ptr[b]]))),
                           shape=(b - a, n_predicates))                       # duplicates summed
        mb = sp.csr_matrix((np.ones(len(rows_b)), (rows_b, np.asarray(graph.in_p[in_ptr[a]:in_ptr[b]]))),
                           shape=(b - a, n_predicates))
        ma.sum_duplicates()
        mb.sum_duplicates()
        counts += np.asarray(ma.sum(axis=0)).ravel()
        distinct_subjects += np.bincount(ma.indices, minlength=n_predicates)
        distinct_objects += np.bincount(mb.indices, minlength=n_predicates)
        for role, (x, y) in (("SS", (ma, ma)), ("SO", (ma, mb)), ("OO", (mb, mb))):
            product = (x.T @ y).tocoo()
            joins[role][product.row, product.col] += product.data
        histograms["subject"].add(ma.indices, ma.data.astype(np.int64))
        histograms["object"].add(mb.indices, mb.data.astype(np.int64))
        a = b
    joins["OS"] = joins["SO"].T.copy()
    distinct = {"S": distinct_subjects, "O": distinct_objects}
    lifts = {}
    for role in ROLES:
        ndv = np.maximum(distinct[role[0]][:, None], distinct[role[1]][None, :])
        independent = counts[:, None] * counts[None, :] / np.maximum(ndv, 1)
        lifts[role] = joins[role] / np.maximum(independent, 1e-12)
    strata = {side: _quantiles_from_histogram(*h.columns(), n_predicates, strata_quantiles)
              for side, h in histograms.items()}
    print(f"Statistics: {n_predicates} predicates, join sizes and lifts for {len(ROLES)} roles "
          f"({time.perf_counter() - start:.0f}s)")
    return Statistics(counts, distinct_subjects, distinct_objects, joins, lifts, strata, degree)


def load_statistics(graph, cache_dir):
    """Cached in cache_dir: statistics.npz (loaded into memory), or statistics/ (mapped) for a graph from
    graph_build.py."""
    cache = Path(cache_dir)
    if (cache / "statistics.npz").exists():
        return Statistics.load(cache)
    if (cache / "statistics").exists():
        return Statistics.load_dir(cache / "statistics")
    statistics = compute_statistics(graph)
    if getattr(graph, "manifest", None) is not None:
        statistics.save_dir(cache / "statistics")
        statistics = Statistics.load_dir(cache / "statistics")
    else:
        statistics.save(cache)
    summary = {"predicates": int(graph.n_predicates), "triples": int(graph.n_triples),
               "lift_quantiles": {role: np.quantile(statistics.lifts[role][statistics.joins[role] > 0],
                                                    [0.01, 0.1, 0.5, 0.9, 0.99]).round(4).tolist()
                                  for role in ROLES}}
    with open(cache / "statistics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return statistics
