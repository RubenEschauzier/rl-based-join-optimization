"""Hierarchical characteristic sets: a budgeted supernode assignment by merging rare characteristic sets
into their neighbours in the subset lattice.

    python -m src.quotient_encoder.hierarchical_cs --config <yaml> --supernodes 2141 --out <entity_colour.npy>

Start from the exact characteristic sets (features f = (predicate, direction), as in build.py). Repeatedly
take the characteristic set with the fewest entities and merge it into a live set one feature away (one
feature dropped or one added), the most populated if there are several. If there is none, the set is
generalised in place by dropping its globally rarest feature. Stop when the number of populated
(merged set, degree bucket) supernodes is at most the budget; the degree bucket is build.py's, so a hub
still never shares a supernode with ordinary entities.
"""
from __future__ import annotations

import argparse
import heapq
import time

import numpy as np

from src.quotient_encoder.build import entity_feature_degrees


def _log(start, message):
    print(f"[hcs] {message} ({time.perf_counter() - start:.0f}s)", flush=True)


def characteristic_sets(graph, seed=0):
    """Per entity: characteristic-set id and degree bucket; per set: its sorted features."""
    n, F = graph.n_entities, 2 * graph.n_predicates
    ef_keys, _ = entity_feature_degrees(graph)
    entity, feature = ef_keys // F, ef_keys % F
    rng = np.random.default_rng(seed)
    h1 = rng.integers(0, np.iinfo(np.int64).max, size=F, dtype=np.int64).astype(np.uint64)
    h2 = rng.integers(0, np.iinfo(np.int64).max, size=F, dtype=np.int64).astype(np.uint64)
    starts = np.r_[0, np.flatnonzero(np.diff(entity)) + 1]
    owners = entity[starts]
    sig1 = np.zeros(n, dtype=np.uint64)
    sig2 = np.zeros(n, dtype=np.uint64)
    sig1[owners] = np.add.reduceat(h1[feature], starts)
    sig2[owners] = np.add.reduceat(h2[feature], starts)
    _, first, cs = np.unique(np.stack([sig1, sig2], 1), axis=0, return_index=True, return_inverse=True)
    cs = cs.reshape(-1).astype(np.int64)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(entity, minlength=n), out=ptr[1:])
    features = [tuple(feature[ptr[e]:ptr[e + 1]].tolist()) for e in first]
    tot_deg = (np.diff(graph.out_ptr) + np.diff(graph.in_ptr)).astype(np.int64)
    bucket = np.floor(np.log2(1.0 + tot_deg)).astype(np.int64) // 2
    feature_freq = np.bincount(feature, minlength=F)            # entities having each feature
    return cs, bucket, features, feature_freq


def merge(features, cs_bucket_counts, feature_freq, budget, start=None):
    """features[c]: sorted features of set c; cs_bucket_counts[c]: {bucket: entities}.
    Returns the final node of every set and the number of (node, bucket) supernodes."""
    start = start or time.perf_counter()
    node_feats = [frozenset(f) for f in features]
    node_buckets = [dict(b) for b in cs_bucket_counts]
    node_count = [sum(b.values()) for b in node_buckets]
    alive = [True] * len(node_feats)
    by_feats = {fs: i for i, fs in enumerate(node_feats)}
    by_minus = {}                                                  # set minus one feature -> live nodes

    def register(i):
        for x in node_feats[i]:
            by_minus.setdefault(node_feats[i] - {x}, set()).add(i)

    def unregister(i):
        for x in node_feats[i]:
            by_minus[node_feats[i] - {x}].discard(i)

    for i in range(len(node_feats)):
        register(i)
    parent = list(range(len(node_feats)))                          # merged sets point at their target
    pairs = sum(len(b) for b in node_buckets)
    heap = [(c, i) for i, c in enumerate(node_count)]
    heapq.heapify(heap)

    def absorb(a, b):
        """Merge live node a into live node b."""
        nonlocal pairs
        for k, v in node_buckets[a].items():
            if k in node_buckets[b]:
                pairs -= 1
            node_buckets[b][k] = node_buckets[b].get(k, 0) + v
        node_count[b] += node_count[a]
        unregister(a)
        del by_feats[node_feats[a]]
        alive[a] = False
        parent[a] = b
        heapq.heappush(heap, (node_count[b], b))

    merges = renames = 0
    while pairs > budget and heap:
        c, a = heapq.heappop(heap)
        if not alive[a] or c != node_count[a]:
            continue
        fa = node_feats[a]
        candidates = [by_feats[fa - {x}] for x in fa if (fa - {x}) in by_feats]
        candidates += list(by_minus.get(fa, ()))
        if candidates:
            absorb(a, max(candidates, key=lambda j: node_count[j]))
            merges += 1
        elif fa:
            # no neighbour: generalise in place by dropping the rarest feature
            x = min(fa, key=lambda y: (feature_freq[y], y))
            unregister(a)
            del by_feats[fa]
            node_feats[a] = fa - {x}
            by_feats[node_feats[a]] = a
            register(a)
            heapq.heappush(heap, (node_count[a], a))
            renames += 1
        else:
            continue                                               # the empty set: nothing to merge into
        if (merges + renames) % 20000 == 0:
            _log(start, f"{pairs:,} supernodes, {merges:,} merges, {renames:,} generalisations")
    _log(start, f"{pairs:,} supernodes, {merges:,} merges, {renames:,} generalisations, "
                f"{sum(alive):,} merged sets")

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    return np.array([root(i) for i in range(len(node_feats))], dtype=np.int64), pairs


def hierarchical_cs(graph, budget=None, fraction=None):
    """Colour per entity. The budget is either a number of supernodes or a fraction of the exact
    (characteristic set, degree bucket) supernodes, rounded (HCS10: 0.1 of 21,408 on YAGO = 2,141)."""
    if (budget is None) == (fraction is None):
        raise ValueError("give either budget or fraction")
    start = time.perf_counter()
    cs, bucket, features, feature_freq = characteristic_sets(graph)
    keys, counts = np.unique(cs * (int(bucket.max()) + 1) + bucket, return_counts=True)
    B = int(bucket.max()) + 1
    cs_bucket_counts = [dict() for _ in features]
    for k, v in zip((keys // B).tolist(), zip((keys % B).tolist(), counts.tolist())):
        cs_bucket_counts[k][v[0]] = v[1]
    if fraction is not None:
        budget = int(round(fraction * len(keys)))
    _log(start, f"{len(features):,} characteristic sets, {len(keys):,} (set, bucket) supernodes, budget {budget:,}")
    node_of_cs, _ = merge(features, cs_bucket_counts, feature_freq, budget, start)
    _, colour = np.unique(node_of_cs[cs] * B + bucket, return_inverse=True)
    return colour.reshape(-1)


def main():
    import yaml
    from pathlib import Path
    from src.random_query_generation.statistics_based_generation.generate import load_generation_config
    from src.random_query_generation.statistics_based_generation.graph import load_graph
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--supernodes", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    gen = load_generation_config(cfg["index"]["generation_config"])
    graph = load_graph(gen.ntriples, gen.cache_directory)
    colour = hierarchical_cs(graph, args.supernodes)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, colour.astype(np.int32))


if __name__ == "__main__":
    main()
