"""Offline index of the quotient factor-graph encoder (paper/QUOTIENT_FICE_SPEC.md, Stage 1).

    python -m src.quotient_encoder.build --config experiments/experiment_configs/quotient_encoder/<config>.yaml

Exact, unsampled statistics of the data graph; everything is computed once, before training.

Features f = (predicate, direction): f = p is "has an outgoing p-edge", f = n_predicates + p "has an
incoming p-edge" (the encoding of src/contextual_embeddings/profiles.py). d_f(u) is u's degree on f.

Supernodes: entities grouped by (characteristic set, degree bucket), the bucket floor(log2(1 + total
degree)) // 2, so a hub never shares a supernode with ordinary entities. Characteristic sets are
compared through two independent 64-bit random feature hashes (a collision among 13M entities has
probability ~1e-24).

Files in out_directory:
  quotient_graph.npz
    entity_super [n_entities]      supernode of every entity
    super_x [S, 4]                 log1p of: members, mean total degree, max total degree, |cs|
    super_feat_ptr [S + 1], super_feat_f, super_feat_m [*, 4]
                                   per supernode and feature of its cs, over its members u:
                                   log1p of mean d_f(u), mean d_f(u)^2, mean d_f(u)^3, max d_f(u)
                                   (the degree profile on *every* feature, not only the one a row is about)
    pred_x [P, 5]                  log1p of: triples, distinct subjects, distinct objects, max d_s, max d_o
    triple_x [T, 9], t_s, t_p, t_o quotient triples (s_cls, p, o_cls): log1p of count, distinct s, distinct o,
                                   sum d_s^2, sum d_o^2, max d_s, max d_o, sum d_s^3, sum d_o^3, where
                                   d_s(u) = p-edges of u into o_cls and d_o(v) = p-edges into v from s_cls
    predicate_iris                 graph predicate index -> predicate IRI number
  entity_incidence.npz             CSR over entities, rows (e, f, s) for the neighbours u reached from e
    ptr, feat (int16), super_id    through f that lie in supernode s; d_rev(u) = u's degree on the reverse
    moments [nnz, 6] (float16)     feature of f: log1p of count, sum d_rev, sum d_rev^2, sum d_rev^3,
                                   max d_rev, max total degree of u
  pred_pairs.npz
    stats [F, F, 7]                over entities x having both f1 and f2 (d1 = d_f1(x), d2 = d_f2(x)):
                                   log1p of sum d1 d2, distinct x, max d1, max d2, sum d1^2 d2, sum d1 d2^2,
                                   sum (d1 d2)^2 / max(sum d1 d2, 1)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

INCIDENCE_MOMENTS = 6
TRIPLE_FEATURES = 9
PAIR_STATS = 7


def _log(start, message):
    print(f"[quotient] {message} ({time.perf_counter() - start:.0f}s)", flush=True)


def _group_max(keys_sorted_inverse, values, n_groups):
    out = np.zeros(n_groups, dtype=values.dtype)
    np.maximum.at(out, keys_sorted_inverse, values)
    return out


def _grouped(keys, columns_sum, columns_max):
    """Unique keys with per-key sums (float64) and maxima of the given columns."""
    unique, inverse = np.unique(keys, return_inverse=True)
    n = len(unique)
    sums = [np.bincount(inverse, weights=c, minlength=n) for c in columns_sum]
    maxima = [_group_max(inverse, c, n) for c in columns_max]
    return unique, sums, maxima


def entity_feature_degrees(graph):
    """Sorted unique keys e * F + f with the degree d_f(e) (the run lengths of the CSR)."""
    P = graph.n_predicates
    F = 2 * P
    n = graph.n_entities
    s = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.out_ptr))
    o = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.in_ptr))
    keys = np.concatenate([s * F + graph.out_p.astype(np.int64), o * F + P + graph.in_p.astype(np.int64)])
    del s, o
    keys, degree = np.unique(keys, return_counts=True)
    return keys, degree.astype(np.int64)


def supernodes(graph, ef_keys, ef_degree, seed=0):
    n, F = graph.n_entities, 2 * graph.n_predicates
    entity = ef_keys // F
    feature = ef_keys % F
    rng = np.random.default_rng(seed)
    h1 = rng.integers(0, np.iinfo(np.int64).max, size=F, dtype=np.int64).astype(np.uint64)
    h2 = rng.integers(0, np.iinfo(np.int64).max, size=F, dtype=np.int64).astype(np.uint64)
    # keys are sorted by entity: a set hash is the (uint64, wrapping) sum over each entity's run
    starts = np.r_[0, np.flatnonzero(np.diff(entity)) + 1]
    owners = entity[starts]
    sig1 = np.zeros(n, dtype=np.uint64)
    sig2 = np.zeros(n, dtype=np.uint64)
    sig1[owners] = np.add.reduceat(h1[feature], starts)
    sig2[owners] = np.add.reduceat(h2[feature], starts)
    cs_size = np.bincount(entity, minlength=n)
    tot_deg = (np.diff(graph.out_ptr) + np.diff(graph.in_ptr)).astype(np.int64)
    bucket = (np.floor(np.log2(1.0 + tot_deg)).astype(np.int64) // 2).astype(np.uint64)
    key = np.stack([sig1, sig2, bucket], axis=1)
    _, entity_super = np.unique(key, axis=0, return_inverse=True)
    entity_super = entity_super.reshape(-1).astype(np.int64)
    return entity_super, tot_deg, cs_size


def build(graph, out_directory, chunk_edges=20_000_000, pair_chunk=40_000_000, entity_super=None):
    """entity_super: an optional colouring (e.g. colouring.quasi_stable_colouring) in place of the
    (characteristic set, degree bucket) supernodes; members then need not share a characteristic set."""
    start = time.perf_counter()
    n, P = graph.n_entities, graph.n_predicates
    F = 2 * P
    out = Path(out_directory)
    out.mkdir(parents=True, exist_ok=True)

    ef_keys, ef_degree = entity_feature_degrees(graph)
    _log(start, f"{len(ef_keys):,} (entity, feature) degrees")
    cs_entity_super, tot_deg, cs_size = supernodes(graph, ef_keys, ef_degree)
    if entity_super is None:
        entity_super = cs_entity_super
    else:
        entity_super = np.unique(np.asarray(entity_super), return_inverse=True)[1].reshape(-1).astype(np.int64)
    del cs_entity_super
    S = int(entity_super.max()) + 1
    _log(start, f"{S:,} supernodes over {n:,} entities")

    # supernode features
    members = np.bincount(entity_super, minlength=S).astype(np.float64)
    deg_sum = np.bincount(entity_super, weights=tot_deg, minlength=S)
    deg_max = _group_max(entity_super, tot_deg, S)
    cs_of_super = np.bincount(entity_super, weights=cs_size, minlength=S) / np.maximum(members, 1)   # mean |cs|
    super_x = np.log1p(np.stack([members, deg_sum / np.maximum(members, 1), deg_max, cs_of_super], 1)).astype(np.float32)

    # per supernode and feature: degree moments over its members (a member without the feature counts 0;
    # with characteristic-set supernodes every member has every feature of the cs)
    ef_entity, ef_feature = ef_keys // F, ef_keys % F
    d = ef_degree.astype(np.float64)
    sf_keys, (sf_d1, sf_d2, sf_d3), (sf_max,) = _grouped(entity_super[ef_entity] * F + ef_feature,
                                                         [d, d ** 2, d ** 3], [ef_degree])
    sf_super, sf_f = sf_keys // F, sf_keys % F
    m = members[sf_super]
    super_feat_m = np.log1p(np.stack([sf_d1 / m, sf_d2 / m, sf_d3 / m, sf_max], 1)).astype(np.float32)
    super_feat_ptr = np.zeros(S + 1, dtype=np.int64)
    np.cumsum(np.bincount(sf_super, minlength=S), out=super_feat_ptr[1:])

    # predicate features
    is_out = ef_feature < P
    p_of = ef_feature % P
    n_triples = np.bincount(p_of[is_out], weights=d[is_out], minlength=P)
    distinct_s = np.bincount(p_of[is_out], minlength=P)
    distinct_o = np.bincount(p_of[~is_out], minlength=P)
    max_ds = _group_max(p_of[is_out], ef_degree[is_out], P)
    max_do = _group_max(p_of[~is_out], ef_degree[~is_out], P)
    pred_x = np.log1p(np.stack([n_triples, distinct_s, distinct_o, max_ds, max_do], 1)).astype(np.float32)
    del ef_entity, p_of, is_out, d
    _log(start, "supernode and predicate features")

    def degree_of(u, f):
        """d_f(u) through the sorted (entity, feature) keys; every asked pair exists."""
        return ef_degree[np.searchsorted(ef_keys, u * F + f)]

    # entity incidence (e, f, s) over ranges of entities, and the quotient-triple partials it implies
    edge_ends = np.cumsum(np.diff(graph.out_ptr) + np.diff(graph.in_ptr))
    feat_parts, super_parts, moment_parts = [], [], []
    tq_parts = []                                   # (t key, role, count) per incidence row
    row_counts = np.zeros(n, dtype=np.int64)
    a = 0
    while a < n:
        done = edge_ends[a - 1] if a else 0
        b = min(n, max(a + 1, int(np.searchsorted(edge_ends, done + chunk_edges, "right"))))
        oa, ob, ia, ib = graph.out_ptr[a], graph.out_ptr[b], graph.in_ptr[a], graph.in_ptr[b]
        es = np.repeat(np.arange(a, b, dtype=np.int64), np.diff(graph.out_ptr[a:b + 1]))
        eo = np.repeat(np.arange(a, b, dtype=np.int64), np.diff(graph.in_ptr[a:b + 1]))
        p_out = graph.out_p[oa:ob].astype(np.int64)
        p_in = graph.in_p[ia:ib].astype(np.int64)
        u_out = graph.out_o[oa:ob].astype(np.int64)        # e p u: reverse feature of u is (p, in)
        u_in = graph.in_s[ia:ib].astype(np.int64)          # u p e: reverse feature of u is (p, out)
        e = np.concatenate([es, eo])
        f = np.concatenate([p_out, P + p_in])
        u = np.concatenate([u_out, u_in])
        d_rev = np.concatenate([degree_of(u_out, P + p_out), degree_of(u_in, p_in)]).astype(np.float64)
        key = (e * F + f) * S + entity_super[u]
        keys, (count, s1, s2, s3), (mx, mt) = _grouped(key, [np.ones_like(d_rev), d_rev, d_rev ** 2, d_rev ** 3],
                                                       [d_rev, tot_deg[u].astype(np.float64)])
        row_e = keys // (F * S)
        row_f = (keys // S) % F
        row_s = keys % S
        row_counts[a:b] = np.bincount(row_e - a, minlength=b - a)
        feat_parts.append(row_f.astype(np.int16))
        super_parts.append(row_s.astype(np.int32))
        moment_parts.append(np.log1p(np.stack([count, s1, s2, s3, mx, mt], 1)).astype(np.float16))
        # quotient triples: an outgoing row is (super(e), p, s) seen from its subject e, an incoming row
        # (s, p, super(e)) seen from its object e; the row's count is e's degree into / from the other class
        outgoing = row_f < P
        p = row_f % P
        s_cls = np.where(outgoing, entity_super[row_e], row_s)
        o_cls = np.where(outgoing, row_s, entity_super[row_e])
        tq_parts.append(((s_cls * P + p) * S + o_cls, outgoing, count))
        a = b
        _log(start, f"incidence: entities up to {b:,}")
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(row_counts, out=ptr[1:])
    np.savez(out / "entity_incidence.npz", ptr=ptr, feat=np.concatenate(feat_parts),
             super_id=np.concatenate(super_parts), moments=np.concatenate(moment_parts))
    _log(start, f"{ptr[-1]:,} incidence rows, max {np.diff(ptr).max():,} per entity")
    del feat_parts, super_parts, moment_parts

    # quotient triples from the rows: subject-side rows give count, distinct s and the d_s moments,
    # object-side rows distinct o and the d_o moments
    t_key = np.concatenate([t[0] for t in tq_parts])
    side = np.concatenate([t[1] for t in tq_parts])
    c = np.concatenate([t[2] for t in tq_parts])
    del tq_parts
    unique, inverse = np.unique(t_key, return_inverse=True)
    T = len(unique)
    sub, obj = side, ~side
    feats = []
    for mask in (sub, obj):
        w = np.where(mask, 1.0, 0.0)
        feats.append([np.bincount(inverse, weights=w * c, minlength=T),        # count (sum of degrees)
                      np.bincount(inverse, weights=w, minlength=T),            # distinct members
                      np.bincount(inverse, weights=w * c ** 2, minlength=T),
                      np.bincount(inverse, weights=w * c ** 3, minlength=T),
                      _group_max(inverse, np.where(mask, c, 0.0), T)])
    (cnt_s, dis_s, sq_s, cu_s, mx_s), (cnt_o, dis_o, sq_o, cu_o, mx_o) = feats
    if not np.array_equal(cnt_s, cnt_o):
        raise AssertionError("quotient triple counts differ between subject and object side")
    triple_x = np.log1p(np.stack([cnt_s, dis_s, dis_o, sq_s, sq_o, mx_s, mx_o, cu_s, cu_o], 1)).astype(np.float32)
    t_o = (unique % S).astype(np.int32)
    t_p = ((unique // S) % P).astype(np.int32)
    t_s = (unique // (S * P)).astype(np.int32)
    del t_key, side, c, inverse, unique
    np.savez(out / "quotient_graph.npz", entity_super=entity_super.astype(np.int32), super_x=super_x,
             super_feat_ptr=super_feat_ptr, super_feat_f=sf_f.astype(np.int16), super_feat_m=super_feat_m,
             pred_x=pred_x, triple_x=triple_x, t_s=t_s, t_p=t_p, t_o=t_o,
             predicate_iris=np.asarray(graph.predicate_iris), n_entities=np.int64(n), n_predicates=np.int64(P))
    _log(start, f"{T:,} quotient triples over {int(cnt_s.sum()):,} triples")

    # predicate-pair statistics: for every entity, all ordered pairs of its features (incl. f1 == f2)
    stats = pair_stats(ef_keys, ef_degree, F, pair_chunk)
    np.savez(out / "pred_pairs.npz", stats=stats)
    _log(start, f"pair stats -> {out}")


def pair_stats(ef_keys, ef_degree, F, pair_chunk=40_000_000):
    entity = ef_keys // F
    feature = ef_keys % F
    starts = np.r_[0, np.flatnonzero(np.diff(entity)) + 1]
    sizes = np.diff(np.r_[starts, len(entity)])
    pair_ends = np.cumsum(sizes.astype(np.int64) ** 2)
    acc = np.zeros((5, F * F))                                  # sum d1d2, count, d1^2 d2, d1 d2^2, (d1d2)^2
    max1 = np.zeros(F * F)
    max2 = np.zeros(F * F)
    g = 0
    while g < len(starts):
        done = pair_ends[g - 1] if g else 0
        h = min(len(starts), max(g + 1, int(np.searchsorted(pair_ends, done + pair_chunk, "right"))))
        st, sz = starts[g:h], sizes[g:h]
        rows = np.arange(st[0], st[-1] + sz[-1])               # this group's (entity, feature) rows
        k_row = np.repeat(sz, sz)                              # each row pairs with k_e rows of its entity
        first = np.repeat(st, sz)
        i1 = np.repeat(rows, k_row)
        offs = np.arange(len(i1)) - np.repeat(np.cumsum(k_row) - k_row, k_row)
        i2 = np.repeat(first, k_row) + offs
        d1 = ef_degree[i1].astype(np.float64)
        d2 = ef_degree[i2].astype(np.float64)
        key = feature[i1] * F + feature[i2]
        prod = d1 * d2
        for j, w in enumerate((prod, np.ones_like(prod), d1 * prod, d2 * prod, prod ** 2)):
            acc[j] += np.bincount(key, weights=w, minlength=F * F)
        np.maximum.at(max1, key, d1)
        np.maximum.at(max2, key, d2)
        g = h
    sum12, count, s112, s122, sq = acc[:5]
    stats = np.stack([sum12, count, max1, max2, s112, s122, sq / np.maximum(sum12, 1.0)], 1)
    return np.log1p(stats).reshape(F, F, PAIR_STATS).astype(np.float32)


def main():
    import yaml
    from src.random_query_generation.statistics_based_generation.generate import load_generation_config
    from src.random_query_generation.statistics_based_generation.graph import load_graph
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    gen = load_generation_config(cfg["index"]["generation_config"])
    colouring = cfg["index"].get("colouring")             # optional entity -> colour .npy (colouring.py)
    build(load_graph(gen.ntriples, gen.cache_directory), cfg["index"]["directory"],
          entity_super=np.load(colouring) if colouring else None)


if __name__ == "__main__":
    main()
