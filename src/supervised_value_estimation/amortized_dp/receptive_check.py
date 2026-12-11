"""Receptive-field test of the backbone (2 TripleGINEConv layers on the term graph of each sub-query, then sum pooling).

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.receptive_check

A constant's information reaches terms within 2 patterns; two constants can interact (meet in one node's receptive
field) only if they are <= 4 patterns apart; sum pooling adds the per-node results without further interaction.
Per counted sub-query of the uncapped YAGO kept validation block (bound_check's estimates + true counts):
  ncon      distinct constant terms (subject / object; predicates are edge features)
  dcc       largest term-graph distance between two constants (patterns on the shortest path)
  uncov     variable terms farther than 2 patterns from every constant
  diam      term-graph diameter
Error: log10 q-error on log10(max(x, 1)), underestimate / overestimate > 10x. The effect of constant distance is read
within strata of (size, diameter bucket, ncon), so query shape and size are held fixed -> BASE/receptive/report.txt
"""
from __future__ import annotations

import pickle
from collections import deque
from multiprocessing import Pool

import numpy as np

from src.supervised_value_estimation.amortized_dp import bound_check as bc

OUTD = bc.BASE / "receptive"


def _terms(patterns):
    ids, ends, const = {}, [], []
    for p in patterns:
        tok = p.rstrip(" .").split(" ")
        s, o = tok[0], " ".join(tok[2:])
        e = []
        for t in (s, o):
            if t not in ids:
                ids[t] = len(ids)
                const.append(not t.startswith("?"))
            e.append(ids[t])
        ends.append(tuple(e))
    return ends, np.array(const)


def _bfs(adj, src, nodes):
    d = {src: 0}
    dq = deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in d:
                d[v] = d[u] + 1
                dq.append(v)
    return d


def _one(args):
    k, patterns, masks, est, true = args
    ends, const = _terms(patterns)
    rows = []
    for m, e, t in zip(masks, est, true):
        ps = [i for i in range(len(patterns)) if m >> i & 1]
        adj = {}
        for i in ps:
            a, b = ends[i]
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        nodes = list(adj)
        dist = {u: _bfs(adj, u, nodes) for u in nodes}
        cons = [u for u in nodes if const[u]]
        diam = max(max(d.values()) for d in dist.values())
        dcc = max((dist[a][b] for i, a in enumerate(cons) for b in cons[i + 1:]), default=-1)
        uncov = sum(1 for u in nodes if not const[u] and (not cons or min(dist[u][c] for c in cons) > 2))
        rows.append((len(ps), len(cons), dcc, uncov, diam, e, t))
    return rows


def main():
    import pickle as pk
    E = pk.load(open(bc.OUT / "estimates.pkl", "rb"))
    T = bc.true_counts()
    keys = [k for k in E if k in T]
    args = []
    for k in keys:
        r, t = E[k], T[k]
        sel = [j for j, m in enumerate(r["masks"].tolist()) if t.get(m) is not None]
        if sel:
            ms = r["masks"][sel].tolist()
            args.append((k, r["patterns"], ms, r["est"][sel].tolist(), [float(t[m]) for m in ms]))
    with Pool(14) as pool:
        A = np.array([row for rows in pool.imap_unordered(_one, args, chunksize=4) for row in rows], float)
    OUTD.mkdir(parents=True, exist_ok=True)
    pickle.dump(A, open(OUTD / "rows.pkl", "wb"))
    size, ncon, dcc, uncov, diam, est, true = A.T
    lg = lambda x: np.log10(np.maximum(x, 1.0))
    err = lg(true) - lg(est)
    q = np.abs(err)
    under, over = err > 1, err < -1
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    say(f"== receptive-field test: {len(A)} counted sub-queries of {len(args)} queries (uncapped YAGO kept block); "
        f"backbone = 2 GINE layers on the term graph + sum pooling")
    bins = ((2, 2), (3, 3), (4, 5), (6, 8), (9, 12), (13, 99))

    def stat(m):
        return (f"n {int(m.sum()):7d}  q p50 {np.median(q[m]):.2f} p90 {np.quantile(q[m], .9):.2f}  "
                f"under>10x {under[m].mean():.3f} over>10x {over[m].mean():.3f}") if m.sum() >= 30 else f"n {int(m.sum())}"

    say("")
    say("-- 1. marginal views per size bin")
    for a, b in bins:
        S = (size >= a) & (size <= b)
        say(f"size {a}-{b}:")
        for name, m in (("no constant", S & (ncon == 0)), ("1 constant", S & (ncon == 1)),
                        ("2+ constants, all <= 4 apart", S & (ncon >= 2) & (dcc <= 4)),
                        ("2+ constants, some > 4 apart", S & (ncon >= 2) & (dcc > 4)),
                        ("constant(s), every variable <= 2 from one", S & (ncon >= 1) & (uncov == 0)),
                        ("constant(s), some variable > 2 from all", S & (ncon >= 1) & (uncov > 0)),
                        ("diameter <= 4", S & (diam <= 4)), ("diameter > 4", S & (diam > 4))):
            say(f"   {name:42s} {stat(m)}")

    # ---- controlled comparisons: strata of (size, diameter, ncon); groups differ only in constant placement
    def controlled(name, g1, g0):
        say(f"-- {name}")
        tot = {"w": 0.0, "dq": 0.0, "du": 0.0, "do": 0.0, "n1": 0, "n0": 0, "s": 0}
        per_size = {}
        for s_ in np.unique(size):
            for d_ in np.unique(diam):
                for c_ in np.unique(ncon):
                    st = (size == s_) & (diam == d_) & (ncon == c_)
                    m1, m0 = st & g1, st & g0
                    if m1.sum() < 30 or m0.sum() < 30:
                        continue
                    w = min(m1.sum(), m0.sum())
                    dq = np.median(q[m1]) - np.median(q[m0])
                    du = under[m1].mean() - under[m0].mean()
                    do = over[m1].mean() - over[m0].mean()
                    for acc in (tot, per_size.setdefault(int(s_), {"w": 0.0, "dq": 0.0, "du": 0.0, "do": 0.0,
                                                                     "n1": 0, "n0": 0, "s": 0})):
                        acc["w"] += w
                        acc["dq"] += w * dq
                        acc["du"] += w * du
                        acc["do"] += w * do
                        acc["n1"] += int(m1.sum())
                        acc["n0"] += int(m0.sum())
                        acc["s"] += 1
        for lab, acc in [("all", tot)] + [(f"size {s_}", acc) for s_, acc in sorted(per_size.items())]:
            if acc["w"]:
                say(f"   {lab:9s} strata {acc['s']:3d}  n {acc['n1']:7d} vs {acc['n0']:7d}  difference (first - second): "
                    f"q-error p50 {acc['dq'] / acc['w']:+.2f}  under>10x {acc['du'] / acc['w']:+.3f}  "
                    f"over>10x {acc['do'] / acc['w']:+.3f}")
    say("")
    say("-- 2. controlled: same size, same diameter, same number of constants (weighted mean of within-stratum "
        "differences; strata with >= 30 per group)")
    controlled("constants some > 4 apart  vs  all <= 4 apart (2+ constants)", (ncon >= 2) & (dcc > 4),
               (ncon >= 2) & (dcc <= 4))
    controlled("some variable > 2 from every constant  vs  none (1+ constants)", (ncon >= 1) & (uncov > 0),
               (ncon >= 1) & (uncov == 0))
    (OUTD / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
