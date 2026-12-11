"""Upper bounds on the cardinality of every connected sub-query of a BGP, from degree statistics only.

Statistics (DegreeStats), per predicate p and side (s = objects per subject, o = subjects per object): the degree
sequence sorted in descending order, compressed to its prefix sums S(k) at ~log-spaced ranks k plus the degree just
after each kept rank. Between kept ranks the prefix sum is bounded by S(k_i) + (x - k_i) * d(k_i + 1) (the sequence
is non-increasing, so this never underestimates). Plus |p|, max degree and number of distinct values per side.

Bounds (bounds()), bottom-up over connected subsets U, each the minimum over every single pattern q whose removal
leaves U connected (every connected elimination order):
  linf  N(U) <= N(U - q) * maxdeg_q(shared side) when q adds a variable; <= N(U - q) otherwise. The max-degree chain
        bound (Hertzschuch et al., CIDR 2021); equal to history_dp.degree_bound without the model's estimates.
  seq   tracks, besides N, per variable v an upper bound MF(v) on how often one value of v occurs in U's result and an
        upper bound D(v) on its number of distinct values. Joining a pattern q on one shared variable w:
          N'    <= max { sum_a m_a deg_q(a) : 0 <= m_a <= MF(w), sum m_a <= N, at most D(w) values } = MF(w) * S(min(N /
                   MF(w), D(w)))   (the largest degrees taken first: the degree-sequence bound, Deeds et al. 2023)
          MF'(u) <= MF(u) * maxdeg_q(w side) for u in U;  MF'(v) <= MF(w) * maxdeg_q(v side) for the new variable v
          D'(v)  <= min(distinct_q(v side), D(w) * maxdeg_q(w side))
        A pattern with a constant restricts w to a set of size s (its exact count): N' <= min(N, MF(w) * s),
        D'(w) <= s. A pattern on two shared variables: N' <= N and <= each one-variable bound.
        A single pattern starts at N = its count; for a constant pattern MF = 1 and D = its count.
All bounds are sound for set semantics (SPARQL solutions of a BGP over a set of triples), checked against brute force
in test/test_cardinality_bounds.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INF = math.inf


# ------------------------------------------------------------------------------------------------- statistics
class DegreeStats:
    """Compressed degree sequences per (predicate, side). Predicates by name (the N3 IRI used in queries)."""

    def __init__(self, names, ptr, ranks, prefix, after, total, maxdeg, distinct):
        self.names = list(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.ptr, self.ranks, self.prefix, self.after = ptr, ranks, prefix, after        # ptr over 2 * P sequences
        self.total, self.maxdeg, self.distinct = total, maxdeg, distinct                # (P, 2): side 0 = s, 1 = o

    # sequence id = 2 * predicate + side
    def prefix_ub(self, seq: int, x: float) -> float:
        """Upper bound on the sum of the largest x degrees (x real >= 0, linear in the fractional part)."""
        if x <= 0:
            return 0.0
        a, b = self.ptr[seq], self.ptr[seq + 1]
        r = self.ranks[a:b]
        if x >= r[-1]:                                   # the last kept rank is the number of non-zero degrees
            return float(self.prefix[b - 1])
        i = a + int(np.searchsorted(r, x, side="right")) - 1
        return float(self.prefix[i] + (x - self.ranks[i]) * self.after[i])

    @classmethod
    def from_triples(cls, s, p, o, names, breakpoints=256):
        s, p, o = (np.asarray(a, np.int64) for a in (s, p, o))
        P = len(names)
        ptr, ranks, prefix, after = [0], [], [], []
        total = np.zeros((P, 2))
        maxdeg = np.zeros((P, 2))
        distinct = np.zeros((P, 2))
        E = int(max(s.max(initial=0), o.max(initial=0))) + 1
        seqs = {}                                        # degrees per (predicate, entity), both sides (triples: a set)
        for side, ent in ((0, s), (1, o)):
            key, deg = np.unique(p * E + ent, return_counts=True)
            pid = key // E
            order = np.lexsort((-deg, pid))
            pid, deg = pid[order], deg[order]
            bounds = np.searchsorted(pid, np.arange(P + 1))
            for q in range(P):
                seqs[(q, side)] = deg[bounds[q]:bounds[q + 1]]
        for q in range(P):
            for side in (0, 1):
                d = seqs[(q, side)].astype(np.float64)
                n = len(d)
                cs = np.concatenate([[0.0], np.cumsum(d)])
                if n == 0:
                    k = np.array([0])
                else:
                    k = np.unique(np.concatenate([[0, n], np.round(np.geomspace(1, n, breakpoints)).astype(np.int64)]))
                ranks.append(k)
                prefix.append(cs[k])
                after.append(np.where(k < n, d[np.minimum(k, max(n - 1, 0))] if n else 0.0, 0.0))
                ptr.append(ptr[-1] + len(k))
                total[q, side] = cs[-1]
                maxdeg[q, side] = d[0] if n else 0.0
                distinct[q, side] = n
        return cls(names, np.array(ptr, np.int64), np.concatenate(ranks).astype(np.float64), np.concatenate(prefix),
                   np.concatenate(after).astype(np.float64), total, maxdeg, distinct)

    @classmethod
    def from_graph_npz(cls, path, breakpoints=256):
        """statistics_based_generation graph cache (out CSR: s, out_p, out_o; predicate_iris)."""
        g = np.load(path)
        names = [f"<http://example.com/{int(i)}>" for i in g["predicate_iris"]]
        ptr = g["out_ptr"]
        s = np.repeat(np.arange(len(ptr) - 1, dtype=np.int64), np.diff(ptr))
        return cls.from_triples(s, g["out_p"], g["out_o"], names, breakpoints)

    def save(self, path):
        np.savez(path, names=np.array(self.names), ptr=self.ptr, ranks=self.ranks, prefix=self.prefix,
                 after=self.after, total=self.total, maxdeg=self.maxdeg, distinct=self.distinct)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls([str(n) for n in z["names"]], z["ptr"], z["ranks"], z["prefix"], z["after"], z["total"],
                   z["maxdeg"], z["distinct"])

    def nbytes(self):
        return sum(a.nbytes for a in (self.ptr, self.ranks, self.prefix, self.after, self.total, self.maxdeg,
                                      self.distinct))


# ------------------------------------------------------------------------------------------------- patterns
@dataclass
class Pat:
    kind: str            # "bin" (two distinct variables), "set" (one variable: a constant end, or ?x p ?x), "none"
    pid: int
    s: str | None        # subject variable (bin) / the variable (set)
    o: str | None
    size: float          # exact count of the pattern


def parse(patterns, sizes, stats: DegreeStats):
    out = []
    for pat, size in zip(patterns, sizes):
        t = pat.strip().rstrip(" .").split()
        s, p, o = t[0], t[1], " ".join(t[2:])
        if p.startswith("?"):
            raise ValueError(f"variable predicate not supported: {pat}")
        pid = stats.index[p]
        vs, vo = s.startswith("?"), o.startswith("?")
        if vs and vo and s != o:
            out.append(Pat("bin", pid, s, o, float(size)))
        elif vs or vo:
            out.append(Pat("set", pid, s if vs else o, None, float(size)))
        else:
            out.append(Pat("none", pid, None, None, float(size)))
    return out


# ------------------------------------------------------------------------------------------------- bounds
def _ext(stats, seq, n, mf, d):
    if n <= 0:
        return 0.0
    mf = min(max(mf, 1.0), n)
    return mf * stats.prefix_ub(seq, min(n / mf, d))


def _base(p: Pat, stats, mode):
    if p.kind == "bin" and mode == "seq":
        mf = {p.s: min(stats.maxdeg[p.pid, 0], p.size), p.o: min(stats.maxdeg[p.pid, 1], p.size)}
        d = {p.s: min(stats.distinct[p.pid, 0], p.size), p.o: min(stats.distinct[p.pid, 1], p.size)}
        return p.size, mf, d
    vs = [v for v in (p.s, p.o) if v is not None]
    return p.size, {v: 1.0 if p.kind == "set" else p.size for v in vs}, {v: p.size for v in vs}


def _extend(state, p: Pat, stats, mode):
    n, mf, d = state
    if p.kind == "none":
        return n, mf, d
    if p.kind == "set":
        w = p.s
        if mode == "linf":
            return n, mf, d
        n2 = min(n, mf[w] * p.size)
        mf2 = {u: min(x, n2) for u, x in mf.items()}
        d2 = dict(d)
        d2[w] = min(d[w], p.size, n2)
        return n2, mf2, d2
    shared_s, shared_o = p.s in mf, p.o in mf
    if shared_s and shared_o:
        if mode == "linf":
            return n, mf, d
        n2 = min(n, _ext(stats, 2 * p.pid, n, mf[p.s], d[p.s]), _ext(stats, 2 * p.pid + 1, n, mf[p.o], d[p.o]))
        mf2 = {u: min(x, n2) for u, x in mf.items()}
        d2 = dict(d)
        d2[p.s] = min(d[p.s], stats.distinct[p.pid, 0], n2)
        d2[p.o] = min(d[p.o], stats.distinct[p.pid, 1], n2)
        return n2, mf2, d2
    w, v, side = (p.s, p.o, 0) if shared_s else (p.o, p.s, 1)       # side of the shared variable
    fan_w = stats.maxdeg[p.pid, side]                                  # new values per value of w
    fan_v = stats.maxdeg[p.pid, 1 - side]                              # values of w per value of v
    if mode == "linf":
        n2 = n * fan_w
        return n2, {**mf, v: INF}, {**d, v: INF}
    n2 = min(_ext(stats, 2 * p.pid + side, n, mf[w], d[w]), n * fan_w)
    mf2 = {u: min(x * fan_w, n2) for u, x in mf.items()}
    mf2[v] = min(mf[w] * fan_v, n2)
    d2 = dict(d)
    d2[w] = min(d[w], stats.distinct[p.pid, side])
    d2[v] = min(stats.distinct[p.pid, 1 - side], d[w] * fan_w, n2)
    return n2, mf2, d2


def bounds(patterns, sizes, masks, stats: DegreeStats, mode="seq"):
    """{mask: upper bound on |U|} for the given connected masks (singletons are added). mode linf / seq."""
    pats = parse(patterns, sizes, stats)
    n = len(pats)
    order = sorted(set(masks) | {1 << i for i in range(n)}, key=lambda m: (bin(m).count("1"), m))
    st = {}
    for m in order:
        if m & (m - 1) == 0:
            st[m] = _base(pats[m.bit_length() - 1], stats, mode)
            continue
        best = None
        x = m
        while x:
            b = x & -x
            x ^= b
            rest = m ^ b
            if rest not in st:
                continue
            c = _extend(st[rest], pats[b.bit_length() - 1], stats, mode)
            if best is None:
                best = (c[0], dict(c[1]), dict(c[2]))
            else:
                best = (min(best[0], c[0]), {u: min(best[1][u], c[1][u]) for u in best[1]},
                        {u: min(best[2][u], c[2][u]) for u in best[2]})
        if best is None:
            raise ValueError(f"subset {m:b} has no connected predecessor among the given masks")
        st[m] = best
    return {m: st[m][0] for m in order}


def default_stats_path(dataset="yago"):
    return Path(f"data/statistics_based_generation/{dataset}/degree_sequences.npz")
