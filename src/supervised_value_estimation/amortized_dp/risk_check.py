"""Plan-level risk test on the uncapped YAGO kept validation block (fully counted queries, 5-fold cross-fitted by query).

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.risk_check cands|fit|report

cands   candidate plans per query: our beam-8, headroom's swap candidates, beam-8 on per-size residual quantiles of the
        estimates (q50 .. q97: est * exp(Q_tau(size))), and beam-8 on joint per-pattern noise samples
        (log est + mu(size) + s * sd(size) * sum_{i in S} eps_i / sqrt(|S|), s = 1, 2). Residual tables are fitted on the
        other folds. Per plan: estimated cost, true cost (cost model on true counts), costs under 64 joint noise samples
        (the untrained risk model), node tokens for the learned head -> RISK/cands.pkl
fit     plan-level head: node-token transformer -> 20 quantiles of y = log1p(true cost) - log1p(est cost), pinball loss,
        trained on 4 folds, predicted on the 5th -> RISK/preds.pkl
report  1. coverage: best candidate's true cost vs beam-8 (by generator)
        2. calibration of the head on held-out queries; AUC for 'plan > 10x costlier than estimated'
        3. choosing a plan by estimated cost, by the noise model (E / q90) and by the head (q50 / q75 / q90 / E / CVaR90);
           primary rule fixed in advance: head E (expected linear cost) -> RISK/report.txt
Inputs: bound_check's estimates.pkl and bounds.pkl, the true count tables, light.json (beam-8 + swap candidates).
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

from src.supervised_value_estimation.amortized_dp import bound_check as bc

RISK = bc.BASE / "risk"
FOLDS = 5
TAUS = (0.5, 0.75, 0.9, 0.97)
QT = (np.arange(20) + 0.5) / 20                       # quantile levels of the head
N_MC = 64
MAXN = 16


def popcounts(ms):
    return np.array([bin(m).count("1") for m in ms])


# ------------------------------------------------------------------------------------------------- residual tables
def residual_tables(keys, E, T, folds):
    """fold -> {size: (mu, sd, {tau: Q_tau})} of r = log1p(true) - log1p(est), from the queries of the other folds."""
    per = {}
    for k in keys:
        r, t = E[k], T[k]
        ms = r["masks"].tolist()
        sz = popcounts(ms)
        tv = np.array([np.nan if t.get(m) is None else float(t[m]) for m in ms])
        ok = ~np.isnan(tv)
        res = np.log1p(tv[ok]) - np.log1p(np.maximum(r["est"][ok], 0.0))
        per[k] = (sz[ok], res)
    out = {}
    for f in range(FOLDS):
        szs = np.concatenate([per[k][0] for k in keys if folds[k] != f])
        rs = np.concatenate([per[k][1] for k in keys if folds[k] != f])
        tab = {}
        for s in range(2, MAXN + 1):
            x = rs[szs == s] if (szs == s).sum() >= 200 else rs[szs >= min(s, szs.max())]
            spread = max(1.4826 * np.median(np.abs(x - np.median(x))), (np.quantile(x, .9) - np.quantile(x, .1)) / 2.563)
            tab[s] = (float(np.median(x)), float(spread) + 1e-3,
                      {t: float(np.quantile(x, t)) for t in TAUS})
        out[f] = tab
    return out


# ------------------------------------------------------------------------------------------------- candidates
def _plan(CardCtx, po, r, cards):
    c = CardCtx(r["patterns"], r["nb"], r["sizes"], dict(zip(r["masks"].tolist(), cards.tolist())))
    return po.BatchedPlanner(c).beam(8)[0][2][c.full]


def _cands(args):
    from src.supervised_value_estimation.amortized_dp import bushy
    from src.supervised_value_estimation.amortized_dp.search_ladder import CardCtx, set_cost
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb
    set_cost("yago")
    k, r, seq, t, light, tab, seed = args
    ms = r["masks"].tolist()
    n = len(r["patterns"])
    e = np.maximum(r["est"], 0.0)
    le = np.log1p(e)
    sz = popcounts(ms)
    mu = np.array([tab[s][0] for s in sz])
    sd = np.array([tab[s][1] for s in sz])
    bits = np.array([[(m >> i) & 1 for i in range(n)] for m in ms], np.float64)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    trees = {}

    def add(tree, src):
        key = bc.canon(tree)
        if key not in trees:
            trees[key] = (json.loads(key), set())
        trees[key][1].add(src)

    add(bushy.from_json(json.loads(light["beam"])), "beam8")
    for d in light["cands"]:
        add(bushy.from_json(json.loads(d["tree"])), "swap")
    for tau in TAUS:
        q = np.array([tab[s][2][tau] for s in sz])
        add(_plan(CardCtx, po, r, np.expm1(le + q)), f"q{tau}")
    for j in range(24):
        s = 1.0 if j < 12 else 2.0
        z = bits @ rng.standard_normal(n) / np.sqrt(sz)
        add(_plan(CardCtx, po, r, np.expm1(le + mu + s * sd * z)), f"mc{int(s)}")
    t_plan = time.time() - t0

    # contexts: estimates, true counts, joint noise samples (vector cardinalities)
    c_est = CardCtx(r["patterns"], r["nb"], r["sizes"], dict(zip(ms, e.tolist())))
    tc = {m: (float(t[m]) if t[m] is not None else max(float(e[j]), bc.FLOOR)) for j, m in enumerate(ms)}
    c_true = CardCtx(r["patterns"], r["nb"], r["sizes"], tc)
    Z = rng.standard_normal((n, N_MC))
    noisy = np.expm1(le[:, None] + mu[:, None] + sd[:, None] * (bits @ Z) / np.sqrt(sz)[:, None])
    c_mc = CardCtx(r["patterns"], r["nb"], r["sizes"], {})
    c_mc.R = {1 << p: np.full(N_MC, float(s)) for p, s in enumerate(r["sizes"])}
    c_mc.R.update({m: noisy[j] for j, m in enumerate(ms)})
    seqd = dict(zip(ms, seq.tolist()))

    plans = []
    for key, (tree, srcs) in trees.items():
        est_cost = float(pb.tree_cost(c_est, tree)[0])
        true_cost = float(pb.tree_cost(c_true, tree)[0])
        mc = np.asarray(pb.tree_cost(c_mc, tree), float)
        toks = []

        def visit(node, depth):
            if isinstance(node, int):
                return 1 << node, 0.0
            (ma, ca), (mb, cb) = visit(node[0], depth + 1), visit(node[1], depth + 1)
            u = ma | mb
            cum = float(pb.tree_cost(c_est, node)[0])
            own = cum - ca - cb
            pa, pb_ = c_est.P[ma], c_est.P[mb]
            toks.append([math.log1p(c_est.P[u]), bin(u).count("1") / n, math.log1p(pa), math.log1p(pb_),
                         float(not ma & (ma - 1)), float(not mb & (mb - 1)),
                         math.log1p(seqd[u]) - math.log1p(c_est.P[u]), math.log1p(max(own, 0.0)), math.log1p(cum),
                         depth / n, float(u == c_est.full)])
            return u, cum
        visit(tree, 0)
        plans.append({"tree": key, "srcs": sorted(srcs), "est": est_cost, "true": true_cost, "mc": mc,
                      "toks": np.array(toks, np.float32)})
    tcb = float(pb.tree_cost(c_true, po.BatchedPlanner(c_true).beam(8)[0][2][c_true.full])[0])
    from src.supervised_value_estimation.amortized_dp.search_ladder import exact_dp
    dp = exact_dp(c_est, 60)
    dpt = None if dp is None else float(pb.tree_cost(c_true, dp[1])[0])
    dpe = None if dp is None else float(pb.tree_cost(c_est, dp[1])[0])
    return k, {"n": n, "plans": plans, "truecount_beam": tcb, "dp_est_true": dpt, "dp_est_est": dpe, "timed_out": any(v is None for v in t.values()),
               "t_plan": t_plan}


def cands():
    E = pickle.load(open(bc.OUT / "estimates.pkl", "rb"))
    B = pickle.load(open(bc.OUT / "bounds.pkl", "rb"))
    L = {" ".join(k.split()): v for k, v in bc.load_light().items()}
    T = bc.true_counts()
    keys = [k for k in L if k in E and all(int(m) in T.get(k, {}) for m in E[k]["masks"].tolist())]
    rng = np.random.default_rng(0)
    folds = dict(zip(keys, rng.permutation(len(keys)) % FOLDS))
    tabs = residual_tables(keys, E, T, folds)
    print(f"{len(keys)} fully counted queries; residual tables per fold done", flush=True)
    args = [(k, E[k], B[k]["seq"], {m: T[k][m] for m in E[k]["masks"].tolist()}, L[k], tabs[folds[k]], i)
            for i, k in enumerate(keys)]
    args.sort(key=lambda a: -len(a[1]["masks"]))             # big queries first
    res, t0 = {}, time.time()
    with Pool(14) as pool:
        for i, (k, v) in enumerate(pool.imap_unordered(_cands, args)):
            res[k] = v
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(args)} ({time.time() - t0:.0f} s)", flush=True)
    RISK.mkdir(parents=True, exist_ok=True)
    pickle.dump({"folds": folds, "tabs": tabs, "q": res}, open(RISK / "cands.pkl", "wb"))
    print(f"candidates: {sum(len(v['plans']) for v in res.values())} plans, median "
          f"{np.median([len(v['plans']) for v in res.values()]):.0f} per query ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------------------------------------- learned head
def _batch(items, dev):
    import torch
    F = items[0][0].shape[1] + 2
    L_ = max(len(x[0]) for x in items)
    X = np.zeros((len(items), L_, F), np.float32)
    pad = np.ones((len(items), L_), bool)
    for i, (tok, n, le) in enumerate(items):
        X[i, :len(tok), :-2] = tok
        X[i, :len(tok), -2] = n / MAXN
        X[i, :len(tok), -1] = le / 20
        pad[i, :len(tok)] = False
    X[:, :, [0, 2, 3, 6, 7, 8]] /= 20
    return torch.tensor(X, device=dev), torch.tensor(pad, device=dev)


def make_head(F):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(F, 64)
            layer = nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.out = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, len(QT)))

        def forward(self, X, pad):
            h = self.enc(self.inp(X), src_key_padding_mask=pad)
            keep = (~pad).unsqueeze(-1).float()
            mean = (h * keep).sum(1) / keep.sum(1)
            mx = h.masked_fill(pad.unsqueeze(-1), -1e4).max(1).values
            o = self.out(torch.cat([mean, mx], -1))
            return torch.cat([o[:, :1], o[:, :1] + torch.cumsum(nn.functional.softplus(o[:, 1:]), -1)], -1)
    return Head()


def fit():
    import torch
    D = pickle.load(open(RISK / "cands.pkl", "rb"))
    folds, Q = D["folds"], D["q"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []                                    # (key, plan index, tokens, n, log est, y, weight)
    for k, v in Q.items():
        for j, p in enumerate(v["plans"]):
            rows.append((k, j, p["toks"], v["n"], math.log1p(p["est"]),
                         math.log1p(p["true"]) - math.log1p(p["est"]), 1.0 / len(v["plans"])))
    qt = torch.tensor(QT, device=dev, dtype=torch.float32)
    preds = {}
    for f in range(FOLDS):
        tr = [x for x in rows if folds[x[0]] != f]
        te = [x for x in rows if folds[x[0]] == f]
        torch.manual_seed(f)
        head = make_head(tr[0][2].shape[1] + 2).to(dev)
        opt = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=1e-4)
        rng = np.random.default_rng(f)
        t0 = time.time()
        for ep in range(40):
            head.train()
            order = rng.permutation(len(tr))
            tot = 0.0
            for a in range(0, len(order), 256):
                b = [tr[i] for i in order[a:a + 256]]
                X, pad = _batch([(x[2], x[3], x[4]) for x in b], dev)
                y = torch.tensor([x[5] for x in b], device=dev).unsqueeze(1)
                w = torch.tensor([x[6] for x in b], device=dev).unsqueeze(1)
                d = y - head(X, pad)
                loss = (w * torch.maximum(qt * d, (qt - 1) * d)).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(b)
        head.eval()
        with torch.no_grad():
            for a in range(0, len(te), 1024):
                b = te[a:a + 1024]
                X, pad = _batch([(x[2], x[3], x[4]) for x in b], dev)
                out = head(X, pad).cpu().numpy()
                for x, o in zip(b, out):
                    preds[(x[0], x[1])] = o
        print(f"fold {f}: {len(tr)} train / {len(te)} test plans, last epoch loss {tot / len(tr):.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    pickle.dump(preds, open(RISK / "preds.pkl", "wb"))


# ------------------------------------------------------------------------------------------------- report
def report():
    D = pickle.load(open(RISK / "cands.pkl", "rb"))
    P = pickle.load(open(RISK / "preds.pkl", "rb"))
    Q = D["q"]
    keys = sorted(Q)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    nplans = [len(Q[k]["plans"]) for k in keys]
    say(f"== plan-level risk test, uncapped YAGO kept validation block: {len(keys)} fully counted queries, "
        f"{FOLDS}-fold cross-fitted by query; {sum(nplans)} candidate plans (median {np.median(nplans):.0f} per query); "
        f"true cost = QLever cost model (YAGO weights) on true counts, timed-out counts -> max(est, 1e6) on "
        f"{sum(Q[k]['timed_out'] for k in keys)} queries (results also on the {sum(not Q[k]['timed_out'] for k in keys)} without)")
    tb = np.array([[p["true"] for p in Q[k]["plans"] if "beam8" in p["srcs"]][0] for k in keys])
    tb = np.maximum(tb, 1.0)
    opt = np.maximum(np.array([Q[k]["truecount_beam"] for k in keys]), 1.0)
    opt = np.minimum(opt, np.array([min(p["true"] for p in Q[k]["plans"]) for k in keys]))
    opt = np.maximum(opt, 1.0)

    clean = np.array([not Q[k]["timed_out"] for k in keys])

    def line(name, chosen):
        x = np.maximum(chosen, 1.0) / tb
        o = np.maximum(chosen, 1.0) / opt
        say(f"   {name:28s} gm {bc.gm(x):.3f} (no timed-out counts {bc.gm(x[clean]):.3f})  sum {chosen.sum() / tb.sum():.3f}  "
            f"better>1.2x {int((x < 1 / 1.2).sum()):4d} worse>1.2x {int((x > 1.2).sum()):4d}  | vs optimum "
            f"p95 {np.quantile(o, .95):.1f} >10x {int((o > 10).sum()):3d}")
        return
        say(f"   {name:28s} gm {bc.gm(x):.3f}  sum {chosen.sum() / tb.sum():.3f}  better>1.2x {int((x < 1 / 1.2).sum()):4d} "
            f"worse>1.2x {int((x > 1.2).sum()):4d}  | vs optimum p50 {np.median(o):.2f} p95 {np.quantile(o, .95):.1f} "
            f">10x {int((o > 10).sum()):3d}")

    say("")
    say("== 1. coverage: true cost of the best candidate from each generator (vs our beam-8 plan; "
        "'optimum' = best of true-count beam-8 and all candidates)")
    line("our beam-8", tb)
    line("true-count beam-8", np.array([Q[k]["truecount_beam"] for k in keys]))
    dpk = np.array([Q[k]["dp_est_true"] is not None for k in keys])
    say(f"   exact DP on our estimates (finished on {int(dpk.sum())} / {len(keys)}; else beam-8): est cost vs beam-8's est "
        f"cost gm {bc.gm([max(Q[k]['dp_est_est'], 1) / max([p['est'] for p in Q[k]['plans'] if 'beam8' in p['srcs']][0], 1) for k in keys if Q[k]['dp_est_est'] is not None]):.3f}")
    line("exact DP on estimates", np.array([Q[k]["dp_est_true"] if Q[k]["dp_est_true"] is not None else tb[i]
                                            for i, k in enumerate(keys)]))
    for name, pred in (("beam-8 + swaps", lambda s: s & {"beam8", "swap"}),
                       ("quantile beams q50..q97", lambda s: {x for x in s if x.startswith("q")}),
                       ("noise beams s=1 (12)", lambda s: s & {"mc1"}),
                       ("noise beams s=2 (12)", lambda s: s & {"mc2"}),
                       ("all candidates", lambda s: s)):
        best = np.array([min([p["true"] for p in Q[k]["plans"] if pred(set(p["srcs"]))] or
                             [[p["true"] for p in Q[k]["plans"] if "beam8" in p["srcs"]][0]]) for k in keys])
        say(f"   best of {name}:")
        line("", best)
    for tau in TAUS:
        ch = np.array([[p["true"] for p in Q[k]["plans"] if f"q{tau}" in p["srcs"]][0] for k in keys])
        line(f"beam-8 on q{tau} estimates", ch)

    # ---- calibration
    say("")
    say("== 2. the learned head on held-out queries: y = log1p(true cost) - log1p(est cost)")
    ys, qs, lest, npat, mcq = [], [], [], [], []
    for k in keys:
        for j, p in enumerate(Q[k]["plans"]):
            ys.append(math.log1p(p["true"]) - math.log1p(p["est"]))
            qs.append(P[(k, j)])
            lest.append(math.log1p(p["est"]))
            npat.append(Q[k]["n"])
            mcq.append(np.log1p(np.quantile(p["mc"], 0.9)) - math.log1p(p["est"]))
    ys, qs, lest, npat, mcq = map(np.array, (ys, qs, lest, npat, mcq))
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        i = int(np.argmin(np.abs(QT - t)))
        say(f"   P(y <= q{QT[i]:.3f}) = {np.mean(ys <= qs[:, i]):.3f}")
    say(f"   y: median {np.median(ys):.2f}, p90 {np.quantile(ys, .9):.2f}; plans > 10x costlier than estimated "
        f"{np.mean(ys > math.log(10)):.3f}")
    big = ys > math.log(10)
    i50, i90 = int(np.argmin(np.abs(QT - .5))), int(np.argmin(np.abs(QT - .9)))
    for name, s in (("head q50", qs[:, i50]), ("head q90", qs[:, i90]), ("noise model q90 gap", mcq),
                    ("log est cost", lest), ("n patterns", npat)):
        say(f"   AUC 'true > 10x est' by {name:20s} {bc.auc(big, s):.3f}")
    # within-query ranking
    sp_est, sp_head = [], []
    from scipy.stats import spearmanr
    for k in keys:
        pl = Q[k]["plans"]
        if len(pl) < 3:
            continue
        tr_ = np.log1p([p["true"] for p in pl])
        if np.ptp(tr_) < 1e-9:
            continue
        sp_est.append(spearmanr(np.log1p([p["est"] for p in pl]), tr_)[0])
        sp_head.append(spearmanr([math.log1p(p["est"]) + P[(k, j)][i50] for j, p in enumerate(pl)], tr_)[0])
    say(f"   within-query Spearman with true cost ({len(sp_est)} queries): est cost {np.nanmean(sp_est):.3f}, "
        f"est + head q50 {np.nanmean(sp_head):.3f}")

    # ---- choice
    say("")
    say("== 3. choosing among the candidates (primary rule, fixed in advance: head E = est * mean_tau exp(q_tau))")
    hi = QT >= 0.9
    rules = {
        "min est cost": lambda k, j, p: math.log1p(p["est"]),
        "noise model E": lambda k, j, p: math.log(np.mean(p["mc"]) + 1),
        "noise model q90": lambda k, j, p: math.log1p(np.quantile(p["mc"], .9)),
        "head q50": lambda k, j, p: math.log1p(p["est"]) + P[(k, j)][i50],
        "head q75": lambda k, j, p: math.log1p(p["est"]) + P[(k, j)][int(np.argmin(np.abs(QT - .75)))],
        "head q90": lambda k, j, p: math.log1p(p["est"]) + P[(k, j)][i90],
        "head E (primary)": lambda k, j, p: math.log1p(p["est"]) + math.log(np.mean(np.exp(P[(k, j)]))),
        "head CVaR90": lambda k, j, p: math.log1p(p["est"]) + math.log(np.mean(np.exp(P[(k, j)][hi]))),
    }
    for name, f in rules.items():
        ch = np.array([min(((f(k, j, p), p["true"]) for j, p in enumerate(Q[k]["plans"])))[1] for k in keys])
        line(name, ch)
    say("   the same, choosing only between our beam-8 and the q-beams (5 plans max):")
    for name in ("min est cost", "noise model E", "head E (primary)", "head q90"):
        f = rules[name]
        ch = np.array([min(((f(k, j, p), p["true"]) for j, p in enumerate(Q[k]["plans"])
                            if set(p["srcs"]) & ({"beam8"} | {f"q{t}" for t in TAUS})))[1] for k in keys])
        line(name, ch)
    say(f"   planning time per query (all candidate beams): median "
        f"{np.median([Q[k]['t_plan'] for k in keys]):.2f} s, max {max(Q[k]['t_plan'] for k in keys):.1f} s")
    (RISK / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"cands": cands, "fit": fit, "report": report}[sys.argv[1]]()
