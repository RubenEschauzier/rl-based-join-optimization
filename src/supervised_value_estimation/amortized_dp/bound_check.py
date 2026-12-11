"""Degree-sequence upper bounds vs our estimates on the uncapped YAGO kept validation block (1000 queries).

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.bound_check estimates|bounds|analyze

estimates  the backbone's estimate of every connected sub-query (GPU) -> OUT/estimates.pkl
bounds     cardinality_bounds linf and seq of every connected sub-query -> OUT/bounds.pkl
analyze    1. tightness: bound / true count per size, ell-inf chain vs degree sequence
           2. signal: does log(bound / estimate) find the sub-queries we underestimate (AUC), on all counted
              sub-queries and on the nodes of beam-8's and its swap candidates' plans
           3. planning: beam-8 on estimates, clamped estimates min(est, B), geometric mixes towards B, and B itself;
              true cost (QLever cost model on true counts) vs our beam-8 on the fully counted queries; measured latency
              where the plan is already in an exec memo (headroom, search ladder); plans not yet measured ->
              OUT/to_execute.jsonl
Inputs (copied from the Virtual Wall): diag_2026-12-07/{light.json, counts.pkl, exec.jsonl},
search_ladder/{counts_val.pkl, kept_block/exec.jsonl, kept_block_truecounts/exec.jsonl}.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

U = "statistics_based_yago_fast_uncapped"
BASE = Path(f"experiments/experiment_outputs/{U}")
OUT = BASE / "bounds"
DIAG = BASE / "diag_2026-12-07"
LAD = BASE / "search_ladder"
DATA = f"data/generated_queries/{U}/hll_contextual_attention/dataset_val"
FLOOR = 1e6                                                  # timed-out count fallback, as search_ladder / truecard


def load_light():
    return json.load(open(DIAG / "light.json"))


def queries():
    from src.supervised_value_estimation.amortized_dp.search_ladder import load_queries
    return load_queries(DATA, list(load_light()))


def masks_of(n, nb):
    from src.baselines.enumeration import connected_subgraphs
    return sorted((m for m in connected_subgraphs(n, list(nb)) if m & (m - 1)), key=lambda m: (bin(m).count("1"), m))


# ------------------------------------------------------------------------------------------------- estimates / bounds
def estimates():
    import torch
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    dev = torch.device("cuda")
    model, ep = load_backbone(po.BACKBONE_CFG, po.BACKBONE_RUN, "val_loss", dev)
    est = po.Estimator(model, dev, taps=False)
    res, t0 = {}, time.time()
    qs = queries()
    for i, q in enumerate(qs):
        sizes = po.pattern_sizes(q)
        ms = masks_of(q.n, q.neighbour_masks)
        c = po.Ctx(q, sizes, est)
        c.fetch(ms)
        res[q.key] = {"patterns": q.patterns, "nb": list(q.neighbour_masks), "sizes": sizes,
                      "masks": np.array(ms, np.int64), "est": np.array([c.P[m] for m in ms])}
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(qs)} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(res, open(OUT / "estimates.pkl", "wb"))
    print(f"backbone epoch {ep}; {sum(len(r['masks']) for r in res.values())} sub-queries", flush=True)


def _bound_one(args):
    from src.supervised_value_estimation.amortized_dp import cardinality_bounds as cb
    key, r = args
    st = _STATS
    out = {}
    for mode in ("linf", "seq"):
        b = cb.bounds(r["patterns"], r["sizes"], r["masks"].tolist(), st, mode)
        out[mode] = np.array([b[int(m)] for m in r["masks"]])
    return key, out


def _init():
    global _STATS
    from src.supervised_value_estimation.amortized_dp import cardinality_bounds as cb
    _STATS = cb.DegreeStats.load(cb.default_stats_path())


def bounds():
    E = pickle.load(open(OUT / "estimates.pkl", "rb"))
    t0 = time.time()
    with Pool(14, initializer=_init) as pool:
        res = dict(pool.imap_unordered(_bound_one, E.items(), chunksize=4))
    pickle.dump(res, open(OUT / "bounds.pkl", "wb"))
    print(f"bounds of {len(res)} queries in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------- analysis helpers
def true_counts():
    T = {}
    for p in (DIAG / "counts.pkl", LAD / "counts_val.pkl"):
        for k, v in pickle.load(open(p, "rb")).items():
            d = T.setdefault(" ".join(k.split()), {})
            for m, c in v.items():
                if d.get(m) is None:
                    d[m] = c
    return T


def memo():
    """(key, canonical tree) -> [records] from every exec memo."""
    from src.supervised_value_estimation.amortized_dp import bushy
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    ex = po.Executor(OUT / "exec_readonly.jsonl", [])
    for p in (DIAG / "exec.jsonl", LAD / "kept_block" / "exec.jsonl", LAD / "kept_block_truecounts" / "exec.jsonl"):
        for r in map(json.loads, open(p)):
            t = r["tree"] if r["tree"] == po.NATIVE else canon(bushy.from_json(json.loads(r["tree"])))
            ex.memo.setdefault((" ".join(r["key"].split()), t), []).append(r)
    return ex


def canon(tree):
    from src.supervised_value_estimation.amortized_dp import bushy
    return json.dumps(bushy.canonical(tree))


def tree_nodes(tree):
    out = []

    def visit(n):
        if isinstance(n, int):
            return 1 << n
        u = visit(n[0]) | visit(n[1])
        out.append(u)
        return u
    visit(tree)
    return out


gm = lambda v: float(np.exp(np.mean(np.log(v))))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


# ------------------------------------------------------------------------------------------------- analysis
def analyze():
    from src.supervised_value_estimation.amortized_dp import bushy
    from src.supervised_value_estimation.amortized_dp.search_ladder import CardCtx, set_cost
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb
    set_cost("yago")
    E = pickle.load(open(OUT / "estimates.pkl", "rb"))
    B = pickle.load(open(OUT / "bounds.pkl", "rb"))
    L = {" ".join(k.split()): v for k, v in load_light().items()}
    T = true_counts()
    keys = [k for k in L if k in E]
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    say(f"== degree-sequence bounds vs estimates, uncapped YAGO kept validation block: {len(keys)} queries, "
        f"{sum(len(E[k]['masks']) for k in keys)} connected sub-queries (>= 2 patterns)")

    # ---- per sub-query table
    rows = []                   # (qi, size, est, linf, seq, true or nan, timed out, in plan trees)
    for qi, k in enumerate(keys):
        r, b, t = E[k], B[k], T.get(k, {})
        trees = [L[k]["beam"]] + [d["tree"] for d in L[k]["cands"]]
        plan_nodes = {m for tr in trees for m in tree_nodes(bushy.from_json(json.loads(tr)))}
        for j, m in enumerate(r["masks"].tolist()):
            tv = t.get(m, "missing")
            rows.append((qi, bin(m).count("1"), r["est"][j], b["linf"][j], b["seq"][j],
                         np.nan if tv in ("missing", None) else float(tv), tv is None, m in plan_nodes))
    A = np.array(rows, dtype=float)
    qi, size, est, linf, seq, true, tout, inplan = A.T
    tout, inplan = tout.astype(bool), inplan.astype(bool)
    counted = ~np.isnan(true)
    lg = lambda x: np.log10(np.maximum(x, 1.0))
    say(f"   counted (true count known): {int(counted.sum())}; timed out at 15 s: {int(tout.sum())}; on beam-8 / swap "
        f"plan nodes: {int(inplan.sum())} ({int((inplan & counted).sum())} counted)")
    viol = counted & (seq < true * (1 - 1e-9) - 1e-6)
    viol_l = counted & (linf < true * (1 - 1e-9) - 1e-6)
    say(f"   soundness: bound < true count on {int(viol.sum())} (seq) / {int(viol_l.sum())} (linf) sub-queries")
    if viol.any():
        i = np.nonzero(viol)[0][:5]
        say(f"   e.g. (query, size, seq, true): {[(int(qi[j]), int(size[j]), seq[j], true[j]) for j in i]}")

    # ---- step 1: tightness
    say("")
    say("== step 1: tightness, log10(bound / true) on counted non-empty sub-queries (and q-error of our estimate)")
    nz = counted & (true >= 1)
    bins = ((2, 2), (3, 3), (4, 5), (6, 8), (9, 12), (13, 99))
    say(f"   {'size':>6s} {'n':>7s} | {'linf p50':>9s} {'p90':>6s} | {'seq p50':>8s} {'p90':>6s} {'p99':>6s} | "
        f"{'est log10 q p50':>15s} {'p90':>5s} | under>10x  seq<linf/10")
    for a, b_ in bins:
        m = nz & (size >= a) & (size <= b_)
        if not m.any():
            continue
        tl, ts = lg(linf[m]) - lg(true[m]), lg(seq[m]) - lg(true[m])
        q = np.abs(lg(est[m]) - lg(true[m]))
        say(f"   {f'{a}-{b_}':>6s} {int(m.sum()):7d} | {np.median(tl):9.2f} {np.quantile(tl, .9):6.2f} | "
            f"{np.median(ts):8.2f} {np.quantile(ts, .9):6.2f} {np.quantile(ts, .99):6.2f} | {np.median(q):15.2f} "
            f"{np.quantile(q, .9):5.2f} | {np.mean(lg(true[m]) - lg(est[m]) > 1):9.3f}  "
            f"{np.mean(lg(seq[m]) < lg(linf[m]) - 1):.3f}")
    em = counted & (true < 1)
    say(f"   empty sub-queries (true 0): {int(em.sum())}; bound <= 1 row on {np.mean(seq[em] <= 1):.3f} (seq) / "
        f"{np.mean(linf[em] <= 1):.3f} (linf); estimate <= 1 row on {np.mean(est[em] <= 1):.3f}")
    say(f"   estimate above the bound (an overestimate the bound proves): {np.mean(est > seq):.3f} of all sub-queries; "
        f"on counted ones the clamp min(est, seq) changes log10 q-error p50 / p90 / p99 from "
        + "/".join(f"{np.quantile(np.abs(lg(est[nz]) - lg(true[nz])), x):.2f}" for x in (.5, .9, .99)) + " to "
        + "/".join(f"{np.quantile(np.abs(lg(np.minimum(est, seq)[nz]) - lg(true[nz])), x):.2f}" for x in (.5, .9, .99)))

    # ---- step 2: signal
    say("")
    say("== step 2: does the gap log(bound / estimate) find our underestimates? AUC for 'true > 10x estimate' "
        "(counted sub-queries; empty ones are never underestimates)")
    under = lg(true) - lg(est) > 1
    gap_s, gap_l = lg(seq) - lg(est), lg(linf) - lg(est)
    for name, m in (("all counted", counted), ("non-empty", nz), ("beam-8 / swap plan nodes", counted & inplan),
                    ("plan nodes, 6+ patterns", counted & inplan & (size >= 6))):
        say(f"-- {name}: {int(m.sum())} sub-queries, underestimated > 10x {np.mean(under[m]):.3f}")
        for sname, s in (("gap seq", gap_s), ("gap linf", gap_l), ("bound seq alone", lg(seq)),
                         ("-estimate (small estimates)", -lg(est)), ("size", size)):
            say(f"   {sname:28s} AUC {auc(under[m], s[m]):.3f}")
        hi = m & (gap_s > np.quantile(gap_s[m], 0.9))
        say(f"   top-10% gap seq: underestimated > 10x {np.mean(under[hi]):.3f} (base {np.mean(under[m]):.3f}); "
            f"median log10 true/est there {np.median((lg(true) - lg(est))[hi]):.2f}")
    # within-size AUC (the gap must not just be size)
    s_auc = []
    for a, b_ in bins:
        m = counted & (size >= a) & (size <= b_)
        if m.sum() > 50:
            s_auc.append(f"{a}-{b_}: {auc(under[m], gap_s[m]):.3f}")
    say(f"   gap seq AUC within size bins: {', '.join(s_auc)}")

    # ---- step 3: planning
    say("")
    say("== step 3: beam-8 (QLever cost model, YAGO weights) on different cardinalities")
    alphas = (0.1, 0.25, 0.5)
    variants = ["est", "clamp"] + [f"mix{a}" for a in alphas] + ["bound", "bound-linf"]
    plans = {v: {} for v in variants}
    t0 = time.time()
    same_beam = 0
    for qi_, k in enumerate(keys):
        r, b = E[k], B[k]
        ms = r["masks"].tolist()
        e = np.maximum(r["est"], 0.0)
        cl = np.minimum(e, b["seq"])
        cards = {"est": e, "clamp": cl, "bound": b["seq"], "bound-linf": b["linf"]}
        for a in alphas:
            cards[f"mix{a}"] = np.exp((1 - a) * np.log1p(cl) + a * np.log1p(b["seq"])) - 1
        for v in variants:
            c = CardCtx(r["patterns"], r["nb"], r["sizes"], dict(zip(ms, cards[v].tolist())), k)
            final = po.BatchedPlanner(c).beam(8)[0]
            plans[v][k] = canon(final[2][c.full])
        same_beam += plans["est"][k] == canon(bushy.from_json(json.loads(L[k]["beam"])))
        if (qi_ + 1) % 200 == 0:
            print(f"planned {qi_ + 1}/{len(keys)} ({time.time() - t0:.0f} s)", flush=True)
    say(f"   our beam-8 on cached estimates = headroom's beam-8 plan on {same_beam} / {len(keys)} queries")
    # true cost on fully counted queries
    full = []
    for k in keys:
        t = T.get(k, {})
        if all(int(m) in t for m in E[k]["masks"].tolist()):
            full.append(k)
    say(f"-- true cost (cost model on true counts; timed-out count -> max(estimate, 1e6)) on the {len(full)} fully "
        f"counted queries, vs beam-8 on estimates")
    tc = {v: [] for v in variants}
    tc["truecount"] = []
    nofb = []
    for k in full:
        r, t = E[k], T[k]
        ms = r["masks"].tolist()
        cards = {m: (float(t[m]) if t[m] is not None else max(float(r["est"][j]), FLOOR)) for j, m in enumerate(ms)}
        nofb.append(all(t[m] is not None for m in ms))
        c = CardCtx(r["patterns"], r["nb"], r["sizes"], cards, k)
        for v in variants:
            tc[v].append(float(pb.tree_cost(c, bushy.from_json(json.loads(plans[v][k])))[0]))
        tc["truecount"].append(float(pb.tree_cost(c, po.BatchedPlanner(c).beam(8)[0][2][c.full])[0]))
    nofb = np.array(nofb)
    ref = np.maximum(np.array(tc["est"]), 1.0)
    for v in variants + ["truecount"]:
        x = np.maximum(np.array(tc[v]), 1.0) / ref
        ch = np.array([plans[v][k] != plans["est"][k] for k in full]) if v in plans else np.ones(len(full), bool)
        say(f"   {v:11s} gm {gm(x):.3f}  (no timed-out counts {gm(x[nofb]):.3f})  changed {int(ch.sum()):4d}  "
            f"better>1.2x {int(np.sum(x < 1 / 1.2)):4d} worse>1.2x {int(np.sum(x > 1.2)):4d}  "
            f"sum {np.sum(tc[v]) / np.sum(tc['est']):.3f}")
    # latency where measured
    ex = memo()
    say("-- measured latency where the plan is in an exec memo (median of 3, 30 s cap); ratio vs our beam-8")
    todo = []
    tb = np.array([po.ms_of(ex, k, plans["est"][k])[0] for k in keys])
    have_b = np.array([ex.time(k, plans["est"][k]) is not None for k in keys])
    say(f"   our beam-8 measured on {int(have_b.sum())} / {len(keys)} queries, total {tb[have_b].sum() / 1e3:.1f} s")
    for v in variants[1:]:
        ch = np.array([plans[v][k] != plans["est"][k] for k in keys])
        have = np.array([ex.time(k, plans[v][k]) is not None for k in keys])
        tv = np.array([po.ms_of(ex, k, plans[v][k])[0] for k in keys])
        m = ch & have & have_b
        miss = ch & ~have
        for i in np.nonzero(miss)[0]:
            todo.append({"key": keys[i], "patterns": L[keys[i]]["patterns"], "tree": plans[v][keys[i]], "variant": v})
        if m.any():
            say(f"   {v:11s} changed {int(ch.sum()):4d}, measured {int(m.sum()):4d}: gm {gm(tv[m] / tb[m]):.3f}, total "
                f"{tv[m].sum() / 1e3:.1f} vs {tb[m].sum() / 1e3:.1f} s; not measured {int(miss.sum())}")
        else:
            say(f"   {v:11s} changed {int(ch.sum()):4d}, none measured; not measured {int(miss.sum())}")
    uniq = {(d["key"], d["tree"]): d for d in todo}
    with open(OUT / "to_execute.jsonl", "w") as f:
        for d in uniq.values():
            f.write(json.dumps(d) + "\n")
    say(f"   {len(uniq)} distinct unmeasured plans -> {OUT / 'to_execute.jsonl'}")
    json.dump(plans, open(OUT / "plans.json", "w"))
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"estimates": estimates, "bounds": bounds, "analyze": analyze}[sys.argv[1]]()
