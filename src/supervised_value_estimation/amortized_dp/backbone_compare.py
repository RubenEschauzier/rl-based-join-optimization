"""Cardinality backbones compared on the uncapped YAGO kept validation block (bound_check's 1000 queries).

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.backbone_compare estimates NAME CONFIG RUN [--diag D] [--select KEY]
    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.backbone_compare report NAME [NAME ...] [--diag D]

estimates  the backbone (model config, pretraining run, epoch of the lowest val_loss, or of --select) on every connected sub-query
           -> OUT/NAME/estimates.pkl
report     per backbone, first NAME the reference:
           0. pretraining validation metrics at the selected epoch (train_progress.json)
           1. counted sub-queries: log10 q-error and under / over > 10x per size bin
           2. long paths: under > 10x at diameter <= 4 vs > 4 per size bin (E8e's signal)
           3. planning: beam-8 (QLever cost model, YAGO weights) on the estimates, true cost on the fully counted
              queries (timed-out count -> max(estimate, 1e6)) over true-count beam-8; per query vs the reference
           -> OUT/report.txt
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.supervised_value_estimation.amortized_dp import bound_check as bc
from src.supervised_value_estimation.amortized_dp import receptive_check as rc

OUT = bc.BASE / "backbone_compare"
BINS = ((2, 2), (3, 3), (4, 5), (6, 8), (9, 12), (13, 99))
lg = lambda x: np.log10(np.maximum(x, 1.0))


def best_epoch(run, select="val_loss"):
    progress = json.load(open(Path(run) / "train_progress.json"))
    v = progress[select]
    e = min(range(len(v)), key=v.__getitem__)
    return e, {k: vals[e] for k, vals in progress.items() if len(vals) > e}


def estimates(name, config, run, select="val_loss"):
    import torch
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    dev = torch.device("cuda")
    model, ep = load_backbone(config, run, select, dev)
    est = po.Estimator(model, dev, taps=False)
    res, t0 = {}, time.time()
    for i, q in enumerate(bc.queries()):
        sizes = po.pattern_sizes(q)
        ms = bc.masks_of(q.n, q.neighbour_masks)
        c = po.Ctx(q, sizes, est)
        c.fetch(ms)
        res[q.key] = {"patterns": q.patterns, "nb": list(q.neighbour_masks), "sizes": sizes,
                      "masks": np.array(ms, np.int64), "est": np.array([c.P[m] for m in ms])}
        if (i + 1) % 100 == 0:
            print(f"{i + 1} queries ({time.time() - t0:.0f} s)", flush=True)
    (OUT / name).mkdir(parents=True, exist_ok=True)
    pickle.dump(res, open(OUT / name / "estimates.pkl", "wb"))
    json.dump({"config": config, "run": run, "epoch": ep, "select": select, "seconds": time.time() - t0},
              open(OUT / name / "meta.json", "w"), indent=1)
    print(f"{name}: epoch {ep}, {sum(len(r['masks']) for r in res.values())} sub-queries, "
          f"{time.time() - t0:.0f} s", flush=True)


def _rows(E, T):
    args = []
    for k in E:
        if k not in T:
            continue
        r, t = E[k], T[k]
        sel = [j for j, m in enumerate(r["masks"].tolist()) if t.get(m) is not None]
        if sel:
            ms = r["masks"][sel].tolist()
            args.append((k, r["patterns"], ms, r["est"][sel].tolist(), [float(t[m]) for m in ms]))
    args.sort(key=lambda a: a[0])
    with Pool(14) as pool:
        return np.array([row for rows in pool.map(rc._one, args, chunksize=4) for row in rows], float)


def _true_costs(args):
    from src.supervised_value_estimation.amortized_dp.search_ladder import CardCtx, set_cost
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb
    set_cost("yago")
    k, ests, r, t = args
    ms = r["masks"].tolist()
    out = []
    for e in ests:
        e = np.maximum(e, 0.0)
        c = CardCtx(r["patterns"], r["nb"], r["sizes"], dict(zip(ms, e.tolist())))
        tree = po.BatchedPlanner(c).beam(8)[0][2][c.full]
        # timed-out count -> max(this backbone's estimate, 1e6), as bound_check / risk_check
        tc = {m: (float(t[m]) if t[m] is not None else max(float(e[j]), bc.FLOOR)) for j, m in enumerate(ms)}
        ct = CardCtx(r["patterns"], r["nb"], r["sizes"], tc)
        out.append((float(pb.tree_cost(ct, tree)[0]),
                    float(pb.tree_cost(ct, po.BatchedPlanner(ct).beam(8)[0][2][ct.full])[0]), bc.canon(tree)))
    return k, out, all(t[m] is not None for m in ms)


def report(names):
    T = bc.true_counts()
    Es = [pickle.load(open(OUT / n / "estimates.pkl", "rb")) for n in names]
    metas = [json.load(open(OUT / n / "meta.json")) for n in names]
    keys = sorted(set.intersection(*(set(E) for E in Es)))
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    say(f"== backbones on the uncapped YAGO kept validation block: {len(keys)} queries; reference {names[0]}")
    for n, m in zip(names, metas):
        say(f"   {n}: {m['config']}  epoch {m['epoch']}  estimating every sub-query {m['seconds']:.0f} s")

    say("")
    say("-- 0. pretraining validation at the selected epoch (lowest val_loss, or the estimates' --select)")
    cols = ("val_loss", "val_median_q_error", "val_p90_q_error", "val_p95_q_error", "val_p99_q_error",
            "val_sub_loss", "val_sub_median_log10_ratio", "val_sub_share_100x_too_low", "val_sub_empty_below_one")
    for n, m in zip(names, metas):
        e, v = best_epoch(m["run"], m.get("select", "val_loss"))
        say(f"   {n:12s} " + "  ".join(f"{c.replace('val_', '')} {v[c]:.3f}" for c in cols if c in v))

    rows = [_rows({k: E[k] for k in keys}, T) for E in Es]
    same = all(len(A) == len(rows[0]) and np.array_equal(A[:, -1], rows[0][:, -1]) for A in rows)
    say("")
    say(f"-- 1. counted sub-queries ({len(rows[0])}; same set for every backbone: {same}): log10 q-error p50 / p90 / "
        f"p99, under > 10x, over > 10x")
    for a, b in BINS:
        say(f"   size {a}-{b}:")
        for n, A in zip(names, rows):
            size, est, true = A[:, 0], A[:, 5], A[:, 6]
            m = (size >= a) & (size <= b)
            err = lg(true[m]) - lg(est[m])
            q = np.abs(err)
            say(f"      {n:12s} n {int(m.sum()):6d}  q {np.median(q):.2f} / {np.quantile(q, .9):.2f} / "
                f"{np.quantile(q, .99):.2f}  under {np.mean(err > 1):.3f}  over {np.mean(err < -1):.3f}")
    say("   all sizes:")
    for n, A in zip(names, rows):
        err = lg(A[:, 6]) - lg(A[:, 5])
        q = np.abs(err)
        say(f"      {n:12s} q {np.median(q):.2f} / {np.quantile(q, .9):.2f} / {np.quantile(q, .99):.2f}  "
            f"under {np.mean(err > 1):.3f}  over {np.mean(err < -1):.3f}")

    say("")
    say("-- 2. long paths: under > 10x (and q p50) at term-graph diameter <= 4 vs > 4, same size bin")
    for a, b in BINS[2:]:
        say(f"   size {a}-{b}:")
        for n, A in zip(names, rows):
            size, diam, est, true = A[:, 0], A[:, 4], A[:, 5], A[:, 6]
            err = lg(true) - lg(est)
            parts = []
            for lab, m in (("diam<=4", (size >= a) & (size <= b) & (diam <= 4)),
                           ("diam>4", (size >= a) & (size <= b) & (diam > 4))):
                parts.append(f"{lab} n {int(m.sum()):6d} under {np.mean(err[m] > 1):.3f} q {np.median(np.abs(err[m])):.2f}"
                             if m.sum() >= 30 else f"{lab} n {int(m.sum())}")
            say(f"      {n:12s} " + "  |  ".join(parts))

    full = [k for k in keys if k in T and all(int(m) in T[k] for m in Es[0][k]["masks"].tolist())]
    say("")
    say(f"-- 3. planning: beam-8 on each backbone's estimates, true cost / true-count beam-8 on the {len(full)} fully "
        f"counted queries [no timed-out counts]")
    with Pool(14) as pool:
        res = dict((k, (o, nofb)) for k, o, nofb in pool.imap_unordered(
            _true_costs, [(k, [E[k]["est"] for E in Es], Es[0][k], T[k]) for k in full], chunksize=2))
    nofb = np.array([res[k][1] for k in full])
    tcs = np.array([[res[k][0][i][0] for k in full] for i in range(len(names))])
    refs = np.array([[res[k][0][i][1] for k in full] for i in range(len(names))])
    trees = [[res[k][0][i][2] for k in full] for i in range(len(names))]
    for i, n in enumerate(names):
        x = np.maximum(tcs[i], 1.0) / np.maximum(refs[i], 1.0)
        say(f"   {n:12s} gm {bc.gm(x):.3f} [{bc.gm(x[nofb]):.3f}]  p90 {np.quantile(x, .9):.2f}  > 2x {int(np.sum(x > 2)):4d}  "
            f"sum true cost / sum true-count beam-8 {tcs[i].sum() / refs[i].sum():.3f}")
        if i:
            y = np.maximum(tcs[i], 1.0) / np.maximum(tcs[0], 1.0)
            ch = np.array([a != b for a, b in zip(trees[i], trees[0])])
            say(f"   {'':12s} vs {names[0]}: gm {bc.gm(y):.3f} [{bc.gm(y[nofb]):.3f}], other plan on {int(ch.sum())}, "
                f"better > 1.2x {int(np.sum(y < 1 / 1.2))}, worse > 1.2x {int(np.sum(y > 1.2))}")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    pickle.dump({"names": names, "full": full, "true_cost": tcs, "ref": refs, "nofb": nofb,
                 "rows": rows}, open(OUT / "report.pkl", "wb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["estimates", "report"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--diag", default=None, help="diag_2026-12-07 directory, if not under BASE")
    ap.add_argument("--select", default="val_loss", help="estimates: the train_progress.json key whose minimum picks the epoch")
    a = ap.parse_args()
    if a.diag:
        bc.DIAG = Path(a.diag)
    if a.cmd == "estimates":
        estimates(*a.args, select=a.select)
    else:
        report(a.args)


if __name__ == "__main__":
    main()
