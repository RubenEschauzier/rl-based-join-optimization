"""Planner validation on uncapped YAGO (2026-12-06): GNCE vs our pretrained estimator, each with greedy (GOO) and
beam-8 on QLever's cost (YAGO weights, pivot_online), next to QLever's own plan; measured latency.

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.online.planner_validation plan|exec|report \
        --out DIR --endpoints <list> --gnce-run RUN [options]

Queries: a fixed random sample of the kept validation split (--n) and of the failed (QLever count failed) validation
split (--n-failed). GNCE estimates come from GNCE's own featurisation of the same queries (same pattern order checked);
single patterns use the exact counts for both estimators (as every planner here).
Execution: every distinct plan of a query at 30 s, 3 repeats (1 when the first times out); median ms.
Report: per block (kept / failed) and planner: total, geomean vs our beam-8 and vs QLever, median / p90 / p95 / p99,
timeouts; per shape and per size; result-bound = every planner times out.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.supervised_value_estimation.amortized_dp.online import pivot_online as po

UNC = po.UNC
PLANNERS = ["ours greedy", "ours beam-8", "GNCE greedy", "GNCE beam-8", "QLever native"]


class Q:
    def __init__(self, d):
        self.key, self.patterns = d["key"], d["patterns"]


def plan(args):
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone, load_split
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import Query, query_readout
    dev = torch.device("cuda")
    ours, e1 = load_backbone(args.ours_config, args.ours_run, "val_loss", dev)
    gnce, e2 = load_backbone(args.gnce_config, args.gnce_run, "val_loss", dev)
    print(f"ours epoch {e1}, GNCE epoch {e2}", flush=True)
    est_o, est_g = po.Estimator(ours, dev, False), po.Estimator(gnce, dev, False)
    out = []
    for block, d_ours, d_gnce, n in (("kept", f"{args.data}/dataset_val", f"{args.gnce_data}/dataset_val", args.n),
                                     ("failed", f"{args.failed_data}/dataset_val", f"{args.failed_gnce_data}/dataset_val",
                                      args.n_failed)):
        if not Path(d_gnce, "processed", "processed_queries.pt").exists():
            print(f"{block}: GNCE data {d_gnce} missing, block skipped", flush=True)
            continue
        A, G = load_split(d_ours), load_split(d_gnce)
        gi = {" ".join(G[i].query.split()): i for i in range(len(G))}
        idx = list(range(len(A)))
        random.Random(args.seed).shuffle(idx)
        done, skipped, t0 = 0, 0, time.time()
        for i in idx:
            if done >= n:
                break
            q = Query(A[i])
            j = gi.get(q.key)
            if j is None or list(G[j].triple_patterns) != q.patterns:
                skipped += 1
                continue
            qg = Query(G[j])
            sizes = po.pattern_sizes(q)
            rec = {"block": block, "key": q.key, "patterns": q.patterns, "n": q.n, "sizes": sizes,
                   "shape": str(q.data.type if isinstance(q.data.type, str) else q.data.type[0]).replace("statistics_based_", ""),
                   "plans": {"QLever native": po.NATIVE}, "plan_ms": {}}
            for name, est, qq in (("ours", est_o, q), ("GNCE", est_g, qg)):
                t1 = time.perf_counter()
                c = po.Ctx(qq, sizes, est, None, readout=query_readout(est.model, qq.data, dev))
                p = po.plan_query(c, goo=True, swaps=False)
                rec["plans"][f"{name} beam-8"], rec["plans"][f"{name} greedy"] = p["beam"], p["goo"]
                rec["est_" + name] = p["est"]
                rec["plan_ms"][name] = round(1e3 * (time.perf_counter() - t1), 1)
            out.append(rec)
            done += 1
            if done % 100 == 0:
                print(f"{block}: planned {done} ({time.time() - t0:.0f} s)", flush=True)
        print(f"{block}: {done} queries planned, {skipped} skipped (missing in GNCE's featurisation / other pattern order)",
              flush=True)
        del A, G
    Path(args.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(args.out) / "plans.json", "w"))


def exec_(args):
    P = json.load(open(Path(args.out) / "plans.json"))
    ex = po.Executor(Path(args.out) / "exec.jsonl", args.endpoints.split(","))
    items = list(dict.fromkeys((q["key"], t) for q in P for t in q["plans"].values()))
    cs = {q["key"]: Q(q) for q in P}
    print(f"{len(P)} queries, {len(items)} distinct plans", flush=True)
    n = po.execute(ex, [(cs[k], t) for k, t in items], po.CAP_S, repeats=3)
    print(f"{n} executions", flush=True)


def report(args):
    P = json.load(open(Path(args.out) / "plans.json"))
    ex = po.Executor(Path(args.out) / "exec.jsonl.readonly", [])
    for r in map(json.loads, open(Path(args.out) / "exec.jsonl")):
        ex.memo.setdefault((r["key"], r["tree"]), []).append(r)
    gm = lambda v: float(np.exp(np.mean(np.log(v)))) if len(v) else float("nan")
    lines, res = [], {}
    for block in ("kept", "failed"):
        B = [q for q in P if q["block"] == block]
        if not B:
            continue
        T = {p: np.array([po.ms_of(ex, q["key"], q["plans"][p])[0] for q in B]) for p in PLANNERS}
        C = {p: np.array([po.ms_of(ex, q["key"], q["plans"][p])[1] for q in B]) for p in PLANNERS}
        bound = np.all(np.stack([C[p] for p in PLANNERS]), 0)
        live = ~bound
        lines.append(f"== {block} validation queries: {len(B)} ({int(bound.sum())} result-bound: every planner times out; "
                     f"excluded below). Times = median of up to 3 runs, a timeout counts as 30 s.")
        lines.append(f"{'planner':15s} {'total s':>8s} {'gm/ours b8':>10s} {'gm/QLever':>9s} {'median':>8s} {'p90':>8s} "
                     f"{'p95':>8s} {'p99':>8s} {'timeouts':>8s} {'plan ms':>8s}")
        res[block] = {}
        for p in PLANNERS:
            v = T[p][live]
            pm = [q["plan_ms"].get(p.split()[0], 0) for q in B] if not p.startswith("QLever") else [0]
            r = {"total_s": round(v.sum() / 1e3, 1), "gm_vs_ours_beam": round(gm(v / T["ours beam-8"][live]), 4),
                 "gm_vs_native": round(gm(v / T["QLever native"][live]), 4), "median": round(float(np.median(v)), 1),
                 "p90": round(float(np.quantile(v, .9)), 1), "p95": round(float(np.quantile(v, .95)), 1),
                 "p99": round(float(np.quantile(v, .99)), 1), "timeouts": int(C[p][live].sum()),
                 "plan_ms_median": round(float(np.median(pm)), 1)}
            res[block][p] = r
            lines.append(f"{p:15s} {r['total_s']:8.1f} {r['gm_vs_ours_beam']:10.3f} {r['gm_vs_native']:9.3f} {r['median']:8.1f} "
                         f"{r['p90']:8.1f} {r['p95']:8.1f} {r['p99']:8.1f} {r['timeouts']:8d} {r['plan_ms_median']:8.1f}")
        lines.append("per shape: geomean vs QLever native (queries) | ours b8 / GNCE b8 / ours greedy / GNCE greedy")
        shapes = np.array([q["shape"] for q in B])
        for sh in sorted(set(shapes)):
            m = live & (shapes == sh)
            if m.sum():
                lines.append(f"  {sh:10s} ({int(m.sum()):4d}) " + " / ".join(
                    f"{gm(T[p][m] / T['QLever native'][m]):.3f}" for p in ("ours beam-8", "GNCE beam-8", "ours greedy", "GNCE greedy")))
        lines.append("per size: same columns")
        ns = np.array([q["n"] for q in B])
        for lo, hi in ((0, 6), (6, 9), (9, 12), (12, 99)):
            m = live & (ns >= lo) & (ns < hi)
            if m.sum():
                lines.append(f"  {lo:2d}-{min(hi, 99) - 1:2d} pat ({int(m.sum()):4d}) " + " / ".join(
                    f"{gm(T[p][m] / T['QLever native'][m]):.3f}" for p in ("ours beam-8", "GNCE beam-8", "ours greedy", "GNCE greedy")))
        lines.append("tail: queries where QLever native >= 1 s: total s per planner")
        m = live & (T["QLever native"] >= 1000)
        lines.append(f"  ({int(m.sum())} q) " + " | ".join(f"{p} {T[p][m].sum() / 1e3:.1f}" for p in PLANNERS))
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    (Path(args.out) / "report.txt").write_text(txt + "\n")
    json.dump(res, open(Path(args.out) / "report.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "exec", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoints", default="")
    ap.add_argument("--ours-config", default=po.BACKBONE_CFG)
    ap.add_argument("--ours-run", default=po.BACKBONE_RUN)
    ap.add_argument("--gnce-config", default="experiments/model_configs/pretrain_model/t_cv_repr_exact_separate_head_own_embeddings_gnce.yaml")
    ap.add_argument("--gnce-run", default="")
    ap.add_argument("--data", default=f"data/generated_queries/{UNC}/hll_contextual_attention")
    ap.add_argument("--gnce-data", default=f"data/generated_queries/{UNC}/gnce")
    ap.add_argument("--failed-data", default=f"data/generated_queries/{UNC}_failed/hll_contextual_attention")
    ap.add_argument("--failed-gnce-data", default=f"data/generated_queries/{UNC}_failed_gnceval/gnce")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-failed", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    {"plan": plan, "exec": exec_, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
