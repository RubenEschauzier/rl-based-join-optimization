"""E1 (cardinality accuracy): q-error of several cardinality models on the same validation queries and their counted
sub-queries, broken down by sub-query size and shape.

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.qerror_report \
        --data data/generated_queries/<D>/hll_contextual_attention/dataset_val \
        --labels data/generated_queries/<D>/subquery_labels/subquery_labels_val.json \
        --model ours=<model config>,<run dir>,<featurised val dir> \
        --model GNCE-sq=<model config>,<run dir>,<featurised val dir> \
        --out paper/results/<dataset>/e1_qerror.txt [--n 3000]

Truth: data.y of the full query and the sub-query labels (imputed = timed-out counts skipped). Single patterns are
excluded (every planner uses their exact counts). q-error = max(e/t, t/e) with e, t clamped to >= 1 row; empty truths
are reported separately (share of estimates <= 1 / <= 10 rows, median estimate). Each model is loaded at its best
val_loss epoch and reads the query from its own featurisation; queries missing in any featurisation are skipped.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

QS = (0.5, 0.75, 0.9, 0.95, 0.99)
SIZE_BINS = ((2, 2), (3, 4), (5, 7), (8, 99))


def parse_model(s):
    name, rest = s.split("=", 1)
    cfg, run, data = rest.split(",")
    return name, cfg, run, data


def collect(args, dev):
    """rows: (size, truth, full, shape) and {model: log1p estimates}, aligned."""
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone, load_split
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import Query, query_readout
    from src.supervised_value_estimation.amortized_dp.search_ladder import shape
    models = {}
    for name, cfg, run, data in map(parse_model, args.model):
        m, ep = load_backbone(cfg, run, "val_loss", dev)
        split = load_split(data)
        models[name] = (po.Estimator(m, dev, False), split, {po.norm(split[i].query): i for i in range(len(split))})
        print(f"{name}: {Path(run).name} epoch {ep}", flush=True)
    labels = {po.norm(k): v for k, v in json.load(open(args.labels)).items()}
    A = load_split(args.data)
    idx = list(range(len(A)))
    random.Random(args.seed).shuffle(idx)
    meta, est = [], {n: [] for n in models}
    done = skipped = 0
    for i in idx:
        if done >= args.n:
            break
        q = Query(A[i])
        qs = {}
        for name, (_, split, index) in models.items():
            j = index.get(q.key)
            if j is None or list(split[j].triple_patterns) != q.patterns:
                break
            qs[name] = Query(split[j])
        if len(qs) < len(models):
            skipped += 1
            continue
        full = (1 << q.n) - 1
        truth = {full: float(A[i].y.view(-1)[0])}
        ent = labels.get(q.key)
        if ent is not None and list(ent["triple_patterns"]) == q.patterns:
            imp = set(ent.get("imputed", []))
            truth.update({int(m): float(c) for m, c in ent["counts"].items() if m not in imp and int(m) != full})
        masks = [m for m in truth if m & (m - 1)]
        if not masks:
            continue
        for name, (e, _, _) in models.items():
            _, l, _ = e.run(qs[name].data, masks, readout=query_readout(e.model, qs[name].data, dev))
            est[name] += np.clip(l.float().cpu().numpy(), 0, None).tolist()
        meta += [(bin(m).count("1"), truth[m], m == full, shape([p for k, p in enumerate(q.patterns) if m >> k & 1]))
                 for m in masks]
        done += 1
    print(f"{done} queries ({skipped} skipped: missing in a featurisation / other pattern order), {len(meta)} "
          f"(sub-)queries of size >= 2", flush=True)
    return meta, {n: np.array(v) for n, v in est.items()}


def report(meta, est, header):
    size = np.array([r[0] for r in meta])
    truth = np.array([r[1] for r in meta])
    full = np.array([r[2] for r in meta])
    shp = np.array([r[3] for r in meta])
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    w = max(map(len, est))

    def block(title, m):
        nz, z = m & (truth > 0), m & (truth == 0)
        if not m.any():
            return
        say(f"-- {title}: {int(m.sum())} (non-empty {int(nz.sum())}, empty {int(z.sum())})")
        for name, l in est.items():
            e, t = np.maximum(np.expm1(l), 1.0), np.maximum(truth, 1.0)
            s = ""
            if nz.any():
                qe = np.maximum(e / t, t / e)[nz]
                s = (" ".join(f"p{int(x * 100)} {np.quantile(qe, x):10.1f}" for x in QS) +
                     f"  max {qe.max():.3g}  underestimates {np.mean(e[nz] < t[nz]):.2f}")
            if z.any():
                ez = np.expm1(l[z])
                s += f" | empty: est<=1 {np.mean(ez <= 1):.2f}, <=10 {np.mean(ez <= 10):.2f}, median est {np.median(ez):.3g}"
            say(f"   {name:{w}s} {s}")

    say(header)
    block("full queries", full)
    block("all (sub-)queries of size >= 2", np.ones(len(meta), bool))
    for a, b in SIZE_BINS:
        block(f"sub-queries with {a}-{b} patterns (excl. full)", ~full & (size >= a) & (size <= b))
    for s in ("chain", "star", "tree", "cyclic"):
        block(f"shape {s} (all sizes, incl. full)", shp == s)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="reference featurised split (defines the query sample)")
    ap.add_argument("--labels", required=True, help="sub-query label json of the same split")
    ap.add_argument("--model", action="append", required=True, help="NAME=CONFIG,RUN,FEATURISED_SPLIT (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta, est = collect(args, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    lines = report(meta, est, f"q-error on {args.data} ({args.n} queries, seed {args.seed}); each model at its best "
                              f"val_loss epoch; truth clamped to >= 1 row")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    (out.with_suffix(".args.json")).write_text(json.dumps(vars(args), indent=1))


if __name__ == "__main__":
    main()
