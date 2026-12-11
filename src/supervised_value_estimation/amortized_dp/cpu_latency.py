"""CPU inference latency of cardinality backbones on real uncapped-YAGO validation queries, per query size and thread count.

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.cpu_latency run [--threads 1 2 4 8] [--per-size 20]
    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.cpu_latency report

Per query (the same queries for every backbone, matched by query text across the GNCE and HLL feature sets):
  full   one forward pass (backbone + cardinality head) of the full query, one graph
  lattice one forward pass of every connected sub-query of >= 2 patterns, batched in one call (the DP's estimation)
Inputs are built before timing; the time is model.forward only. Per query the median of REPS calls after WARMUP calls;
per size the median over queries. Each thread count in its own process (torch.set_num_threads + OMP/MKL env).
-> OUT/latency.json, OUT/report.txt
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

U = "statistics_based_yago_fast_uncapped"
OUT = Path(f"experiments/experiment_outputs/{U}/cpu_latency")
RUNS = Path(f"experiments/experiment_outputs/{U}/pretrained_models")
MC = Path("experiments/model_configs/pretrain_model")
HLL = f"data/generated_queries/{U}/hll_contextual_attention/dataset_val"
GNCE = f"data/generated_queries/{U}/gnce/dataset_val"
MODELS = {   # name: (model config, pretraining run, dataset)
    "GNCE": (MC / "t_cv_repr_exact_separate_head_own_embeddings_gnce.yaml",
             "pretrain_experiment_triple_conv_gnce_subqueries_statistics_based_yago_fast_uncapped.yaml-07-12-2026-10-33-59", GNCE),
    "GNCE-HLL": (MC / "t_cv_repr_exact_separate_head_own_embeddings_hll.yaml",
                 "pretrain_experiment_triple_conv_hll_contextual_attention_subqueries_statistics_based_yago_fast_uncapped.yaml-09-12-2026-13-24-38", HLL),
    "TET-h64": (MC / "triple_edge_transformer_h64_hll.yaml",
                "pretrain_experiment_triple_edge_transformer_h64_hll_contextual_attention_subqueries_statistics_based_yago_fast_uncapped.yaml-09-12-2026-14-39-14", HLL),
    "DualStream": (MC / "dual_stream_triple_edge_transformer_hll.yaml",
                   "pretrain_experiment_dual_stream_triple_edge_transformer_hll_contextual_attention_subqueries_statistics_based_yago_fast_uncapped.yaml-09-12-2026-12-42-43", HLL),
}
SIZES = range(2, 17)
WARMUP, REPS = 2, 5
SLOW = 2.0      # a call above SLOW s: 1 warmup, 1 timed call


def pick_queries(per_size, seed=0):
    """Query keys present in both feature sets, up to per_size per pattern count (seeded)."""
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_split
    keys = []
    for path in (HLL, GNCE):
        A = load_split(path)
        keys.append({" ".join(A[i].query.split()): len(A[i].triple_patterns) for i in range(len(A))})
    both = sorted(set(keys[0]) & set(keys[1]))
    by = {}
    for k in both:
        by.setdefault(keys[0][k], []).append(k)
    rng, out = random.Random(seed), []
    for n in SIZES:
        ks = by.get(n, [])
        rng.shuffle(ks)
        out += ks[:per_size]
    return out


def time_call(f):
    t = time.perf_counter()
    f()
    first = time.perf_counter() - t
    if first > SLOW:
        t = time.perf_counter()
        f()
        return time.perf_counter() - t
    for _ in range(WARMUP - 1):
        f()
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def worker(threads, keys_path, out_path):
    import torch
    from src.baselines.enumeration import connected_subgraphs
    from src.supervised_value_estimation.amortized_dp import soft_dp
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone
    from src.supervised_value_estimation.amortized_dp.search_ladder import load_queries
    torch.set_num_threads(threads)
    dev = torch.device("cpu")
    keys = json.load(open(keys_path))
    res = {"threads": threads, "torch_threads": torch.get_num_threads(), "models": {}}
    qsets = {}
    for name, (config, run, data) in MODELS.items():
        if data not in qsets:
            qsets[data] = load_queries(data, keys)
        model, epoch = load_backbone(str(config), str(RUNS / run), "val_loss", dev)
        params = sum(p.numel() for p in model.parameters())
        rows = []
        with torch.inference_mode():
            for q in qsets[data]:
                ms = sorted(m for m in connected_subgraphs(q.n, list(q.neighbour_masks)) if m & (m - 1))
                full = soft_dp.subset_batch(q.data, torch.tensor([(1 << q.n) - 1]), dev)
                lat = soft_dp.subset_batch(q.data, torch.tensor(ms), dev)
                fwd = lambda b: model.forward(x=b[0], edge_index=b[1], edge_attr=b[2], batch=b[3])
                rows.append({"key": q.key, "n": q.n, "nodes": int(full[0].shape[0]), "subqueries": len(ms),
                             "lattice_nodes": int(lat[0].shape[0]),
                             "full_ms": 1e3 * time_call(lambda: fwd(full)),
                             "lattice_ms": 1e3 * time_call(lambda: fwd(lat))})
        res["models"][name] = {"config": str(config), "run": run, "epoch": epoch, "params": params, "rows": rows}
        print(f"threads {threads}: {name} done ({len(rows)} queries)", flush=True)
    json.dump(res, open(out_path, "w"))


def run(threads, per_size):
    OUT.mkdir(parents=True, exist_ok=True)
    keys = pick_queries(per_size)
    json.dump(keys, open(OUT / "keys.json", "w"))
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    import torch
    meta = {"host": platform.node(), "cpu": next((l.split(":", 1)[1].strip() for l in cpu.splitlines()
                                                    if l.startswith("Model name")), ""),
            "torch": torch.__version__, "python": platform.python_version(), "per_size": per_size,
            "warmup": WARMUP, "reps": REPS, "date": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
    for t in threads:
        env = dict(os.environ, OMP_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t))
        subprocess.run([sys.executable, "-m", "src.supervised_value_estimation.amortized_dp.cpu_latency", "_worker",
                        str(t), str(OUT / "keys.json"), str(OUT / f"latency_t{t}.json")], env=env, check=True)
    report()


def report():
    meta = json.load(open(OUT / "meta.json"))
    files = sorted(OUT.glob("latency_t*.json"), key=lambda p: int(p.stem.split("_t")[1]))
    R = [json.load(open(f)) for f in files]
    names = list(R[0]["models"])
    med = statistics.median
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    say(f"== CPU latency (ms, median per size of the per-query medians), real uncapped-YAGO validation queries")
    say(f"   {meta['cpu']} ({meta['host']}), torch {meta['torch']}, up to {meta['per_size']} queries per size, "
        f"{meta['warmup']} warmup + {meta['reps']} timed calls (1 + 1 above {SLOW:.0f} s), {meta['date']}")
    for n in names:
        m = R[0]["models"][n]
        say(f"   {n}: {m['params']} parameters, epoch {m['epoch']}, {m['config']}")
    for kind, title in (("full_ms", "1. single full-query forward pass (1 graph)"),
                        ("lattice_ms", "2. all connected sub-queries (size >= 2) batched in one call")):
        for r in R:
            say("")
            say(f"-- {title}, {r['threads']} thread(s)")
            rows0 = R[0]["models"][names[0]]["rows"]
            head = f"   {'TPs':>3} {'n':>3} {'nodes':>5} {'subq':>5} " + " ".join(f"{n:>11}" for n in names) + \
                   " " + " ".join(f"{n + '/GNCE':>16}" for n in names[1:])
            say(head)
            for size in sorted({x['n'] for x in rows0}):
                sel = [i for i, x in enumerate(rows0) if x["n"] == size]
                v = {n: med([r["models"][n]["rows"][i][kind] for i in sel]) for n in names}
                say(f"   {size:3d} {len(sel):3d} {med([rows0[i]['nodes'] for i in sel]):5.0f} "
                    f"{med([rows0[i]['subqueries'] for i in sel]):5.0f} " + " ".join(f"{v[n]:11.2f}" for n in names) +
                    " " + " ".join(f"{v[n] / v[names[0]]:15.1f}x" for n in names[1:]))
    say("")
    say("-- 3. thread scaling: median over all queries of (1-thread time / t-thread time), lattice call")
    for n in names:
        base = [x["lattice_ms"] for x in R[0]["models"][n]["rows"]]
        say(f"   {n:11s} " + "  ".join(f"t{r['threads']} {med([b / x['lattice_ms'] for b, x in zip(base, r['models'][n]['rows'])]):.2f}x"
                                       for r in R))
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--per-size", type=int, default=20)
    a = ap.parse_args()
    run(a.threads, a.per_size) if a.cmd == "run" else report()


if __name__ == "__main__":
    main()
