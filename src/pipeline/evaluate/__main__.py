"""Plan quality of every method on a fixed block of queries (paper/PLANNING_EVAL_SPEC.md).

    python -m src.pipeline.evaluate queries --config <dataset>.yaml [--split val] [--block kept|failed]
    python -m src.pipeline.evaluate plan    --config ... --method <name> --worker "<command>" | --true-counts
    python -m src.pipeline.evaluate time    --config ... --method <name> --worker "<command>" [--n 200]
    python -m src.pipeline.evaluate execute --config ... --methods <name>,<name> [--n 100]
    python -m src.pipeline.evaluate perror  --config ... --methods <name>,<name> --counts <method planned with --true-counts>

Everything is under <root>/eval/plans/<split>/<block>/: queries.json, <method>/{estimates,plans,timing}.jsonl and one
exec.jsonl for all methods.
"""
import argparse
import json
import shlex
import sys
import time

import numpy as np

from src.pipeline.config import load_config
from src.pipeline.evaluate import plan as planning
from src.pipeline.evaluate.estimates import EstimateStore, TrueCounts
from src.pipeline.evaluate.queries import load_block, sample, split_directory
from src.pipeline.evaluate.worker import Worker


def cmd_queries(args, cfg, out):
    path = out / "queries.json"
    if path.exists():
        raise SystemExit(f"{path} exists: every method has to use the same block")
    counts = json.loads((cfg["root"] / "stats" / "tp_cardinalities.json").read_text())
    n = args.n or (300 if args.block == "failed" else 1000)
    block = sample(split_directory(cfg["root"], args.split, args.block), n, args.seed, counts)
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(block, indent=1))
    print(f"{len(block)} queries -> {path}")


def estimator_of(args, cfg):
    if args.true_counts:
        return TrueCounts(cfg["graph"]["endpoints"], cfg["labels"]["subquery_timeout_s"])
    return Worker(shlex.split(args.worker))


def cmd_plan(args, cfg, out):
    weights = planning.set_cost(args.cost)
    queries = load_block(out / "queries.json")[:args.n]
    estimator = estimator_of(args, cfg)
    store = EstimateStore(out / args.method / "estimates.jsonl", estimator.id)
    planners = args.planners.split(",")
    rounds = args.rounds or args.true_counts
    ask = planning.plan_rounds if rounds else planning.plan_direct
    done, start = [], time.time()
    for r in ask(queries, estimator, store, planners, args.dp_max):
        done.append(r)
        if len(done) % 100 == 0:
            print(f"{len(done)}/{len(queries)} queries ({time.time() - start:.0f} s)", flush=True)
    order = {q.key: i for i, q in enumerate(queries)}
    path = out / args.method / "plans.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in sorted(done, key=lambda r: order[r["key"]])))
    (out / args.method / "plan_args.json").write_text(json.dumps(
        {"estimator": estimator.id, "planners": planners, "dp_max": args.dp_max, "weights": weights}, indent=1))
    print(f"{len(done)} queries planned with {estimator.id}, {sum('dp' in r['tree'] for r in done)} with dp, "
          f"{sum(r['missing'] > 0 for r in done)} with a sub-query without an estimate -> {path}")


def cmd_time(args, cfg, out):
    planning.set_cost(args.cost)
    queries = load_block(out / "queries.json")[:args.n or 200]
    estimator = estimator_of(args, cfg)
    planners = args.planners.split(",")
    for q in queries[:5]:                                                       # warm up
        planning.time_query(q, estimator, planners[0])
    path = out / args.method / "timing.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with open(path, "w") as f:
        f.write(json.dumps({"id": estimator.id}) + "\n")
        for q in queries:
            for name in planners:
                if name == "dp" and len(q.subqueries()) > args.dp_max:
                    continue
                runs = [planning.time_query(q, estimator, name) for _ in range(args.repeats)]
                records.append(sorted(runs, key=lambda r: r["total_ms"])[len(runs) // 2])
                f.write(json.dumps(records[-1]) + "\n")
    for name in planners:
        rs = [r for r in records if r["planner"] == name]
        if rs:
            med = lambda k: np.median([r[k] for r in rs])
            print(f"{name:8s} {len(rs)} queries, median ms: total {med('total_ms'):.1f} = estimates "
                  f"{med('estimate_ms'):.1f} + search {med('search_ms'):.1f}; one call "
                  f"{np.median([ms for r in rs for _, ms in r['calls']]):.1f}; calls per query "
                  f"{np.median([len(r['calls']) for r in rs]):.0f}; p95 total "
                  f"{np.quantile([r['total_ms'] for r in rs], .95):.1f}")


def cmd_execute(args, cfg, out):
    from src.pipeline.evaluate.execute import NATIVE, Executor
    keys = [q.key for q in load_block(out / "queries.json")[:args.n]]
    plans = {m: {r["key"]: r for r in map(json.loads, open(out / m / "plans.jsonl"))} for m in args.methods.split(",")}
    todo = {}
    for k in keys:
        rs = [plans[m][k] for m in plans if k in plans[m]]
        if rs:
            todo[k] = (rs[0]["patterns"], [NATIVE] + [t for r in rs for t in r["tree"].values()])
    ex = Executor(out / "exec.jsonl", args.endpoints.split(",") if args.endpoints else cfg["graph"]["endpoints"])
    left = ex.run(todo)
    if left:
        print(f"{len(left)} queries unfinished, no endpoint left: run again")
    known = [ex.cout(k, t) for k, (_, trees) in todo.items() for t in dict.fromkeys(trees)]
    print(f"{len(known)} distinct plans, {sum(c is not None for c in known)} with their intermediate results")
    noise = ex.noise()
    if len(noise):
        print(f"repeats of plans above 100 ms: max / min p50 {np.median(noise):.2f}, p90 {np.quantile(noise, .9):.2f} "
              f"({len(noise)} plans)")
    rows = [("QLever", {k: NATIVE for k in todo})]
    for m in plans:
        names = dict.fromkeys(p for r in plans[m].values() for p in r["tree"])
        rows += [(f"{m} {p}", {k: plans[m][k]["tree"][p] for k in todo if p in plans[m].get(k, {"tree": {}})["tree"]})
                 for p in names]
    for name, trees in rows:
        ms = [r[0] for r in (ex.result(k, t) for k, t in trees.items()) if r]
        if ms:
            print(f"{name:20s} {len(ms):5d} queries, total {sum(ms) / 1e3:.1f} s, {dict(ex.outcomes(trees.items()))}")


def cmd_perror(args, cfg, out):
    from src.pipeline.evaluate.execute import NATIVE, Executor
    from src.pipeline.evaluate.quality import best_cout, p_error, plan_cout, summary
    queries = load_block(out / "queries.json")[:args.n]
    lines = (out / args.counts / "estimates.jsonl").read_text().splitlines()
    if not json.loads(lines[0])["id"].startswith("true counts"):
        raise SystemExit(f"{args.counts} holds the estimates of {json.loads(lines[0])['id']}, not true counts")
    counts = EstimateStore(out / args.counts / "estimates.jsonl", json.loads(lines[0])["id"]).rows
    ex = Executor(out / "exec.jsonl", [])
    best = {q.key: best_cout(q, counts.get(q.key, {})) for q in queries}
    best = {k: b for k, b in best.items() if b is not None}
    exact = {k for k, (_, timed_out) in best.items() if not timed_out}
    print(f"p-error = C_out of the plan / lowest C_out of any plan, true counts. {len(queries)} queries: {len(best)} "
          f"counted, {len(exact)} of them without a count that timed out")
    plans = {m: {r["key"]: r for r in map(json.loads, open(out / m / "plans.jsonl"))} for m in args.methods.split(",")}
    rows = [("QLever", {k: NATIVE for k in best})]
    for m in plans:
        names = dict.fromkeys(p for r in plans[m].values() for p in r["tree"])
        rows += [(f"{m} {p}", {k: plans[m][k]["tree"][p] for k in best if p in plans[m].get(k, {"tree": {}})["tree"]})
                 for p in names]
    for name, trees in rows:
        errors = {k: p_error(plan_cout(t, counts[k], ex.cout(k, t)), best[k][0]) for k, t in trees.items()}
        for title, keys in (("all", trees), ("no timed-out count", exact)):
            known = [errors[k] for k in keys if errors.get(k) is not None]
            print(f"{name:20s} {title:18s} {summary(known)}, unknown {sum(k in errors for k in keys) - len(known)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(required=True)
    for name, func in (("queries", cmd_queries), ("plan", cmd_plan), ("time", cmd_time), ("execute", cmd_execute),
                       ("perror", cmd_perror)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--config", required=True)
        p.add_argument("--split", default="val", choices=["val", "test"])
        p.add_argument("--block", default="kept", choices=["kept", "failed"])
        p.add_argument("--n", type=int, help="only the first n queries (queries: the size of the block)")
        if name == "queries":
            p.add_argument("--seed", type=int, default=7)
        if name in ("plan", "time"):
            p.add_argument("--method", required=True, help="name of the output directory")
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--worker", help="command that serves the method's estimates (worker.serve)")
            source.add_argument("--true-counts", action="store_true")
            p.add_argument("--planners", default="greedy,beam-8,dp" if name == "plan" else "beam-8")
            p.add_argument("--dp-max", type=int, default=2000)
            p.add_argument("--cost", required=True, help="yago | watdiv | OUT,READ,SORT")
        if name == "plan":
            p.add_argument("--rounds", action="store_true", help="one call for all queries per step (slow starters)")
        if name == "time":
            p.add_argument("--repeats", type=int, default=5)
        if name in ("execute", "perror"):
            p.add_argument("--methods", required=True)
        if name == "perror":
            p.add_argument("--counts", default="true", help="output directory of the plan run with --true-counts")
        if name == "execute":
            p.add_argument("--endpoints", help="default: the config's")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    args.func(args, cfg, cfg["root"] / "eval" / "plans" / args.split / args.block)


if __name__ == "__main__":
    sys.exit(main())
