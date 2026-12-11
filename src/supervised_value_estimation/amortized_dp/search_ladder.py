"""Search-intensity ladder: how far are greedy and beam-k from the exact optimum under the SAME cardinalities and cost?

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.search_ladder plan \
        --data <featurised split dir> --out <dir> [--keys <json>] [--n 1000] [--cost yago|watdiv|OUT,READ,SORT] \
        [--backbone-config <yaml> --backbone-run <dir>] [--widths 2,4,8,16,32] [--dp-max-csg 20000] [--dp-budget-s 120]
    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.search_ladder count --counts <counts.pkl> \
        --data <featurised split dir> --keys <json> --endpoints <list> [--max-csg 1000] [--seed-counts <pkl>]
    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.search_ladder plan ... --cards counts \
        --counts <counts.pkl>
    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.search_ladder summarize --out <dir>
    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.search_ladder execute --out <dir> \
        --data <featurised split dir> --endpoints <list> [--memo <exec.jsonl>] [--planners beam-8,beam-16,beam-32,dp]

Planners (all on one cost: QLever's heuristic, pivot_bandit's Planner / tree_cost, weights per --cost):
  greedy     cheapest merge at every step
  beam-k     pivot_online.BatchedPlanner beam search of width k (the deployed planner is beam-8)
  dp         exact bushy DP without cross products (DPccp csg-cmp pairs). The cost of a join depends on whether each
             input is sorted on the join variables, i.e. on the join that built it, so the DP state is (subset, its
             join variables): best[U][jv] = cheapest plan of U whose top join is on jv. Per pair only two keys per
             input can be optimal (the join's own variables: no sort; the cheapest: sort), and every join is priced
             by Planner.step itself, so DP and beam cost are the same function. Queries with more than --dp-max-csg
             connected subsets, or over --dp-budget-s, are recorded as skipped / timeout.
Cardinalities (--cards): model = the backbone's point estimates of every connected subset; counts = TRUE counts
(phase C) from a counts store {query key: {mask: rows, None = count timed out}} filled by `count` (every connected
multi-pattern subset of the queries with at most --max-csg connected subsets; QLever COUNT, --count-timeout s). A
timed-out count falls back to max(backbone estimate, 1e6 rows), recorded per query as "fallback". Single patterns are
exact pattern counts in both modes. Only fully counted queries are planned with counts.
Shapes: star / chain / tree / cyclic (shape()). Times: search only (every estimate is fetched first when DP runs).
execute (phase B): runs the planners' plans on QLever (30 s timeout, 3 repeats, pivot_online.Executor; --memo preloads
earlier measurements, e.g. the beam-8 runs of the same block), then latency.txt: per planner vs beam-8 total, geomean,
timeouts, slow tail; per size bin; and whether a lower estimated cost than beam-8 means a faster plan.
Outputs (--out): args.json, exec.jsonl, latency.txt, plans.jsonl (one line per query: key, n, family, csg, cost / canonical tree / ms per
planner, dp status; resumable), summary.txt (summarize: per size bin and family, cost ratio to DP per planner).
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

import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb
from src.supervised_value_estimation.amortized_dp import bushy
from src.baselines.enumeration import connected_subgraphs, csg_cmp_pairs

COSTS = {"yago": (1.0, 0.98, 0.33), "watdiv": (1.0, 2.81, 0.48)}           # (out, lazy read, sort): QLever fits


def set_cost(spec: str):
    from src.supervised_value_estimation.amortized_dp.online import pivot_online  # noqa: F401 (sets YAGO on import)
    w =COSTS[spec] if spec in COSTS else tuple(float(x) for x in spec.split(","))
    pb.WOUT, pb.WREAD, pb.WSORT = w
    return w


class CardCtx:
    """A query with fixed cardinalities (every connected subset known): for the planners, tree_cost and tests."""

    def __init__(self, patterns, neighbour_masks, sizes, cards, key=""):
        from src.supervised_value_estimation.amortized_dp.work_function import variable_masks
        self.key, self.patterns, self.n = key, list(patterns), len(patterns)
        self.nb, self.vm, self.sizes = list(neighbour_masks), variable_masks(patterns), list(sizes)
        self.full = (1 << self.n) - 1
        self.P = {1 << p: float(s) for p, s in enumerate(sizes)}
        self.P.update({int(m): float(v) for m, v in cards.items() if m & (m - 1)})
        self.R = {m: np.array([v, v]) for m, v in self.P.items()}

    def fetch(self, masks):
        missing = [m for m in masks if m not in self.P]
        if missing:
            raise KeyError(f"no cardinality for subsets {missing[:5]}")


def connected_masks(n, nb):
    return list(connected_subgraphs(n, list(nb)))


def exact_dp(c, budget_s=None):
    """-> (cost, tree) of the cheapest bushy plan under c.P and Planner.step's cost; None on timeout."""
    p = pb.Planner(c)
    t0 = time.time()
    best = {1 << i: {None: (0.0, None)} for i in range(c.n)}       # U -> {jv: (cost, (a, ka, b, kb))}

    def options(m, jv):
        ks = best[m]
        if m & (m - 1) == 0:
            return [None]
        low = min(ks, key=lambda k: ks[k][0])
        return [jv, low] if jv in ks and jv != low else [low]

    hood = connected_subgraphs(c.n, list(c.nb))
    for i, (a, b) in enumerate(csg_cmp_pairs(c.n, list(c.nb), hood)):
        if budget_s is not None and i % 4096 == 0 and time.time() - t0 > budget_s:
            return None
        u = a | b
        jv = p.mv(a, c.vm) & p.mv(b, c.vm)
        cell = best.setdefault(u, {})
        for ka in options(a, jv):
            for kb in options(b, jv):
                sc, _ = p.step(a, b, {a: ka, b: kb})
                v = best[a][ka][0] + best[b][kb][0] + sc
                if v < cell.get(jv, (math.inf,))[0]:
                    cell[jv] = (v, (a, ka, b, kb))
    if c.full not in best:
        return None

    def build(m, k):
        if m & (m - 1) == 0:
            return m.bit_length() - 1
        a, ka, b, kb = best[m][k][1]
        return build(a, ka), build(b, kb)
    if c.n == 1:
        return 0.0, 0
    jv = min(best[c.full], key=lambda k: best[c.full][k][0])
    return best[c.full][jv][0], build(c.full, jv)


def canon(tree):
    return json.dumps(bushy.canonical(tree))


def ladder(c, widths, dp_max_csg, dp_budget_s):
    """All planners on one query context -> record (costs, canonical trees, ms)."""
    from src.supervised_value_estimation.amortized_dp.online.pivot_online import BatchedPlanner
    out = {"cost": {}, "tree": {}, "ms": {}}
    hood = connected_masks(c.n, c.nb)
    out["csg"] = len(hood)
    if len(hood) <= dp_max_csg:                      # all estimates first: the ms below are search only
        c.fetch([m for m in hood if m & (m - 1)])

    def put(name, cost, tree, t0):
        out["cost"][name], out["tree"][name] = float(cost), canon(tree)
        out["ms"][name] = 1e3 * (time.time() - t0)
    t0 = time.time()
    p = BatchedPlanner(c)
    s = p.greedy(p.start())
    put("greedy", s[0], s[2][c.full], t0)
    for w in widths:
        t0 = time.time()
        final = BatchedPlanner(c).beam(w)[0]
        put(f"beam-{w}", final[0], final[2][c.full], t0)
    if len(hood) > dp_max_csg:
        out["dp_status"] = "skipped"
        return out
    t0 = time.time()
    r = exact_dp(c, dp_budget_s)
    if r is None:
        out["dp_status"] = "timeout"
        return out
    put("dp", r[0], r[1], t0)
    tc = float(pb.tree_cost(c, r[1])[0])
    out["dp_status"] = "ok" if abs(tc - r[0]) <= 1e-6 * max(1.0, tc) else f"cost mismatch {r[0]} vs {tc}"
    return out


def shape(patterns):
    """star (one variable in every pattern) / chain (patterns form a path through shared variables) / tree (acyclic
    term graph; constants are separate nodes per occurrence) / cyclic."""
    terms = [p.split()[:3] for p in patterns]
    var = lambda t: t.startswith("?")
    shared = set.intersection(*[{t for t in tp if var(t)} for tp in terms]) if terms else set()
    nodes, parent = {}, {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    cyclic = False
    for i, (s_, _, o) in enumerate(terms):
        a, b = (s_ if var(s_) else f"c{i}s"), (o if var(o) else f"c{i}o")
        for x in (a, b):
            parent.setdefault(x, x)
        ra, rb = find(a), find(b)
        if ra == rb:
            cyclic = True
        parent[ra] = rb
        for x in (a, b):
            if var(x):
                nodes[x] = nodes.get(x, 0) + 1
    if cyclic:
        return "cyclic"
    if len(patterns) > 2 and shared:
        return "star"
    return "chain" if max(nodes.values(), default=0) <= 2 else "tree"


# ------------------------------------------------------------------------------------------------- queries
def load_queries(data, keys=None, n=None, seed=0):
    """Queries of a featurised split: the given keys (in that order, missing ones dropped), else n sampled with seed."""
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_split
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import Query
    A = load_split(data)
    if keys is None:
        idx = list(range(len(A)))
        random.Random(seed).shuffle(idx)
        return [Query(A[i].clone()) for i in idx[:n]]
    want = {" ".join(k.split()) for k in keys}
    found = {}
    for i in range(len(A)):
        k = " ".join(A[i].query.split())
        if k in want and k not in found:
            found[k] = Query(A[i].clone())
    return [found[" ".join(k.split())] for k in keys if " ".join(k.split()) in found]


def read_keys(path):
    obj = json.load(open(path))
    return list(obj) if isinstance(obj, (dict, list)) else None


def plan(args):
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    weights = set_cost(args.cost)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(args), weights=weights)
    meta.pop("func", None)
    (out / "args.json").write_text(json.dumps(meta, indent=1))
    done = set()
    res = out / "plans.jsonl"
    if res.exists():
        done = {json.loads(line)["key"] for line in open(res)}
    keys = read_keys(args.keys) if args.keys else None
    qs = load_queries(args.data, keys, args.n, args.seed)
    if keys is not None and args.n:
        qs = qs[:args.n]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, epoch = load_backbone(args.backbone_config, args.backbone_run, "val_loss", dev)
    est = po.Estimator(model, dev, taps=False)
    widths = [int(w) for w in args.widths.split(",")]
    T = load_counts(args.counts) if args.cards == "counts" else None
    if T is not None:
        qs = [q for q in qs if fully_counted(q, T.get(q.key, {}))]
    print(f"{len(qs)} queries ({len(done)} done), backbone epoch {epoch}, cost {weights}, widths {widths}", flush=True)
    t0 = time.time()
    with open(res, "a") as f:
        for i, q in enumerate(qs):
            if q.key in done:
                continue
            if T is None:
                c, fb = po.Ctx(q, po.pattern_sizes(q), est), 0
            else:
                c, fb = counts_ctx(q, T[q.key], est, args.fallback_floor)
            r = ladder(c, widths, args.dp_max_csg, args.dp_budget_s)
            r.update(key=q.key, n=q.n, family=shape(q.patterns), patterns=q.patterns, cards=args.cards, fallback=fb)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(qs)} ({time.time() - t0:.0f} s)", flush=True)
    summarize(args)


# ------------------------------------------------------------------------------------------------- true counts
def load_counts(path):
    import pickle
    return pickle.load(open(path, "rb")) if path and Path(path).exists() else {}


def save_counts(T, path):
    import pickle
    tmp = Path(str(path) + ".tmp")
    pickle.dump(T, open(tmp, "wb"))
    tmp.replace(path)


def multi_masks(q):
    return [m for m in connected_masks(q.n, q.neighbour_masks) if m & (m - 1)]


def fully_counted(q, t):
    return all(m in t for m in multi_masks(q))


def counts_ctx(q, t, est, floor):
    """CardCtx on true counts; timed-out counts -> max(backbone estimate, floor). -> (ctx, number of fallbacks)."""
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    masks = multi_masks(q)
    cards = {m: t[m] for m in masks if t[m] is not None}
    none = [m for m in masks if t[m] is None]
    if none:
        _, l, _ = est.run(q.data, none)
        for m, v in zip(none, np.expm1(np.clip(l.float().cpu().numpy(), 0, pb.MAX_LOG))):
            cards[m] = max(float(v), floor)
    return CardCtx(q.patterns, q.neighbour_masks, po.pattern_sizes(q), cards, q.key), len(none)


def count(args):
    """Counts every connected multi-pattern subset of the queries with <= --max-csg connected subsets (resumable)."""
    from src.supervised_value_estimation.amortized_dp.online import true_cardinalities as tcd
    T = load_counts(args.counts)
    for k, v in load_counts(args.seed_counts).items():
        for m, c in v.items():
            T.setdefault(k, {}).setdefault(m, c)
    keys = read_keys(args.keys) if args.keys else None
    qs = load_queries(args.data, keys, args.n, args.seed)
    qs = [q for q in qs if len(connected_masks(q.n, q.neighbour_masks)) <= args.max_csg]
    for q in qs:                                              # the full query's count is the label
        T.setdefault(q.key, {}).setdefault((1 << q.n) - 1, float(q.data.y.view(-1)[0]))
    tasks = [((q.key, m), tcd.count_query(q.patterns, m)) for q in qs for m in multi_masks(q) if m not in T[q.key]]
    print(f"{len(qs)} queries with <= {args.max_csg} connected subsets; counting {len(tasks)} subsets on "
          f"{len(args.endpoints.split(','))} endpoints", flush=True)
    save_counts(T, args.counts)
    t0 = time.time()
    for a in range(0, len(tasks), args.chunk):
        res = tcd.count_subsets(tasks[a:a + args.chunk], args.endpoints.split(","), args.count_timeout)
        for (k, m), v in res.items():
            T[k][m] = None if v is None else float(v)
        save_counts(T, args.counts)
        done = min(a + args.chunk, len(tasks))
        print(f"  {done}/{len(tasks)} ({done / max(time.time() - t0, 1):.1f}/s), timed out in this chunk "
              f"{sum(v is None for v in res.values())}", flush=True)


# ------------------------------------------------------------------------------------------------- summary
def summarize(args):
    out = Path(args.out)
    R = [json.loads(line) for line in open(out / "plans.jsonl")]
    ok = [r for r in R if r.get("dp_status") == "ok"]
    names = [k for k in R[0]["cost"] if k != "dp"] if R else []
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    status = {}
    for r in R:
        status[r.get("dp_status")] = status.get(r.get("dp_status"), 0) + 1
    say(f"== search ladder: {len(R)} queries, DP {status}; ratio = planner's estimated cost / DP optimum (same "
        f"cardinalities, same cost); 'same' = the DP plan itself")
    say(f"   largest query with DP: {max((r['n'] for r in ok), default=0)} patterns; skipped / timed out: sizes "
        f"{sorted({r['n'] for r in R if r.get('dp_status') != 'ok'})}")

    def block(title, rs):
        if not rs:
            return
        dp = np.array([max(r["cost"]["dp"], 1e-9) for r in rs])
        say(f"-- {title}: {len(rs)} queries (DP plan cost: median {np.median(dp):.3g})")
        for nm in names:
            x = np.array([r["cost"][nm] for r in rs]) / dp
            same = np.mean([r["tree"][nm] == r["tree"]["dp"] for r in rs])
            say(f"   {nm:8s} same {same:.3f}  <=1.01x {np.mean(x <= 1.01):.3f}  <=1.1x {np.mean(x <= 1.1):.3f}  "
                f"<=2x {np.mean(x <= 2):.3f}  | gm {math.exp(np.mean(np.log(x))):.4f}  p95 {np.quantile(x, .95):.3f}  "
                f"max {x.max():.3g}  | total {np.sum(x * dp) / dp.sum():.4f}  ms median "
                f"{np.median([r['ms'][nm] for r in rs]):.1f}")
        say(f"   dp       ms median {np.median([r['ms']['dp'] for r in rs]):.1f}  p95 "
            f"{np.quantile([r['ms']['dp'] for r in rs], .95):.1f}")
    block("all queries with DP", ok)
    if any(r.get("fallback") for r in ok):
        block("no timed-out counts", [r for r in ok if not r.get("fallback")])
    for a, b in ((1, 3), (4, 6), (7, 9), (10, 12), (13, 99)):
        block(f"{a}-{b} patterns", [r for r in ok if a <= r["n"] <= b])
    for fam in sorted({r["family"] for r in ok}):
        block(f"family {fam}", [r for r in ok if r["family"] == fam])
    if ok:
        cut = np.quantile([r["cost"]["dp"] for r in ok], 0.75)
        block("most expensive quarter (DP cost)", [r for r in ok if r["cost"]["dp"] >= cut])
    (out / "summary.txt").write_text("\n".join(lines) + "\n")


def execute(args):
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    out = Path(args.out)
    R = [r for r in map(json.loads, open(out / "plans.jsonl")) if r.get("dp_status") == "ok"]
    planners = args.planners.split(",")
    if any("patterns" not in r for r in R):
        qs = {q.key: q.patterns for q in load_queries(args.data, [r["key"] for r in R if "patterns" not in r])}
        for r in R:
            r.setdefault("patterns", qs.get(r["key"]))
        R = [r for r in R if r["patterns"]]
    fresh = not (out / "exec.jsonl").exists()                # preload the memo once, not on every resume
    ex = po.Executor(out / "exec.jsonl", args.endpoints.split(","), preload=args.memo if fresh else None)
    Qc = type("Q", (), {})
    items = []
    for r in R:
        q = Qc()
        q.key, q.patterns = r["key"], r["patterns"]
        items += [(q, t) for t in dict.fromkeys(r["tree"][p] for p in planners)]
    print(f"{len(R)} queries, {len(items)} distinct plans of {planners}", flush=True)
    print(f"{po.execute(ex, items, po.CAP_S, repeats=3)} executions", flush=True)
    latency(R, planners, ex, out)


def latency(R, planners, ex, out, ref="beam-8"):
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    T = {p: np.array([po.ms_of(ex, r["key"], r["tree"][p])[0] for r in R]) for p in planners}
    C = {p: np.array([po.ms_of(ex, r["key"], r["tree"][p])[1] for r in R]) for p in planners}
    E = {p: np.array([r["cost"][p] for r in R]) for p in planners}
    n = np.array([r["n"] for r in R])
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    say(f"== search ladder, measured latency: {len(R)} queries with DP; ratio = planner / {ref}; median of 3 runs, "
        f"30 s timeout (counted at 30 s)")

    def block(title, m):
        if not m.any():
            return
        rr = T[ref][m]
        say(f"-- {title}: {int(m.sum())} queries, {ref} total {rr.sum() / 1e3:.1f} s, slow (>= 1 s) {int((rr >= 1e3).sum())}")
        for p in planners:
            t = T[p][m]
            ch = np.array([R[i]["tree"][p] != R[i]["tree"][ref] for i in np.nonzero(m)[0]])
            say(f"   {p:8s} total {t.sum() / 1e3:7.1f} s  gm {math.exp(np.mean(np.log(t / rr))):.3f}  timeouts "
                f"{int(C[p][m].sum()):3d}  slow-tail {t[rr >= 1e3].sum() / 1e3:6.1f} s  | changed {int(ch.sum())}: "
                f"faster > 1.2x {int(np.sum(ch & (rr / t > 1.2)))}, slower > 1.2x {int(np.sum(ch & (t / rr > 1.2)))}")
    block("all", np.ones(len(R), bool))
    for a, b in ((1, 6), (7, 9), (10, 12), (13, 99)):
        block(f"{a}-{b} patterns", (n >= a) & (n <= b))
    say("-- does a lower estimated cost than beam-8 mean a faster plan? (plans that differ from beam-8)")
    for p in planners:
        if p == ref:
            continue
        ch = np.array([r["tree"][p] != r["tree"][ref] for r in R])
        for lo, hi in ((1.0, 1.1), (1.1, 2.0), (2.0, math.inf)):
            gain = E[ref] / E[p]
            m = ch & (gain > lo) & (gain <= hi)
            if m.any():
                say(f"   {p:8s} estimated {lo:g}-{hi:g}x cheaper: {int(m.sum()):4d} queries, measured gm "
                    f"{math.exp(np.mean(np.log(T[p][m] / T[ref][m]))):.3f}, total {T[p][m].sum() / 1e3:.1f} vs "
                    f"{T[ref][m].sum() / 1e3:.1f} s")
    (out / "latency.txt").write_text("\n".join(lines) + "\n")


def main():
    from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(required=True)
    a = sub.add_parser("plan")
    a.add_argument("--data", required=True, help="featurised split directory (dataset_val, ...)")
    a.add_argument("--out", required=True)
    a.add_argument("--keys", help="JSON list (or dict) of query keys, e.g. a headroom block; default: sample --n")
    a.add_argument("--n", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--cost", default="yago", help="yago | watdiv | OUT,READ,SORT")
    a.add_argument("--backbone-config", default=po.BACKBONE_CFG)
    a.add_argument("--backbone-run", default=po.BACKBONE_RUN)
    a.add_argument("--widths", default="2,4,8,16,32")
    a.add_argument("--dp-max-csg", type=int, default=20000)
    a.add_argument("--dp-budget-s", type=float, default=120.0)
    a.add_argument("--cards", default="model", choices=["model", "counts"])
    a.add_argument("--counts", help="counts store (pickle) for --cards counts")
    a.add_argument("--fallback-floor", type=float, default=1e6)
    a.set_defaults(func=plan)
    c = sub.add_parser("count")
    c.add_argument("--counts", required=True, help="counts store (pickle), created / extended")
    c.add_argument("--seed-counts", help="another counts store to merge in first (earlier counts of the same queries)")
    c.add_argument("--data", required=True)
    c.add_argument("--keys")
    c.add_argument("--n", type=int, default=1000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--endpoints", required=True)
    c.add_argument("--max-csg", type=int, default=1000)
    c.add_argument("--count-timeout", type=float, default=15.0)
    c.add_argument("--chunk", type=int, default=20000)
    c.set_defaults(func=count)
    e = sub.add_parser("execute")
    e.add_argument("--out", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--endpoints", required=True, help="comma-separated QLever endpoints")
    e.add_argument("--memo", help="exec.jsonl of earlier runs to reuse (copied into --out)")
    e.add_argument("--planners", default="beam-8,beam-16,beam-32,dp")
    e.set_defaults(func=execute)
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    s.set_defaults(func=summarize)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
