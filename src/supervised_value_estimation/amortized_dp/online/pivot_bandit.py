"""Pivot correction bandit: learn online, from measured latencies, when to change ONE decisive join decision of beam-8.

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.online.pivot_bandit --endpoints <list> [options]

Why (2026-11-25 findings, ~/diag_2026-11-21/epinet/): on WatDiv the regret of a plan concentrates in one or two
myopic decisions; one swap (an alternative merge at one step, the rest completed greedily) fixes most of greedy's
regret, and the look-ahead signals (point gain, epinet expected gain / P(alternative better)) locate the pivotal
alternatives (within-query AUC 0.80-0.85). A fixed expected-gain swap on beam-8, triggered on the expensive queries,
cut total time ~5.6% at no geomean cost; the remaining error is the cost formula's, so this learns the decision from
latency directly instead of counting every subset (the forest-value runs' cost: ~80% of a round).

Per query (frozen pretrained backbone, frozen cardinality epinet):
  1. point log1p estimates of every connected subset + joint epinet samples (per-pattern structured noise, the
     epinet's calibrated std as size), as epinet_watdiv.make_samples;
  2. beam-8 on the heuristic QLever cost (WatDiv weights) with its merge path; trigger: the plan's estimated cost
     is in the top `trigger` share (threshold: that quantile of the validation queries' estimated costs; no timings);
  3. candidates: along the path, the ALT cheapest other merges at each step, each completed greedily (distinct
     trees, not the current plan), with features: point gain, sample gains (mean / q25 / q75 / P>0), step position,
     estimated rows and spread of both merged subsets, step-cost margin, the plan's estimated cost, and
     phi(U_alt) - phi(U_cur) (backbone embeddings).
Gain model: an MLP predicting y = log(t_alt / t_current) (censored: a swap that hits its timeout gives a lower
bound), plus an MLPEpinet head on its standardised inputs for Thompson sampling.
Rounds: a fresh sample of training-split queries; the triggered ones (training trigger, looser) execute the current
plan, then up to `explore` candidates: one by Thompson sampling (round 0: the largest expected gain) and one uniformly
at random; timeouts clamp(2 x t_current, 1 s, 30 s); queries whose current plan times out are skipped (result-bound).
The model is refit on all labels each round. Validation each round on a fixed set of validation queries (not the
460 used in the design): beam-8, beam-8 + fixed EG swap (trigger), beam-8 + learned swap (trigger), 3 repeats.

Outputs (output_directory/pivot-bandit-<time>/): args.json, exec.jsonl (memo of every execution), labels.jsonl,
gain-<round>.pt, rounds.jsonl, val_queries.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

CAP_S = 30.0
WOUT, WREAD, WSORT = 1.0, 2.81, 0.48            # WatDiv-fitted QLever cost (work_check_watdiv)
LAZY, BLOCK = 1_000_000, 31_250
EXACT, LOWER = 0, 1
MAX_LOG = 40.0


def norm(k):
    return " ".join(k.split())


# ---------------------------------------------------------------------------------------------------- query context
class Ctx:
    """One query: structure, point estimates and joint samples of every connected subset, backbone embeddings."""

    def __init__(self, q, masks, l, phi, samples, sizes):
        from src.supervised_value_estimation.amortized_dp.work_function import variable_masks
        self.key, self.n, self.nb, self.patterns = q.key, q.n, list(q.neighbour_masks), list(q.patterns)
        self.vm = variable_masks(q.patterns)
        self.sizes = sizes
        self.full = (1 << q.n) - 1
        self.index = {m: i for i, m in enumerate(masks)}
        self.phi = phi                                                    # (M, F) float16
        R = {}
        # log1p rows clipped at 40 (2e17 rows): far-out samples (large epinet std x scale) overflow expm1 otherwise
        rows = np.expm1(np.clip(np.concatenate([l[None, :], samples], 0), 0.0, MAX_LOG))   # (1 + K, M)
        for i, m in enumerate(masks):
            R[m] = rows[:, i]
        K1 = rows.shape[0]
        for p, s in enumerate(sizes):
            R[1 << p] = np.full(K1, float(s))
        self.R = R
        self.P = {m: float(v[0]) for m, v in R.items()}


@torch.no_grad()
def prepare(queries, model, epinet, scale, n_samples, dev, seed):
    """[Query] -> [Ctx]: backbone estimates + structured epinet samples (epinet_watdiv.make_samples)."""
    from src.supervised_value_estimation.amortized_dp import history_dp, soft_dp
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import subset_phi_many
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn(n_samples, epinet.index_dim, device=dev, generator=g)
    out = []
    for s in range(0, len(queries), 32):
        group = queries[s:s + 32]
        items, allm = [], []
        for q in group:
            masks = soft_dp.SubsetStructure(q.neighbour_masks, torch.device("cpu")).masks
            multi = masks[(masks & (masks - 1)) != 0]
            allm.append(multi)
            items.append((q.data, None, multi))
        res = subset_phi_many(model, items, dev)
        for q, multi, (phi, l) in zip(group, allm, res):
            m1 = torch.tensor([1 << j for j in range(q.n)])
            sizes = [int(round(float(x))) for x in history_dp.single_pattern_logcounts(q.data, m1).expm1()]
            phi_f, l_f = phi.float(), l.float()
            smp = torch.cat([epinet.sample(phi_f[a:a + 2048], l_f[a:a + 2048], z) for a in range(0, len(l_f), 2048)], 1)
            mean = smp.mean(0, keepdim=True)
            std = (scale * (smp - mean)).std(0)
            B = ((multi.to(dev).unsqueeze(1) >> torch.arange(q.n, device=dev)) & 1).float()
            eps = torch.randn(n_samples, q.n, device=dev, generator=g)
            smp = mean + std * (eps @ B.T) / B.sum(1).sqrt()
            out.append(Ctx(q, multi.tolist(), l_f.cpu().numpy(), phi.half().cpu().numpy(), smp.cpu().numpy(), sizes))
    return out


# ------------------------------------------------------------------------------------------------------- cost model
def expected_read(size, keys):
    blocks = max(1, math.ceil(size / BLOCK))
    if blocks <= 1:
        return np.where(keys > 0, float(size), 0.0)
    return np.where(keys > 0, size * -np.expm1(keys * math.log1p(-1.0 / blocks)), 0.0)


def tree_cost(c, tree):
    """Cost vector (point, samples...) of a complete tree."""
    from src.supervised_value_estimation.amortized_dp.work_function import mask_variables

    def visit(node):
        if isinstance(node, int):
            return 1 << node, None, 0.0
        (ma, ka, ca), (mb, kb, cb) = visit(node[0]), visit(node[1])
        jv = mask_variables(ma, c.vm) & mask_variables(mb, c.vm)
        u = ma | mb
        cost = WOUT * (1.0 + c.R[u])
        for m, o, k in ((ma, mb, ka), (mb, ma, kb)):
            if not m & (m - 1):
                p = m.bit_length() - 1
                if c.sizes[p] >= LAZY:
                    cost = cost + WREAD * expected_read(c.sizes[p], c.R[o])
            elif k != jv:
                cost = cost + WSORT * c.R[m] * np.log2(np.maximum(c.R[m], 2.0))
        return u, jv, ca + cb + cost
    return visit(tree)[2]


class Planner:
    """Scalar point-cost planning on a Ctx (lookahead.Planner / pivot_plan.P)."""

    def __init__(self, c):
        from src.supervised_value_estimation.amortized_dp import bushy
        from src.supervised_value_estimation.amortized_dp.work_function import mask_variables
        self.c, self.bushy, self.mv = c, bushy, mask_variables

    def start(self):
        n = self.c.n
        return (0.0, tuple(sorted(1 << i for i in range(n))), {1 << i: i for i in range(n)}, {})

    def step(self, x, y, keys):
        c = self.c
        jv = self.mv(x, c.vm) & self.mv(y, c.vm)
        cost = WOUT * (1.0 + c.P[x | y])
        for m, o in ((x, y), (y, x)):
            if not m & (m - 1):
                p = m.bit_length() - 1
                if c.sizes[p] >= LAZY:
                    k = c.P[o]
                    blocks = max(1, math.ceil(c.sizes[p] / BLOCK))
                    cost += WREAD * (0.0 if k <= 0 else c.sizes[p] if blocks <= 1 else
                                     c.sizes[p] * -math.expm1(k * math.log1p(-1.0 / blocks)))
            elif keys.get(m) != jv:
                cost += WSORT * c.P[m] * math.log2(max(c.P[m], 2.0))
        return cost, jv

    def merge(self, s, x, y):
        cost, forest, trees, keys = s
        sc, jv = self.step(x, y, keys)
        u = x | y
        nt, nk = dict(trees), dict(keys)
        nt[u] = (nt.pop(x), nt.pop(y))
        nk.pop(x, None), nk.pop(y, None)
        nk[u] = jv
        return cost + sc, tuple(sorted([m for m in forest if m not in (x, y)] + [u])), nt, nk

    def children(self, s):
        return sorted(((self.merge(s, x, y), (x, y)) for x, y in self.bushy.candidate_merges(s[1], self.c.nb)),
                      key=lambda t: t[0][0])

    def greedy(self, s):
        while len(s[1]) > 1:
            s = self.children(s)[0][0]
        return s

    def beam(self, width=8):
        beam = [(self.start(), [])]
        while len(beam[0][0][1]) > 1:
            cand = {}
            for st, path in beam:
                for ch, mv in self.children(st):
                    if ch[1] not in cand or ch[0] < cand[ch[1]][0][0]:
                        cand[ch[1]] = (ch, path + [mv])
            beam = sorted(cand.values(), key=lambda t: t[0][0])[:width]
        return beam[0]


def candidates(c, alt=4):
    """beam-8 plan, its estimated cost vector, and the single-swap candidates with features."""
    p = Planner(c)
    final, path = p.beam()
    cur = final[2][c.full]
    cur_t = json.dumps(p.bushy.canonical(cur))
    cur_v = tree_cost(c, cur)
    lcur = np.log(np.maximum(cur_v, 1.0))
    s, cands, steps = p.start(), {}, len(path)
    for i, mv in enumerate(path):
        ch = p.children(s)
        chosen = next(t for t in ch if set(t[1]) == set(mv))
        u_cur = mv[0] | mv[1]
        alts = [t for t in ch if set(t[1]) != set(mv)][:alt]
        for (a, amv) in alts:
            tree = p.greedy(a)[2][c.full]
            t = json.dumps(p.bushy.canonical(tree))
            if t == cur_t or t in cands:
                continue
            v = tree_cost(c, tree)
            d = lcur - np.log(np.maximum(v, 1.0))                        # > 0: alternative cheaper
            u_alt = amv[0] | amv[1]
            r_cur, r_alt = np.log1p(c.R[u_cur]), np.log1p(c.R[u_alt])
            scal = [d[0], d[1:].mean(), np.quantile(d[1:], .25), np.quantile(d[1:], .75), float(np.mean(d[1:] > 0)),
                    i / max(1, steps - 1), steps, len(ch),
                    r_cur[0], r_alt[0], r_cur[1:].std(), r_alt[1:].std(),
                    math.log(max(a[0] - s[0], 1.0) / max(chosen[0][0] - s[0], 1.0)), lcur[0]]
            ph = (c.phi[c.index[u_alt]].astype(np.float32) if u_alt in c.index else np.zeros(c.phi.shape[1], np.float32)) - \
                 (c.phi[c.index[u_cur]].astype(np.float32) if u_cur in c.index else np.zeros(c.phi.shape[1], np.float32))
            cands[t] = {"tree": t, "x": np.concatenate([np.array(scal, np.float32), ph]), "eg": float(d[1:].mean()),
                        "step": i}
        s = chosen[0]
    return cur_t, float(cur_v[0]), list(cands.values())


# ------------------------------------------------------------------------------------------------------- gain model
class GainModel(torch.nn.Module):
    def __init__(self, dim, hidden=128, index_dim=8, epi_hidden=32, prior_hidden=64):
        from src.models.mlp_epinet import MLPEpinet
        super().__init__()
        self.base = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                        torch.nn.Linear(hidden, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        self.epinet = MLPEpinet(dim, index_dim, ["gain"], epi_hidden, prior_hidden)
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.register_buffer("alpha", torch.tensor(1.0))
        self.dim, self.index_dim = dim, index_dim

    def inputs(self, x):
        return (x - self.mu) / self.sd

    def mean(self, x):
        return self.base(self.inputs(x)).squeeze(-1)

    def sample(self, x, z):
        """(K, N) predictions for indices z."""
        xi = self.inputs(x)
        return self.epinet.sample(self.base(xi).squeeze(-1).detach(), xi, z, "gain", float(self.alpha))


def censored_huber(pred, y, cens, delta=0.5):
    err = torch.where(cens == LOWER, torch.relu(y - pred), pred - y)
    a = err.abs()
    return torch.where(a < delta, 0.5 * a ** 2, delta * (a - 0.5 * delta)).mean()


def fit_gain(X, y, cens, keys, dev, epochs=60, seed=0, prior=0.3, sigma=0.05, K=32):
    from src.utils.epinet_utils.epinet_loss import anchor_vectors, epinet_term_loss, stable_key
    torch.manual_seed(seed)
    X, y, cens = (torch.tensor(a, device=dev) for a in (X, y, cens))
    X, y = X.float(), y.float()
    m = GainModel(X.shape[1]).to(dev)
    m.mu.copy_(X.mean(0)), m.sd.copy_(X.std(0).clamp(min=1e-3))
    opt = torch.optim.AdamW(m.base.parameters(), lr=1e-3, weight_decay=1e-3)
    n, bs = len(y), 256
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, device=dev)
        for a in range(0, n, bs):
            i = perm[a:a + bs]
            loss = censored_huber(m.mean(X[i]), y[i], cens[i])
            opt.zero_grad(), loss.backward(), opt.step()
    m.eval()
    width = m.epinet.prior_scale(m.inputs(X[:4096]), n_indexes=64, head_name="gain")
    m.alpha.fill_(prior / max(width, 1e-6))
    anchors = anchor_vectors(np.array([stable_key(k) for k in keys]), m.index_dim, seed).to(dev)
    opt = torch.optim.AdamW(m.epinet.get_learnable_epinet_params(), lr=1e-3)
    with torch.no_grad():
        base = m.mean(X)
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for a in range(0, n, bs):
            i = perm[a:a + bs]
            z = torch.randn(K, m.index_dim, device=dev)
            cz = cens[i].repeat(K)
            loss, _, _ = epinet_term_loss(m.epinet, "gain", base[i].unsqueeze(1), m.inputs(X[i]), y[i], z, anchors[i],
                                          sigma, float(m.alpha), lambda p, t: censored_huber(p, t, cz))
            opt.zero_grad(), loss.backward(), opt.step()
    return m


# -------------------------------------------------------------------------------------------------------- execution
class Executor:
    def __init__(self, path, endpoints, preload=None):
        self.path, self.endpoints = path, endpoints
        self.memo = {}
        for src in (preload, path):
            if src is not None and Path(src).exists():
                with open(path, "a") as f:
                    for r in map(json.loads, open(src)):
                        self.memo.setdefault((r["key"], r["tree"]), []).append(r)
                        if src is preload:
                            f.write(json.dumps(r) + "\n")

    def run(self, jobs, timeout):
        """jobs [(ctx, tree json, repeat)] -> executes those not in the memo at `timeout` seconds."""
        from src.supervised_value_estimation.amortized_dp import bushy
        from src.supervised_value_estimation.amortized_dp.online.evaluate_planners import run_on_endpoints
        from src.supervised_value_estimation.amortized_dp.online.runtime_tree import bushy_sparql
        todo = []
        for c, t, rep in jobs:
            have = [r for r in self.memo.get((c.key, t), []) if r["repeat"] == rep]
            if have and (not have[0]["censored"] or have[0]["timeout"] >= timeout):
                continue
            todo.append(((c.key, t, rep), bushy_sparql(bushy.from_json(json.loads(t)), c.patterns)))
        random.Random(len(todo)).shuffle(todo)
        for a in range(0, len(todo), 512):
            res = run_on_endpoints(todo[a:a + 512], self.endpoints, None, timeout)
            with open(self.path, "a") as f:
                for (key, t, rep), r in res:
                    rec = {"key": key, "tree": t, "repeat": rep, "censored": bool(r["censored"]) or r.get("exec_ms") is None,
                           "exec_ms": r.get("exec_ms"), "timeout": timeout}
                    self.memo.setdefault((key, t), []).append(rec)
                    f.write(json.dumps(rec) + "\n")
        return len(todo)

    def time(self, key, t, repeats=None):
        """(median ms, censored, timeout) over the repeats so far (a censored run counts at its timeout)."""
        rs = self.memo.get((key, t), [])
        if repeats is not None:
            rs = [r for r in rs if r["repeat"] < repeats]
        if not rs:
            return None
        ms = [r["timeout"] * 1e3 if r["censored"] else r["exec_ms"] for r in rs]
        return float(np.median(ms)), any(r["censored"] for r in rs), max(r["timeout"] for r in rs)


def bucket(t_ms):
    to = min(CAP_S, max(1.0, 2.0 * t_ms / 1e3))
    return min(b for b in (1, 2, 5, 10, 20, 30) if b >= to)


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--data", default="data/generated_queries/statistics_based_watdiv_fast_v1/hll_contextual_concat")
    ap.add_argument("--backbone-config", default="experiments/model_configs/pretrain_model/"
                    "t_cv_repr_exact_separate_head_own_embeddings_hll_contextual_concat_ln_drop.yaml")
    ap.add_argument("--backbone-run", default="experiments/experiment_outputs/statistics_based_watdiv_fast_v1/"
                    "pretrained_models/pretrain_experiment_triple_conv_hll_contextual_concat_ln_drop_subqueries_"
                    "watdiv_fast_v1.yaml-20-11-2026-09-30-22")
    ap.add_argument("--epinet", required=True, help="cardinality epinet checkpoint (epinet_watdiv.py run_train)")
    ap.add_argument("--exclude", default=None, help="json list of query keys never used for validation")
    ap.add_argument("--output-directory", default="experiments/experiment_outputs/statistics_based_watdiv_fast_v1/pivot_bandit")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--pool", type=int, default=2000, help="fresh training queries per round")
    ap.add_argument("--train-trigger", type=float, default=0.5, help="share of the pool (by estimated cost) explored")
    ap.add_argument("--trigger", type=float, default=0.3, help="deployed trigger share")
    ap.add_argument("--explore", type=int, default=2)
    ap.add_argument("--margin", type=float, default=math.log(1.05), help="swap if predicted log ratio < -margin")
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--memo", default=None, help="an earlier run's exec.jsonl to reuse (same endpoints and setup)")
    args = ap.parse_args()

    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone, load_split
    from src.supervised_value_estimation.amortized_dp.cardinality_epinet import CardinalityEpinet
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import Query

    rng = random.Random(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_directory) / f"pivot-bandit-{datetime.now().strftime('%d-%m-%Y-%H-%M-%S')}"
    out.mkdir(parents=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    log = lambda s: print(s, flush=True)
    log(f"Run directory: {out} | device {dev}")
    model, _ = load_backbone(args.backbone_config, args.backbone_run, "val_loss", dev)
    model.eval()
    saved = torch.load(args.epinet, map_location=dev, weights_only=False)
    epinet = CardinalityEpinet.load(args.epinet, dev)
    scale = float(saved["scale"])
    ex = Executor(out / "exec.jsonl", args.endpoints.split(","), args.memo)

    # validation queries: fixed, from the validation split, not in --exclude
    val = load_split(f"{args.data}/dataset_val")
    excl = set(json.load(open(args.exclude))) if args.exclude else set()
    vidx = [i for i in range(len(val)) if norm(val[i].query) not in excl]
    rng.shuffle(vidx)
    vq = [Query(val[i]) for i in vidx[:args.val]]
    json.dump([q.key for q in vq], open(out / "val_queries.json", "w"))
    t0 = time.perf_counter()
    vctx = prepare(vq, model, epinet, scale, args.samples, dev, args.seed + 1)
    t1 = time.perf_counter()
    vc = {c.key: candidates(c) for c in vctx}
    t2 = time.perf_counter()
    log(f"validation: {len(vctx)} queries; estimates + epinet samples {1e3 * (t1 - t0) / len(vctx):.1f} ms/query, "
        f"beam-8 + candidates {1e3 * (t2 - t1) / len(vctx):.1f} ms/query")
    train = load_split(f"{args.data}/dataset_train")
    order = list(range(len(train)))
    rng.shuffle(order)

    X, Y, CENS, KEYS, EIDS, threshold, gain = [], [], [], [], [], None, None
    for rnd in range(args.rounds + 1):
        rec = {"round": rnd}
        # ---- validation (round r uses the model fitted after round r-1; round 0: no model)
        if threshold is None:
            threshold = float(np.quantile([math.log(max(v[1], 1.0)) for v in vc.values()], 1 - args.trigger))
        policies = {"beam-8": {}, "beam-8 + EG swap": {}, "beam-8 + learned swap": {}}
        for c in vctx:
            cur, est, cands = vc[c.key]
            policies["beam-8"][c.key] = cur
            trig = math.log(max(est, 1.0)) >= threshold and cands
            eg = max(cands, key=lambda d: d["eg"]) if trig else None
            policies["beam-8 + EG swap"][c.key] = eg["tree"] if eg is not None and eg["eg"] > 0 else cur
            pick = cur
            if trig and gain is not None:
                with torch.no_grad():
                    pr = gain.mean(torch.tensor(np.stack([d["x"] for d in cands]), device=dev)).cpu().numpy()
                j = int(np.argmin(pr))
                if pr[j] < -args.margin:
                    pick = cands[j]["tree"]
            policies["beam-8 + learned swap"][c.key] = pick
        jobs = [(c, policies[p][c.key], rep) for p in policies for c in vctx for rep in range(3)]
        n_exec = ex.run(jobs, CAP_S)
        ref = {c.key: ex.time(c.key, policies["beam-8"][c.key], 3)[0] for c in vctx}
        rec["validation"] = {}
        bound = {c.key for c in vctx if all(ex.time(c.key, policies[p][c.key], 3)[0] >= CAP_S * 1e3 for p in policies)}
        for p, plan in policies.items():
            tt = np.array([ex.time(c.key, plan[c.key], 3)[0] for c in vctx])
            rr = np.array([ref[c.key] for c in vctx])
            live = np.array([c.key not in bound for c in vctx])
            rec["validation"][p] = {"geomean": float(np.exp(np.mean(np.log(np.maximum(tt, .5) / np.maximum(rr, .5))))),
                                    "total": float(tt.sum() / rr.sum()), "timeouts": int(np.sum(tt >= CAP_S * 1e3)),
                                    "total_not_bound": float(tt[live].sum() / rr[live].sum()),
                                    "changed": int(sum(plan[c.key] != policies["beam-8"][c.key] for c in vctx))}
        log(f"[round {rnd} validation] ({n_exec} new executions) " + " | ".join(
            f"{p}: geomean {v['geomean']:.3f}, total {v['total']:.3f} (not result-bound {v['total_not_bound']:.3f}), "
            f"timeouts {v['timeouts']}, changed {v['changed']}"
            for p, v in rec["validation"].items()))
        if rnd == args.rounds:
            with open(out / "rounds.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            break

        # ---- exploration on fresh training queries
        t0 = time.perf_counter()
        batch = [Query(train[i]) for i in order[rnd * args.pool:(rnd + 1) * args.pool]]
        ctx = prepare(batch, model, epinet, scale, args.samples, dev, args.seed + 100 + rnd)
        plans = {c.key: candidates(c) for c in ctx}
        cut = np.quantile([math.log(max(v[1], 1.0)) for v in plans.values()], 1 - args.train_trigger)
        chosen = [c for c in ctx if math.log(max(plans[c.key][1], 1.0)) >= cut and plans[c.key][2]]
        rec["prepare_s"] = round(time.perf_counter() - t0)
        ex.run([(c, plans[c.key][0], 0) for c in chosen], CAP_S)
        picks = []
        for c in chosen:
            tc = ex.time(c.key, plans[c.key][0])
            if tc is None or tc[1]:
                continue                                                     # result-bound / failed current plan
            cands = plans[c.key][2]
            if gain is None:
                first = max(range(len(cands)), key=lambda j: cands[j]["eg"])
            else:
                z = torch.randn(1, gain.index_dim, device=dev)
                with torch.no_grad():
                    pr = gain.sample(torch.tensor(np.stack([d["x"] for d in cands]), device=dev), z)[0].cpu().numpy()
                first = int(np.argmin(pr))
            sel = [first]
            rest = [j for j in range(len(cands)) if j != first]
            sel += rng.sample(rest, min(args.explore - 1, len(rest)))
            picks += [(c, cands[j], tc[0]) for j in sel]
        by_to = {}
        for c, d, tcur in picks:
            by_to.setdefault(bucket(tcur), []).append((c, d["tree"], 0))
        n_swaps = 0
        for to, jobs in sorted(by_to.items()):
            n_swaps += ex.run(jobs, float(to))
        new = 0
        with open(out / "labels.jsonl", "a") as f:
            for c, d, tcur in picks:
                ta = ex.time(c.key, d["tree"])
                if ta is None:
                    continue
                y = math.log(max(ta[0], .5) / max(tcur, .5))
                cz = LOWER if ta[1] else EXACT
                X.append(d["x"]), Y.append(y), CENS.append(cz), KEYS.append(c.key), EIDS.append(f"{c.key}|{d['tree']}")
                f.write(json.dumps({"round": rnd, "key": c.key, "tree": d["tree"], "y": y, "censored": cz, "eg": d["eg"],
                                    "step": d["step"]}) + "\n")
                new += 1
        yy, cc = np.array(Y), np.array(CENS)
        rec.update({"explored_queries": len(chosen), "labels_new": new, "labels": len(Y), "swap_executions": n_swaps,
                    "faster_1.2x": float(np.mean((yy < -math.log(1.2)) & (cc == EXACT))),
                    "slower_1.2x_or_timeout": float(np.mean((yy > math.log(1.2)) | (cc == LOWER)))})
        # ---- refit; held-out check on 10% of the queries
        keys = np.array(KEYS)
        hold = np.array([zlib.crc32(k.encode()) % 10 == 0 for k in keys])
        eids = np.array(EIDS)
        Xa, Ya, Ca = np.stack(X), np.array(Y, np.float32), np.array(CENS)
        if hold.sum() > 20 and (~hold).sum() > 50:
            from scipy.stats import spearmanr
            from sklearn.metrics import roc_auc_score
            h = fit_gain(Xa[~hold], Ya[~hold], Ca[~hold], list(eids[~hold]), dev, seed=args.seed + rnd)
            with torch.no_grad():
                ph = h.mean(torch.tensor(Xa[hold], device=dev)).cpu().numpy()
            ex_ = Ca[hold] == EXACT
            good = (Ya[hold] < -math.log(1.2)) & ex_
            rec["heldout"] = {"spearman_exact": float(spearmanr(ph[ex_], Ya[hold][ex_]).correlation) if ex_.sum() > 5 else None,
                              "auc_faster_1.2x": float(roc_auc_score(good, -ph)) if 0 < good.sum() < len(good) else None,
                              "auc_eg_baseline": float(roc_auc_score(good, Xa[hold][:, 1])) if 0 < good.sum() < len(good) else None}
        gain = fit_gain(Xa, Ya, Ca, EIDS, dev, seed=args.seed + rnd)
        torch.save({"state_dict": gain.state_dict(), "dim": gain.dim}, out / f"gain-{rnd}.pt")
        rec["round_s"] = round(time.perf_counter() - t0)
        log(f"[round {rnd}] explored {len(chosen)} queries, {new} new labels ({len(Y)} total; {n_swaps} swap executions), "
            f"faster>1.2x {rec['faster_1.2x']:.1%}, slower/timeout {rec['slower_1.2x_or_timeout']:.1%} | held-out "
            f"{rec.get('heldout')} | {rec['round_s']}s")
        with open(out / "rounds.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
