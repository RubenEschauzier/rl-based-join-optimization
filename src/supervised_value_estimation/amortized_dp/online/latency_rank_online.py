"""Online total-latency ranking of complete executed plans through the bushy soft DP (paper/PLAN_LOSS_SPEC.md,
Stage 2), on uncapped YAGO with the dual-stream backbone.

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.online.latency_rank_online NAME \
        --endpoints <list> [--rounds 8] [--pool 600] [--pool-failed 100] [--passes 3] [--lr 2e-5] [options]

Per round:
  1 VALIDATION  fixed validation queries (kept + failed, seeded): the deployed planner (beam-8 on QLever's cost,
                pivot_online.plan_query) on the current estimates; its plans executed (30 s, 3 repeats, cached result
                evicted before each run; unchanged plans come from the memo), compared with round 0's plans
                (the pretrained backbone). Guardrail: val_loss / val_sub_loss as in pretraining. Checkpoint epoch-k.
  2 CANDIDATES  fresh training queries (kept: the top --train-share by estimated cost; failed: all). Per query beam-8,
                its single swap with the largest estimated gain, one random single swap, and a noise-beam plan (beam-8 on
                estimates with per-pattern log-normal noise, --noise): up to 4 distinct complete bushy trees.
  3 EXECUTION   beam-8 at 30 s; the others at pivot_bandit.bucket(t_beam) (~2x the beam plan's time, 30 s if the beam
                timed out). Pairs by latency_rank.latency_pairs (1.25x and 30 ms dead zone; a candidate cut off at the
                shorter timeout is a lower bound); plans of pairs below 0.2 s get 3 runs and are compared by median.
                Exact join row counts are harvested from the runtime trees (runtime_tree.parse_bushy_execution,
                strict: completed joins only, so no lazily materialized partial counts).
  4 TRAINING    min(--steps, --passes x buffer / --batch) AdamW steps over all queries with a pair so far (batch
                --batch; a step count tied to the buffer, so the first rounds do not repeat a few queries), drawn by
                prioritized replay: P(query) ~ quality x (its last weighted pair loss + 0.01)^--per-alpha, quality =
                its mean pair weight (log latency ratio; 3 for a 30 s timeout); new queries enter at the largest
                priority; importance weights (N P)^-beta / max on its L1 terms and pairs, beta annealed from
                --per-beta to 1 over the rounds. Per query the family is the
                union of its executed trees' nodes; soft_dp over the family at the estimates clamped at 0 (tau), each
                tree's log p_tau (soft_dp.plan_log_prob), latency_rank.pair_loss over the pairs (eps 0.05). Then
                    loss = L1 + alpha * loss_lat + l2sp * sum (theta - theta0)^2
                    L1 = (1 - replay) * censored L1 on the harvested counts (and the full query's count, kept queries)
                         + replay * censored L1 of a batch of random pretraining training sub-queries
                alpha is recalibrated every 25 steps so that alpha * loss_lat holds --lat-share of the summed gradient
                norm (EMA). Before training, the pair accuracy of the new round's pairs (fresh, not yet trained on)
                is logged: P(log p fast > log p slow), weighted.

Outputs (OUT/NAME/): args.json, log.txt, exec.jsonl (every run), counts.jsonl (harvested counts), pairs.jsonl,
rounds.jsonl, epoch-k/model/{embedding_model,head_cardinality}.pt (k = the round; 0 = pretrained).
--fake-latency: no QLever (local smoke test): latency = the pretrained estimates' QLever cost x log-normal noise.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb
from src.supervised_value_estimation.amortized_dp import bushy, soft_dp
from src.supervised_value_estimation.amortized_dp.latency_rank import latency_pairs, pair_loss
from src.supervised_value_estimation.amortized_dp.online import pivot_online as po
from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import log_cards, multi_query_batch
from src.supervised_value_estimation.amortized_dp.plan_loss_offline import (BASE, CONFIG, DATA, RUN, grad_norm,
                                                                            guardrail, guardrail_loaders, l2_sp,
                                                                            save_epoch)

OUT = BASE / "latency_rank_online"
CAP_S = po.CAP_S


class NoisyCtx(po.Ctx):
    """pivot_online.Ctx with per-pattern log-normal noise on every join estimate (noise-beam): log1p rows +
    sigma * sum of the subset's pattern noises / sqrt(size); the patterns' own sizes stay exact."""

    def __init__(self, q, sizes, est, sigma, rng):
        super().__init__(q, sizes, est)
        self.noise, self.sigma = rng.standard_normal(q.n), sigma

    def fetch(self, masks):
        new = [m for m in dict.fromkeys(masks) if m not in self.P]
        super().fetch(masks)
        for m in new:
            bits = [p for p in range(self.n) if m >> p & 1]
            z = self.noise[bits].sum() / math.sqrt(len(bits))
            v = float(np.expm1(np.clip(np.log1p(self.P[m]) + self.sigma * z, 0.0, pb.MAX_LOG)))
            self.P[m], self.R[m] = v, np.array([v, v])


class CountingExecutor(po.Executor):
    """pivot_online.Executor that also keeps the exact join row counts of the executed plans (completed joins only)."""

    def __init__(self, path, counts_path, endpoints, fake=None):
        super().__init__(path, endpoints)
        self.counts_path, self.counts, self.fake = counts_path, {}, fake

    def run(self, jobs, timeout):
        from src.supervised_value_estimation.amortized_dp.online.evaluate_planners import run_on_endpoints
        from src.supervised_value_estimation.amortized_dp.online.runtime_tree import bushy_sparql, parse_bushy_execution
        todo, pats = [], {}
        for c, t, rep in jobs:
            have = [r for r in self.memo.get((c.key, t), []) if r["repeat"] == rep]
            if have and (not have[0]["censored"] or have[0]["timeout"] >= timeout):
                continue
            pats[c.key] = c.patterns
            todo.append(((c.key, t, rep), bushy_sparql(bushy.from_json(json.loads(t)), c.patterns)))
        todo = list(dict(todo).items())
        random.Random(len(todo)).shuffle(todo)
        for a in range(0, len(todo), 512):
            part = todo[a:a + 512]
            res = self.fake(part, timeout) if self.fake else run_on_endpoints(part, self.endpoints, None, timeout)
            with open(self.path, "a") as f, open(self.counts_path, "a") as fc:
                for (key, t, rep), r in res:
                    rec = {"key": key, "tree": t, "repeat": rep, "censored": bool(r["censored"]) or r.get("exec_ms") is None,
                           "exec_ms": r.get("exec_ms"), "timeout": timeout}
                    self.memo.setdefault((key, t), []).append(rec)
                    f.write(json.dumps(rec) + "\n")
                    if not r.get("tree"):
                        continue
                    plan_masks = bushy.internal_masks(bushy.from_json(json.loads(t)))
                    obs = parse_bushy_execution(r["tree"], plan_masks, pats[key], strict=True)
                    if not (obs["aligned"] or rec["censored"]):
                        continue
                    got = {m: c for m, c in obs["rows"].items() if m in set(plan_masks)}
                    if got:
                        self.counts.setdefault(key, {}).update(got)
                        fc.write(json.dumps({"key": key, "rows": {str(m): c for m, c in got.items()}}) + "\n")
        return len(todo)

    def runs(self, key, t):
        """(seconds of the finished runs, or [the largest timeout] if none finished; timed out)."""
        rs = self.memo.get((key, t), [])
        done = [r["exec_ms"] / 1e3 for r in rs if not r["censored"]]
        if done:
            return done, False
        return [max(r["timeout"] for r in rs)] if rs else [], True


def make_fake(costs, seed):
    """Fake QLever: latency (s) = 1e-7 x the tree's QLever cost under the pretrained estimates x log-normal(0.3)."""
    rng = np.random.default_rng(seed)

    def run(part, timeout):
        out = []
        for (key, t, rep), _ in part:
            s = 1e-7 * costs(key, t) * float(np.exp(0.3 * rng.standard_normal())) + 0.005
            out.append(((key, t, rep), {"censored": s > timeout, "exec_ms": None if s > timeout else s * 1e3,
                                        "tree": None}))
        return out
    return run


class Entry:
    """A training query with its executed trees, pairs (indices into trees) and harvested counts."""

    def __init__(self, q, trees, pairs, failed):
        self.q, self.trees, self.pairs, self.failed = q, trees, pairs, failed
        self.tuples = [bushy.from_json(json.loads(t)) for t in trees]
        self.family = sorted({m for tr in self.tuples for m in bushy.internal_masks(tr)})
        self.structure = None

    def build(self, dev):
        if self.structure is None:
            self.structure = soft_dp.SubsetStructure(self.q.neighbour_masks, dev, family=self.family)
            self.masks = self.structure.masks.tolist()
        return self.structure


def batch_losses(model, entries, counts, dev, tau, iw=None, per_entry=None):
    """(family L1 sum, its term count, latency pair loss, pair accuracy (weighted), pair count) of a batch.
    iw: per-entry importance weights (prioritized replay), on each entry's L1 terms and pairs; per_entry: a list that
    receives each entry's own weighted pair loss (detached), for its priority."""
    iw = [1.0] * len(entries) if iw is None else iw
    for e in entries:
        e.build(dev)
    out = log_cards(model, *multi_query_batch([(e.q, e.structure.masks) for e in entries], dev))
    off, l1, n1, fast, slow, ws, ivs, owner = 0, 0.0, 0, [], [], [], [], []
    for k, e in enumerate(entries):
        est = out[off:off + len(e.masks)]
        off += len(e.masks)
        known = dict(counts.get(e.q.key, {}))
        if not e.failed:
            known[(1 << e.q.n) - 1] = int(round(float(e.q.data.y.view(-1)[0])))
        idx = [j for j, m in enumerate(e.masks) if m in known and m & (m - 1)]
        if idx:
            y = torch.tensor([math.log1p(known[e.masks[j]]) for j in idx], device=dev, dtype=est.dtype)
            p = est[idx]
            l1 = l1 + iw[k] * torch.where(y == 0, torch.relu(p), (p - y).abs()).sum()
            n1 += len(idx)
        _, log_p = soft_dp.soft_dp(e.structure, est.clamp(min=0.0), tau)
        lp = [soft_dp.plan_log_prob(e.structure, log_p, tr) for tr in e.tuples]
        for i, j, w in e.pairs:
            fast.append(lp[i]), slow.append(lp[j]), ws.append(w), ivs.append(iw[k]), owner.append(k)
    if not ws:
        z = torch.zeros((), device=dev)
        return l1, n1, z, float("nan"), 0
    fast, slow = torch.stack(fast), torch.stack(slow)
    w = torch.tensor(ws, device=dev, dtype=fast.dtype)
    acc = float(((fast > slow).float() * w).sum() / w.sum())
    per = pair_loss(fast, slow, None)                               # per pair, unweighted
    if per_entry is not None:
        num, den = [0.0] * len(entries), [0.0] * len(entries)
        for k, lv, wv in zip(owner, per.detach().tolist(), ws):
            num[k] += wv * lv
            den[k] += wv
        per_entry[:] = [n / d if d else None for n, d in zip(num, den)]
    v = torch.tensor(ivs, device=dev, dtype=fast.dtype)
    return l1, n1, (v * w * per).sum() / w.sum(), acc, len(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--endpoints", default="")
    ap.add_argument("--fake-latency", action="store_true")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--data", default=str(DATA / "hll_contextual_attention"))
    ap.add_argument("--failed-data", default=f"data/generated_queries/{DATA.name}_failed/hll_contextual_attention")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--pool", type=int, default=600, help="fresh kept training queries per round")
    ap.add_argument("--train-share", type=float, default=0.5, help="kept: the top share by estimated cost")
    ap.add_argument("--pool-failed", type=int, default=100, help="fresh failed training queries per round")
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--val-failed", type=int, default=150)
    ap.add_argument("--noise", type=float, default=1.0, help="noise-beam: per-pattern log noise std")
    ap.add_argument("--steps", type=int, default=1000, help="at most this many training steps per round")
    ap.add_argument("--passes", type=float, default=3.0, help="training steps per round: passes over the buffer")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--lat-share", type=float, default=0.25, help="alpha * loss_lat share of the gradient norm")
    ap.add_argument("--alpha", type=float, default=None, help="fixed alpha (no calibration)")
    ap.add_argument("--per-alpha", type=float, default=0.6, help="prioritized replay exponent on the loss (0: uniform)")
    ap.add_argument("--per-beta", type=float, default=0.4, help="importance-sampling exponent, annealed to 1 over the rounds")
    ap.add_argument("--replay", type=float, default=0.5)
    ap.add_argument("--replay-batch", type=int, default=256)
    ap.add_argument("--l2sp", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if not a.endpoints and not a.fake_latency:
        raise SystemExit("--endpoints or --fake-latency")

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = OUT / a.name
    run.mkdir(parents=True, exist_ok=False)
    json.dump(vars(a), open(run / "args.json", "w"), indent=1)
    logf = open(run / "log.txt", "w")

    def log(s):
        s = f"[{datetime.now().strftime('%H:%M:%S')}] {s}"
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone
    model, ep = load_backbone(a.config, a.run, "val_loss", dev)
    model.eval()
    est = po.Estimator(model, dev, taps=False)
    log(f"backbone {a.run} epoch {ep}, device {dev}, {'FAKE latency' if a.fake_latency else str(len(a.endpoints.split(','))) + ' endpoints'}")

    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    vq = po.load_queries(f"{a.data}/dataset_val", a.val, rng)
    fvq = po.load_queries(f"{a.failed_data}/dataset_val", a.val_failed, rng) if a.val_failed else []
    kq = po.load_queries(f"{a.data}/dataset_train", a.pool * a.rounds, rng)
    fq = po.load_queries(f"{a.failed_data}/dataset_train", a.pool_failed * a.rounds, rng) if a.pool_failed else []
    failed_keys = {q.key for q in fvq + fq}
    json.dump({"val": [q.key for q in vq], "val_failed": [q.key for q in fvq]}, open(run / "val_queries.json", "w"))
    log(f"queries: val {len(vq)} + failed {len(fvq)}, train {len(kq)} + failed {len(fq)}")

    fake = None
    if a.fake_latency:
        cache = {}

        def costs(key, t):
            q = qmap[key]
            if key not in cache:
                cache[key] = po.Ctx(q, po.pattern_sizes(q), est)
            c = cache[key]
            tree = bushy.from_json(json.loads(t))
            c.fetch(bushy.internal_masks(tree))
            return float(pb.tree_cost(c, tree)[0])
        qmap = {q.key: q for q in vq + fvq + kq + fq}
        fake = make_fake(costs, a.seed)
    ex = CountingExecutor(run / "exec.jsonl", run / "counts.jsonl", a.endpoints.split(",") if a.endpoints else [], fake)

    replay_iter = None
    if a.replay > 0:
        from torch_geometric.loader import DataLoader
        from src.datastructures.subquery_training import CardinalityExamples, EpochSampler
        from src.supervised_value_estimation.amortized_dp.bushy_train import load_split
        examples = CardinalityExamples(load_split(f"{a.data}/dataset_train"),
                                       DATA / "subquery_labels" / "subquery_labels_train.json", censored=True)

        def replay_batches():
            e = 0
            while True:
                yield from DataLoader(examples, batch_size=a.replay_batch,
                                      sampler=EpochSampler(examples, 1.0, seed=a.seed + e), num_workers=2)
                e += 1
        replay_iter = replay_batches()
        log(f"replay: {len(examples):,} pretraining examples, share {a.replay} of the L1")

    loaders = guardrail_loaders()
    theta0 = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    alpha = a.alpha
    buffer, base_plans, base_sub = [], None, None

    def plan_all(qs):
        model.eval()
        return {q.key: po.plan_query(po.Ctx(q, po.pattern_sizes(q), est), swaps=False)["beam"] for q in qs}

    for rnd in range(a.rounds + 1):
        t_round = time.time()
        rec = {"round": rnd}
        # ---- 1 validation + guardrail + checkpoint
        model.eval()
        g = guardrail(model, loaders, dev)
        base_sub = base_sub or g["val_sub_loss"]
        save_epoch(model, run, rnd)
        cur = {**plan_all(vq), **plan_all(fvq)}
        base_plans = base_plans or dict(cur)
        n_exec = po.execute(ex, [(q, cur[q.key]) for q in vq + fvq], CAP_S, repeats=3)
        plans = {"round0": base_plans, "current": cur}
        rec["validation"] = {"kept": po.summarize([q.key for q in vq], plans, ex, ref="round0"),
                             "failed": po.summarize([q.key for q in fvq], plans, ex, ref="round0") if fvq else None}
        rec["guardrail"] = {k: g[k] for k in ("val_loss", "val_sub_loss")}
        log(f"[round {rnd}] guardrail val_loss {g['val_loss']:.4f} val_sub_loss {g['val_sub_loss']:.4f} "
            f"(x{g['val_sub_loss'] / base_sub:.3f}) | {n_exec} new validation executions")
        for blk, s in rec["validation"].items():
            if s:
                v, b = s["current"], s["round0"]
                log(f"  validation {blk}: geomean vs round 0 {v['geomean']:.4f}, total {v['total_s']} s (round 0 "
                    f"{b['total_s']} s), not bound {v['total_not_bound_s']} s ({b['total_not_bound_s']}), p99 "
                    f"{v['p99_ms']:.0f} ms ({b['p99_ms']:.0f}), timeouts {v['timeouts']} ({b['timeouts']}), "
                    f"better/worse 1.2x {v['better_1.2']}/{v['worse_1.2']}, changed {v['changed']}")
        if rnd == a.rounds:
            with open(run / "rounds.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            break

        # ---- 2 candidates on fresh training queries
        model.eval()
        t0 = time.time()
        K = [(q, po.plan_query(po.Ctx(q, po.pattern_sizes(q), est))) for q in kq[rnd * a.pool:(rnd + 1) * a.pool]]
        F = [(q, po.plan_query(po.Ctx(q, po.pattern_sizes(q), est))) for q in fq[rnd * a.pool_failed:(rnd + 1) * a.pool_failed]]
        if K:
            cut = np.quantile([math.log(max(p["est"], 1.0)) for _, p in K], 1 - a.train_share)
            K = [(q, p) for q, p in K if math.log(max(p["est"], 1.0)) >= cut]
        chosen, n_noise = [], 0
        for q, p in K + F:
            trees = [p["beam"]]
            if p["cands"]:
                trees.append(p["cands"][0]["tree"])
                rest = [d["tree"] for d in p["cands"][1:]]
                if rest:
                    trees.append(rng.choice(rest))
            nb = po.plan_query(NoisyCtx(q, po.pattern_sizes(q), est, a.noise, nrng), swaps=False)["beam"]
            if nb not in trees:
                trees.append(nb)
                n_noise += 1
            trees = list(dict.fromkeys(trees))
            if len(trees) > 1:
                chosen.append((q, trees))
        rec["candidates"] = {"queries": len(chosen), "plans": sum(len(t) for _, t in chosen), "noise_beam_new": n_noise,
                             "plan_s": round(time.time() - t0)}

        # ---- 3 execution and pairs
        t0 = time.time()
        po.execute(ex, [(q, trees[0]) for q, trees in chosen], CAP_S)
        by_to = {}
        for q, trees in chosen:
            ms, cens, _ = ex.time(q.key, trees[0])
            to = CAP_S if cens else float(pb.bucket(ms))
            for t in trees[1:]:
                by_to.setdefault(to, []).append((q, t))
        for to, items in sorted(by_to.items()):
            po.execute(ex, items, to)
        for attempt in range(2):                       # confirm fast pairs with 3-run medians
            more = []
            for q, trees in chosen:
                _, rep = latency_pairs({i: ex.runs(q.key, t) for i, t in enumerate(trees)})
                for i in rep:
                    n = len(ex.memo.get((q.key, trees[i]), []))
                    more += [(q, trees[i], k) for k in range(n, 3)]
            if not more:
                break
            ex.run(more, CAP_S)
        new, kinds = [], {"A": 0, "B": 0, "B'": 0}
        with open(run / "pairs.jsonl", "a") as f:
            for q, trees in chosen:
                runs = {i: ex.runs(q.key, t) for i, t in enumerate(trees)}
                pairs, _ = latency_pairs(runs)
                for i, j, w in pairs:
                    kinds["A" if not runs[j][1] else ("B" if runs[j][0][0] >= CAP_S else "B'")] += 1
                    f.write(json.dumps({"round": rnd, "key": q.key, "fast": trees[i], "slow": trees[j], "w": w,
                                        "fast_is_beam": i == 0, "slow_is_beam": j == 0}) + "\n")
                if pairs:
                    new.append(Entry(q, trees, pairs, q.key in failed_keys))
        n_pairs = sum(len(e.pairs) for e in new)
        rec["pairs"] = {"queries": len(new), "pairs": n_pairs, "kinds": kinds,
                        "beam_slow": sum(1 for e in new for i, j, _ in e.pairs if j == 0),
                        "beam_fast": sum(1 for e in new for i, j, _ in e.pairs if i == 0),
                        "counted_queries": sum(1 for q, _ in chosen if q.key in ex.counts), "exec_s": round(time.time() - t0)}
        log(f"[round {rnd}] candidates {rec['candidates']} | pairs {rec['pairs']}")

        # ---- 4 training
        model.eval()
        with torch.no_grad():                           # fresh pairs: accuracy before training on them
            accs = []
            for s in range(0, len(new), 32):
                _, _, _, acc, n = batch_losses(model, new[s:s + 32], ex.counts, dev, a.tau)
                if n:
                    accs.append((acc, n))
        rec["fresh_pair_acc"] = round(sum(x * n for x, n in accs) / max(sum(n for _, n in accs), 1), 4) if accs else None
        buffer += new
        for e in new:                                   # new queries enter at the largest priority so far
            e.quality = sum(w for _, _, w in e.pairs) / len(e.pairs)
            e.loss = max([b.loss for b in buffer if getattr(b, "loss", None) is not None], default=1.0)
        beta = a.per_beta + (1.0 - a.per_beta) * rnd / max(a.rounds - 1, 1)
        model.train()
        sums = {"l1": 0.0, "lat": 0.0, "acc": 0.0, "n": 0}
        t0 = time.time()
        n_steps = min(a.steps, math.ceil(a.passes * len(buffer) / a.batch))
        for step in range(n_steps):
            pr = np.array([e.quality * (e.loss + 0.01) ** a.per_alpha for e in buffer])
            pr /= pr.sum()
            idx = nrng.choice(len(buffer), size=min(a.batch, len(buffer)), replace=False, p=pr)
            batch = [buffer[i] for i in idx]
            iw = (len(buffer) * pr[idx]) ** -beta
            iw = (iw / ((len(buffer) * pr.min()) ** -beta)).tolist()      # normalised by the largest weight
            per_e = []
            l1s, n1, lat, acc, npair = batch_losses(model, batch, ex.counts, dev, a.tau, iw, per_e)
            for e, lv in zip(batch, per_e):
                if lv is not None:
                    e.loss = lv
            l1 = l1s / max(n1, 1)
            if replay_iter is not None:
                from src.datastructures.subquery_training import censored_l1
                from src.pretrain_procedure import _predict
                rb = next(replay_iter)
                l1 = (1 - a.replay) * l1 + a.replay * censored_l1(_predict(model, rb, dev), rb.y.to(dev).view(-1),
                                                                  rb.censor.to(dev).view(-1))
            if step % 25 == 0 and npair:
                g1, g2 = grad_norm(l1, params), grad_norm(lat, params)
                if a.alpha is None and g2 > 0:
                    target = a.lat_share / (1 - a.lat_share) * g1 / g2
                    alpha = target if alpha is None else 0.7 * alpha + 0.3 * target
                if step % 100 == 0:
                    log(f"  round {rnd} step {step}: L1 {float(l1):.4f} lat {float(lat):.4f} acc {acc:.3f} | grad L1 "
                        f"{g1:.3f} lat {g2:.3f} alpha {alpha:.3f} (share {alpha * g2 / max(g1 + alpha * g2, 1e-12):.2f})")
            reg = l2_sp(model, theta0)
            loss = l1 + (alpha or 0.0) * lat + a.l2sp * reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            sums["l1"] += float(l1)
            sums["lat"] += float(lat)
            sums["acc"] += acc if npair else 0.0
            sums["n"] += 1
        n = max(sums["n"], 1)
        pl = np.array([e.loss for e in buffer])
        rec["per"] = {"beta": round(beta, 3), "loss_median": round(float(np.median(pl)), 4),
                      "loss_p90": round(float(np.quantile(pl, 0.9)), 4)}
        rec["train"] = {"buffer_queries": len(buffer), "buffer_pairs": sum(len(e.pairs) for e in buffer),
                        "l1": round(sums["l1"] / n, 4), "lat": round(sums["lat"] / n, 4), "acc": round(sums["acc"] / n, 4),
                        "alpha": alpha, "train_s": round(time.time() - t0)}
        rec["round_s"] = round(time.time() - t_round)
        log(f"[round {rnd}] fresh pair accuracy {rec['fresh_pair_acc']} | train {rec['train']} | PER {rec['per']} | "
            f"{rec['round_s']} s")
        with open(run / "rounds.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
