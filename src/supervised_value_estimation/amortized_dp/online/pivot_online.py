"""Online pivot-net training on uncapped YAGO (2026-12-06): learn from measured latency when to replace beam-8's plan by
one of its single swaps.

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.online.pivot_online --policy mlp|attn|hybrid \
        --endpoints <list> --epinet <epinet_best.pt> --epinet-cache <cache_val.pt> [options]

Per query (frozen uncapped backbone, epoch with the best val_loss): lazy point estimates, beam-8 on QLever's cost (YAGO
weights: out 1, lazy read 0.98 for >= 1M-row patterns, sort 0.33 n log2 n), its single swaps = the discarded children
along the winning path (4 per step) completed greedily in lockstep (fast_candidates.BatchedPlanner), at most 32 per
query (largest point gain first). Every backbone call also keeps the pooled states at depths 0 / 1 / 2 (the
"messages") and structured cardinality-epinet samples (per-pattern noise, std scaled to 90% coverage on validation
sub-queries) for the expected gain EG of a swap.
Policies (the pivot net predicts y = log(t_swap / t_beam); swap if the lowest prediction < -log 1.05):
  mlp     variant A of the attention ablation: MLP on 8 scalars + phi(U_alt) - phi(U_cur)
  attn    variant D: cross-attention of a scalar query over the messages of both subsets (depths 0-2), the query's
          pattern tokens (membership flags) and a context token, then set attention across the query's candidates
  hybrid  the fixed EG rule (max EG > 0, only on the 30% most expensive plans) until the MLP pivot net beats EG on
          held-out labels (AUC of "swap > 1.05x faster"), then the MLP (the epinet as zero-shot safety net, the
          latency-trained net as data accrue)
  ts      the attn net for validation, but exploration by Thompson sampling over the cardinality epinet: per query one
          structured sample k (a coherent world: the same per-pattern noise for every subset), explore the swap with
          the largest gain in that sample. The epinet is not updated from latency: this samples cardinality
          uncertainty, not the latency model's.
Missing-feature test (2026-12-07): --backbone-* / --plan-data plan with another backbone (GNCE + sub-queries) on its own
featurisation; --feat chooses what the pivot net sees: plan (its pattern features and messages = control), raw (our
featurisation's raw pattern features as pattern tokens: HLL + contextual, absent from the planning backbone), msgs
(raw + our backbone's messages of both subsets). Pattern sizes always from --data (exact counts). No failed training
queries then (not featurised for GNCE); without --epinet, EG = the point gain.
Rounds: fresh training queries (kept: the top half by estimated cost; failed: all); the beam-8 plan is executed (30 s),
then 2 swaps: the policy's pick (round 0 / no model: max point gain, hybrid: max EG) and one uniformly at random, at
clamp(2 x t_beam, 1, 30) s. Labels are censored: swap timed out -> lower bound; beam-8 timed out but the swap finished
-> upper bound (log(t_swap / 30 s)); both timed out -> no label. The net is refit from scratch on all labels each round.
Validation each round on fixed queries (same seed -> the same queries in every policy's run): kept val and failed val,
beam-8 / QLever native / EG@30% / learned (/ hybrid's deployed choice), 3 repeats (1 when the first times out).

Outputs (output_directory/pivot-online-<policy>-<time>/): args.json, exec.jsonl, labels.jsonl, rounds.jsonl,
val_decisions.jsonl, pivot-<round>.pt.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import src.supervised_value_estimation.amortized_dp.online.pivot_bandit as pb

pb.WSORT, pb.WREAD = 0.33, 0.98                     # YAGO fit (QLeverCost defaults), as headroom.py
EXACT, LOWER, UPPER = 0, 1, 2
CAP_S = 30.0
NATIVE = "native"
N_SCAL = 8
MAX_CANDS = 32
UNC = "statistics_based_yago_fast_uncapped"
BACKBONE_CFG = "experiments/model_configs/pretrain_model/t_cv_repr_exact_separate_head_own_embeddings_hll.yaml"
BACKBONE_RUN = (f"experiments/experiment_outputs/{UNC}/pretrained_models/pretrain_experiment_triple_conv_hll_contextual_"
                f"attention_subqueries_{UNC}.yaml-04-12-2026-18-33-01")


def norm(k):
    return " ".join(k.split())


# ------------------------------------------------------------------------------------------------- estimates
class Estimator:
    """Backbone estimates of subsets; with taps, also the per-depth pooled subset states (messages)."""

    def __init__(self, model, dev, taps):
        self.model, self.dev, self.taps = model, dev, taps
        self.layers = list(model.embedding_model.children())
        self.head = model.heads[model.head_types.index("cardinality")]

    @torch.no_grad()
    def run(self, data, masks, readout=None):
        from torch_geometric.nn.aggr import Aggregation
        from torch_geometric.nn.conv import MessagePassing
        from torch_geometric.utils import scatter
        from src.supervised_value_estimation.amortized_dp import soft_dp
        from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import subset_phi
        if not self.taps:
            phi, l = subset_phi(self.model, data, torch.tensor(masks), self.dev, readout=readout)
            return phi, l, None
        x, ei, ea, b = soft_dp.subset_batch(data, torch.tensor(masks), self.dev)
        taps, phi = [], None
        for c in self.layers:
            if isinstance(c, MessagePassing):
                if not taps:
                    taps.append(x)
                x = c(x, ei, ea)
                taps.append(x)
            elif isinstance(c, Aggregation):
                phi = c(x, b)
            else:
                x = c(x, b)
        l = self.head(phi).reshape(-1)
        m0, m1 = scatter(taps[0], b, 0, reduce="mean"), scatter(taps[1], b, 0, reduce="mean")
        return phi, l, (m0.half().cpu(), m1.half().cpu(), phi.half().cpu())


class Epi:
    """Structured cardinality-epinet samples (policies.EpiCtx): log1p rows = mean + std * per-pattern noise."""

    def __init__(self, path, dev, K=64):
        from src.supervised_value_estimation.amortized_dp.cardinality_epinet import CardinalityEpinet
        self.net = CardinalityEpinet.load(str(path), dev)
        self.dev, self.K, self.scale = dev, K, 1.0
        self.z = torch.randn(K, self.net.index_dim, device=dev, generator=torch.Generator(device=dev).manual_seed(0))

    @torch.no_grad()
    def calibrate(self, cache_path, n=40000):
        """Std scale for 90% coverage of mean +- 1.645 std on exact validation sub-queries (epinet_watdiv.metrics)."""
        d = torch.load(cache_path, weights_only=False, map_location="cpu")
        idx = torch.nonzero(d["censor"] == EXACT).squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:n]]
        z = torch.randn(256, self.net.index_dim, device=self.dev, generator=torch.Generator(device=self.dev).manual_seed(1))
        za = []
        for a in range(0, len(idx), 8192):
            i = idx[a:a + 8192]
            smp = self.net.sample(d["phi"][i].float().to(self.dev), d["base"][i].float().to(self.dev), z)
            t = torch.log1p(d["y"][i].float()).to(self.dev)
            za.append(((smp.mean(0) - t).abs() / smp.std(0).clamp(min=1e-6)).cpu())
        self.scale = float(np.quantile(torch.cat(za).numpy(), 0.9) / 1.645)
        return self.scale

    @torch.no_grad()
    def structured(self, phi, l, masks, eps):
        smp = self.net.sample(phi.float(), l.float(), self.z)                         # (K, M)
        mean = smp.mean(0)
        std = (self.scale * (smp - mean)).std(0)
        mean, std = mean.cpu().numpy(), std.cpu().numpy()
        out = np.empty((self.K, len(masks)))
        for j, m in enumerate(masks):
            bits = [p for p in range(eps.shape[1]) if m >> p & 1]
            out[:, j] = mean[j] + std[j] * eps[:, bits].sum(1) / math.sqrt(len(bits))
        return out


class Ctx:
    """One query for pivot_bandit's Planner / tree_cost, estimates fetched lazily (one backbone pass per call):
    P[m] point rows, R[m] = [point, K epinet samples] (or [point, point]), S[m] messages (with taps)."""

    def __init__(self, q, sizes, est, epi=None, readout=None):
        from src.supervised_value_estimation.amortized_dp.work_function import variable_masks
        self.key, self.n, self.nb, self.patterns = q.key, q.n, list(q.neighbour_masks), list(q.patterns)
        self.data, self.est, self.epi, self.readout = q.data, est, epi, readout
        self.vm = variable_masks(q.patterns)
        self.sizes = sizes
        self.full = (1 << q.n) - 1
        k1 = 1 + (epi.K if epi else 1)
        self.P = {1 << p: float(s) for p, s in enumerate(sizes)}
        self.R = {m: np.full(k1, v) for m, v in self.P.items()}
        self.S = {}
        self.eps = np.random.default_rng(zlib.crc32(q.key.encode())).standard_normal((epi.K, q.n)) if epi else None
        self.fetched = 0

    def fetch(self, masks):
        miss = list(dict.fromkeys(m for m in masks if m not in self.P))
        for a in range(0, len(miss), 8192):
            part = miss[a:a + 8192]
            phi, l, taps = self.est.run(self.data, part, self.readout)
            lp = l.float().cpu().numpy()
            smp = self.epi.structured(phi, l, part, self.eps) if self.epi else None
            for j, m in enumerate(part):
                s = np.concatenate([[lp[j]], smp[:, j]]) if smp is not None else np.array([lp[j], lp[j]])
                r = np.expm1(np.clip(s, 0.0, pb.MAX_LOG))
                self.P[m], self.R[m] = float(r[0]), r
                if taps is not None:
                    self.S[m] = (taps[0][j], taps[1][j], taps[2][j])
        self.fetched += len(miss)


def pattern_sizes(q):
    from src.supervised_value_estimation.amortized_dp import history_dp
    m1 = torch.tensor([1 << j for j in range(q.n)])
    return [int(round(float(x))) for x in history_dp.single_pattern_logcounts(q.data, m1).expm1()]


# ------------------------------------------------------------------------------------------------- planning
class BatchedPlanner(pb.Planner):
    """fast_candidates.BatchedPlanner: beam entries of a step expanded with one estimate call; children kept per state."""

    def __init__(self, c):
        super().__init__(c)
        self.kids, self.keep = {}, []

    def expand(self, states):
        todo = list({id(s): s for s in states if id(s) not in self.kids}.values())
        merges = {id(s): self.bushy.candidate_merges(s[1], self.c.nb) for s in todo}
        need = [x | y for ms in merges.values() for x, y in ms if (x | y) not in self.c.P]
        if need:
            self.c.fetch(need)
        for s in todo:
            self.kids[id(s)] = sorted(((self.merge(s, x, y), (x, y)) for x, y in merges[id(s)]), key=lambda t: t[0][0])
            self.keep.append(s)
        return [self.kids[id(s)] for s in states]

    def children(self, s):
        return self.expand([s])[0]

    def beam(self, width=8):
        root = self.start()
        beam = [(root, [], [root])]
        while len(beam[0][0][1]) > 1:
            cand = {}
            for (st, path, sts), ch in zip(beam, self.expand([b[0] for b in beam])):
                for child, mv in ch:
                    if child[1] not in cand or child[0] < cand[child[1]][0][0]:
                        cand[child[1]] = (child, path + [mv], sts + [child])
            beam = sorted(cand.values(), key=lambda t: t[0][0])[:width]
        return beam[0]

    def greedy_many(self, states):
        states = list(states)
        while True:
            live = [i for i, s in enumerate(states) if len(s[1]) > 1]
            if not live:
                return states
            for i, ch in zip(live, self.expand([states[i] for i in live])):
                states[i] = ch[0][0]


def plan_query(c, alt=4, goo=False, swaps=True):
    """-> {"beam": tree json, "est": estimated cost, "goo": tree json, "cands": [...] (point gain desc, <= MAX_CANDS)}."""
    from src.supervised_value_estimation.amortized_dp import bushy
    p = BatchedPlanner(c)
    final, path, states = p.beam()
    cur_tree = final[2][c.full]
    cur_t, cur_cost = json.dumps(bushy.canonical(cur_tree)), final[0]
    out = {"beam": cur_t, "est": cur_cost, "cands": []}
    if goo:
        out["goo"] = json.dumps(bushy.canonical(p.greedy(p.start())[2][c.full]))
    if not swaps:
        return out
    alts = []
    for step, (mv, s) in enumerate(zip(path, states)):
        ch = p.kids[id(s)]
        chosen = next(t for t in ch if set(t[1]) == set(mv))
        for a, amv in [t for t in ch if set(t[1]) != set(mv)][:alt]:
            alts.append((step, a, amv, chosen, s, len(ch)))
    done = p.greedy_many([a[1] for a in alts])
    steps = len(path)
    lcur = np.log(np.maximum(pb.tree_cost(c, cur_tree), 1.0))
    seen = set()
    for (step, a, amv, chosen, s, nch), d in zip(alts, done):
        tree = d[2][c.full]
        t = json.dumps(bushy.canonical(tree))
        if t == cur_t or t in seen:
            continue
        seen.add(t)
        u_alt, u_cur = amv[0] | amv[1], chosen[1][0] | chosen[1][1]
        gv = lcur - np.log(np.maximum(pb.tree_cost(c, tree), 1.0))                    # > 0: swap estimated cheaper
        scal = [float(gv[0]), step / max(1, steps - 1), steps, nch, math.log1p(c.P[u_cur]), math.log1p(c.P[u_alt]),
                math.log(max(a[0] - s[0], 1.0) / max(chosen[0][0] - s[0], 1.0)), math.log(max(cur_cost, 1.0))]
        cd = {"tree": t, "step": step, "scal": scal, "point": float(gv[0]),
              "eg": float(gv[1:].mean()) if c.epi else float(gv[0]), "m_alt": u_alt, "m_cur": u_cur,
              "gs": gv[1:].astype(np.float32) if c.epi else None}                  # per epinet sample (Thompson)
        if u_alt in c.S:
            cd["alt"], cd["cur"] = c.S[u_alt], c.S[u_cur]
        out["cands"].append(cd)
    out["cands"] = sorted(out["cands"], key=lambda d: -d["point"])[:MAX_CANDS]
    return out


# ------------------------------------------------------------------------------------------------- pivot nets
class MLPPivot(nn.Module):
    """A: MLP on scalars + phi(U_alt) - phi(U_cur)."""

    def __init__(self, dims):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_SCAL + dims[2], 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64),
                                 nn.ReLU(), nn.Linear(64, 1))

    def forward(self, b):
        return self.net(torch.cat([b["scal"], b["alt2"] - b["cur2"]], -1)).squeeze(-1)


class AttnPivot(nn.Module):
    """D: query = MLP(scalars); cross-attention over the candidate's messages (depths 0-2 of both subsets), the pattern
    tokens (membership 0..3) and a context token; set attention across the query's candidates."""

    def __init__(self, dims, d=32, heads=4):
        super().__init__()
        self.depths = [0, 1, 2]
        self.proj = nn.ModuleDict({str(k): nn.Linear(dims[k], d) for k in self.depths})
        self.kind = nn.Embedding(2 * 3 + 4 + 1, d)
        self.pat = nn.Linear(dims["pat"], d)
        self.ctx = nn.Linear(N_SCAL, d)
        self.q = nn.Sequential(nn.Linear(N_SCAL, d), nn.ReLU(), nn.Linear(d, d))
        self.ln_tok = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff1 = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln3, self.ln4 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff2 = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.out = nn.Linear(d, 1)

    def features(self, b):
        Q, K, _ = b["scal"].shape
        toks, kinds = [], []
        for side, base in (("alt", 0), ("cur", 3)):
            for k in self.depths:
                toks.append(self.proj[str(k)](b[f"{side}{k}"]))
                kinds.append(base + k)
        tok = torch.stack(toks, 2) + self.kind(torch.tensor(kinds, device=b["scal"].device))
        ctx = (self.ctx(b["scal"]) + self.kind.weight[10]).unsqueeze(2)
        pt = self.pat(b["pat"]).unsqueeze(1).expand(Q, K, -1, -1) + self.kind(6 + b["pin"])
        mem = self.ln_tok(torch.cat([tok, ctx, pt], 2)).reshape(Q * K, -1, tok.shape[-1])
        kpm = torch.cat([torch.zeros(Q, K, tok.shape[2] + 1, dtype=torch.bool, device=tok.device),
                         b["pmask"].unsqueeze(1).expand(Q, K, -1)], 2).reshape(Q * K, -1)
        qv = self.q(b["scal"]).reshape(Q * K, 1, -1)
        a, _ = self.cross(qv, mem, mem, key_padding_mask=kpm)
        h = self.ln1(qv + a)
        h = self.ln2(h + self.ff1(h)).reshape(Q, K, -1)
        a, _ = self.sa(h, h, h, key_padding_mask=b["cmask"])
        h = self.ln3(h + a)
        return self.ln4(h + self.ff2(h))

    def forward(self, b):
        return self.out(self.features(b)).squeeze(-1)


class EpiPivot(nn.Module):
    """Attn pivot net with an epinet (Osband et al. 2023, "Approximate Thompson Sampling via Epistemic Neural Networks"):
    f(x, z) = base(x) + learnable(sg(h), z) . z + prior_scale * prior(sg(h), z) . z, z ~ N(0, I_dz), h = the base's last
    hidden state per candidate, prior = a fixed random MLP. Mean over z = base(x)."""

    def __init__(self, dims, dz=8, hidden=64, prior_scale=1.0):
        super().__init__()
        self.base = AttnPivot(dims)
        d = self.base.out.in_features
        mk = lambda: nn.Sequential(nn.Linear(d + dz, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                   nn.Linear(hidden, dz))
        self.learn, self.prior = mk(), mk()
        for p in self.prior.parameters():
            p.requires_grad_(False)
        self.dz, self.prior_scale = dz, prior_scale

    def forward(self, b):
        return self.base(b)

    def sample(self, b, z):
        """z (M, Q, dz) -> f (M, Q, K), base (Q, K); one z per query = one coherent draw over its candidates."""
        h = self.base.features(b)
        mu = self.base.out(h).squeeze(-1)
        M, K = z.shape[0], h.shape[1]
        zz = z.unsqueeze(2).expand(-1, -1, K, -1)
        hz = torch.cat([h.detach().unsqueeze(0).expand(M, -1, -1, -1), zz], -1)
        e = ((self.learn(hz) + self.prior_scale * self.prior(hz)) * zz).sum(-1)
        return mu.unsqueeze(0) + e, mu


def censored_err(pred, y, cens):
    return torch.where(cens == LOWER, torch.relu(y - pred), torch.where(cens == UPPER, torch.relu(pred - y), pred - y))


def censored_huber_q(pred, y, cens, valid, delta=0.5):
    """Per-query mean censored Huber over the valid candidates (last axis)."""
    a = censored_err(pred, y, cens).abs()
    loss = torch.where(a < delta, 0.5 * a ** 2, delta * (a - 0.5 * delta))
    return (loss * valid).sum(-1) / valid.sum(-1).clamp(min=1)


def censored_huber(pred, y, cens, valid, delta=0.5):
    a = censored_err(pred, y, cens).abs()
    loss = torch.where(a < delta, 0.5 * a ** 2, delta * (a - 0.5 * delta))
    return (loss * valid).sum() / valid.sum().clamp(min=1)


def batchify(recs, dims, K=None, N=None, half=False):
    """Records [{"n", "patterns", "cands": [{scal, alt, cur, m_alt, m_cur, lab, y, cens}]}] -> padded CPU tensors
    (K, N: fixed padding, for a replay buffer; half: messages in float16)."""
    Q = len(recs)
    K = K or max(1, max(len(r["cands"]) for r in recs))
    N = N or max(r["n"] for r in recs)
    z = torch.zeros
    b = {"scal": z(Q, K, N_SCAL), "pat": z(Q, N, dims["pat"]), "pin": z(Q, K, N, dtype=torch.long),
         "pmask": torch.ones(Q, N, dtype=torch.bool), "cmask": torch.ones(Q, K, dtype=torch.bool),
         "lab": z(Q, K, dtype=torch.bool), "y": z(Q, K), "cens": z(Q, K, dtype=torch.long)}
    for side in ("alt", "cur"):
        for k in range(3):
            b[f"{side}{k}"] = z(Q, K, dims[k], dtype=torch.float16 if half else torch.float32)
    for i, r in enumerate(recs):
        n = r["n"]
        b["pat"][i, :n] = r["patterns"].float()
        b["pmask"][i, :n] = False
        for j, c in enumerate(r["cands"]):
            b["scal"][i, j] = torch.tensor(c["scal"])
            for side in ("alt", "cur"):
                for k in range(3):
                    b[f"{side}{k}"][i, j] = c[side][k].float()
            b["pin"][i, j, :n] = torch.tensor([((c["m_alt"] >> p) & 1) + 2 * ((c["m_cur"] >> p) & 1) for p in range(n)])
            b["cmask"][i, j] = False
            b["lab"][i, j] = bool(c.get("lab", False))
            b["y"][i, j], b["cens"][i, j] = float(c.get("y", 0.0)), int(c.get("cens", 0))
    return b


def fit_stats(b):
    valid = ~b["cmask"]
    ms = lambda x: (x.float().mean(0), x.float().std(0).clamp(min=1e-3))
    st = {"scal": ms(b["scal"][valid]), "pat": ms(b["pat"][~b["pmask"]])}
    for k in range(3):
        st[f"d{k}"] = ms(torch.cat([b[f"alt{k}"][valid], b[f"cur{k}"][valid]]))
    return st


def take(b, rows, st, dev):
    o = {k: (v[rows].to(dev).float() if v.is_floating_point() else v[rows].to(dev)) for k, v in b.items()}
    o["scal"] = (o["scal"] - st["scal"][0].to(dev)) / st["scal"][1].to(dev)
    o["pat"] = (o["pat"] - st["pat"][0].to(dev)) / st["pat"][1].to(dev)
    for side in ("alt", "cur"):
        for k in range(3):
            o[f"{side}{k}"] = (o[f"{side}{k}"] - st[f"d{k}"][0].to(dev)) / st[f"d{k}"][1].to(dev)
    return o


class PivotNet:
    def __init__(self, variant, dims, dev):
        self.variant, self.dims, self.dev = variant, dims, dev
        self.m, self.st = None, None

    def make(self):
        return (MLPPivot(self.dims) if self.variant == "mlp" else AttnPivot(self.dims)).to(self.dev)

    def fit(self, recs, seed, epochs=40, bs=32):
        recs = [r for r in recs if any(c.get("lab") for c in r["cands"])]
        torch.manual_seed(seed)
        b = batchify(recs, self.dims)
        st = fit_stats(b)
        m = self.make()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
        g = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            m.train()
            order = torch.randperm(len(recs), generator=g)
            for a in range(0, len(order), bs):
                o = take(b, order[a:a + bs], st, self.dev)
                loss = censored_huber(m(o), o["y"], o["cens"], (~o["cmask"] & o["lab"]).float())
                opt.zero_grad(), loss.backward(), opt.step()
        m.eval()
        self.m, self.st = m, st
        return self

    @torch.no_grad()
    def predict(self, recs, bs=64):
        """[record] -> [np.array of predictions per candidate]."""
        out = []
        for a in range(0, len(recs), bs):
            part = recs[a:a + bs]
            if not any(r["cands"] for r in part):
                out += [np.zeros(0)] * len(part)
                continue
            b = batchify(part, self.dims)
            p = self.m(take(b, torch.arange(len(part)), self.st, self.dev)).cpu().numpy()
            out += [p[i, :len(r["cands"])] for i, r in enumerate(part)]
        return out

    def save(self, path):
        torch.save({"variant": self.variant, "dims": self.dims, "state_dict": self.m.state_dict(), "stats": self.st}, path)


class PERPivot:
    """Continual EpiPivot trained from a prioritized replay buffer (Schaul et al. 2016, proportional variant): item =
    one query record (its candidates, labelled swaps); P(i) ~ p_i^alpha, importance weights (N P(i))^-beta normalised
    by the buffer's largest; new items at the current max priority; p_i = mean |censored error| of the base prediction
    over the query's labels + eps. The loss averages over n_z epinet indices. Input statistics fixed after the first add."""

    def __init__(self, dims, dev, K, N, alpha=0.6, eps=1e-3, lr=1e-3, dz=8, n_z=8, prior_scale=1.0, seed=0):
        torch.manual_seed(seed)
        self.dims, self.dev, self.K, self.N = dims, dev, K, N
        self.alpha, self.eps, self.dz, self.n_z = alpha, eps, dz, n_z
        self.m = EpiPivot(dims, dz, prior_scale=prior_scale).to(dev)
        self.opt = torch.optim.AdamW([p for p in self.m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
        self.b, self.st, self.prio = None, None, np.zeros(0)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.scale = 1.0                             # epinet spread scale (calibrate)
        self.m.eval()

    def __len__(self):
        return len(self.prio)

    def add(self, recs):
        recs = [r for r in recs if any(c.get("lab") for c in r["cands"])]
        if not recs:
            return 0
        nb = batchify(recs, self.dims, K=self.K, N=self.N, half=True)
        if self.st is None:
            self.st = fit_stats(nb)
        self.b = nb if self.b is None else {k: torch.cat([self.b[k], nb[k]]) for k in nb}
        pmax = float(self.prio.max()) if len(self.prio) else 1.0
        self.prio = np.concatenate([self.prio, np.full(len(recs), pmax)])
        return len(recs)

    def train(self, updates, beta, bs=32):
        n = len(self.prio)
        if n == 0:
            return None
        self.m.train()
        losses = []
        for _ in range(updates):
            P = self.prio ** self.alpha
            P = P / P.sum()
            idx = self.rng.choice(n, size=min(bs, n), p=P)
            w = (n * P[idx]) ** -beta / (n * P.min()) ** -beta
            o = take(self.b, torch.from_numpy(idx), self.st, self.dev)
            valid = (~o["cmask"] & o["lab"]).float()
            z = torch.randn(self.n_z, len(idx), self.dz, device=self.dev, generator=self.gen)
            f, mu = self.m.sample(o, z)
            lq = censored_huber_q(f, o["y"], o["cens"], valid).mean(0)
            loss = (torch.as_tensor(w, device=self.dev, dtype=torch.float32) * lq).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            with torch.no_grad():
                err = censored_err(mu, o["y"], o["cens"]).abs()
                pr = (err * valid).sum(1) / valid.sum(1).clamp(min=1)
            self.prio[idx] = pr.cpu().numpy() + self.eps
            losses.append(float(loss))
        self.m.eval()
        return float(np.mean(losses))

    @torch.no_grad()
    def _run(self, recs, ts, bs=64):
        out = []
        for a in range(0, len(recs), bs):
            part = recs[a:a + bs]
            if not any(r["cands"] for r in part):
                out += [np.zeros(0)] * len(part)
                continue
            o = take(batchify(part, self.dims), torch.arange(len(part)), self.st, self.dev)
            if ts:
                z = torch.randn(1, len(part), self.dz, device=self.dev, generator=self.gen)
                f, mu = self.m.sample(o, z)
                p = mu + self.scale * (f[0] - mu)
            else:
                p = self.m(o)
            p = p.cpu().numpy()
            out += [p[i, :len(r["cands"])] for i, r in enumerate(part)]
        return out

    @torch.no_grad()
    def calibrate(self, recs, n=128, cov=0.9, bs=64):
        """Spread scale s for `cov` coverage of mean +- z_cov * s * std (std over n epinet indices) on the exact labels of
        held-out records, as the cardinality epinet's post-hoc calibration. -> (raw coverage at s = 1, s)."""
        zq = {0.9: 1.645, 0.8: 1.2816, 0.95: 1.96}[cov]
        zs = []
        for a in range(0, len(recs), bs):
            part = [r for r in recs[a:a + bs] if r["cands"]]
            if not part:
                continue
            o = take(batchify(part, self.dims), torch.arange(len(part)), self.st, self.dev)
            z = torch.randn(n, len(part), self.dz, device=self.dev, generator=self.gen)
            f, mu = self.m.sample(o, z)
            sd = f.std(0).clamp(min=1e-6)
            m = (~o["cmask"] & o["lab"] & (o["cens"] == EXACT))
            zs.append(((o["y"] - mu).abs() / sd)[m].cpu())
        if not zs or sum(len(x) for x in zs) < 20:
            return None, self.scale
        zs = torch.cat(zs).numpy()
        self.scale = float(np.quantile(zs, cov) / zq)
        return float(np.mean(zs <= zq)), self.scale

    def predict(self, recs):
        """Base (= mean over z) predictions, as PivotNet.predict."""
        return self._run(recs, False)

    def predict_ts(self, recs):
        """One epinet draw per query (approximate Thompson sample)."""
        return self._run(recs, True)

    def save(self, path):
        torch.save({"variant": "per-epi-attn", "dims": self.dims, "state_dict": self.m.state_dict(), "stats": self.st,
                    "prio": self.prio}, path)


def heldout_eval(te, ph, margin):
    """AUC of "swap > margin faster" for the net / EG / point gain, and the net's censored Huber loss, on labelled
    candidates of held-out records."""
    from sklearn.metrics import roc_auc_score
    lab, s_net, s_eg, s_pt, sq, n = [], [], [], [], 0.0, 0
    for r, pr in zip(te, ph):
        for cd, v in zip(r["cands"], pr):
            if cd.get("lab"):
                lab.append(cd["y"] < -margin and cd["cens"] != LOWER)
                s_net.append(-float(v)), s_pt.append(cd["scal"][0]), s_eg.append(cd["eg"])
                e = float(censored_err(torch.tensor(float(v)), torch.tensor(float(cd["y"])), torch.tensor(cd["cens"])).abs())
                sq += 0.5 * e * e if e < 0.5 else 0.5 * (e - 0.25)
                n += 1
    if not 0 < sum(lab) < len(lab):
        return None
    return {"n": len(lab), "auc_net": round(roc_auc_score(lab, s_net), 4), "auc_eg": round(roc_auc_score(lab, s_eg), 4),
            "auc_point": round(roc_auc_score(lab, s_pt), 4), "loss": round(sq / n, 4)}


def record(q, plan, labels=None):
    """A training / decision record of a query: the candidates (messages kept) with their labels."""
    labels = labels or {}
    cands = []
    for d in plan["cands"]:
        c = {k: d[k] for k in ("tree", "scal", "alt", "cur", "m_alt", "m_cur", "eg")}
        if d["tree"] in labels:
            c["lab"], c["y"], c["cens"] = True, labels[d["tree"]][0], labels[d["tree"]][1]
        cands.append(c)
    return {"key": q.key, "n": q.n, "patterns": getattr(q, "tok", q).data.edge_attr[0::2].half().cpu(), "cands": cands}


# ------------------------------------------------------------------------------------------------- execution
class Executor(pb.Executor):
    """pivot_bandit.Executor plus QLever's own plan (tree == "native": the flat query)."""

    def run(self, jobs, timeout):
        from src.supervised_value_estimation.amortized_dp import bushy
        from src.supervised_value_estimation.amortized_dp.online.evaluate_planners import run_on_endpoints
        from src.supervised_value_estimation.amortized_dp.online.runtime_tree import bushy_sparql
        todo = []
        for c, t, rep in jobs:
            have = [r for r in self.memo.get((c.key, t), []) if r["repeat"] == rep]
            if have and (not have[0]["censored"] or have[0]["timeout"] >= timeout):
                continue
            sparql = ("SELECT * WHERE {\n" + "\n".join(f"  {p}" for p in c.patterns) + "\n}" if t == NATIVE
                      else bushy_sparql(bushy.from_json(json.loads(t)), c.patterns))
            todo.append(((c.key, t, rep), sparql))
        todo = list({(k, t, r): s for (k, t, r), s in todo}.items())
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


def execute(ex, items, timeout, repeats=1):
    """items [(ctx-like, tree)]: repeat 0 for all; repeats 1.. only where repeat 0 finished."""
    n = ex.run([(c, t, 0) for c, t in items], timeout)
    if repeats > 1:
        more = []
        for c, t in items:
            r = ex.time(c.key, t)
            if r is not None and not r[1]:
                more += [(c, t, k) for k in range(1, repeats)]
        n += ex.run(more, timeout)
    return n


def ms_of(ex, key, t):
    """(ms, censored); a missing or censored run counts at its timeout."""
    r = ex.time(key, t)
    if r is None:
        return CAP_S * 1e3, True
    return max(r[0], 1.0), bool(r[1])


def summarize(keys, plans, ex, ref="beam-8"):
    """Per policy over `keys`: geomean vs ref, total, total without result-bound queries, timeouts, p95 / p99, tail."""
    T = {p: np.array([ms_of(ex, k, plans[p][k])[0] for k in keys]) for p in plans}
    C = {p: np.array([ms_of(ex, k, plans[p][k])[1] for k in keys]) for p in plans}
    bound = np.all(np.stack([C[p] for p in plans]), 0) if keys else np.zeros(0, bool)
    rr = T[ref]
    tail = rr >= 100
    out = {}
    for p in plans:
        tt = T[p]
        out[p] = {"geomean": round(float(np.exp(np.mean(np.log(tt / rr)))), 4), "total_s": round(tt.sum() / 1e3, 1),
                  "total_not_bound_s": round(tt[~bound].sum() / 1e3, 1), "timeouts": int(C[p].sum()),
                  "p95_ms": round(float(np.quantile(tt, .95)), 1), "p99_ms": round(float(np.quantile(tt, .99)), 1),
                  "tail_total_s": round(tt[tail].sum() / 1e3, 1),
                  "better_1.2": round(float(np.mean(rr / tt > 1.2)), 4), "worse_1.2": round(float(np.mean(tt / rr > 1.2)), 4),
                  "changed": int(sum(plans[p][k] != plans[ref][k] for k in keys))}
    out["_"] = {"queries": len(keys), "bound": int(bound.sum()), "tail_queries": int(tail.sum())}
    return out


# ------------------------------------------------------------------------------------------------- main
def load_queries(directory, n, rng, exclude=()):
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_split
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import Query
    ds = load_split(directory)
    idx = [i for i in range(len(ds))]
    rng.shuffle(idx)
    out, ex = [], set(exclude)
    for i in idx:
        if len(out) >= n:
            break
        q = Query(ds[i].clone())                # clone: ds[i] holds views into the whole collated split
        if q.key not in ex:
            out.append(q)
    del ds
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    return out


def load_pairs(plan_dir, feat_dir, n, rng, exclude=()):
    """Queries sampled from plan_dir's split, each with .feat = the same query in feat_dir's featurisation (itself
    when the directories are equal); queries missing there or with another pattern order are dropped."""
    from src.supervised_value_estimation.amortized_dp.bushy_train import load_split
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import Query
    if n == 0:
        return []
    qs = load_queries(plan_dir, n, rng, exclude)
    if plan_dir == feat_dir or n == 0:
        for q in qs:
            q.feat = q
        return qs
    want = {q.key for q in qs}
    ds, got = load_split(feat_dir), {}
    for i in range(len(ds)):
        k = norm(ds[i].query)
        if k in want:
            got[k] = Query(ds[i].clone())
    del ds
    gc.collect()
    out = []
    for q in qs:
        f = got.get(q.key)
        if f is not None and f.patterns == q.patterns:
            q.feat = f
            out.append(q)
    return out


def retap(plan, qf, est_f):
    """Replace the candidates' messages by est_f's (another backbone on qf's featurisation)."""
    ms = list(dict.fromkeys(m for d in plan["cands"] for m in (d["m_alt"], d["m_cur"])))
    if not ms:
        return plan
    _, _, taps = est_f.run(qf.data, ms)
    S = {m: (taps[0][j], taps[1][j], taps[2][j]) for j, m in enumerate(ms)}
    for d in plan["cands"]:
        d["alt"], d["cur"] = S[d["m_alt"]], S[d["m_cur"]]
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["mlp", "attn", "hybrid", "ts", "per"], required=True)
    ap.add_argument("--updates", type=int, default=1000, help="per: prioritized minibatch updates per round")
    ap.add_argument("--per-alpha", type=float, default=0.6)
    ap.add_argument("--per-beta0", type=float, default=0.4, help="per: IS exponent, annealed linearly to 1")
    ap.add_argument("--dz", type=int, default=8, help="per: epinet index dimension")
    ap.add_argument("--n-z", type=int, default=64, help="per: epinet indices per minibatch (k ~ 0.8/sqrt(n_z) + 0.08)")
    ap.add_argument("--prior-scale", type=float, default=1.0, help="per: epinet prior scale")
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--data", default=f"data/generated_queries/{UNC}/hll_contextual_attention")
    ap.add_argument("--failed-data", default=f"data/generated_queries/{UNC}_failed/hll_contextual_attention")
    ap.add_argument("--backbone-config", default=BACKBONE_CFG)
    ap.add_argument("--backbone-run", default=BACKBONE_RUN)
    ap.add_argument("--epinet", default=None, help="cardinality epinet (needed by ts / per / hybrid's EG)")
    ap.add_argument("--epinet-cache", default=None, help="the epinet run's cache_val.pt (std calibration)")
    ap.add_argument("--plan-data", default=None, help="planning backbone's featurisation (default --data)")
    ap.add_argument("--plan-failed-data", default=None, help="(default --failed-data)")
    ap.add_argument("--feat", choices=["plan", "raw", "msgs"], default="plan",
                    help="pivot net inputs: plan = planning backbone's; raw = --data's pattern features; msgs = raw "
                         "+ messages of --feat-backbone-* on --data")
    ap.add_argument("--feat-backbone-config", default=BACKBONE_CFG)
    ap.add_argument("--feat-backbone-run", default=BACKBONE_RUN)
    ap.add_argument("--tag", default="", help="run directory suffix")
    ap.add_argument("--output-directory", default=f"experiments/experiment_outputs/{UNC}/pivot_online")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--pool", type=int, default=1500, help="fresh kept training queries per round")
    ap.add_argument("--pool-failed", type=int, default=200, help="fresh failed training queries per round")
    ap.add_argument("--train-trigger", type=float, default=0.5, help="share of the kept pool (by estimated cost) explored")
    ap.add_argument("--trigger", type=float, default=0.3, help="EG rule's trigger share")
    ap.add_argument("--margin", type=float, default=math.log(1.05))
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--val-failed", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0, help="query sampling (keep equal across policies)")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone
    from sklearn.metrics import roc_auc_score

    torch.set_num_threads(args.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_directory) / f"pivot-online-{args.policy}{args.tag}-{datetime.now().strftime('%d-%m-%Y-%H-%M-%S')}"
    out.mkdir(parents=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    log = lambda s: print(f"[{datetime.now().strftime('%H:%M:%S')}] {s}", flush=True)
    log(f"Run directory: {out} | policy {args.policy} | device {dev} | {len(args.endpoints.split(','))} endpoints")
    model, epoch = load_backbone(args.backbone_config, args.backbone_run, "val_loss", dev)
    est = Estimator(model, dev, taps=True)
    epi = None
    if args.epinet:
        epi = Epi(args.epinet, dev)
        log(f"epinet std scale for 90% coverage {epi.calibrate(args.epinet_cache):.3f}")
    elif args.policy in ("ts", "per", "hybrid"):
        raise SystemExit(f"--policy {args.policy} needs --epinet")
    est_f = None
    if args.feat == "msgs":
        fm, fe = load_backbone(args.feat_backbone_config, args.feat_backbone_run, "val_loss", dev)
        est_f = Estimator(fm, dev, taps=True)
        log(f"feature backbone epoch {fe}")
    pd_, pfd = args.plan_data or args.data, args.plan_failed_data or args.failed_data
    if args.feat != "plan" and pd_ == args.data:
        raise SystemExit("--feat raw / msgs needs --plan-data (another featurisation than --data)")
    log(f"backbone epoch {epoch} ({args.backbone_run}); planning data {pd_}; pivot features {args.feat}")
    ex = Executor(out / "exec.jsonl", args.endpoints.split(","))
    rng = random.Random(args.seed)
    vq = load_pairs(f"{pd_}/dataset_val", f"{args.data}/dataset_val", args.val, rng)
    fvq = load_pairs(f"{pfd}/dataset_val", f"{args.failed_data}/dataset_val", args.val_failed, rng)
    kq = load_pairs(f"{pd_}/dataset_train", f"{args.data}/dataset_train", args.pool * args.rounds, rng)
    fq = load_pairs(f"{pfd}/dataset_train", f"{args.failed_data}/dataset_train", args.pool_failed * args.rounds, rng)
    for q in vq + fvq + kq + fq:                     # pattern tokens of the pivot net
        q.tok = q.feat if args.feat != "plan" else q
    json.dump({"val": [q.key for q in vq], "val_failed": [q.key for q in fvq]}, open(out / "val_queries.json", "w"))
    log(f"queries: val {len(vq)}, val failed {len(fvq)}, train {len(kq)}, train failed {len(fq)}")

    def prepare(qs):
        t0, res = time.perf_counter(), {}
        for q in qs:
            p = plan_query(Ctx(q, pattern_sizes(q.feat), est, epi))                # the context is dropped (memory)
            res[q.key] = (q, retap(p, q.feat, est_f) if est_f is not None else p)
        return res, (time.perf_counter() - t0) / max(1, len(qs))

    # tapped estimates equal subset_phi's (as pivot_attn.build)
    from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import subset_phi
    diffs = []
    for q in vq[:20]:
        c = Ctx(q, pattern_sizes(q.feat), est, None)
        plan_query(c, swaps=False)
        ms = [m for m in c.S][:32]
        with torch.no_grad():
            _, lref = subset_phi(model, q.data, torch.tensor(ms), dev)
        diffs.append(float(np.max(np.abs(np.log1p([c.P[m] for m in ms]) - np.clip(lref.float().cpu().numpy(), 0, pb.MAX_LOG)))))
    log(f"tapped vs subset_phi log rows: max |diff| {max(diffs):.2e}")

    V, tv = prepare(vq)
    FV, tf = prepare(fvq)
    dims = None
    for P in (V, FV):
        for c, p in P.values():
            if p["cands"]:
                d = p["cands"][0]
                dims = {0: d["alt"][0].shape[0], 1: d["alt"][1].shape[0], 2: d["alt"][2].shape[0],
                        "pat": c.tok.data.edge_attr.shape[1]}
                break
        if dims:
            break
    log(f"validation planned: {tv * 1e3:.0f} ms/query (kept), {tf * 1e3:.0f} ms/query (failed); message dims {dims}")
    thr = float(np.quantile([math.log(max(p["est"], 1.0)) for _, p in V.values()], 1 - args.trigger))
    vrec = {k: record(c, p) for P in (V, FV) for k, (c, p) in P.items()}

    def eg_pick(p, use_trigger=True):
        if not p["cands"] or (use_trigger and math.log(max(p["est"], 1.0)) < thr):
            return p["beam"]
        d = max(p["cands"], key=lambda d: d["eg"])
        return d["tree"] if d["eg"] > 0 else p["beam"]

    def learned_pick(p, pred):
        if not p["cands"] or len(pred) == 0:
            return p["beam"]
        j = int(np.argmin(pred))
        return p["cands"][j]["tree"] if pred[j] < -args.margin else p["beam"]

    net_variant = "attn" if args.policy in ("attn", "ts") else "mlp"
    rng_ts = random.Random(args.seed + 1)            # Thompson draws (separate from query sampling)
    net, deployed = None, ("EG@30%" if args.policy == "hybrid" else "learned")
    agent, held, ys_all = None, [], []                # per: replay agent, held-out records, all (y, censoring)
    n_max = max(q.n for qs in (vq, fvq, kq, fq) for q in qs)
    recs, n_labels = [], 0
    for rnd in range(args.rounds + 1):
        rec = {"round": rnd, "deployed": deployed if net is not None or args.policy == "hybrid" else "beam-8"}
        t_round = time.perf_counter()
        # ---- validation
        plans = {"beam-8": {}, NATIVE: {}, "EG@30%": {}}
        if net is not None:
            plans["learned"] = {}
            if args.policy == "hybrid":
                plans["hybrid"] = {}
        for P in (V, FV):
            keys = list(P)
            preds = net.predict([vrec[k] for k in keys]) if net is not None else None
            for i, k in enumerate(keys):
                p = P[k][1]
                plans["beam-8"][k], plans[NATIVE][k], plans["EG@30%"][k] = p["beam"], NATIVE, eg_pick(p)
                if net is not None:
                    plans["learned"][k] = learned_pick(p, preds[i])
                    if args.policy == "hybrid":
                        plans["hybrid"][k] = plans["learned"][k] if deployed == "learned" else plans["EG@30%"][k]
        items = list(dict.fromkeys((k, plans[pol][k]) for pol in plans for P in (V, FV) for k in P))
        ctx_of = {k: c for P in (V, FV) for k, (c, _) in P.items()}
        n_exec = execute(ex, [(ctx_of[k], t) for k, t in items], CAP_S, repeats=3)
        rec["validation"] = {"kept": summarize(list(V), plans, ex), "failed": summarize(list(FV), plans, ex)}
        with open(out / "val_decisions.jsonl", "a") as f:
            f.write(json.dumps({"round": rnd, "plans": {p: v for p, v in plans.items() if p != NATIVE}}) + "\n")
        for blk, s in rec["validation"].items():
            log(f"[round {rnd} validation {blk}] ({n_exec} new executions; {s['_']}) " + " | ".join(
                f"{p}: geomean {v['geomean']:.3f}, total {v['total_s']} s (not bound {v['total_not_bound_s']}), "
                f"tail {v['tail_total_s']} s, p99 {v['p99_ms']:.0f}, timeouts {v['timeouts']}, changed {v['changed']}"
                for p, v in s.items() if p != "_"))
        if rnd == args.rounds:
            rec["round_s"] = round(time.perf_counter() - t_round)
            with open(out / "rounds.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            break

        # ---- exploration on fresh training queries
        K, tk = prepare(kq[rnd * args.pool:(rnd + 1) * args.pool])
        F, tfl = prepare(fq[rnd * args.pool_failed:(rnd + 1) * args.pool_failed])
        cut = math.inf
        if K:
            cut = np.quantile([math.log(max(p["est"], 1.0)) for _, p in K.values()], 1 - args.train_trigger)
        chosen = [(c, p) for c, p in K.values() if math.log(max(p["est"], 1.0)) >= cut and p["cands"]]
        chosen += [(c, p) for c, p in F.values() if p["cands"]]
        rec["prepare_ms_per_query"] = {"kept": round(tk * 1e3), "failed": round(tfl * 1e3)}
        execute(ex, [(c, p["beam"]) for c, p in chosen], CAP_S)
        use_net = net is not None and args.policy != "ts" and (args.policy != "hybrid" or deployed == "learned")
        preds = None
        if use_net:                                  # per: one epinet draw per query (approximate Thompson sampling)
            rc = [record(c, p) for c, p in chosen]
            preds = net.predict_ts(rc) if args.policy == "per" else net.predict(rc)
            del rc
        picks = []
        for i, (c, p) in enumerate(chosen):
            cands = p["cands"]
            if args.policy == "ts":                  # one epinet sample per query = one coherent world; act greedily in it
                k = rng_ts.randrange(len(cands[0]["gs"]))
                first = max(range(len(cands)), key=lambda j: cands[j]["gs"][k])
            elif use_net:
                first = int(np.argmin(preds[i]))
            elif args.policy == "hybrid":
                first = max(range(len(cands)), key=lambda j: cands[j]["eg"])
            else:
                first = max(range(len(cands)), key=lambda j: cands[j]["point"])
            sel = [first] + rng.sample([j for j in range(len(cands)) if j != first], min(1, len(cands) - 1))
            tcur, ccur = ms_of(ex, c.key, p["beam"])
            to = CAP_S if ccur else float(pb.bucket(tcur))
            picks += [(c, p, j, tcur, ccur, to) for j in sel]
        by_to, n_swaps = {}, 0
        for c, p, j, tcur, ccur, to in picks:
            by_to.setdefault(to, []).append((c, p["cands"][j]["tree"]))
        for to, items in sorted(by_to.items()):
            n_swaps += execute(ex, items, to)
        labels, kinds = {}, {"exact": 0, "lower": 0, "upper": 0, "none": 0}
        with open(out / "labels.jsonl", "a") as f:
            seen_q = set()
            for c, p, j, tcur, ccur, to in picks:
                t = p["cands"][j]["tree"]
                pick = "random" if c.key in seen_q else "policy"
                seen_q.add(c.key)
                ta, ca = ms_of(ex, c.key, t)
                if ccur and ca:
                    kinds["none"] += 1
                    continue
                cz = UPPER if ccur else (LOWER if ca else EXACT)
                y = math.log(ta / tcur)
                kinds[["exact", "lower", "upper"][cz]] += 1
                labels.setdefault(c.key, {})[t] = (y, cz)
                f.write(json.dumps({"round": rnd, "key": c.key, "tree": t, "y": y, "censored": cz,
                                    "eg": p["cands"][j]["eg"], "point": p["cands"][j]["point"],
                                    "step": p["cands"][j]["step"], "failed": c.key in F, "pick": pick}) + "\n")
        new_recs = [record(c, p, labels[c.key]) for c, p in chosen if c.key in labels]
        if args.policy != "per":
            recs += new_recs
        del K, F
        gc.collect()
        new = sum(len(v) for v in labels.values())
        n_labels += new
        ys_all += [(y, cz) for v in labels.values() for y, cz in v.values()]
        rec.update({"explored_queries": len(chosen), "labels_new": new, "labels": n_labels, "label_kinds": kinds,
                    "swap_executions": n_swaps,
                    "faster_1.2x": round(float(np.mean([y < -math.log(1.2) and c != LOWER for y, c in ys_all])), 4)
                    if ys_all else None})
        heldout_metrics = lambda te, ph: heldout_eval(te, ph, args.margin)

        if args.policy == "per":
            # ---- continual: new records into the prioritized buffer (held-out 10% of the queries stay out), updates
            hold = [zlib.crc32(r["key"].encode()) % 10 == 0 for r in new_recs]
            if agent is None:
                agent = PERPivot(dims, dev, MAX_CANDS, n_max, alpha=args.per_alpha, dz=args.dz, n_z=args.n_z,
                                 prior_scale=args.prior_scale, seed=args.seed)
            agent.add([r for r, h in zip(new_recs, hold) if not h])
            held += [r for r, h in zip(new_recs, hold) if h]
            beta = args.per_beta0 + (1 - args.per_beta0) * min(1.0, rnd / max(1, args.rounds - 1))
            t_fit = time.perf_counter()
            rec["train_loss"] = agent.train(args.updates, beta)
            rec.update({"buffer": len(agent), "beta": round(beta, 3), "fit_s": round(time.perf_counter() - t_fit, 1),
                        "priority_q": [round(float(x), 4) for x in np.quantile(agent.prio, [.1, .5, .9, .99])]})
            if len(held) > 20 and len(agent):
                h = heldout_metrics(held, agent.predict(held))
                if h:
                    rec["heldout"] = h
                raw, s = agent.calibrate(held)
                rec["epinet"] = {"coverage90_raw": None if raw is None else round(raw, 4), "scale": round(s, 4)}
            net = agent
            net.save(out / f"pivot-{rnd}.pt")
        else:
            # ---- refit from scratch; held-out check (10% of the queries)
            hold = [zlib.crc32(r["key"].encode()) % 10 == 0 for r in recs]
            tr = [r for r, h in zip(recs, hold) if not h]
            te = [r for r, h in zip(recs, hold) if h]
            if len(te) > 20 and len(tr) > 50:
                hnet = PivotNet(net_variant, dims, dev).fit(tr, args.seed + rnd, args.epochs)
                h = heldout_metrics(te, hnet.predict(te))
                if h:
                    rec["heldout"] = h
            net = PivotNet(net_variant, dims, dev).fit(recs, args.seed + rnd, args.epochs)
            net.save(out / f"pivot-{rnd}.pt")
        del new_recs
        if args.policy == "hybrid":
            h = rec.get("heldout")
            deployed = "learned" if h and h["auc_net"] > h["auc_eg"] else "EG@30%"
            rec["next_deployed"] = deployed
        rec["round_s"] = round(time.perf_counter() - t_round)
        log(f"[round {rnd}] explored {len(chosen)} queries, {new} new labels ({n_labels} total; {kinds}; {n_swaps} swap "
            f"executions), faster>1.2x {rec['faster_1.2x']} | held-out {rec.get('heldout')} | "
            + (f"train loss {rec['train_loss']:.4f}, epinet {rec.get('epinet')}, buffer {rec['buffer']}, beta {rec['beta']}, priority q10/50/90/99 "
               f"{rec['priority_q']}, fit {rec['fit_s']} s | " if args.policy == "per" else "") +
            f"{'next: ' + deployed + ' | ' if args.policy == 'hybrid' else ''}{rec['round_s']} s")
        with open(out / "rounds.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
