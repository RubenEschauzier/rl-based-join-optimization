"""Ranking supervision from executed complete plans (paper/PLAN_LOSS_SPEC.md, Stage 2.2-2.3).

latency_pairs  ordered (fast, slow, weight) pairs of one query's executed plans, kept only when the
               latency difference is beyond jitter and scan dominance:
                 A  both finished: t_slow / t_fast >= 1.25 and t_slow - t_fast >= 30 ms; when t_slow < 0.2 s
                    both plans need >= 3 runs (their medians are compared), else the pair waits for repeats;
                    weight min(log(t_slow / max(t_fast, 1 ms)), 3)
                 B  slow timed out at the full cap (30 s), fast finished: weight 3
                 B' slow cut off at a shorter timeout b (a candidate run at about 2x the beam plan's time):
                    b is a lower bound on t_slow, so the pair needs b / t_fast >= 1.25 and b - t_fast >= 30 ms,
                    weight min(log(b / t_fast), 3)
pair_loss      label-smoothed pairwise logistic loss on the plans' log p_tau (soft_dp.plan_log_prob),
               weighted mean over the pairs.
"""
from __future__ import annotations

import math
from statistics import median

import torch
import torch.nn.functional as F

RATIO, GAP, CONFIRM_BELOW, CONFIRM_RUNS, MAX_WEIGHT, CAP = 1.25, 0.03, 0.2, 3, 3.0, 30.0


def latency_pairs(plans, cap=CAP):
    """plans: {plan id: (seconds [runs], timed_out)} of one query; for a timed-out plan the seconds are its
    timeout (empty: `cap`). Returns (pairs [(fast id, slow id, weight)], ids needing more runs to decide a pair)."""
    finished = {k: median(ts) for k, (ts, out) in plans.items() if not out and ts}
    timed_out = {k: max(ts) if ts else cap for k, (ts, out) in plans.items() if out}
    pairs, repeat = [], set()
    for f, tf in finished.items():
        for s, bound in timed_out.items():
            if bound >= cap:
                pairs.append((f, s, MAX_WEIGHT))
            elif bound >= tf * RATIO and bound - tf >= GAP:
                pairs.append((f, s, min(math.log(bound / max(tf, 1e-3)), MAX_WEIGHT)))
        for s, ts in finished.items():
            if s == f or ts < tf * RATIO or ts - tf < GAP:
                continue
            if ts < CONFIRM_BELOW and min(len(plans[f][0]), len(plans[s][0])) < CONFIRM_RUNS:
                repeat.update(k for k in (f, s) if len(plans[k][0]) < CONFIRM_RUNS)
                continue
            pairs.append((f, s, min(math.log(ts / max(tf, 1e-3)), MAX_WEIGHT)))
    return pairs, repeat


def pair_loss(log_p_fast: torch.Tensor, log_p_slow: torch.Tensor, weight: torch.Tensor, eps: float = 0.05):
    """sum w * [-(1 - eps) log sigmoid(d) - eps log sigmoid(-d)] / sum w, d = log p(fast) - log p(slow);
    weight None: the per-pair losses."""
    diff = log_p_fast - log_p_slow
    loss = -(1.0 - eps) * F.logsigmoid(diff) - eps * F.logsigmoid(-diff)
    if weight is None:                                              # the per-pair losses
        return loss
    return (weight * loss).sum() / weight.sum().clamp(min=1e-6)
