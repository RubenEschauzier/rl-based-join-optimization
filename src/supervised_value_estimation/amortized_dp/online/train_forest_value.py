"""Online training of the forest value planner (forest_value.py) and the cardinality model together, with true counts.

    python -m src.supervised_value_estimation.amortized_dp.online.train_forest_value --config-name forest_value_mixed_yago_v2.yaml

The planner is a beam over forests ranked by log(cost so far + V(F)), with the cardinality model's per-subset
estimates bounded by the components already built (forest_value.py's module text). It starts from the pretrained
cardinality model and an untrained planner (W = 0, gate ~ off): round 0 is the estimator beam with the hard degree
bound. Each ROUND, as train_plan_loss:
  1. take `queries_per_round` training queries (a share `revisit_fraction` already seen, re-planned);
  2. plan each with the current model: the beam of width `deployed_width` (all its final trees with
     `count_beam_alternatives`) and `explore_plans` beams with N(0, explore_sigma) noise on the scores; with
     forest.count_candidates also the result of every candidate merge along the deployed plan (all beams of a
     query run as one batch, fv.beam_plans);
  3. COUNT the new subsets on QLever (a failed count costs the query's failed-count bound, 2 x its largest count),
     streamed: each query's subsets are counted while the next queries are planned (CountStream, in its own
     process: CountProcess);
  4. train on the most recent `replay_queries` counted queries (up to forest.max_plans_per_query counted plans each):
         l1_weight * L1(l) + forest.bound_l1_weight * L1(l'') + forest.value_weight * |V - log G|
         + plan_weight * per-step plan regret + forest.consistency_weight * |V - min Q^|   (forest_value.losses)
     with gradients into the backbone (online.lr) and the planner (forest.lr). The plan regret is off for the first
     forest.plan_warmup_rounds rounds: the untrained V would otherwise push the estimates to compensate for it.
     With forest.stop_gradient the planner reads the backbone's phi and l detached: only the L1 on l trains the
     backbone (the plan loss pulled the estimates away from the counts: the references drifted in the run of 17-10).
With epinet.enabled (forest_epinet.py: one epistemic index z drives an epinet on the subset estimates and one on
the value; Osband et al. 2023, Wen et al. 2023):
  - Thompson sampling (epinet.thompson): each exploration beam draws one z and plans with l_z, V_z, instead of
    N(0, explore_sigma) noise on its scores; the deployed beam uses z = 0 (the plain planner);
  - which queries to count (epinet.select_pool_factor f > 1): the new queries of a round are the top 1/f of f times
    as many candidates by priority Var_z V_z(F0), the epistemic variance of the predicted cost of the whole query
    ("Fine-Tuning Language Models via Epistemic Neural Networks", the "variance" priority);
  - which queries to train on (epinet.train_select_factor f > 1): each batch is the top 1/f of f times as many
    window queries by the same priority (computed once per round);
  - training: the epinet losses (forest_epinet.losses, Gaussian bootstrap) next to the planner's, epinet only;
  - calibration: each round on its fresh counts (not yet trained on): coverage of the 90% interval and Spearman of
    std vs |error|, per head; with epinet.sample_scale auto the sample scale is refitted so 90% intervals cover 90%.
With online.replay.prioritized (regret-based prioritized experience replay, Schaul et al. 2016): after each round's
counts, every executed query's realized regret = log C_out(its deployed plan) - log min C_out(its counted plans), true
costs from the counts (the alternatives: beam alternatives, exploration / Thompson plans, earlier rounds' plans).
Training batches and revisits draw queries with p ~ (min(regret, cap) + eps)^alpha, mixed with a uniform floor;
the training losses weigh each query by its importance weight (N p)^-beta / max (beta annealed to beta_end). A
query's regret is updated whenever it is executed again. Common offsets of a query (its final result) cancel.
online.replay.priority "decision" (with the epinet's Thompson beams) uses instead the decision uncertainty
    D(q) = mean over the Thompson indexes z_j of [ total_zj(T_0) - min_T total_zj(T) ]
over this execution's plans T (T_0 the deployed one), total_z(T) = fv.plan_scores (the plan's estimated log C_out
under model z): how much worse the deployed decision is in the sampled worlds; 0 when every sampled model agrees.
The realized regret is then only logged, with Spearman(D, realized regret) over the executed queries: does the
decision uncertainty point at the decisions that go wrong?
With epinet.robust_validation, validation also plans each query with risk-aware beams (fv.beam_plans robust): every
decision ranks its candidates by a statistic over epinet.robust_indexes sampled models (the same models every
validation) of their total_z: "value robust-mean GOO / beam-8" (E_z, the expected log cost) and "value robust-p90
GOO / beam-8" (the 90% quantile, conservative); "oracle best cand" is the cheapest by true counts among the plain and
robust beam-8 beams' final trees (the ceiling of any choice among them; epinet.robust_oracle counts them all).
Validation (round 0, then every validation.every_rounds) on the same 2,000 queries as train_plan_loss: "value GOO /
beam-4 / beam-8" (this planner) next to GNCE GOO / beam-4 / beam-8, and with forest.reference_planners the current
cardinality model's plain estimator beam-8 and its lattice DP with the hard degree bound. True C_out, geomean vs
GNCE GOO and vs round 0, plus the queries more than 10x better / worse than round 0 (the tail decides the geomean),
and the tail: percentiles (PERCENTILES) and shares > 2x / > 10x of the per-query C_out over a FIXED reference, the
cheapest plan any planner (ours or GNCE) found for the query at round 0.

Search and objective options (defaults: the runs before 2026-11-04):
  - forest.builds_per_forest b: every beam keeps the best b builds of each child forest (fv.beam_plans per_forest),
    in training, validation and evaluate_planners;
  - forest.beam_loss.enabled: the per-state plan loss is replaced, at the same weight online.plan_weight, by the
    beam loss over the pools of the deployed beam (fv's module text: the best known plan must survive each step's
    selection); each query's deployed beam width is drawn from forest.beam_loss.widths, so the loss sees the
    states of each width (the exploration beams keep online.deployed_width);
  - cost.model qlever: the planner plans and trains on QLever's planning cost (work_function.QLeverCost with the
    weights cost.qlever) instead of C_out: every split with a lazily read pattern operand on a counted plan (and
    along the deployed plan with forest.count_candidates) gets a ReadTask next to the counts, whose read is the
    label of the planner's rows-read head (l1_read at cost.read_l1_weight); G, the plan regret and the realized
    regret are in that cost, and validation also reports it (vs GNCE GOO). C_out only with the epinet.
Planning: with online.plan_workers > 0 a round's queries are planned by that many worker processes around this
process's GPU (plan_server.py: the beams' selection in the workers on CPU tensors, each step's network part batched
over the waiting queries on the GPU: one encoder pass over all their new subsets, then the bound and the value net);
0 plans in this process, one query at a time (the runs before 2026-11-05). The plain planner only (no epinet). Either
way the counts run in their own process (CountProcess).
Outputs in online.output_directory/forest-value-<time>/: config.yaml, rounds.jsonl, validation.jsonl,
validation-<round>.json, model-<round>.pt (cardinality model), planner-<round>.pt, epinet-<round>.pt, counts.pkl,
reads.pkl (QLever cost).
With online.plan_counting.enabled (plan_counting.py), step 3 executes each plan with an unknown join once, forced,
and reads every join's size from QLever's runtime tree, with a per-query timeout tightened on the query's fastest
successful execution (a failed execution keeps its completed joins; its other joins count as failed); joins QLever
skipped (sibling empty) are counted as subsets afterwards. Validation always counts subsets (true C_out).
The generator's failed queries (failed_queries.py): online.failed.fraction of each round's new queries, online.retire_after,
and a failed validation reported apart (online.validation.failed).
Label fixes (2026-11-23; the strict run of 20-11 lost est quality on queries with an empty join, see
l1_excluded and pretrain_replay):
  - online.label_filter.impossible_zeros: a zero count with a counted superset that has rows is not an L1 target;
    online.label_filter.redundant_zeros: neither is a zero whose counted proper subset (2+ patterns) is already
    zero (supersets of an empty join, which over-weight queries with an empty join). Both still define true costs.
  - online.pretrain_replay.labels (the pretraining subquery labels of the train split, subquery_training.py): each
    step adds pretrain_replay.weight x the L1 (log1p, as pretraining) on the labels of
    pretrain_replay.queries_per_batch training queries drawn uniformly, the full query included: the unbiased
    subqueries of pretraining next to the plan-path subsets of the online counts.
QLever cost additions (2026-11-23):
  - validation plans the heuristic baseline "est heur GOO / beam-8" (work_function.heuristic_beam_plan: the current
    model's estimates with the analytic rows read and QLever's sort rule, in the run's cost weights);
  - with plan counting, a successful execution's lazily read patterns give their reads (plan_counting.harvest_reads,
    equal to a ReadTask's on 41 of 41 local checks); only the splits of a failed execution, of plans not executed and
    of the candidate merges get ReadTasks;
  - online.plan_counting.sampling.enabled: a failed execution's unfinished joins come from sampled executions of the
    plan (plan_sampling.py) instead of the subset fallback; trusted sampled labels are training targets only
    (train_table), never counts (validation, the count memo and the realized regret stay exact).
Latency labels (2026-11-24, online.latency.enabled, QLever cost with plan counting): every successful plan execution
  gives each join's step time (runtime_tree.parse_bushy_execution: the join's total minus the nearest joins below it, so
  it includes its scans and sorts; the steps add up to the plan's time), kept per query by work_function.latency_key
  (operands and whether each is sorted first; plan_counting.harvest_latency) and saved as latency.pkl. A timed join's
  true cost is its median time in the cost's rows (online.latency.ns_per_row ns a row), in G and the join targets
  (WorkStitchTable measured); forest_value's latency head corrects the formula's join cost (l1_latency, weight
  online.latency.l1_weight). A plan is executed again until every one of its joins is timed (online.latency.cache:
  earlier runs' latency.pkl). forest.init_from {model, planner}: warm start from an earlier run's checkpoints.
Counts are memoised across runs (count_memo.py) in online.count_memo (default online.output_directory/count_memo.pkl;
"none": off): a subset any earlier run counted is taken from there, and every round adds this run's counts.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from scipy.stats import spearmanr
from tqdm import tqdm

from src.models.model_layers.row_readout import packed_to
from src.supervised_value_estimation.amortized_dp import bushy, forest_epinet as fe, forest_value as fv, history_dp, soft_dp
from src.supervised_value_estimation.amortized_dp.bushy_train import count_connected_subsets, load_backbone, load_split
from src.supervised_value_estimation.amortized_dp.labels import model_log_cardinalities
from src.supervised_value_estimation.amortized_dp.online.train_online import _endpoints
from src.supervised_value_estimation.amortized_dp.online.train_online_bushy import connected, neighbour_masks_of
from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import (BUCKETS, Query, failed_bound,
                                                                                 multi_query_batch, phi_and_direct,
                                                                                 plan_cost, query_readout, subset_phi,
                                                                                 subset_phi_many)
from src.supervised_value_estimation.amortized_dp.online.plan_server import PlanPool
from src.supervised_value_estimation.amortized_dp.online.count_memo import CountMemo
from src.supervised_value_estimation.amortized_dp.online import failed_queries as fq
from src.supervised_value_estimation.amortized_dp.online import plan_sampling, validation_latency
from src.supervised_value_estimation.amortized_dp.online.plan_counting import PlanTask, QueryTimeouts
from src.supervised_value_estimation.amortized_dp.online.plan_counting import (harvest_latency, harvest_reads,
                                                                              merge_plan_result, plan_latency_keys)
from src.supervised_value_estimation.amortized_dp.online.true_cardinalities import (CountProcess, ReadTask, count_query,
                                                                                     count_subsets)
from src.supervised_value_estimation.amortized_dp.work_function import (QLeverCost, heuristic_beam_plan, lazy_splits,
                                                                        plan_internal_splits, plan_work, variable_masks)

PERCENTILES = (50, 90, 95, 99)


def encoder(model, q, device):
    """encode(masks) -> (phi, l) for forest_value.QueryContext: the cardinality model's embedding and estimate,
    exact counts for single patterns. Without autograd, a RowReadout backbone reads through a per-query
    row_readout.QueryReadout (the same numbers, the query's own work done once)."""
    readout = query_readout(model, q.data, device)

    def encode(masks):
        m = torch.tensor(masks, dtype=torch.long, device=device)
        phi, l = subset_phi(model, q.data, m, device, readout=None if torch.is_grad_enabled() else readout)
        single = (m & (m - 1)) == 0
        return phi, torch.where(single, history_dp.single_pattern_logcounts(q.data, m), l)
    return encode


VALUE_CHUNK = 32768        # forests per value-net pass: the fused attention kernel fails above 65,535 in one batch


def realized_regret(deployed, plans, counts, bound, cost=plan_cost):
    """log C(deployed) - log min C(plans) (true costs from counts; plans include the deployed one), or None. cost:
    (tree, counts, bound) -> (cost or None, failed counts used); C_out by default."""
    costs = [cost(t, counts, bound)[0] for t in plans]
    costs = [c for c in costs if c is not None]
    mine = cost(deployed, counts, bound)[0]
    if mine is None or not costs:
        return None
    return max(0.0, math.log(max(mine, 1)) - math.log(max(min(costs), 1)))


def decision_uncertainty(net, epi, ctx, trees, indexes):
    """(D, share of indexes whose best plan is not trees[0]): trees[0] the deployed plan, indexes [J, D] Thompson."""
    S = fv.plan_scores(net, ctx, trees, epi, indexes)                     # [J, T]
    return float((S[:, 0] - S.min(1).values).mean()), float((S.argmin(1) != 0).float().mean())


def replay_probabilities(regrets, alpha, floor, eps, cap):
    """p_i ~ (min(regret_i, cap) + eps)^alpha, mixed with a uniform share `floor`."""
    pr = (np.clip(np.asarray(regrets, dtype=np.float64), 0.0, cap) + eps) ** alpha
    return (1 - floor) * pr / pr.sum() + floor / len(pr)


def importance_weights(p, beta):
    """(N p_i)^-beta, normalised by its max (Schaul et al.): corrects non-uniform sampling, never scales up."""
    w = (len(p) * np.asarray(p)) ** -beta
    return w / w.max()


@torch.no_grad()
def encode_batch(model, queries, parts, device):
    """The encoder's (phi, l) for the concatenated masks of the parts (single patterns: exact counts)."""
    x = multi_query_batch([(q, p["masks"].to(device)) for q, p in zip(queries, parts)], device)
    phi, l = phi_and_direct(model, *x)
    m = torch.cat([p["masks"] for p in parts]).to(device)
    exact = torch.cat([history_dp.single_pattern_logcounts(q.data, p["masks"].to(device)) for q, p in zip(queries, parts)])
    return phi, torch.where((m & (m - 1)) == 0, exact, l)


@torch.no_grad()
def start_items(model, queries, device, chunk=256):
    """forest_epinet.start_forests items: per query (phi, l) of its single patterns and of the whole query."""
    items = []
    for s in range(0, len(queries), chunk):
        qs = queries[s:s + chunk]
        masks = [torch.tensor([1 << i for i in range(q.n)] + [(1 << q.n) - 1], device=device) for q in qs]
        phi, l = phi_and_direct(model, *multi_query_batch(list(zip(qs, masks)), device))
        off = 0
        for q, m in zip(qs, masks):
            exact = history_dp.single_pattern_logcounts(q.data, m)
            items.append((phi[off:off + q.n + 1], torch.cat([exact[:q.n], l[off + q.n:off + q.n + 1]]), q.neighbour_masks))
            off += q.n + 1
    return items


@torch.no_grad()
def card_calibration(model, net, epi, pairs, device, n_indexes=64, generator=None):
    """forest_epinet.calibration of the subset head on [(query, {mask: count})] (multi-pattern, counted)."""
    pairs = [(q, table) for q, table in pairs if table]
    if not pairs:
        return None
    queries = [q for q, _ in pairs]
    phi, l = encode_batch(model, queries, [{"masks": torch.tensor(list(t), dtype=torch.long)} for _, t in pairs], device)
    true = torch.tensor([math.log1p(c) for _, t in pairs for c in t.values()], device=device)
    Z = torch.randn(n_indexes, epi.index_dim, device=device, generator=generator)
    return fe.calibration(fe.scaled_card_samples(epi, net, phi, l, Z), l, true)


@torch.no_grad()
def value_calibration(model, net, epi, queries, parts, device, n_indexes=64, generator=None, chunk=32, target="v"):
    """forest_epinet.calibration of the value head on these parts' forests: target "v" V_z against log G (forests
    with a stitched G), "w" W + s e_value against W* (forests where W* is defined)."""
    samples, base, true = [], [], []
    Z = torch.randn(n_indexes, epi.index_dim, device=device, generator=generator)
    for s in range(0, len(parts), chunk):
        qs, ps = queries[s:s + chunk], parts[s:s + chunk]
        phi, l = encode_batch(model, qs, ps, device)
        out = fv.forward_batch(net, ps, phi, l, device, 1.0, True, value_chunk=VALUE_CHUNK, hidden=True)
        if target == "w":
            f = (~torch.isnan(out["w_true"])).nonzero().squeeze(1)
            samples.append(out["W"][f] + epi.scale_value * epi.value_samples(out["H"][f], Z))
            base.append(out["W"][f]), true.append(out["w_true"][f])
        else:
            f = (~torch.isnan(out["g_true"]) & (out["forest_k"] >= 3)).nonzero().squeeze(1)
            samples.append(fe.forest_value_samples(epi, net, out, phi, f, Z, float(epi.scale_card), float(epi.scale_value)))
            base.append(out["V"][f]), true.append(out["g_true"][f])
    if not samples:
        return None
    return fe.calibration(torch.cat(samples, 1), torch.cat(base), torch.cat(true))


def pattern_sizes(q):
    """Rows per pattern of a query (its exact single-pattern counts), cached on the Query."""
    if getattr(q, "sizes", None) is None:
        singles = torch.tensor([1 << i for i in range(q.n)])
        q.sizes = [int(round(math.expm1(float(x)))) for x in history_dp.single_pattern_logcounts(q.data, singles)]
    return q.sizes


def read_tasks(q, splits, cost, known, queued):
    """ReadTasks for the splits (A, B) with a lazily read pattern operand whose read is not measured yet."""
    sizes, tasks = pattern_sizes(q), []
    for a, b in dict.fromkeys(tuple(sorted(x)) for x in lazy_splits(splits, sizes, cost)):
        need = [(other, m.bit_length() - 1) for m, other in ((a, b), (b, a))
                if not m & (m - 1) and sizes[m.bit_length() - 1] >= cost.lazy_rows]
        key = (q.key, "read", a, b)
        if any(x not in known for x in need) and key not in queued:
            tasks.append((key, ReadTask(q.patterns, a, b)))
    return tasks


def candidate_splits(tree, q):
    """Every candidate merge (A, B) at the states along `tree`."""
    out, forest = [], bushy.initial_forest(q.n)
    for a, b in bushy.tree_to_merges(tree):
        out += bushy.candidate_merges(forest, q.neighbour_masks)
        forest = bushy.merge(forest, a, b)
    return out


def plan_groups(widths, explore=0, sigma=0.0, alternatives=False, thompson=False, explore_width=None):
    """plan_query's beams: (name, width, score noise, all final trees) per group."""
    groups = [("GOO" if w == 1 else f"beam-{w}", w, 0.0, alternatives) for w in widths]
    return groups + [(f"explore-{i}", explore_width or widths[-1], 0.0 if thompson else sigma, False)
                     for i in range(explore)]


def group_plans(groups, out):
    """{name: tree} of beam_plans's trees per group (a group's alternatives "name #i")."""
    plans = {}
    for (name, *_), trees in zip(groups, out):
        plans[name] = trees[0]
        plans.update({f"{name} #{i}": t for i, t in enumerate(trees[1:], 1)})
    return plans


def batched_encoder(model, device):
    """The planning server's encode_many ([(fv.PlanState, masks)] -> [(phi, l)]): encoder over several queries in
    one backbone pass (subset_phi_many; a state's data is its Query, its readout the query's QueryReadout)."""
    def on_device(st):                                   # the query's graph on the device, once per query
        if getattr(st, "graph", None) is None:
            d = st.data.data
            st.graph = SimpleNamespace(x=d.x.to(device), edge_index=torch.as_tensor(d.edge_index).to(device),
                                       edge_attr=d.edge_attr.to(device), triple_patterns=d.triple_patterns)
            st.graph.exact = st.graph.edge_attr[0::2, -2].float()           # single patterns' log1p counts
        return st.graph

    def encode_many(items):
        ms = [torch.tensor(m, dtype=torch.long) for _, m in items]          # on the CPU: one copy in the batch
        out = subset_phi_many(model, [(on_device(st), st.readout, m) for (st, _), m in zip(items, ms)], device)
        # single patterns: the exact count (history_dp.single_pattern_logcounts), for all queries at once
        m = torch.cat(ms)
        po = np.repeat(np.concatenate([[0], np.cumsum([len(st.graph.triple_patterns) for st, _ in items])[:-1]]), [len(x) for x in ms])
        g = packed_to(device, {"single": (m & (m - 1)) == 0,
                               "row": torch.log2(m.double()).round().long().clamp(min=0) + torch.from_numpy(po)})
        exact = torch.cat([st.graph.exact for st, _ in items])
        l = torch.where(g["single"], exact[g["row"].clamp(max=len(exact) - 1)], torch.cat([l for _, l in out]))
        return [(phi, part) for (phi, _), part in zip(out, l.split([len(x) for x in ms]))]
    return encode_many


@torch.no_grad()
def plan_query(model, net, q, degrees, device, widths, explore=0, sigma=0.0, generator=None, alternatives=False,
               reference=False, epinet=None, thompson=False, details=False, per_forest=1, explore_width=None,
               trace_kept=False, heuristic=None):
    """{name: tree} for "beam-w" (with alternatives also "beam-w #i"), "explore-i" and, with reference, the plain
    estimator "est GOO" (greedy, no bound) and "est beam-8", and "est DP + bound"; with reference and a QLeverCost
    `heuristic` also "est heur GOO" / "est heur beam-8" (work_function.heuristic_beam_plan: the estimates with the
    analytic rows read, the baseline a learned QLever cost has to beat); plus the deployed beam's states' candidate merges (masks). With an
    epinet and thompson, each exploration beam plans with its own epistemic index instead of score noise. details:
    (plans, {"ctx": the QueryContext, "indexes": the exploration beams' indexes [explore, D] or None, "kept": with
    trace_kept, per step the component trees of each forest the first beam (widths[0]) kept}). per_forest: builds
    per forest every beam keeps (fv.beam_plans); explore_width: the exploration beams' width (default widths[-1])."""
    ctx = fv.QueryContext(q.n, q.neighbour_masks, q.patterns, degrees, encoder(model, q, device))
    groups = plan_groups(widths, explore, sigma, alternatives, thompson, explore_width)
    indexes = None
    if epinet is not None:
        indexes = torch.zeros(len(groups), epinet.index_dim, device=device)
        if thompson and explore:
            indexes[len(widths):] = torch.randn(explore, epinet.index_dim, device=device, generator=generator)
    kept = [] if trace_kept else None
    out, _ = fv.beam_plans(net, ctx, [g[1] for g in groups], [g[2] for g in groups], [g[3] for g in groups], generator,
                           epinet=epinet, indexes=indexes, per_forest=per_forest, kept=kept)
    plans = group_plans(groups, out)                         # all beams of the query in one batch
    if reference:
        s = soft_dp.SubsetStructure(q.neighbour_masks, device)
        est = soft_dp.model_subset_logcards(model, q.data, s.masks, device)
        table = dict(zip(s.masks.tolist(), est.tolist()))
        est_of = lambda ms: [table[m] for m in ms]
        plans["est GOO"], _ = bushy.estimator_beam_plan(q.n, q.neighbour_masks, est_of, 1)
        plans["est beam-8"], _ = bushy.estimator_beam_plan(q.n, q.neighbour_masks, est_of, 8)
        exact = history_dp.single_pattern_logcounts(q.data, s.masks)
        bounded = history_dp.degree_bound(q.patterns, s, torch.where(s.singleton, exact, est).clamp(min=0), degrees)
        plans["est DP + bound"] = soft_dp.hard_plan(s, soft_dp.soft_dp(s, bounded, 0.0)[1])
        if heuristic is not None:                            # the QLever cost's heuristic baseline (no learned reads)
            sizes, var_masks = pattern_sizes(q), variable_masks(q.patterns)
            for w in (1, 8):
                plans[f"est heur {'GOO' if w == 1 else f'beam-{w}'}"] = heuristic_beam_plan(
                    q.n, q.neighbour_masks, est_of, sizes, var_masks, w, heuristic)
    if details:
        return plans, {"ctx": ctx, "indexes": indexes[len(widths):] if indexes is not None and thompson and explore else None,
                       "kept": [[t for g, t in step if g == 0] for step in kept] if kept is not None else None}
    return plans


def candidate_masks(tree, q):
    """The result of every candidate merge at the states along `tree`."""
    out, forest = [], bushy.initial_forest(q.n)
    for a, b in bushy.tree_to_merges(tree):
        out += [x | y for x, y in bushy.candidate_merges(forest, q.neighbour_masks)]
        forest = bushy.merge(forest, a, b)
    return out


_BUILD_DEGREES = None


def _build_init(degrees):
    global _BUILD_DEGREES
    _BUILD_DEGREES = degrees
    torch.set_num_threads(1)


def _build_one(args):
    """A part with numpy arrays: torch would send each of its tensors through its own shared-memory file."""
    n, neighbour_masks, patterns, plans, counts, failed_count, *extra = args
    part = fv.build_query_data(n, neighbour_masks, patterns, _BUILD_DEGREES, plans, counts, failed_count,
                               **(extra[0] if extra else {}))
    return {k: v.numpy() if torch.is_tensor(v) else v for k, v in part.items()}


class PartBuilder:
    """fv.build_query_data over many queries: in `workers` spawned processes (pure CPU work, one query each), or
    in this process with workers 0. Spawned, not forked: this process holds the CUDA context."""

    def __init__(self, degrees, workers):
        self.degrees, self.pool = degrees, None
        if workers > 0:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_build_init,
                                            initargs=(degrees,))

    def build(self, jobs):
        """jobs [(n, neighbour_masks, patterns, plans, counts, failed_count[, build_query_data keyword arguments])]
        -> their parts, in order."""
        if self.pool is None or len(jobs) < 2:
            return [fv.build_query_data(n, nb, pt, self.degrees, pl, c, f, **(extra[0] if extra else {}))
                    for n, nb, pt, pl, c, f, *extra in jobs]
        parts = self.pool.map(_build_one, jobs, chunksize=max(1, len(jobs) // (8 * self.pool._max_workers)))
        return [{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in p.items()} for p in parts]


def l1_excluded(counts, impossible=True, redundant=False):
    """Masks whose counts are not L1 targets (module text, label fixes): zeros with a counted superset that has rows
    (impossible), and zeros with a counted proper subset of 2+ patterns that is a (possible) zero (redundant)."""
    zeros = [m for m, v in counts.items() if v == 0 and m & (m - 1)]
    if not zeros or not (impossible or redundant):
        return frozenset()
    rows = [m for m, v in counts.items() if v]
    bad = {z for z in zeros if any(r & z == z for r in rows)}
    out = set(bad) if impossible else set()
    if redundant:
        good = [z for z in zeros if z not in bad]
        out |= {z for z in good if any(y != z and y & z == y for y in good)}
    return frozenset(out)


def pretrain_labels(path, dataset, pool):
    """(dataset indexes, masks per query, log1p counts per query) of the pretraining subquery labels of the queries
    in `pool` (pattern order checked as subquery_training.CardinalityExamples; imputed labels left out), with the
    full query's count (dataset y) as one more label."""
    import ast
    lit = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    with open(path) as f:
        labels = {" ".join(k.split()): v for k, v in json.load(f).items()}
    index, masks, targets = [], [], []
    for i in pool:
        data = dataset[i]
        entry = labels.get(" ".join(data.query.split()))
        if entry is None or list(lit(entry["triple_patterns"])) != list(data.triple_patterns):
            continue
        imputed = {int(m) for m in lit(entry.get("imputed") or [])}
        pairs = {int(m): float(c) for m, c in lit(entry["counts"]).items()
                 if int(m) not in imputed and c is not None and int(m) & (int(m) - 1)}
        pairs[(1 << len(data.triple_patterns)) - 1] = float(data.y.view(-1)[0])
        index.append(i)
        masks.append(np.array(sorted(pairs), dtype=np.int64))
        targets.append(np.log1p(np.array([pairs[m] for m in sorted(pairs)], dtype=np.float32)))
    del labels
    return index, masks, targets


@hydra.main(version_base=None, config_path="../../../../experiments/experiment_configs/amortized_dp",
            config_name="forest_value_mixed_yago_v2.yaml")
def main(cfg: DictConfig):
    online, fcfg = cfg.online, cfg.forest
    rng = np.random.default_rng(int(online.seed))
    torch.manual_seed(int(online.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device.type).manual_seed(int(online.seed))
    run_directory = Path(online.output_directory) / f"forest-value-{datetime.now().strftime('%d-%m-%Y-%H-%M-%S')}"
    run_directory.mkdir(parents=True, exist_ok=False)
    with open(run_directory / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))
    print(f"Run directory: {run_directory} | device {device}", flush=True)

    model, epoch = load_backbone(cfg.estimator.config, cfg.estimator.run, cfg.estimator.select, device)
    with open(fcfg.degrees) as f:
        degrees = json.load(f)
    builder = PartBuilder(degrees, int(online.get("build_workers", 0)))   # before the datasets: light spawned workers
    plan_workers = int(online.get("plan_workers", 0))
    if plan_workers and bool((cfg.get("epinet") or {"enabled": False})["enabled"]):
        raise ValueError("online.plan_workers: the planning server plans with the plain planner, not the epinet")
    cost_cfg = cfg.get("cost") or {"model": "cout"}
    pool = PlanPool(plan_workers, degrees, dict(cost_cfg["qlever"]) if str(cost_cfg["model"]) == "qlever" else None) \
        if plan_workers else None                        # planning processes around this process's GPU (plan_server.py)

    # --- queries: the same seeded selection as train_plan_loss ----------------------------------------
    train_dataset = load_split(cfg.data.train_dir)
    train_pool = [i for i in range(len(train_dataset)) if connected(neighbour_masks_of(train_dataset[i].triple_patterns))]
    rng.shuffle(train_pool)
    val_dataset = load_split(cfg.data.val_dir)
    gnce_dataset = load_split(cfg.gnce.dataset)
    gnce_index = {" ".join(gnce_dataset[i].query.split()): i for i in range(len(gnce_dataset))}
    candidates = [i for i in range(len(val_dataset))
                  if " ".join(val_dataset[i].query.split()) in gnce_index
                  and list(gnce_dataset[gnce_index[" ".join(val_dataset[i].query.split())]].triple_patterns)
                  == list(val_dataset[i].triple_patterns)
                  and connected(neighbour_masks_of(val_dataset[i].triple_patterns))]
    picked = sorted(rng.choice(len(candidates), min(int(online.validation.n_queries), len(candidates)), replace=False))
    validation = [Query(val_dataset[candidates[k]]) for k in picked]

    # --- the generator's failed queries (failed_queries.py): own generator, so runs without them draw as before ----
    failed_cfg = online.get("failed") or {}
    failed_fraction = float(failed_cfg.get("fraction", 0.0))
    count_root = bool(failed_cfg.get("count_root", False))
    failed_rng = np.random.default_rng(int(online.seed) + 104729)
    failed_keys: set[str] = set()                        # failed queries met in this run (training or validation)
    failed_dataset, failed_pool = None, []
    if failed_fraction > 0:
        failed_dataset = load_split(cfg.data.failed_train_dir)
        failed_pool = [i for i in range(len(failed_dataset)) if connected(neighbour_masks_of(failed_dataset[i].triple_patterns))]
        failed_rng.shuffle(failed_pool)
    retirement = fq.Retirement(int(online.get("retire_after", 0)))
    vf_cfg = online.validation.get("failed") or {}
    failed_validation, failed_gnce_dataset, failed_gnce_index = [], None, {}
    if int(vf_cfg.get("n_queries", 0)) > 0:
        failed_val_dataset = load_split(cfg.data.failed_val_dir)
        failed_gnce_dataset = load_split(cfg.gnce.failed_dataset)
        failed_gnce_index = {" ".join(failed_gnce_dataset[i].query.split()): i for i in range(len(failed_gnce_dataset))}
        options = [i for i in range(len(failed_val_dataset))
                   if " ".join(failed_val_dataset[i].query.split()) in failed_gnce_index
                   and list(failed_gnce_dataset[failed_gnce_index[" ".join(failed_val_dataset[i].query.split())]].triple_patterns)
                   == list(failed_val_dataset[i].triple_patterns)
                   and connected(neighbour_masks_of(failed_val_dataset[i].triple_patterns))]
        chosen = sorted(failed_rng.choice(len(options), min(int(vf_cfg.n_queries), len(options)), replace=False))
        failed_validation = [Query(failed_val_dataset[options[k]]) for k in chosen]
        failed_keys.update(v.key for v in failed_validation)

    with torch.no_grad():                                # phi standardisation from a sample of training subsets
        phis = []
        for i in train_pool[:64]:
            q = Query(train_dataset[i])
            if count_connected_subsets(q.neighbour_masks, 1024) <= 1024:
                phis.append(subset_phi(model, q.data, soft_dp.SubsetStructure(q.neighbour_masks, device).masks, device)[0])
        phi = torch.cat(phis)
    ccfg = cfg.get("cost") or {"model": "cout"}
    if str(ccfg["model"]) not in ("cout", "qlever"):
        raise ValueError(f"cost.model: cout or qlever, not {ccfg['model']}")
    qcost = QLeverCost(**dict(ccfg["qlever"])) if str(ccfg["model"]) == "qlever" else None
    per_forest = int(fcfg.get("builds_per_forest", 1))
    bcfg = fcfg.get("beam_loss") or {"enabled": False}
    beam_loss = bool(bcfg["enabled"])
    beam_widths = [int(w) for w in bcfg.get("widths", [int(online.deployed_width)])]
    tl_cfg = online.get("latency") or {}                 # latency labels (module text, "Latency labels")
    latency_on = bool(tl_cfg.get("enabled", False))
    if latency_on and qcost is None:
        raise ValueError("online.latency: needs cost.model qlever (and online.plan_counting)")
    net = fv.ForestPlanner(phi.shape[1], int(fcfg.d), int(fcfg.heads), int(fcfg.layers), int(fcfg.bound_hidden),
                           cost=dict(ccfg["qlever"]) if qcost else None,
                           latency_hidden=int(tl_cfg.get("hidden", 64)) if latency_on else 0).to(device)
    net.mean.copy_(phi.mean(0)), net.std.copy_(phi.std(0).clamp(min=1e-3))
    init = fcfg.get("init_from") or {}                   # warm start: an earlier run's cardinality model / planner
    if init.get("model"):
        model.load_state_dict(torch.load(str(init["model"]), map_location=device))
    if init.get("planner"):
        state = torch.load(str(init["planner"]), map_location=device)["state"]
        missing, unexpected = net.load_state_dict(state, strict=False)
        print(f"Warm start: model {init.get('model')}, planner {init['planner']} (not in it: {sorted(set(k.split('.')[0] for k in missing))}"
              f"{', unexpected ' + str(unexpected) if unexpected else ''})", flush=True)
    print(f"Estimator: {cfg.estimator.run} (epoch {epoch}), {sum(p.numel() for p in model.parameters()):,} parameters | "
          f"forest planner {sum(p.numel() for p in net.parameters()):,} parameters (untrained) | degrees of {len(degrees)} predicates",
          flush=True)
    print(f"Cost: {'QLever ' + str(qcost) if qcost else 'C_out'} | builds per forest {per_forest} | beam loss "
          f"{'widths ' + str(beam_widths) if beam_loss else 'off (per-state plan loss)'}", flush=True)
    ecfg = cfg.get("epinet") or {"enabled": False}
    epi = None
    if bool(ecfg["enabled"]) and qcost is not None:
        raise ValueError("the epinet scores plans by C_out (fv.plan_scores): not with cost.model qlever")
    if bool(ecfg["enabled"]):
        epi = fe.ForestEpinet(phi.shape[1], int(fcfg.d), int(ecfg.index_dim), int(ecfg.hidden_dim),
                                          int(ecfg.prior_hidden_dim)).to(device)
        sample = start_items(model, [Query(train_dataset[i]) for i in train_pool[:256]], device)
        epi.set_prior_scale(net.standardise(phi), fe.start_forests(net, sample, device)[4], float(ecfg.prior_scale_target))
        if str(ecfg.sample_scale) != "auto":
            epi.scale_card.fill_(float(ecfg.sample_scale)), epi.scale_value.fill_(float(ecfg.sample_scale))
        n_train = sum(p.numel() for p in epi.trainable())
        print(f"Epinet: {n_train:,} trainable parameters (+{sum(p.numel() for p in epi.parameters()) - n_train:,} frozen "
              f"prior) | index dim {ecfg.index_dim} | Thompson exploration {bool(ecfg.thompson)} | select queries "
              f"top 1/{ecfg.select_pool_factor} to count, top 1/{ecfg.train_select_factor} to train | sample scale "
              f"{ecfg.sample_scale}", flush=True)
    print(f"Train pool: {len(train_pool):,} connected queries | validation: {len(validation)} "
          f"(sizes {np.bincount([v.n for v in validation]).tolist()})", flush=True)
    if failed_pool or failed_validation:
        print(f"Failed queries: {len(failed_pool):,} in the training pool, {failed_fraction:.0%} of each round's new queries | "
              f"failed validation: {len(failed_validation)} | whole-query count "
              f"{'sent' if count_root else 'not sent (failed with QLever plan)'} | retire after "
              f"{retirement.limit or 'never'} executions with every plan failed", flush=True)

    widths = [int(w) for w in online.validation.widths]
    gnce, _ = load_backbone(cfg.gnce.config, cfg.gnce.run, cfg.gnce.select, device)
    gnce_plans = {}
    for v in validation:
        data = gnce_dataset[gnce_index[v.key]]
        est = lambda masks: model_log_cardinalities(gnce, data, masks, device)
        gnce_plans[v.key] = {f"GNCE {'GOO' if w == 1 else f'beam-{w}'}": bushy.estimator_beam_plan(v.n, v.neighbour_masks, est, w)[0]
                             for w in widths}
    failed_gnce_plans = {}
    for v in failed_validation:
        data = failed_gnce_dataset[failed_gnce_index[v.key]]
        est = lambda masks: model_log_cardinalities(gnce, data, masks, device)
        failed_gnce_plans[v.key] = {f"GNCE {'GOO' if w == 1 else f'beam-{w}'}":
                                    bushy.estimator_beam_plan(v.n, v.neighbour_masks, est, w)[0] for w in widths}
    del gnce

    endpoints = _endpoints(online.execution)
    print(f"{len(endpoints)} QLever endpoints: {endpoints[0]} ... {endpoints[-1]}", flush=True)
    counter = CountProcess(endpoints, float(online.count_timeout_s))   # each round's counts, in their own process
    # plan executions (plan_counting.py): the training rounds count a plan's joins with one forced execution, with a
    # per-query timeout tightened on successful executions; validation keeps the subset counts (true C_out)
    pc_cfg = online.get("plan_counting") or {}
    plan_counting = bool(pc_cfg.get("enabled", False))
    timeouts = QueryTimeouts(float(pc_cfg.get("default_s", online.count_timeout_s)), float(pc_cfg.get("min_s", 1.0)),
                             float(pc_cfg.get("multiplier", 3.0)))
    executed: set[tuple] = set()                         # (query key, plan id) executed in this run
    plan_tasks: dict[tuple, PlanTask] = {}               # this round's queued executions
    direct_specs: dict[tuple, tuple] = {}                # this round's plans sampled at once: (query, tree, samplers)
    if latency_on and not plan_counting:
        raise ValueError("online.latency: needs online.plan_counting (the times come from the plan executions)")
    lat_ms: dict[str, dict] = {}                         # query -> {latency_key: [ms of each execution]}
    ns_per_row = float(tl_cfg.get("ns_per_row", 12.78))  # one row of the QLever cost in ns (its out weight)
    vmasks_of: dict[str, list] = {}

    def vmasks(q):
        if q.key not in vmasks_of:
            vmasks_of[q.key] = variable_masks(q.patterns)
        return vmasks_of[q.key]
    if latency_on:
        for path in tl_cfg.get("cache") or []:           # earlier runs' latency.pkl: plans timed before are not re-run
            with open(str(path), "rb") as f:
                for qk, table in pickle.load(f).items():
                    for lk, v in table.items():
                        lat_ms.setdefault(qk, {}).setdefault(lk, []).extend(v)
        print(f"Latency labels: per-join step times of the plan executions, {ns_per_row:g} ns a cost row, L1 weight "
              f"{float(tl_cfg.get('l1_weight', 1.0)):g}, latency head {int(tl_cfg.get('hidden', 64))} | cached: "
              f"{sum(len(t) for t in lat_ms.values()):,} joins of {len(lat_ms):,} queries", flush=True)

    def latency_rows(key):
        """{latency_key: median measured ms in the cost's rows} of a query (None without latency labels)."""
        if not latency_on:
            return None
        return {lk: max(float(np.median(v)), 0.5) * 1e6 / ns_per_row      # QLever times in whole ms: 0 is < 1 ms
                for lk, v in lat_ms.get(key, {}).items()}
    cens_cfg = fcfg.get("censored") or {"enabled": False}
    censored = None                                      # forest_value.losses' censored targets (failed = lower bound)
    if bool(cens_cfg["enabled"]):
        if qcost is not None:
            raise ValueError("forest.censored: C_out only")
        margin = cens_cfg.get("margin")
        censored = {"card": str(cens_cfg.get("card", "strict")), "scale": float(cens_cfg.get("laplace_scale", 1.0)),
                    "margin": math.log(timeouts.multiplier) if margin is None else float(margin)}
        if censored["card"] not in ("strict", "laplace"):
            raise ValueError(f"forest.censored.card: strict or laplace, not {censored['card']}")
        print(f"Censored targets: a failed count is >= {float(cens_cfg.get('bound_factor', 1.0)):g} x the query's largest "
              f"count | cardinality {censored['card']}"
              f"{' (scale %g)' % censored['scale'] if censored['card'] == 'laplace' else ''} | value: interval | plan: "
              f"margin m = {censored['margin']:.3f}", flush=True)

    def training_bound(table):
        """The failed-count value of a query's training targets: failed_bound (2 x its largest count) as before, or
        with censored targets the lower bound bound_factor x its largest count."""
        if censored is None:
            return failed_bound(table, largest[0])
        done = [c for c in table.values() if c is not None]
        return max(float(cens_cfg.get("bound_factor", 1.0)) * (max(done) if done else largest[0]), 1.0)

    if plan_counting:
        print(f"Counting: one forced execution per plan, timeout per query min({timeouts.default_s:g} s, max("
              f"{timeouts.min_s:g} s, {timeouts.multiplier:g} x its fastest successful execution))", flush=True)
    encode_many = batched_encoder(model, device)
    if pool is not None:
        print(f"Planning: {plan_workers} worker processes around a GPU network server (plan_server.py)", flush=True)
    counts: dict[str, dict[int, int | None]] = {}
    largest = [0]
    seed_cache = online.validation.get("true_counts_cache")
    if seed_cache and Path(seed_cache).exists():
        with open(seed_cache, "rb") as f:
            for key, table in pickle.load(f).items():
                counts[key] = {m: c for m, c in table.items() if c is not None}
                largest[0] = max([largest[0], *counts[key].values()])
        print(f"Seeded counts from {seed_cache}: {sum(len(t) for t in counts.values()):,}", flush=True)
    # counts memoised across runs (count_memo.py): a subset counted by any earlier run is not sent to QLever again
    memo_path = online.get("count_memo", None) or str(Path(online.output_directory) / "count_memo.pkl")
    memo = None if str(memo_path).lower() == "none" else CountMemo(memo_path)
    memo_seen = set()
    if memo is not None:
        print(f"Count memo {memo_path}: {len(memo):,} counts of {len(memo.table):,} queries", flush=True)

    def known_counts(q):
        """counts[q.key], with the memo's counts of q added the first time q is seen in this run."""
        table = counts.setdefault(q.key, {})
        if memo is not None and q.key not in memo_seen:
            memo_seen.add(q.key)
            for m, c in memo.known(q.key, q.patterns).items():
                if table.get(m) is None:
                    table[m] = c
                    largest[0] = max(largest[0], c)
        if q.key in failed_keys and not count_root:      # failed with QLever's plan: not sent again
            table.setdefault(fq.root_mask(q.n), None)
        return table

    reads: dict[str, dict] = {}                          # query -> {(other operand, pattern): rows read or None}

    def true_cost(q):
        """(tree, counts, bound) -> (true cost, failed counts used) in the run's cost: C_out, or the QLever cost."""
        if qcost is None:
            return plan_cost
        sizes, var_masks = pattern_sizes(q), variable_masks(q.patterns)
        return lambda t, c, bound=None: plan_work(t, c, sizes, var_masks, reads.get(q.key, {}), qcost, bound)

    def count_missing(pairs, splits=None):
        """Counts of the masks of [(query, masks)] not known yet; with a QLever cost also the reads of the splits
        {query key: [(A, B)]} with a lazily read pattern operand."""
        tasks = []
        for q, masks in pairs:
            known = known_counts(q)
            tasks += [((q.key, m), count_query(q.patterns, m)) for m in dict.fromkeys(masks) if m not in known]
            if qcost is not None and splits:
                tasks += read_tasks(q, splits.get(q.key, []), qcost, reads.setdefault(q.key, {}), set())
        tasks = list(dict(tasks).items())
        start = time.perf_counter()
        results = count_subsets(tasks, endpoints, float(online.count_timeout_s)) if tasks else {}
        return store_counts(results), sum(v is None for v in results.values()), time.perf_counter() - start

    def store_counts(results):
        """Subset counts and reads into counts / reads; plan executions (keys (query, "plan", id)) are not taken here.
        Returns how many results it took."""
        results = {key: value for key, value in results.items() if len(key) not in (3, 5)}   # plans / sampled runs
        for key, value in results.items():
            if len(key) == 4:                          # a ReadTask (query, "read", A, B): reads of its patterns
                table = reads.setdefault(key[0], {})
                for m, other in ((key[2], key[3]), (key[3], key[2])):
                    if not m & (m - 1):
                        table[(other, m.bit_length() - 1)] = None if value is None else value.get(m.bit_length() - 1)
                continue
            q_key, m = key
            counts[q_key][m] = value
            if value is not None:
                largest[0] = max(largest[0], value)
        return len(results)

    # sampled labels (plan_sampling.py): the joins of a failed plan execution from sampled executions, training only
    # (never in counts: validation, the count memo and the realized regret keep exact counts)
    s_cfg = (pc_cfg.get("sampling") or {"enabled": False}) if plan_counting else {"enabled": False}
    sampling = dict(s_cfg) if bool(s_cfg.get("enabled", False)) else None
    sampled_labels: dict[str, dict[int, float]] = {}
    check_memo = CountMemo(str(sampling["check_memo"])) if sampling is not None and sampling.get("check_memo") else None
    if sampling is not None:
        print(f"Sampling: a failed plan execution's joins from sampled executions (budget {float(sampling['budget_rows']):g} "
              f"rows per join, levels x{int(sampling['level_factor'])}, trusted: 2 repeats >= {int(sampling['min_rows'])} "
              f"rows within {float(sampling['agree'])}x) instead of the subset fallback", flush=True)

    def train_table(key):
        """A query's training counts: the exact counts, with trusted sampled labels for its failed / unknown joins."""
        table = counts[key]
        extra = sampled_labels.get(key)
        if not extra:
            return table
        out = dict(table)
        for m, v in extra.items():
            if out.get(m) is None:
                out[m] = int(round(v))
        return out

    direct_keys: set[str] = set()                        # sampled at once: failed queries, earlier failed executions

    def place(q, trees):
        """Samplers {mask: m} per tree (plan_sampling.placement) from the current model's estimates of its joins."""
        ms = sorted({m for t in trees for m in bushy.internal_masks(t)})
        with torch.no_grad():
            est = dict(zip(ms, soft_dp.model_subset_logcards(model, q.data, torch.tensor(ms), device).tolist()))
        sizes = pattern_sizes(q)
        size = lambda m: sizes[m.bit_length() - 1] if not m & (m - 1) else math.expm1(est[m])
        return [plan_sampling.placement(t, size, float(sampling["budget_rows"]), int(sampling.get("keep_rows", 1000)))
                for t in trees]

    def sample_plans(plans, pre=None):
        """plans [(query, tree, missing masks, samplers)]; pre {index: (rep 0, rep 1)} of level 0 already run (the
        plans sampled at once, in the count stream). Runs what is left of level 0 (both repeats), level 1 for the
        plans whose level 0 failed, and stores exact counts and trusted sampled labels. -> stats."""
        start = time.perf_counter()
        pre = pre or {}
        timeout_s = float(sampling.get("timeout_s", online.count_timeout_s))
        factor = int(sampling["level_factor"])
        ok = lambda r: r is not None and r["ok"]

        def run(specs):                                  # [(plan index, samplers)] -> [result or None]
            tasks = [((x, k), plan_sampling.SampledPlanTask(plans[x][1], plans[x][0].patterns, sm, timeout_s))
                     for k, (x, sm) in enumerate(specs)]
            res = count_subsets(tasks, endpoints, timeout_s) if tasks else {}
            return [res.get((x, k)) for k, (x, _) in enumerate(specs)]

        todo = [x for x in range(len(plans)) if x not in pre]
        first = dict(zip(todo, run([(x, plans[x][3]) for x in todo])))
        up = {x: {m: v * factor for m, v in plans[x][3].items()} for x in range(len(plans))
              if not (ok(pre[x][0]) and ok(pre[x][1]) if x in pre else ok(first[x]))}
        rep_x = [x for x in todo if ok(first[x])]
        out2 = run([(x, plans[x][3]) for x in rep_x] + list(up.items()))
        second = dict(zip(rep_x, out2[:len(rep_x)]))
        up_first = dict(zip(up, out2[len(rep_x):]))
        up_x = [x for x in up if ok(up_first[x])]
        up_second = dict(zip(up_x, run([(x, up[x]) for x in up_x])))
        stats = {"plans": len(plans), "direct": len(pre), "ok_level0": 0, "ok_level1": 0, "failed": 0,
                 "sampled_joins": 0, "trusted": 0, "exact": 0, "still_failed": 0}
        errors = []
        for x, (q, tree, missing, samplers) in enumerate(plans):
            if x in up:
                reps, used, level = [up_first[x], up_second.get(x)], up[x], 1
            else:
                reps, used, level = (list(pre[x]) if x in pre else [first[x], second.get(x)]), samplers, 0
            table = counts[q.key]
            if not (ok(reps[0]) and ok(reps[1])):
                stats["failed"] += 1
                for m in missing:                        # failed both ways: a failed count, as after the fallback
                    if table.get(m) is None:
                        table[m] = None
                        stats["still_failed"] += 1
                continue
            stats[f"ok_level{level}"] += 1
            exact, trusted, n_sampled = plan_sampling.combine(used, reps, int(sampling["min_rows"]),
                                                              float(sampling["agree"]))
            stats["sampled_joins"] += n_sampled
            if check_memo is not None:                   # accuracy: trusted labels against exact counts known elsewhere
                truth = {**check_memo.known(q.key, q.patterns), **{m: c for m, c in table.items() if c is not None}}
                for m, v in trusted.items():
                    if truth.get(m) is not None:
                        errors.append(abs(math.log((v + 1) / (truth[m] + 1))))
            for m, v in exact.items():
                if table.get(m) is None:
                    table[m] = v
                    largest[0] = max(largest[0], v)
                    stats["exact"] += 1
            for m, v in trusted.items():
                if table.get(m) is None:
                    sampled_labels.setdefault(q.key, {})[m] = v
                    stats["trusted"] += 1
            for m in missing:
                if m not in table:
                    table[m] = None
                    stats["still_failed"] += m not in trusted
        if errors:
            e = np.array(errors)
            stats["checked"] = {"n": len(e), "within_1.5x": round(float(np.mean(e <= math.log(1.5))), 4),
                                "within_2x": round(float(np.mean(e <= math.log(2))), 4),
                                "median_abs_log": round(float(np.median(e)), 4)}
        stats["seconds"] = round(time.perf_counter() - start, 1)
        return stats

    # --- validation --------------------------------------------------------------------------------
    reference = {}
    best0 = {}                                           # query -> cheapest plan of any planner at round 0 (fixed)
    lat_cfg = online.validation.get("latency") or {}     # validation_latency.py: real execution times of a subset

    def validate(round_index):
        model.eval(), net.eval()
        start = time.perf_counter()
        plans = {}
        robust = epi is not None and bool(ecfg.robust_validation)
        oracle = robust and bool(ecfg.robust_oracle)
        candidates: dict[str, list] = {}
        if robust:                                       # the same sampled models every validation
            robust_z = torch.randn(int(ecfg.robust_indexes), epi.index_dim, device=device,
                                   generator=torch.Generator(device=device.type).manual_seed(int(online.seed) + 7919))
        for v in tqdm(validation, desc="Planning (validation)", file=sys.stdout, mininterval=30):
            ours = plan_query(model, net, v, degrees, device, widths, reference=bool(fcfg.reference_planners),
                              per_forest=per_forest, heuristic=qcost)
            plans[v.key] = {(k if k.startswith("est") else f"value {k}"): t for k, t in ours.items()} | gnce_plans[v.key]
            if robust:
                ctx = fv.QueryContext(v.n, v.neighbour_masks, v.patterns, degrees, encoder(model, v, device))
                trees = list(fv.beam_plans(net, ctx, [widths[-1]], all_trees=[True])[0][0])
                for stat in ("mean", "p90"):
                    (goo, beam), _ = fv.beam_plans(net, ctx, [1, widths[-1]], all_trees=[False, True],
                                                   robust={"epinet": epi, "indexes": robust_z, "stat": stat})
                    plans[v.key][f"value robust-{stat} GOO"] = goo[0]
                    plans[v.key][f"value robust-{stat} beam-{widths[-1]}"] = beam[0]
                    trees += beam
                candidates[v.key] = list(dict.fromkeys(bushy.canonical(t) for t in trees))
        planned = time.perf_counter() - start
        extra = {k: [m for t in ts for m in bushy.internal_masks(t)] for k, ts in candidates.items()} if oracle else {}
        new, failed, seconds = count_missing([(v, [m for t in plans[v.key].values() for m in bushy.internal_masks(t)]
                                               + extra.get(v.key, [])) for v in validation],
                                             {v.key: [x for t in plans[v.key].values() for x in plan_internal_splits(t)]
                                              for v in validation} if qcost is not None else None)
        if oracle:
            for v in validation:
                bound = failed_bound(counts[v.key], largest[0])
                costs = [(plan_cost(t, counts[v.key], bound)[0], i) for i, t in enumerate(candidates[v.key])]
                costs = [(c, i) for c, i in costs if c is not None]
                if costs:
                    plans[v.key]["oracle best cand"] = candidates[v.key][min(costs)[1]]
        names = list(plans[validation[0].key])
        costed = {name: {v.key: plan_cost(plans[v.key][name], counts[v.key], failed_bound(counts[v.key], largest[0]))
                         for v in validation} for name in names}
        cost = {name: {k: c for k, (c, _) in table.items()} for name, table in costed.items()}
        imputed = {name: sum(i > 0 for _, i in table.values()) for name, table in costed.items()}
        if round_index == 0:
            reference.update({name: dict(c) for name, c in cost.items()})
            best0.update({v.key: max(min(c[v.key] for c in cost.values() if c[v.key] is not None), 1) for v in validation})
        summary = {"round": round_index, "counted": new, "failed": failed, "count_s": round(seconds, 1),
                   "plan_s": round(planned, 1), "planners": {}}

        def ratios(name, base, keep=lambda n: True):
            return np.array([math.log(max(cost[name][v.key], 1) / max(base[v.key], 1)) for v in validation if keep(v.n)
                             and cost[name][v.key] is not None and base.get(v.key) is not None])

        def geo(name, base):
            out = {}
            for b, keep in BUCKETS.items():
                r = ratios(name, base, keep)
                out[b] = round(float(np.exp(np.mean(r))), 4) if len(r) else None
            return out
        for name in names:
            ours = not name.startswith("GNCE")
            r0 = ratios(name, reference[name]) if ours else np.array([])
            summary["planners"][name] = {"vs_GNCE_GOO": geo(name, cost["GNCE GOO"]), "plans_with_failed_count": imputed[name],
                                         "vs_round_0": geo(name, reference[name]) if ours else None,
                                         "vs_round_0_10x": [int((r0 < -math.log(10)).sum()), int((r0 > math.log(10)).sum())] if ours else None}
            rb = np.array([max(cost[name][v.key], 1) / best0[v.key] for v in validation if cost[name][v.key] is not None])
            summary["planners"][name]["vs_best_round_0"] = {**{f"p{q}": round(float(np.percentile(rb, q)), 3) for q in PERCENTILES},
                                                            ">2x": round(float(np.mean(rb > 2)), 4), ">10x": round(float(np.mean(rb > 10)), 4)}
        work = {}
        if qcost is not None:                            # the run's own cost: QLever's, vs GNCE GOO
            work = {name: {v.key: true_cost(v)(plans[v.key][name], counts[v.key], failed_bound(counts[v.key], largest[0]))[0]
                           for v in validation} for name in names}
            for name in names:
                r = [math.log(max(work[name][k], 1) / max(work["GNCE GOO"][k], 1)) for k in work[name]
                     if work[name][k] is not None and work["GNCE GOO"][k] is not None]
                summary["planners"][name]["work_vs_GNCE_GOO"] = round(float(np.exp(np.mean(r))), 4) if r else None
        latency = {}
        if lat_cfg and int(lat_cfg.get("n_queries", 0)) > 0:   # real execution times of the main planners' plans
            start_l = time.perf_counter()
            lat_ref = str(lat_cfg.get("reference", "GNCE GOO"))
            chosen = list(dict.fromkeys([p for p in lat_cfg.planners if p in names] + [lat_ref]))
            n_lat = int(lat_cfg.n_queries)                   # every k-th validation query (a fixed selection)
            subset = validation[::max(1, len(validation) // n_lat)][:n_lat]
            latency = validation_latency.measure([(v.key, v.patterns, {p: plans[v.key][p] for p in chosen}) for v in subset],
                                                 endpoints, int(lat_cfg.get("repeats", 3)), float(lat_cfg.get("timeout_s", 30)))
            summary["latency"] = validation_latency.summary(latency, [p for p in chosen + ["native"] if p != lat_ref],
                                                            lat_ref, float(lat_cfg.get("timeout_s", 30)) * 1000)
            summary["latency"]["seconds"] = round(time.perf_counter() - start_l, 1)
        with open(run_directory / "validation.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        with open(run_directory / f"validation-{round_index}.json", "w") as f:
            json.dump({v.key: {"n": v.n, "family": v.family, **{name: {"plan": bushy.to_json(plans[v.key][name]),
                       "true_cout": cost[name][v.key], "failed_counts": costed[name][v.key][1],
                       **({"true_work": work[name][v.key]} if work else {}),
                       **({"latency_ms": latency[v.key][name]} if v.key in latency and name in latency[v.key] else {})}
                       for name in names},
                       **({"native latency_ms": latency[v.key]["native"]} if v.key in latency else {})}
                       for v in validation}, f)
        print(f"\n[validation round {round_index}] true C_out, geomean vs GNCE GOO ({new:,} new counts, "
              f"{failed} failed, {seconds:.0f}s; planning {planned:.0f}s):", flush=True)
        print(f"  {'planner':26s}" + "".join(f"{b:>8s}" for b in BUCKETS) + "  failed*   vs round 0 (all)   >10x better/worse",
              flush=True)
        for name in names:
            p = summary["planners"][name]
            line = f"  {name:26s}" + "".join(f"{x:8.3f}" if x is not None else f"{'-':>8s}" for x in p["vs_GNCE_GOO"].values())
            line += f"{imputed[name]:9d}"
            if p["vs_round_0"]:
                line += f"   {p['vs_round_0']['all']:.3f}            {p['vs_round_0_10x'][0]:4d} / {p['vs_round_0_10x'][1]:<4d}"
            print(line, flush=True)
        print("  * plans with a failed count, costed at the query's failed-count bound (2 x its largest count)", flush=True)
        if work:
            print("  QLever cost (the run's objective), geomean vs GNCE GOO: " + ", ".join(
                f"{name} {summary['planners'][name]['work_vs_GNCE_GOO']}" for name in names), flush=True)
        if latency:
            lat = summary["latency"]
            ref = str(lat_cfg.get("reference", "GNCE GOO"))
            print(f"  execution latency ({lat['queries']} queries, {lat_cfg.get('repeats', 3)} repeats, {lat['seconds']:.0f}s), "
                  f"geomean vs {ref}: " + ", ".join(f"{p} {lat[p][f'vs_{ref}']} ({lat[p]['geomean_ms']} ms, {lat[p]['timeouts']} "
                                                   f"timeouts)" for p in lat if isinstance(lat[p], dict)), flush=True)
        print(f"  per-query C_out / the cheapest plan of any planner at round 0 (fixed reference; the tail):", flush=True)
        print(f"  {'planner':26s}" + "".join(f"{'p' + str(q):>8s}" for q in PERCENTILES) + f"{'> 2x':>8s}{'> 10x':>8s}", flush=True)
        for name in names:
            p = summary["planners"][name]["vs_best_round_0"]
            print(f"  {name:26s}" + "".join(f"{p['p' + str(q)]:8.2f}" for q in PERCENTILES)
                  + f"{p['>2x']:8.1%}{p['>10x']:8.1%}", flush=True)
        if epi is not None:
            pick = np.random.default_rng(round_index)
            pairs = []
            for v in validation:
                multi = [m for m, c in counts[v.key].items() if c is not None and m & (m - 1)]
                chosen = pick.choice(len(multi), min(8, len(multi)), replace=False) if multi else []
                pairs.append((v, {multi[i]: counts[v.key][multi[i]] for i in chosen}))
            cal = card_calibration(model, net, epi, pairs, device, generator=generator)
            with open(run_directory / "validation.jsonl", "a") as f:
                f.write(json.dumps({"round": round_index, "epinet_card_calibration": cal}) + "\n")
            print(f"  epinet, subset estimates of the validation plans (never trained on): {cal}", flush=True)
            epi.save(run_directory / f"epinet-{round_index}.pt")
        torch.save(model.state_dict(), run_directory / f"model-{round_index}.pt")
        net.save(run_directory / f"planner-{round_index}.pt")
        with open(run_directory / "counts.pkl", "wb") as f:
            pickle.dump(counts, f)
        if memo is not None:
            memo.save(counts)
        if qcost is not None:
            with open(run_directory / "reads.pkl", "wb") as f:
                pickle.dump(reads, f)
        if latency_on:
            with open(run_directory / "latency.pkl", "wb") as f:
                pickle.dump(lat_ms, f)

    forced_known: dict[tuple, int | None] = {}            # (query key, plan id) -> count of the forced plan, None: failed
    forced_endpoints = list(vf_cfg.get("forced_endpoints") or []) or endpoints

    def validate_failed(round_index):
        """The failed validation queries, reported apart (failed_queries.py): C_out of the counted plans (subsets
        counted as in the main validation, the whole query not sent) and SAVED, each planner's whole plan forced."""
        if not failed_validation:
            return
        model.eval(), net.eval()
        start = time.perf_counter()
        plans = {}
        for v in tqdm(failed_validation, desc="Planning (failed validation)", file=sys.stdout, mininterval=30):
            ours = plan_query(model, net, v, degrees, device, widths, reference=bool(fcfg.reference_planners),
                              per_forest=per_forest)
            plans[v.key] = {(k if k.startswith("est") else f"value {k}"): t for k, t in ours.items()} | failed_gnce_plans[v.key]
        planned = time.perf_counter() - start
        new, failed, seconds = count_missing([(v, [m for t in plans[v.key].values() for m in bushy.internal_masks(t)])
                                              for v in failed_validation])
        names = list(plans[failed_validation[0].key])
        forced_names = [n for n in vf_cfg.get("forced_planners", ["value beam-8", "est beam-8", "GNCE beam-8"]) if n in names]
        tasks = fq.forced_tasks(failed_validation, plans, forced_names, forced_known)
        t_forced = time.perf_counter()
        forced_known.update(count_subsets(tasks, forced_endpoints, float(vf_cfg.get("forced_timeout_s", 60))) if tasks else {})
        forced_s = time.perf_counter() - t_forced
        saved = fq.saved_summary(failed_validation, plans, forced_names, forced_known, "GNCE beam-8")
        costed = {name: {v.key: plan_cost(plans[v.key][name], counts[v.key], failed_bound(counts[v.key], largest[0]))
                         for v in failed_validation} for name in names}
        partial = {name: sum(fq.all_plans_failed(v.n, [plans[v.key][name]], counts[v.key]) for v in failed_validation)
                   for name in names}
        summary = {"round": round_index, "queries": len(failed_validation), "counted": new, "failed": failed,
                   "count_s": round(seconds, 1), "plan_s": round(planned, 1), "forced_counted": len(tasks),
                   "forced_s": round(forced_s, 1), "saved": saved, "planners": {}}
        for name in names:
            r = [math.log(max(costed[name][k][0], 1) / max(costed["GNCE GOO"][k][0], 1)) for k in costed[name]
                 if costed[name][k][0] is not None and costed["GNCE GOO"][k][0] is not None]
            summary["planners"][name] = {"vs_GNCE_GOO": round(float(np.exp(np.mean(r))), 4) if r else None,
                                         "plans_with_failed_join": partial[name]}
        with open(run_directory / "validation_failed.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        with open(run_directory / f"validation-failed-{round_index}.json", "w") as f:
            json.dump({v.key: {"n": v.n, **{name: {"plan": bushy.to_json(plans[v.key][name]), "true_cout": costed[name][v.key][0],
                                                   "forced_count": forced_known.get((v.key, fq.plan_id(plans[v.key][name])), "-")}
                                            for name in names}} for v in failed_validation}, f)
        print(f"\n[failed validation round {round_index}] {len(failed_validation)} failed queries ({new:,} new subset counts, "
              f"{failed} failed, {seconds:.0f}s; {len(tasks)} forced plans counted in {forced_s:.0f}s; planning {planned:.0f}s)",
              flush=True)
        print(f"  {'planner':26s}{'C_out vs GNCE GOO':>18s}{'plans w/ failed join':>22s}{'saved (forced)':>16s}"
              f"{'both / only / only GNCE':>26s}", flush=True)
        for name in names:
            p, s = summary["planners"][name], saved.get(name)
            geo = f"{p['vs_GNCE_GOO']:.3f}" if p["vs_GNCE_GOO"] is not None else "-"
            line = f"  {name:26s}{geo:>18s}{p['plans_with_failed_join']:>22d}"
            if s:
                line += f"{s['saved']:>9d} / {s['of']:<4d}"
                if "both" in s:
                    line += f"{s['both']:>12d} / {s['only_this']} / {s['only_reference']}"
            print(line, flush=True)
        print("  C_out: subsets counted with QLever's plan, a failed join at the query's failed-count bound; the whole "
              "query (failed, shared by every plan) at the same bound in every plan", flush=True)

    # --- training ------------------------------------------------------------------------------------
    groups = [{"params": list(model.parameters()), "lr": float(online.lr)}, {"params": list(net.parameters()), "lr": float(fcfg.lr)}]
    if epi is not None:
        groups.append({"params": epi.trainable(), "lr": float(ecfg.lr)})
    optimizer = torch.optim.AdamW(groups, weight_decay=float(online.weight_decay))
    trainable = list(model.parameters()) + list(net.parameters())   # the epinet is clipped on its own
    seen: dict[str, Query] = {}
    plans_of: dict[str, list] = {}                       # query -> counted plans (canonical, most recent last)
    parts: dict[str, tuple] = {}                         # query -> (build_query_data part, counts seen, plans seen)
    weights = {"l1_raw": float(online.l1_weight), "l1_bound": float(fcfg.bound_l1_weight), "value": float(fcfg.value_weight),
               "w": float(fcfg.w_loss_weight), "plan": 0.0 if beam_loss else float(online.plan_weight),
               "consistency": float(fcfg.consistency_weight),
               "beam": float(online.plan_weight) if beam_loss else 0.0,          # replaces the per-state plan loss
               "l1_read": float(ccfg.get("read_l1_weight", 1.0)) if qcost is not None else 0.0,
               "l1_latency": float(tl_cfg.get("l1_weight", 1.0)) if latency_on else 0.0}
    lf = online.get("label_filter") or {}
    filter_impossible, filter_redundant = bool(lf.get("impossible_zeros", False)), bool(lf.get("redundant_zeros", False))
    pr = online.get("pretrain_replay") or {}
    replay_set = None
    if pr.get("labels"):
        replay_set = pretrain_labels(str(pr["labels"]), train_dataset, train_pool)
        replay_q, replay_w = int(pr.get("queries_per_batch", 32)), float(pr.get("weight", 1.0))
        replay_rng = np.random.default_rng(int(online.seed) + 7919)      # own stream: the run's draws stay as before
        print(f"Pretraining label replay: {len(replay_set[0]):,} training queries, "
              f"{sum(len(m) for m in replay_set[1]):,} labels, {replay_q} queries per step at weight {replay_w}", flush=True)
    label_max: dict[int, float] = {}                     # training query index -> its largest pretraining label
    if sampling is not None and str(sampling.get("select", "failed")) == "large":
        source = replay_set if replay_set is not None else pretrain_labels(str(sampling["labels"]), train_dataset, train_pool)
        label_max = {i: float(np.expm1(t.max())) for i, t in zip(source[0], source[2]) if len(t)}
        print(f"Sampling select large: {sum(v >= float(sampling['large_rows']) for v in label_max.values()):,} of "
              f"{len(label_max):,} training queries have a pretraining label >= {float(sampling['large_rows']):g} rows",
              flush=True)
    beams_of: dict[str, dict] = {}                      # query -> its last deployed beam's trace (the beam loss)
    beam_version: dict[str, int] = {}
    value_target = "v"
    if epi is not None:
        value_target = ("w" if float(fcfg.w_loss_weight) > 0 else "v") if str(ecfg.value_target) == "auto" else str(ecfg.value_target)
        print(f"Epinet value head target: {'W against W*' if value_target == 'w' else 'V against log G'}", flush=True)
    rcfg = online.replay
    prioritized = bool(rcfg.prioritized)
    if prioritized and epi is not None and int(ecfg.train_select_factor) > 1:
        raise ValueError("online.replay.prioritized and epinet.train_select_factor > 1 both choose the training batches")
    by_decision = prioritized and str(rcfg.priority) == "decision"
    if by_decision and (epi is None or not bool(ecfg.thompson) or int(online.explore_plans) < 1):
        raise ValueError("online.replay.priority decision needs the epinet with Thompson exploration beams")
    if str(rcfg.priority) not in ("decision", "realized"):
        raise ValueError(f"online.replay.priority: decision or realized, not {rcfg.priority}")
    decision_of: dict[str, float] = {}                  # query -> decision uncertainty D of its last execution
    disagree_of: dict[str, float] = {}                  # query -> share of Thompson indexes preferring another plan
    regret_of: dict[str, float] = {}                    # query -> realized regret of its last execution
    deployed_of: dict[str, tuple] = {}                  # query -> its deployed plan in its last execution

    def probabilities(keys):
        table = decision_of if by_decision else regret_of
        top = max(table.values(), default=0.0)           # queries without a priority yet: the largest (seen once)
        return replay_probabilities([table.get(k, top) for k in keys], float(rcfg.alpha), float(rcfg.floor),
                                    float(rcfg.eps), float(rcfg.cap))
    tau = float(online.plan_tau)
    next_index = 0
    next_failed = 0

    def draw(dataset, pool, start, count, failed):
        """`count` new queries from the pool (cyclic from `start`), retired ones skipped; (queries, next start)."""
        out, i = [], start
        while len(out) < count and i - start < len(pool):
            q = Query(dataset[pool[i % len(pool)]])
            if not failed:                               # its largest pretraining label (sampling select "large")
                q.label_max = label_max.get(pool[i % len(pool)])
            i += 1
            if q.key in retirement:
                continue
            if failed:
                failed_keys.add(q.key)
            out.append(q)
        return out, i

    if online.validation.at_start:
        validate(0)
        validate_failed(0)
    for round_index in range(1, int(online.rounds) + 1):
        t0 = time.perf_counter()
        keys = [k for k in seen if k not in retirement]
        n_revisit = min(int(round(float(online.revisit_fraction) * int(online.queries_per_round))), len(keys))
        p_revisit = probabilities(keys) if prioritized and bool(rcfg.revisits) and keys else None
        batch = [seen[k] for k in rng.choice(keys, n_revisit, replace=False, p=p_revisit)] if n_revisit else []
        model.eval(), net.eval()
        n_new = int(online.queries_per_round) - len(batch)
        factor = int(ecfg.select_pool_factor) if epi is not None else 1
        n_normal, n_failed_new = fq.new_query_split(n_new * factor, failed_fraction if failed_pool else 0.0)
        candidates, next_index = draw(train_dataset, train_pool, next_index, n_normal, False)
        if n_failed_new:
            more, next_failed = draw(failed_dataset, failed_pool, next_failed, n_failed_new, True)
            candidates += more
        selection = None
        if factor > 1 and n_new:
            priority = fe.query_priorities(net, epi, start_items(model, candidates, device), device,
                                           int(ecfg.n_indexes_priority), generator)
            top = sorted(torch.topk(priority, n_new).indices.tolist())
            selection = {"pool": len(candidates), "pool_mean_n": round(float(np.mean([q.n for q in candidates])), 2),
                         "selected_mean_n": round(float(np.mean([candidates[i].n for i in top])), 2),
                         "pool_mean_priority": round(float(priority.mean()), 4),
                         "selected_mean_priority": round(float(priority[top].mean()), 4)}
            candidates = [candidates[i] for i in top]
        new_keys = {q.key for q in candidates}
        batch += candidates
        stream = counter.begin()                         # counted in its own process while planning goes on
        queued = set()
        round_trees: dict[str, list] = {}                 # query -> its plans counted this round (retirement)

        def planned(q, width, plans, kept):                  # a planned query: its count tasks and plans
            round_trees[q.key] = list(plans.values())
            deployed = f"beam-{width}" if width > 1 else "GOO"
            known = known_counts(q)
            tasks = []
            executing_trees = set()                              # executed now: their reads come with the execution
            if plan_counting:                                    # each plan with an unknown join: one forced execution
                masks, executing = [], set()
                todo = [t for t in dict.fromkeys(bushy.canonical(t) for t in plans.values())
                        if (q.key, fq.plan_id(t)) not in executed and (q.key, "plan", fq.plan_id(t)) not in queued
                        and (q.key, "sample", fq.plan_id(t), 0, 0) not in queued
                        and not (all(m in known for m in bushy.internal_masks(t))
                                 and (not latency_on or all(k in lat_ms.get(q.key, {}) for k in plan_latency_keys(t, vmasks(q)))))]
                select = str(sampling.get("select", "failed")) if sampling is not None else None
                direct = sampling is not None and bool(sampling.get("direct", True)) \
                    and (q.key in direct_keys or q.key in failed_keys or select == "all"
                         or (select == "large" and (getattr(q, "label_max", None) or 0) >= float(sampling["large_rows"])))
                placed = place(q, todo) if direct and todo else [{}] * len(todo)
                for t, samplers in zip(todo, placed):
                    pid = fq.plan_id(t)
                    if samplers:                                 # known to fail: two sampled runs at once (level 0)
                        timeout_s = float(sampling.get("timeout_s", online.count_timeout_s))
                        direct_specs[(q.key, pid)] = (q, t, samplers)
                        for rep in (0, 1):
                            tasks.append(((q.key, "sample", pid, 0, rep),
                                          plan_sampling.SampledPlanTask(t, q.patterns, samplers, timeout_s)))
                        executing.update(bushy.internal_masks(t))
                        continue
                    task = PlanTask(t, q.patterns, timeouts.timeout(q.key))
                    plan_tasks[(q.key, "plan", pid)] = task
                    tasks.append(((q.key, "plan", pid), task))
                    executing.update(task.masks)
                    executing_trees.add(t)
            else:
                masks, executing = [m for t in plans.values() for m in bushy.internal_masks(t)], set()
            if bool(fcfg.count_candidates):
                masks += candidate_masks(plans[deployed], q)
            tasks += [((q.key, m), count_query(q.patterns, m)) for m in dict.fromkeys(masks)
                      if m not in known and m not in executing and (q.key, m) not in queued]
            if qcost is not None:                                # reads of the splits with a lazily read pattern
                splits = [x for t in plans.values() if bushy.canonical(t) not in executing_trees
                          for x in plan_internal_splits(t)]
                if bool(fcfg.count_candidates):
                    splits += candidate_splits(plans[deployed], q)
                tasks += read_tasks(q, splits, qcost, reads.setdefault(q.key, {}), queued)
            queued.update(key for key, _ in tasks)
            stream.add(tasks)                                    # counted while the next queries are planned
            deployed_of[q.key] = bushy.canonical(plans[deployed])
            if beam_loss:
                beams_of[q.key] = {"width": width, "kept": kept}
                beam_version[q.key] = beam_version.get(q.key, 0) + 1
            known = plans_of.setdefault(q.key, [])
            for t in plans.values():
                c = bushy.canonical(t)
                if c in known:
                    known.remove(c)
                known.append(c)
            del known[:-int(fcfg.max_plans_per_query)]

        widths_of = [int(rng.choice(beam_widths)) if beam_loss else int(online.deployed_width) for _ in batch]
        if pool is None:                                     # in this process, one query at a time
            for q, width in tqdm(list(zip(batch, widths_of)), desc="Planning", file=sys.stdout, mininterval=30):
                plans, det = plan_query(model, net, q, degrees, device, [width], int(online.explore_plans),
                                        float(online.explore_sigma), generator, bool(online.count_beam_alternatives),
                                        epinet=epi, thompson=epi is not None and bool(ecfg.thompson), details=True,
                                        per_forest=per_forest, explore_width=int(online.deployed_width),
                                        trace_kept=beam_loss)
                if det["indexes"] is not None:                   # decision uncertainty over this execution's plans
                    deployed = f"beam-{width}" if width > 1 else "GOO"
                    trees = list(dict.fromkeys([bushy.canonical(plans[deployed])] + [bushy.canonical(t) for t in plans.values()]))
                    decision_of[q.key], disagree_of[q.key] = decision_uncertainty(net, epi, det["ctx"], trees, det["indexes"])
                planned(q, width, plans, det["kept"])
        else:                                                # plan_workers processes around this GPU server
            groups_of = [plan_groups([w], int(online.explore_plans), float(online.explore_sigma),
                                     bool(online.count_beam_alternatives), False, int(online.deployed_width))
                         for w in widths_of]
            jobs = [((lambda q=q: fv.PlanState(fv.QueryContext(q.n, q.neighbour_masks, q.patterns, degrees, None), q,
                                               query_readout(model, q.data, device))),
                     {"n": q.n, "neighbour_masks": list(q.neighbour_masks), "patterns": list(q.patterns),
                      "widths": [g[1] for g in gs], "noises": [g[2] for g in gs], "all_trees": [g[3] for g in gs],
                      "per_forest": per_forest, "kept": beam_loss, "seed": int(online.seed) * 1_000_003 + round_index * 4096 + x})
                    for x, (q, gs) in enumerate(zip(batch, groups_of))]
            for x, out, kept in tqdm(pool.plan(net, jobs, encode_many), total=len(jobs), desc="Planning", file=sys.stdout,
                                     mininterval=30):
                planned(batch[x], widths_of[x], group_plans(groups_of[x], out),
                       [[t for g, t in step if g == 0] for step in kept] if kept is not None else None)
        pool_stats = dict(pool.stats) if pool is not None else None
        t1 = time.perf_counter()
        results = stream.finish()
        failed = sum(v is None for k, v in results.items() if len(k) == 2)
        new, count_s = store_counts(results), stream.seconds
        executions = None
        if plan_counting:                                # the plan executions: their joins, timeouts, follow-ups
            executions = {"n": 0, "ok": 0, "errors": {}, "joins": 0, "fallback": 0, "fallback_counted": 0,
                          "fallback_s": 0.0, "timeout_s": [], "reads": 0, "latency": 0}
            followup, followup_keys, to_sample = [], set(), []
            by_key = {q.key: q for q in batch}
            for key, result in results.items():
                if len(key) != 3:
                    continue
                q_key, _, pid = key
                task = plan_tasks.pop(key)
                executed.add((q_key, pid))
                missing = merge_plan_result(counts[q_key], task, result)
                for r in (result or {}).get("rows", {}).values():
                    largest[0] = max(largest[0], r)
                if qcost is not None:                    # the lazily read patterns' reads, from the execution itself
                    q_of = by_key[q_key]
                    if result is not None and result["ok"]:
                        executions["reads"] += harvest_reads(reads.setdefault(q_key, {}), task, result,
                                                             pattern_sizes(q_of), qcost.lazy_rows)
                        if latency_on:
                            executions["latency"] += harvest_latency(lat_ms.setdefault(q_key, {}), task, result, vmasks(q_of))
                    else:                                # failed: its splits' reads are measured on their own
                        followup += read_tasks(q_of, plan_internal_splits(task.tree), qcost,
                                               reads.setdefault(q_key, {}), followup_keys)
                        followup_keys.update(k for k, _ in followup)
                executions["n"] += 1
                if result is not None:
                    timeouts.update(q_key, result["seconds"], result["ok"])
                    executions["timeout_s"].append(result["timeout_s"])
                    executions["joins"] += len(result["rows"])
                if result is not None and result["ok"]:
                    executions["ok"] += 1
                else:
                    kind = "no_response" if result is None else result["error"]
                    executions["errors"][kind] = executions["errors"].get(kind, 0) + 1
                if sampling is not None and not (result is not None and result["ok"]):
                    direct_keys.add(q_key)                 # its next plans are sampled at once
                    if missing:
                        to_sample.append((by_key[q_key], task, missing))   # sampled instead of the fallback
                        continue
                followup += [((q_key, m), count_query(task.patterns, m)) for m in missing]
            if sampling is not None and (to_sample or direct_specs):
                s_plans, pre = [], {}
                for (q_key, pid), (q_of, t, samplers) in direct_specs.items():   # sampled at once, level 0 run
                    pre[len(s_plans)] = (results.get((q_key, "sample", pid, 0, 0)), results.get((q_key, "sample", pid, 0, 1)))
                    executed.add((q_key, pid))
                    s_plans.append((q_of, t, [m for m in bushy.internal_masks(t) if counts[q_key].get(m) is None], samplers))
                direct_specs.clear()
                by_q: dict[str, list] = {}
                for q_of, task, missing in to_sample:
                    by_q.setdefault(q_of.key, []).append((q_of, task, missing))
                no_place = 0
                for jobs in by_q.values():
                    for (q_of, task, missing), samplers in zip(jobs, place(jobs[0][0], [j[1].tree for j in jobs])):
                        if samplers:
                            s_plans.append((q_of, task.tree, missing, samplers))
                        else:                            # the estimator sees no explosion: the subset fallback
                            no_place += 1
                            followup += [((q_of.key, m), count_query(q_of.patterns, m)) for m in missing]
                executions["sampling"] = {**sample_plans(s_plans, pre), "no_placement_plans": no_place}
            if followup:                                 # the fallback: joins a successful execution skipped (sibling
                start_f = time.perf_counter()            # empty) or a failed one did not finish, counted as subsets
                more = count_subsets(list(dict(followup).items()), endpoints, float(online.count_timeout_s))
                new += store_counts(more)
                failed += sum(v is None for v in more.values())
                executions["fallback"] = len(more)
                executions["fallback_counted"] = sum(v is not None for v in more.values())
                executions["fallback_s"] = round(time.perf_counter() - start_f, 1)
            executions["timeout_s"] = round(float(np.mean(executions["timeout_s"])), 2) if executions["timeout_s"] else None
            executions["queries_with_tightened_timeout"] = len(timeouts.best)
            new += executions["joins"]
        count_wait = time.perf_counter() - t1
        for q in batch:                                  # realized regret of this execution (true costs)
            r = realized_regret(deployed_of[q.key], plans_of[q.key], counts[q.key], failed_bound(counts[q.key], largest[0]),
                                true_cost(q))
            if r is not None:
                regret_of[q.key] = r
        executed_regret = [regret_of[q.key] for q in batch if q.key in regret_of]
        retired_now = [q.key for q in batch if retirement.update(q.key, q.n, round_trees.get(q.key, []), counts[q.key])]
        cal_card = cal_value = None
        if epi is not None:                              # this round's counts: not trained on yet
            fresh: dict[str, dict] = {}
            for (key, m), c in results.items():
                if c is not None and m & (m - 1) and len(fresh.setdefault(key, {})) < 16:
                    fresh[key][m] = c
            cal_card = card_calibration(model, net, epi, [(q, fresh.get(q.key, {})) for q in batch], device, generator=generator)
            if str(ecfg.sample_scale) == "auto":
                epi.scale_card.fill_(fe.fit_scale(float(epi.scale_card), cal_card))
        for q in batch:
            seen.pop(q.key, None)
            seen[q.key] = q
        while len(seen) > int(online.replay_queries):
            gone = next(iter(seen))
            seen.pop(gone), plans_of.pop(gone, None), parts.pop(gone, None), regret_of.pop(gone, None), deployed_of.pop(gone, None)
            beams_of.pop(gone, None), beam_version.pop(gone, None)
            decision_of.pop(gone, None), disagree_of.pop(gone, None)

        t2 = time.perf_counter()
        window = list(seen.values())
        stale = [(q, (len(counts[q.key]), tuple(plans_of[q.key]), len(reads.get(q.key, {})), beam_version.get(q.key, 0),
                      len(sampled_labels.get(q.key, {})), sum(len(v) for v in lat_ms.get(q.key, {}).values())))
                 for q in window]
        stale = [(q, state) for q, state in stale if q.key not in parts or parts[q.key][1] != state]
        built = builder.build([(q.n, q.neighbour_masks, q.patterns, plans_of[q.key], train_table(q.key),
                                training_bound(train_table(q.key)),
                                {"censored": censored is not None,
                                 "sizes": pattern_sizes(q) if qcost is not None else None,
                                 "reads": reads.get(q.key) if qcost is not None else None, "cost": qcost,
                                 "beam": beams_of.get(q.key) if beam_loss else None, "per_forest": per_forest,
                                 "l1_exclude": l1_excluded(train_table(q.key), filter_impossible, filter_redundant),
                                 "latency": latency_rows(q.key)})
                               for q, _ in stale])
        for (q, state), part in zip(stale, built):
            parts[q.key] = (part, state)
            if epi is not None:
                parts[q.key][0].update(fe.anchor_keys(parts[q.key][0], q.key))
        priority_w = None
        if epi is not None:
            fresh_q = [q for q in batch if q.key in new_keys][:256]
            cal_value = value_calibration(model, net, epi, fresh_q, [parts[q.key][0] for q in fresh_q], device,
                                          generator=generator, target=value_target)
            if str(ecfg.sample_scale) == "auto":
                epi.scale_value.fill_(fe.fit_scale(float(epi.scale_value), cal_value))
            if int(ecfg.train_select_factor) > 1:
                priority_w = fe.query_priorities(net, epi, start_items(model, window, device), device,
                                                 int(ecfg.n_indexes_priority), generator).cpu().numpy()
        t3 = time.perf_counter()
        model.train(), net.train()
        steps = max(1, int(float(online.gradient_passes_per_round) * len(window) / int(online.queries_per_batch)))
        stats = {k: [] for k in ("loss", "l1_raw", "l1_bound", "value", "w", "plan", "floor", "consistency", "choice",
                                 "epinet_card", "epinet_value", "trained_regret", "is_weight", "beam", "pools_kept",
                                 "l1_read", "l1_replay", "l1_latency")}
        B = min(int(online.queries_per_batch), len(window))
        p_train = iw = None
        if prioritized:
            p_train = probabilities([q.key for q in window])
            frac = (round_index - 1) / max(int(online.rounds) - 1, 1)
            beta = float(rcfg.beta_start) + (float(rcfg.beta_end) - float(rcfg.beta_start)) * frac
            iw = importance_weights(p_train, beta)
        for _ in range(steps):
            if priority_w is not None:                   # the top B of f x B window queries by priority
                cand = rng.choice(len(window), min(int(ecfg.train_select_factor) * B, len(window)), replace=False)
                picked = cand[np.argsort(-priority_w[cand], kind="stable")[:B]]
            else:
                picked = rng.choice(len(window), B, replace=False, p=p_train)
            chosen = [window[k] for k in picked]
            batch_parts = [parts[q.key][0] for q in chosen]
            x = multi_query_batch([(q, p["masks"].to(device)) for q, p in zip(chosen, batch_parts)], device)
            phi_b, l_b = phi_and_direct(model, *x)
            m_all = torch.cat([p["masks"] for p in batch_parts]).to(device)
            exact = torch.cat([history_dp.single_pattern_logcounts(q.data, p["masks"].to(device)) for q, p in zip(chosen, batch_parts)])
            l_b = torch.where((m_all & (m_all - 1)) == 0, exact, l_b)
            out = fv.forward_batch(net, batch_parts, phi_b, l_b, device, tau, bool(fcfg.stop_gradient),
                                   value_chunk=VALUE_CHUNK, hidden=epi is not None)
            qw = torch.tensor(iw[picked], dtype=torch.float32, device=device) if iw is not None else None
            res = fv.losses(out, tau, qw, censored=censored)
            if prioritized:
                stats["trained_regret"].append(float(np.mean([(decision_of if by_decision else regret_of).get(q.key, 0.0)
                                                              for q in chosen])))
                stats["is_weight"].append(float(iw[picked].mean()))
            warm = round_index <= int(fcfg.plan_warmup_rounds)      # V learns from its own targets before the plan loss
            loss = sum(w * res[k] for k, w in weights.items() if not (warm and k in ("plan", "beam")))
            if replay_set is not None:                   # pretraining labels of random training queries
                pick = replay_rng.choice(len(replay_set[0]), replay_q, replace=False)
                rq = [Query(train_dataset[replay_set[0][k]]) for k in pick]
                xr = multi_query_batch([(q, torch.from_numpy(replay_set[1][k]).to(device)) for q, k in zip(rq, pick)], device)
                l_r = phi_and_direct(model, *xr)[1]
                y_r = torch.from_numpy(np.concatenate([replay_set[2][k] for k in pick])).to(device)
                l1_replay = (l_r - y_r).abs().mean()
                loss = loss + replay_w * l1_replay
                stats["l1_replay"].append(float(l1_replay))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if epi is not None:                          # its inputs are detached: a separate, smaller graph
                eres = fe.losses(epi, net, out, phi_b, float(ecfg.sigma), int(ecfg.n_indexes_train), int(ecfg.max_rows), generator,
                                 value_target=value_target)
                (float(ecfg.weight) * (eres["card"] + eres["value"])).backward()
                stats["epinet_card"].append(float(eres["card"])), stats["epinet_value"].append(float(eres["value"]))
            torch.nn.utils.clip_grad_norm_(trainable, float(online.grad_clip))
            if epi is not None:
                torch.nn.utils.clip_grad_norm_(epi.trainable(), float(online.grad_clip))
            optimizer.step()
            stats["loss"].append(float(loss))
            for k in ("l1_raw", "l1_bound", "value", "w", "plan", "floor", "consistency"):
                stats[k].append(float(res[k]))
            stats["choice"].append(res["states_with_choice"] / max(res["states"], 1))
            if beam_loss:
                stats["beam"].append(float(res["beam"]))
                if res["pools"]:
                    stats["pools_kept"].append(res["pools_kept"] / res["pools"])
            if qcost is not None and res["read_labels"]:
                stats["l1_read"].append(float(res["l1_read"]))
            if latency_on and res["latency_labels"]:
                stats["l1_latency"].append(float(res["l1_latency"]))
        record = {"round": round_index, "queries": len(batch), "revisited": n_revisit, "counted": new, "failed": failed,
                  "plan_s": round(t1 - t0, 1), "count_s": round(count_s, 1), "count_wait_s": round(count_wait, 1),
                  "build_s": round(t3 - t2, 1),
                  "train_s": round(time.perf_counter() - t3, 1), "window": len(window), "steps": steps,
                  **{k: round(float(np.mean(v)), 4) for k, v in stats.items() if v}}
        if executions is not None:
            record["plan_executions"] = executions
        if failed_pool or retirement.limit:
            in_batch = [q for q in batch if q.key in failed_keys]
            record["failed_queries"] = {
                "in_batch": len(in_batch), "new": sum(q.key in new_keys for q in in_batch),
                "all_plans_failed": sum(fq.all_plans_failed(q.n, round_trees.get(q.key, []), counts[q.key]) for q in in_batch),
                "retired_now": len(retired_now), "retired_now_failed": sum(k in failed_keys for k in retired_now),
                "retired_total": len(retirement.retired), "retired_total_failed": len(retirement.retired & failed_keys)}
        both = [(decision_of[q.key], regret_of[q.key]) for q in batch if q.key in decision_of and q.key in regret_of]
        if both:
            d, r = np.array(both).T
            rho = spearmanr(d, r).statistic if np.std(d) > 0 and np.std(r) > 0 else float("nan")
            record["decision"] = {"D": round(float(d.mean()), 4), "D>log2": round(float(np.mean(d > math.log(2))), 4),
                                  "disagree": round(float(np.mean([disagree_of[q.key] for q in batch if q.key in disagree_of])), 4),
                                  "spearman_D_realized": round(float(rho), 4) if np.isfinite(rho) else None}
        if pool_stats is not None and pool_stats["batches"]:  # queries per network batch on the planning server
            record["plan_batch"] = round(pool_stats["requests"] / pool_stats["batches"], 2)
        record["executed_regret"] = round(float(np.mean(executed_regret)), 4) if executed_regret else None
        record["executed_regret>log2"] = round(float(np.mean(np.array(executed_regret) > math.log(2))), 4) if executed_regret else None
        if epi is not None:
            record["epinet"] = {"scale_card": round(float(epi.scale_card), 4), "scale_value": round(float(epi.scale_value), 4),
                                "fresh_card": cal_card, "fresh_value": cal_value, "selection": selection}
        if latency_on:                                   # the latency labels so far; repeated joins: noise of a time
            rep = [abs(math.log(max(v[-1], 0.5) / max(v[-2], 0.5))) for t in lat_ms.values() for v in t.values() if len(v) >= 2]
            record["latency"] = {"timed": executions["latency"] if executions else 0,
                                 "joins": sum(len(t) for t in lat_ms.values()), "queries": len(lat_ms),
                                 "repeat_abs_log_median": round(float(np.median(rep)), 4) if rep else None,
                                 "repeats": len(rep)}
        with open(run_directory / "rounds.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[round {round_index}] {new:,} counts ({failed} failed) in {count_s:.0f}s | {steps} steps: L1 {record['l1_raw']:.3f} "
              f"(bounded {record['l1_bound']:.3f}), value {record['value']:.3f} (W {record['w']:.3f}), plan regret {record['plan']:.3f} (floor "
              f"{record['floor']:.3f}), consistency {record['consistency']:.3f}, states with a counted choice "
              f"{record['choice']:.0%} | plan {record['plan_s']:.0f}s"
              f"{' (%.1f queries a network batch)' % record['plan_batch'] if 'plan_batch' in record else ''} "
              f"(+{count_wait:.0f}s waiting for counts), build "
              f"{record['build_s']:.0f}s, train "
              f"{record['train_s']:.0f}s | window {len(window):,}", flush=True)
        if executions is not None:
            reads_note = f" | {executions['reads']:,} reads from executions" if qcost is not None else ""
            print(f"[round {round_index} plan executions] {executions['ok']}/{executions['n']} succeeded "
                  f"(failures {executions['errors']}), {executions['joins']:,} join sizes read, "
                  f"fallback subset counts {executions['fallback_counted']}/{executions['fallback']} succeeded "
                  f"({executions['fallback_s']:.0f}s) | mean timeout "
                  f"{executions['timeout_s']} s, {executions['queries_with_tightened_timeout']:,} queries with a tightened "
                  f"timeout{reads_note}", flush=True)
            if "sampling" in executions:
                sm = executions["sampling"]
                print(f"[round {round_index} sampling] {sm['plans']} plans sampled ({sm['direct']} at once, "
                      f"{sm['plans'] - sm['direct']} after a failed execution; {sm['no_placement_plans']} without "
                      f"a placement: fallback), ok at level 0 / 1: {sm['ok_level0']} / {sm['ok_level1']}, failed "
                      f"{sm['failed']} | {sm['exact']:,} exact + {sm['trusted']:,} trusted sampled labels of "
                      f"{sm['sampled_joins']:,} sampled joins, {sm['still_failed']:,} joins still failed | {sm['seconds']:.0f}s"
                      + (f" | accuracy vs exact ({sm['checked']['n']:,} labels): {sm['checked']['within_2x']:.1%} within 2x, "
                         f"{sm['checked']['within_1.5x']:.1%} within 1.5x" if "checked" in sm else ""), flush=True)
        if "failed_queries" in record:
            fr = record["failed_queries"]
            print(f"[round {round_index} failed queries] {fr['in_batch']} in the batch ({fr['new']} new), every plan with a "
                  f"failed join for {fr['all_plans_failed']} | retired {fr['retired_now']} now ({fr['retired_now_failed']} "
                  f"failed queries), {fr['retired_total']} in total ({fr['retired_total_failed']} failed queries)", flush=True)
        if beam_loss or qcost is not None:
            parts_line = [f"beam loss {record.get('beam', float('nan')):.3f} (the plan regret above is not trained), best "
                          f"plan kept by the beam's scores in {record.get('pools_kept', float('nan')):.1%} of pools"] if beam_loss else []
            parts_line += [f"rows-read L1 {record.get('l1_read', float('nan')):.3f}"] if qcost is not None else []
            if latency_on:
                lr = record["latency"]
                parts_line += [f"latency L1 {record.get('l1_latency', float('nan')):.3f}, {lr['timed']:,} join times this "
                               f"round, {lr['joins']:,} joins of {lr['queries']:,} queries timed, repeated joins "
                               f"({lr['repeats']:,}) differ by a median {math.exp(lr['repeat_abs_log_median'] or 0):.2f}x"]
            print(f"[round {round_index}] " + " | ".join(parts_line), flush=True)
        if executed_regret:
            replay = (f" | trained on regret {record['trained_regret']:.3f}, importance weight {record['is_weight']:.2f}"
                      if prioritized else "")
            dec = record.get("decision")
            dec = "" if dec is None else (f" | decision uncertainty D {dec['D']:.3f} (> log 2 for {dec['D>log2']:.1%}; "
                                           f"Thompson indexes preferring another plan {dec['disagree']:.1%}), "
                                           f"Spearman(D, realized regret) {dec['spearman_D_realized'] if dec['spearman_D_realized'] is not None else float('nan'):+.3f}")
            print(f"[round {round_index} regret] executed queries: realized regret {record['executed_regret']:.3f}, "
                  f"> 2x for {record['executed_regret>log2']:.1%}{dec}{replay}", flush=True)
        if epi is not None:
            show = lambda c: "-" if c is None else (f"coverage90 {c['coverage90']:.2f}, Spearman(std, |err|) "
                                                    f"{c['spearman'] if c['spearman'] is not None else float('nan'):.2f}, "
                                                    f"mean std {c['mean_std']:.2f} vs |err| {c['mean_abs_error']:.2f}")
            sel = "" if selection is None else (f" | counted queries: priority {selection['selected_mean_priority']:.3f} "
                                                f"vs pool {selection['pool_mean_priority']:.3f}, n {selection['selected_mean_n']:.1f} "
                                                f"vs {selection['pool_mean_n']:.1f}")
            print(f"[round {round_index} epinet] loss card {record['epinet_card']:.3f} value {record['epinet_value']:.3f} | "
                  f"fresh subsets: {show(cal_card)} | fresh forests: {show(cal_value)} | sample scale card "
                  f"{float(epi.scale_card):.2f} value {float(epi.scale_value):.2f}{sel}", flush=True)
        if round_index % int(online.validation.every_rounds) == 0 or round_index == int(online.rounds):
            validate(round_index)
            validate_failed(round_index)


if __name__ == "__main__":
    main()
