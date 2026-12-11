"""Offline plan-aware fine-tuning of a pretrained cardinality backbone through the bushy soft DP
(paper/PLAN_LOSS_SPEC.md, Stage 1): true counts already on disk, no QLever.

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.plan_loss_offline NAME [--l2sp 1e-4]
        [--alpha 0.25] [--tau 0.5] [--tau-end T] [--epochs 8] [--batch 12] [--lr 2e-5] [--replay 0.0]

Training queries: the uncapped YAGO training queries that have a COMPLETE counted plan. The pretraining
sub-query labels (subquery_labels_train.json: 2 random pairs + 4 random larger subsets per query) have one
for no query of 8+ patterns, so the plans come from the 2026-12-07 diagnosis (truecard.py prep_train): for
4,000 training queries (the top half by estimated cost) every node of the old baseline's beam-8 plan and of
its single-swap candidates was counted (diag_2026-12-07/counts.pkl). Per query the counted family is those
nodes, the pretraining labels of the query and the full query's own count; a timed-out count of the
diagnosis is failed (cost and right-censoring bound train_plan_loss.failed_bound), an imputed pretraining
label is failed with its imputed value as the bound.

Per batch of `batch` queries (train_plan_loss.query_loss over each family):
    loss = L1 + alpha * plan + l2sp * sum (theta - theta0)^2
    L1    censored L1 over the family's joins (as the pretraining loss); with --replay r the L1 is
          (1 - r) * that + r * the censored L1 of a batch of random pretraining training examples
    plan  log E_p_tau[C_out true] - log min C_out true over the family (soft_dp at the estimates clamped at 0)
AdamW(lr), gradient clip 10. tau goes linearly from --tau to --tau-end (default: constant).

Held out from training: 400 of the 4,000 queries (seeded), the MONITOR: per epoch the hard DP plan (tau 0)
over the family with the model's estimates, its true C_out over the family's best (geomean by size), and
the plan loss. The GUARDRAIL per epoch: val_loss and val_sub_loss as in pretraining (pretrain_procedure;
the same 20,000 seeded validation sub-queries). Every 50 steps the gradient norms of the L1 and of
alpha * plan are logged (the spec's 20-30% share).

Output: OUT/NAME/ as a pretraining run (epoch-k/model/{embedding_model,head_cardinality}.pt, k = 0 the
pretrained model, and train_progress.json with val_loss, val_sub_*, monitor_*, and `selection` = the monitor
geomean, inf where val_sub_loss is more than 3% above the pretrained model's), so backbone_compare can load
it (`estimates NAME CONFIG OUT/NAME --select selection`); log.txt.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from src.supervised_value_estimation.amortized_dp import bushy, soft_dp
from src.supervised_value_estimation.amortized_dp.bushy_train import load_backbone, load_split
from src.supervised_value_estimation.amortized_dp.online.train_plan_loss import (Query, failed_bound, log_cards,
                                                                                  multi_query_batch, query_loss)

U = "statistics_based_yago_fast_uncapped"
DATA = Path(f"data/generated_queries/{U}")
BASE = Path(f"experiments/experiment_outputs/{U}")
OUT = BASE / "plan_loss_offline"
DIAG_COUNTS = BASE / "diag_2026-12-07" / "counts.pkl"
CONFIG = "experiments/model_configs/pretrain_model/dual_stream_triple_edge_transformer_hll.yaml"
RUN = str(BASE / "pretrained_models" / "pretrain_experiment_dual_stream_triple_edge_transformer_hll_contextual_"
                                       "attention_subqueries_statistics_based_yago_fast_uncapped.yaml-09-12-2026-12-42-43")
BINS = ((4, 5), (6, 8), (9, 12), (13, 16))
norm = lambda s: " ".join(s.split())


class Item:
    """A training query with its counted family: counts {mask: count, None = failed}, failed_values {mask:
    imputed lower bound}, bound (failed_bound), and the family structure on the device."""

    def __init__(self, q, counts, failed_values, largest, device):
        self.q, self.counts, self.failed_values = q, counts, failed_values
        self.bound = failed_bound(counts, largest)
        self.structure = soft_dp.SubsetStructure(q.neighbour_masks, device, family=list(counts))
        self.masks = self.structure.masks.tolist()


def load_items(device, log):
    labels = {norm(k): v for k, v in json.load(open(DATA / "subquery_labels" / "subquery_labels_train.json")).items()}
    diag = {norm(k): v for k, v in pickle.load(open(DIAG_COUNTS, "rb")).items()}
    keys = [k for k in diag if k in labels]
    dataset = load_split(DATA / "hll_contextual_attention" / "dataset_train")
    index = {norm(dataset[i].query): i for i in range(len(dataset))}
    raw, largest = [], 0
    for k in keys:
        data = dataset[index[k]]
        q = Query(data)
        if q.patterns != list(labels[k]["triple_patterns"]):
            raise ValueError(f"pattern order of the labels differs from the dataset: {k[:80]}")
        imputed = set(labels[k].get("imputed", []))
        counts, failed_values = {}, {}
        for m, c in labels[k]["counts"].items():
            if m in imputed:
                counts[int(m)], failed_values[int(m)] = None, c
            else:
                counts[int(m)] = int(c)
        for m, c in diag[k].items():
            m = int(m)
            if c is not None:
                counts[m] = int(c)
                failed_values.pop(m, None)
            elif m not in counts:
                counts[m] = None
        full = (1 << q.n) - 1
        y = int(round(float(data.y.view(-1)[0])))
        if counts.get(full) not in (None, y):
            log(f"  full count differs from the dataset's ({counts[full]} vs {y}): {k[:80]}")
        counts[full] = y
        failed_values.pop(full, None)
        largest = max([largest, *(c for c in counts.values() if c is not None)])
        raw.append((q, counts, failed_values))
    items = [Item(q, c, f, largest, device) for q, c, f in raw]
    items = [it for it in items if it.structure.full >= 0]
    log(f"{len(items)} training queries with a complete counted plan (of {len(keys)} counted in the diagnosis); "
        f"sizes {np.bincount([it.q.n for it in items]).tolist()}; mean family {np.mean([len(it.masks) for it in items]):.1f}")
    return items, dataset


def plan_true_cost(tree, it):
    """True C_out of a plan over the family: failed counts cost their imputed value or the bound."""
    total = 0
    for m in bushy.internal_masks(tree):
        c = it.counts[m]
        total += (it.failed_values.get(m, it.bound) if c is None else c)
    return total


@torch.no_grad()
def monitor(model, items, device, tau):
    """Per query: (n, true C_out of the hard DP plan over the family / the family's best, plan loss, L1 mean)."""
    model.eval()
    rows = []
    for start in range(0, len(items), 32):
        chunk = items[start:start + 32]
        out = log_cards(model, *multi_query_batch([(it.q, it.structure.masks) for it in chunk], device))
        offset = 0
        for it in chunk:
            est = out[offset:offset + len(it.masks)]
            offset += len(it.masks)
            l1, n_l1, plan, _ = query_loss(est, it.q, (it.structure, it.masks), it.counts, tau, device, it.bound,
                                           it.failed_values)
            tree = soft_dp.hard_plan(it.structure, soft_dp.soft_dp(it.structure, est.clamp(min=0.0), 0.0)[1])
            true = torch.tensor([math.log1p(it.failed_values.get(m, it.bound) if it.counts.get(m, 0) is None
                                            else it.counts.get(m, 0)) for m in it.masks], device=device)
            best_tree = soft_dp.hard_plan(it.structure, soft_dp.soft_dp(it.structure, true, 0.0)[1])
            ratio = max(plan_true_cost(tree, it), 1) / max(plan_true_cost(best_tree, it), 1)
            rows.append((it.q.n, ratio, float(plan), float(l1) / max(n_l1, 1)))
    return rows


def summarise(rows):
    n = np.array([r[0] for r in rows])
    ratio, plan, l1 = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
    gm = lambda x: float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")
    out = {"monitor_gm": gm(ratio), "monitor_plan_loss": float(plan.mean()), "monitor_l1": float(l1.mean()),
           "monitor_gt2x": float(np.mean(ratio > 2))}
    for lo, hi in BINS:
        out[f"monitor_gm_{lo}_{hi}"] = gm(ratio[(n >= lo) & (n <= hi)])
    return out


def guardrail(model, loaders, device):
    from src.datastructures.subquery_training import subquery_metrics
    from src.pretrain_procedure import _predict, validate_model_dataset
    val_loader, sub_loader = loaders
    val_loss, _, _, _, stats = validate_model_dataset(model, val_loader, torch.nn.L1Loss(), device, print_top_k=0,
                                                      censored_loss=True)
    out = {"val_loss": float(val_loss), **{k: float(v) for k, v in stats.items()}}
    out.update(subquery_metrics(model, sub_loader, device, lambda m, b: _predict(m, b, device)))
    return out


def guardrail_loaders():
    from torch_geometric.loader import DataLoader
    from src.datastructures.subquery_training import CardinalityExamples
    from src.datastructures.query_cardinality_dataset import QueryCardinalityDataset
    val = QueryCardinalityDataset(root=str(DATA / "hll_contextual_attention" / "dataset_val"), featurizer=None,
                                  load_mappings=False)
    val_loader = DataLoader(val, batch_size=256, shuffle=False)
    sub_val = load_split(DATA / "hll_contextual_attention" / "dataset_val")
    examples = CardinalityExamples(sub_val, DATA / "subquery_labels" / "subquery_labels_val.json", include_full=False,
                                   censored=True)
    keep = np.random.default_rng(0).permutation(len(examples))[:20000]
    return val_loader, DataLoader(torch.utils.data.Subset(examples, keep.tolist()), batch_size=512, num_workers=0)


def save_epoch(model, run, epoch):
    d = run / f"epoch-{epoch}" / "model"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.embedding_model.state_dict(), d / "embedding_model.pt")
    torch.save(model.heads[0].state_dict(), d / "head_cardinality.pt")


def l2_sp(model, theta0):
    return sum((p - theta0[k]).pow(2).sum() for k, p in model.named_parameters() if k in theta0)


def grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((g.pow(2).sum() for g in grads if g is not None), torch.zeros((), device=loss.device))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--l2sp", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--tau-end", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--replay", type=float, default=0.0, help="share of the L1 from random pretraining examples")
    ap.add_argument("--replay-batch", type=int, default=256)
    ap.add_argument("--monitor", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-fit", type=int, default=0, help="train on only the first N fit queries (overfit test); 0 = all")
    ap.add_argument("--eval-every", type=int, default=1, help="evaluate and save every K epochs")
    a = ap.parse_args()

    run = OUT / a.name
    run.mkdir(parents=True, exist_ok=False)
    logf = open(run / "log.txt", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    json.dump(vars(a), open(run / "args.json", "w"), indent=1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ep = load_backbone(a.config, a.run, "val_loss", device)
    log(f"backbone {a.run} epoch {ep}, {sum(p.numel() for p in model.parameters()):,} parameters, device {device}")
    items, train_dataset = load_items(device, log)
    order = rng.permutation(len(items))
    held = [items[i] for i in order[:a.monitor]]
    fit = [items[i] for i in order[a.monitor:]]
    if a.n_fit:
        fit = fit[:a.n_fit]
    log(f"fit {len(fit)} | monitor {len(held)}")

    replay_iter = None
    if a.replay > 0:
        from torch_geometric.loader import DataLoader
        from src.datastructures.subquery_training import CardinalityExamples, EpochSampler
        examples = CardinalityExamples(train_dataset, DATA / "subquery_labels" / "subquery_labels_train.json",
                                       censored=True)

        def replay_batches():
            epoch = 0
            while True:
                yield from DataLoader(examples, batch_size=a.replay_batch,
                                      sampler=EpochSampler(examples, 1.0, seed=a.seed + epoch), num_workers=2)
                epoch += 1
        replay_iter = replay_batches()
        log(f"replay: {len(examples):,} pretraining examples, share {a.replay} of the L1")

    loaders = guardrail_loaders()
    theta0 = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    steps_per_epoch = math.ceil(len(fit) / a.batch)
    total_steps = steps_per_epoch * a.epochs
    tau_at = lambda step: a.tau if a.tau_end is None else a.tau + (a.tau_end - a.tau) * step / max(total_steps - 1, 1)

    progress = {}

    def record(epoch, extra):
        g = guardrail(model, loaders, device)
        m = summarise(monitor(model, held, device, tau_at(min(epoch * steps_per_epoch, total_steps - 1))))
        if a.n_fit:
            m.update({k.replace("monitor", "fit"): v for k, v in summarise(
                monitor(model, fit, device, tau_at(min(epoch * steps_per_epoch, total_steps - 1)))).items()})
        row = {**g, **m, **extra}
        for k, v in row.items():
            progress.setdefault(k, []).append(v)
        base_sub = progress["val_sub_loss"][0]
        progress.setdefault("selection", []).append(m["monitor_gm"] if g["val_sub_loss"] <= 1.03 * base_sub else math.inf)
        json.dump(progress, open(run / "train_progress.json", "w"), indent=1)
        save_epoch(model, run, epoch)
        bins = " ".join(f"{lo}-{hi} {m[f'monitor_gm_{lo}_{hi}']:.3f}" for lo, hi in BINS)
        log(f"epoch {epoch}: val_loss {g['val_loss']:.4f} val_sub_loss {g['val_sub_loss']:.4f} "
            f"(x{g['val_sub_loss'] / base_sub:.3f}) | monitor DP regret gm {m['monitor_gm']:.4f} [{bins}] "
            f"> 2x {m['monitor_gt2x']:.3f} plan {m['monitor_plan_loss']:.4f} L1 {m['monitor_l1']:.4f}")
        if a.n_fit:
            fbins = " ".join(f"{lo}-{hi} {m[f'fit_gm_{lo}_{hi}']:.3f}" for lo, hi in BINS)
            log(f"  fit DP regret gm {m['fit_gm']:.4f} [{fbins}] > 2x {m['fit_gt2x']:.3f} "
                f"plan {m['fit_plan_loss']:.4f} L1 {m['fit_l1']:.4f}")

    record(0, {"train_l1": math.nan, "train_plan": math.nan, "train_l2sp": math.nan})
    step, t0 = 0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = rng.permutation(len(fit))
        sums = {"l1": 0.0, "plan": 0.0, "l2sp": 0.0, "n": 0}
        for b in range(steps_per_epoch):
            chunk = [fit[i] for i in perm[b * a.batch:(b + 1) * a.batch]]
            tau = tau_at(step)
            out = log_cards(model, *multi_query_batch([(it.q, it.structure.masks) for it in chunk], device))
            l1_sum, l1_n, plans, offset = 0.0, 0, [], 0
            for it in chunk:
                est = out[offset:offset + len(it.masks)]
                offset += len(it.masks)
                l1, n_l1, plan, _ = query_loss(est, it.q, (it.structure, it.masks), it.counts, tau, device, it.bound,
                                               it.failed_values)
                l1_sum, l1_n = l1_sum + l1, l1_n + n_l1
                if plan is not None:
                    plans.append(plan)
            l1 = l1_sum / max(l1_n, 1)
            if replay_iter is not None:
                from src.datastructures.subquery_training import censored_l1
                from src.pretrain_procedure import _predict
                rb = next(replay_iter)
                l1 = (1 - a.replay) * l1 + a.replay * censored_l1(_predict(model, rb, device), rb.y.to(device).view(-1),
                                                                  rb.censor.to(device).view(-1))
            plan = torch.stack(plans).mean() if plans else torch.zeros((), device=device)
            reg = l2_sp(model, theta0)
            loss = l1 + a.alpha * plan + a.l2sp * reg
            if step % 50 == 0:
                g1 = grad_norm(l1, params)
                g2 = grad_norm(a.alpha * plan, params) if plans else 0.0
                log(f"  step {step} tau {tau:.3f}: L1 {float(l1):.4f} plan {float(plan):.4f} l2sp {float(reg):.3e} | "
                    f"grad norm L1 {g1:.3f} alpha*plan {g2:.3f} (plan share {g2 / max(g1 + g2, 1e-12):.2f}) "
                    f"| {time.time() - t0:.0f} s")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            sums["l1"] += float(l1)
            sums["plan"] += float(plan)
            sums["l2sp"] += float(reg)
            sums["n"] += 1
            step += 1
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            record(epoch, {f"train_{k}": sums[k] / sums["n"] for k in ("l1", "plan", "l2sp")})
    sel = progress["selection"]
    best = min(range(len(sel)), key=sel.__getitem__)
    log(f"selected epoch {best} (monitor gm {progress['monitor_gm'][best]:.4f}, "
        f"val_sub_loss {progress['val_sub_loss'][best]:.4f}); {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
