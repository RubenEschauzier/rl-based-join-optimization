"""Pretraining of the quotient factor-graph encoder with the dual-stream TET, end to end.

    python -m src.quotient_encoder.pretrain --config experiments/experiment_configs/quotient_encoder/<config>.yaml
    python -m src.quotient_encoder.pretrain --config ... --resume <experiment directory>

Same examples, loss and schedule as the E8f dstet pretraining (src/pretrain_procedure.py with
censored_loss and sub-query labels): every full training query plus a fresh `subquery_fraction` of the
counted sub-queries per epoch, censored L1, ReduceLROnPlateau(0.5, patience 3) on the full-query
validation loss, gradient clipping. Validation: full queries (val_loss, q-error percentiles) and the
same fixed sample of validation sub-queries (val_sub_*).

Per epoch, epoch-<i>/model/ holds encoder.pt, embedding_model.pt, head_cardinality.pt and joint.pt
(the joint model's own layers); train_progress.json is the per-epoch history.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

# Variable-size local-graph batches fragment the CUDA cache (WDBench 10k run: OOM at epoch 6); expandable segments
# let freed memory be reused for differently sized tensors. Set before torch touches CUDA; an explicit env var wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import yaml
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from src.datastructures.query_cardinality_dataset import QueryCardinalityDataset
from src.datastructures.subquery_training import (EXACT, EpochSampler, LEFT, SUBQUERY_FIELDS, censored_l1,
                                                  subquery_metrics)
from src.local_encoder.entities import LocalGraphCollate
from src.local_encoder.graph import open_graph
from src.local_encoder.hub_rows import R_MAX, BlockRows, hub_rows
from src.local_encoder.model import LocalHubEncoder
from src.local_encoder.neighbourhood_only import NeighbourhoodEncoder
from src.local_encoder.statistics_only import MomentsCollate, StatisticsOnlyEncoder
from src.local_encoder.validation import ConstantTables
from src.models.model_instantiator import ModelFactory
from src.quotient_encoder.data import GraphDictionary, NumericTerms, QuotientExamples
from src.quotient_encoder.joint_model import JointQuotientEstimator
from src.quotient_encoder.model import QuotientFactorEncoder
from src.random_query_generation.statistics_based_generation.graph import load_graph_dir
from src.utils.training_utils.training_tracking import TrainSummary
from src.utils.training_utils.utils import q_error_fn

FIELDS = [("train_loss", "min"), ("val_loss", "min"), ("val_mean_q_error", "min"), ("val_median_q_error", "min"),
          ("val_p90_q_error", "min"), ("val_p95_q_error", "min"), ("val_p99_q_error", "min"),
          ("epoch_seconds", "none")] + SUBQUERY_FIELDS


BLOCK_FILES = ("entity_super.npy", "quotient_graph.npz")      # the files with the block of every entity


def cardinality(outputs):
    for o in outputs:
        if o["output_type"] == "cardinality":
            return o["output"].view(-1)
    raise ValueError("the decoder has no cardinality head")


def build_model(cfg, device):
    enc_cfg, joint_cfg = cfg["encoder"], cfg["joint"]
    shared = dict(hidden=enc_cfg["hidden"], layers=enc_cfg["layers"], checkpoint=enc_cfg.get("checkpoint", False),
                  super_feature_moments=enc_cfg["super_feature_moments"])
    if "max_triples" in enc_cfg:
        shared["max_triples"] = enc_cfg["max_triples"]
    if "local" in enc_cfg:
        if enc_cfg.get("moment_transform", "none") != "none":
            raise ValueError("moment_transform applies to the incidence rows, which the local encoder does not read")
        if enc_cfg["local"].get("statistics_only"):             # ablation: no GNN, exact statistics only
            encoder = StatisticsOnlyEncoder(cfg["index"]["directory"], enc_cfg["hidden"])
        elif enc_cfg["local"].get("neighbourhood_only"):        # ablation: local graphs without the block graph
            encoder = NeighbourhoodEncoder(cfg["index"]["directory"], enc_cfg["hidden"], enc_cfg["local"].get("codes"))
        else:
            encoder = LocalHubEncoder(cfg["index"]["directory"], **shared, codes=enc_cfg["local"].get("codes"))
    else:
        encoder = QuotientFactorEncoder(cfg["index"]["directory"], **shared,
                                        moment_transform=enc_cfg.get("moment_transform", "none"),
                                        heavy_s1=enc_cfg.get("heavy_s1", 256.0),
                                        hub_degree=enc_cfg.get("hub_degree", 1024.0))
    decoder = ModelFactory(cfg["model_config"]).load_gine_conv()
    model = JointQuotientEstimator(encoder, decoder, mode=joint_cfg["mode"], embed_slice=joint_cfg["embed_slice"],
                                   use_pair_stats=joint_cfg["use_pair_stats"], use_qc_edge=joint_cfg["use_qc_edge"],
                                   pred_pairs_path=Path(cfg["index"]["directory"]) / "pred_pairs.npz",
                                   overlap_feature=joint_cfg.get("overlap_feature", "none"),
                                   overlap_graph=joint_cfg.get("overlap_graph"),
                                   hub_threshold=joint_cfg.get("hub_threshold", 1024))
    model.to(device)
    if "local" not in enc_cfg and not enc_cfg.get("incidence_on_gpu", True):            # keep the 1 GB incidence CSR in host memory
        for name in ("inc_ptr", "inc_feat", "inc_super", "inc_moments"):
            encoder._buffers[name] = encoder._buffers[name].cpu()
    return model


def build_inputs(cfg, encoder, val_entities):
    """The training collate function, and the ConstantTables of the validation constants. Without encoder.local,
    Batch.from_data_list and None: the encoder reads its own rows. Where the second is None, validation batches are
    collated like the training batches."""
    local = cfg["encoder"].get("local")
    if local is None:
        return Batch.from_data_list, None
    g, block, r_max = open_graph(local["graph"]), encoder.entity_blocks, local.get("r_max", R_MAX)
    if g.n_entities != encoder.n_entities:
        raise ValueError(f"{local['graph']} and the quotient index have different entities")
    low, high = local["D_train"]
    # hub_rows: a file of local_encoder.build_index, whose --D-min and --r-max must fit D_train, D_eval and r_max
    hubs = (BlockRows.load(local["hub_rows"]) if local.get("hub_rows")
            else hub_rows(g, min(low, local["D_eval"]), block, r_max))
    if local.get("neighbourhood_only") and (hubs.block > 0).any():
        raise ValueError("neighbourhood_only: these hub_rows hold blocks, make them with local_encoder.neighbourhood_only")
    if local.get("statistics_only"):
        return MomentsCollate(g, hubs, local["D_eval"]), None
    train = LocalGraphCollate(g, block, hubs, (low, high), local.get("n_max"), local.get("max_subjects"), r_max)
    # val_graphs: a directory for the validation constants' local graphs, one per index and split
    sources = [local["graph"], *([local["hub_rows"]] if local.get("hub_rows") else []),
               *(p for p in sorted(Path(cfg["index"]["directory"]).iterdir()) if p.name in BLOCK_FILES)]
    constants = ConstantTables(g, val_entities, local["D_eval"], block, hubs, r_max,
                               local.get("val_workers", cfg["training"]["num_workers"]), directory=local.get("val_graphs"), sources=sources)
    return train, constants


def graph_terms(cfg, encoder):
    graph = Path(cfg["encoder"].get("local", {}).get("graph", ""))
    if (graph / "manifest.json").exists():
        return GraphDictionary(load_graph_dir(graph))
    return NumericTerms(encoder.predicate_iris, encoder.n_entities)


@torch.no_grad()
def full_query_metrics(model, loader, device, tables=None):
    model.eval()
    preds, ys = [], []
    for batch in loader:
        batch = batch.to(device)
        preds.append(cardinality(model(batch, tables=tables)).cpu())
        ys.append(batch.y.view(-1).cpu())
    p, y = torch.cat(preds), torch.cat(ys)
    censor = torch.where(y == 0, torch.full_like(y, LEFT, dtype=torch.long), torch.full_like(y, EXACT, dtype=torch.long))
    q = q_error_fn(torch.expm1(p.clamp(max=80.0)), y).view(-1).numpy()
    pct = np.percentile(q, [50, 90, 95, 99])
    return {"val_loss": float(censored_l1(p, y, censor)), "val_mean_q_error": float(q.mean()),
            "val_median_q_error": float(pct[0]), "val_p90_q_error": float(pct[1]),
            "val_p95_q_error": float(pct[2]), "val_p99_q_error": float(pct[3])}


def save_epoch(directory, model, summary, epoch):
    model_dir = Path(directory) / f"epoch-{epoch}" / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    states = model.state_dicts()
    torch.save(states["encoder"], model_dir / "encoder.pt")
    torch.save(model.decoder.embedding_model.state_dict(), model_dir / "embedding_model.pt")
    for head_type, head in zip(model.decoder.head_types, model.decoder.heads):
        torch.save(head.state_dict(), model_dir / f"head_{head_type}.pt")
    torch.save(states["joint"], model_dir / "joint.pt")
    best, per_epoch = summary.summary()
    with open(Path(directory) / "train_progress.json", "w") as f:
        json.dump(per_epoch, f, indent=2, sort_keys=True)
    with open(model_dir.parent / "best_values.json", "w") as f:
        json.dump(best, f, indent=2, sort_keys=True)


def load_epoch(model, model_dir, device):
    model_dir = Path(model_dir)
    model.encoder.load_state_dict(torch.load(model_dir / "encoder.pt", map_location=device), strict=False)
    model.decoder.embedding_model.load_state_dict(torch.load(model_dir / "embedding_model.pt", map_location=device))
    for head_type, head in zip(model.decoder.head_types, model.decoder.heads):
        head.load_state_dict(torch.load(model_dir / f"head_{head_type}.pt", map_location=device))
    model.load_state_dict(torch.load(model_dir / "joint.pt", map_location=device), strict=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None, help="experiment directory to continue")
    parser.add_argument("--max-train", type=int, default=None, help="smoke test: first N training queries")
    parser.add_argument("--max-steps", type=int, default=None, help="smoke test: steps per epoch")
    parser.add_argument("--epochs", type=int, default=None, help="override training.n_epoch")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    tr = cfg["training"]
    if args.epochs:
        tr["n_epoch"] = args.epochs
    seed = tr.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    start = time.perf_counter()
    model = build_model(cfg, device)
    print(f"[qf] model on {device}: encoder {sum(p.numel() for p in model.encoder.parameters()):,} params, "
          f"decoder {sum(p.numel() for p in model.decoder.parameters()):,}, "
          f"joint {sum(p.numel() for n, p in model.named_parameters() if not n.startswith(('encoder.', 'decoder.'))):,}"
          f" ({time.perf_counter() - start:.0f}s)", flush=True)

    data = cfg["data"]
    to_load = args.max_train
    train_dataset = QueryCardinalityDataset(root=data["dataset_train"], featurizer=None, to_load=to_load)
    val_dataset = QueryCardinalityDataset(root=data["dataset_val"], featurizer=None)
    if args.max_train:
        train_dataset = train_dataset[:args.max_train]
        val_dataset = val_dataset[:max(args.max_train // 5, 50)]
    ids = dict(terms=graph_terms(cfg, model.encoder))
    examples = QuotientExamples(train_dataset, data["subquery_labels_train"], censored=True, **ids)
    # one example set over the validation split: full queries first, then the sub-queries (the same
    # 20k-sub-query sample as E8f, which drew it from the sub-queries alone with the same seed)
    val_examples = QuotientExamples(val_dataset, data["subquery_labels_val"], include_full=True, censored=True, **ids)
    n_full = val_examples.n_full
    keep = np.random.default_rng(0).permutation(val_examples.n_sub)[:tr["subquery_val_examples"]] + n_full
    collate_train, val_constants = build_inputs(cfg, model.encoder, val_examples.node_ids[val_examples.node_ids >= 0])
    collate_val = collate_train if val_constants is None else Batch.from_data_list
    full_val = DataLoader(torch.utils.data.Subset(val_examples, list(range(n_full))), batch_size=256,
                          collate_fn=collate_val)
    sub_val = DataLoader(torch.utils.data.Subset(val_examples, keep.tolist()), batch_size=512,
                         collate_fn=collate_val)
    print(f"[qf] train {examples.n_full:,} full + {examples.n_sub:,} sub-queries "
          f"({tr['subquery_fraction']:.0%} per epoch); val {n_full:,} full + {len(keep):,} sub-queries "
          f"({time.perf_counter() - start:.0f}s)", flush=True)

    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    rest = [p for p in model.parameters() if id(p) not in encoder_ids]
    groups = [{"params": rest, "lr": tr["lr"]}, {"params": encoder_params, "lr": tr.get("encoder_lr", tr["lr"])}]
    optimizer = (torch.optim.AdamW(groups, weight_decay=tr["weight_decay"]) if tr.get("weight_decay")
                 else torch.optim.Adam(groups))
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, threshold=1e-2,
                                  threshold_mode="rel", min_lr=1e-6)

    summary = TrainSummary(FIELDS)
    start_epoch = 0
    if args.resume:
        directory = Path(args.resume)
        with open(directory / "train_progress.json") as f:
            previous = json.load(f)
        start_epoch = len(previous["val_loss"])
        load_epoch(model, directory / f"epoch-{start_epoch - 1}" / "model", device)
        for epoch in range(start_epoch):
            summary.update({k: v[epoch] for k, v in previous.items()}, epoch)
        print(f"[qf] resuming {directory} at epoch {start_epoch} (fresh optimizer)", flush=True)
    else:
        directory = Path(tr["output_root"]) / f"{tr['name']}-{datetime.now().strftime('%d-%m-%Y-%H-%M-%S')}"
        directory.mkdir(parents=True)
        with open(directory / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f)

    loader = DataLoader(examples, batch_size=tr["batch_size"],
                        sampler=EpochSampler(examples, tr["subquery_fraction"], seed=seed + start_epoch),
                        collate_fn=collate_train, num_workers=tr["num_workers"], persistent_workers=tr["num_workers"] > 0)
    params = list(model.parameters())
    for epoch in range(start_epoch, tr["n_epoch"]):
        t0 = time.perf_counter()
        model.train()
        losses = []
        for step, batch in enumerate(loader):
            if args.max_steps and step >= args.max_steps:
                break
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = censored_l1(cardinality(model(batch)), batch.y.view(-1), batch.censor.view(-1))
            (loss + model.encoder.aux_loss).backward()
            if tr.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(params, tr["grad_clip"])
            optimizer.step()
            losses.append(loss.item())
            if step % 1000 == 0:
                print(f"[qf] epoch {epoch} step {step} loss {np.mean(losses[-1000:]):.4f} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
        values = {"train_loss": float(np.mean(losses))}
        tables = val_constants.tables(model.encoder) if val_constants is not None else None
        values.update(full_query_metrics(model, full_val, device, tables))
        values.update(subquery_metrics(model, sub_val, device,
                                       lambda m, b: cardinality(m(b.clone().to(device), tables=tables))))
        del tables
        values["epoch_seconds"] = time.perf_counter() - t0
        scheduler.step(values["val_loss"])
        summary.update(values, epoch)
        save_epoch(directory, model, summary, epoch)
        print(f"[qf] epoch {epoch}: " + ", ".join(f"{k} {v:.4g}" for k, v in values.items())
              + f", lr {optimizer.param_groups[0]['lr']:.2g}", flush=True)
    print(f"[qf] done -> {directory}", flush=True)


if __name__ == "__main__":
    main()
