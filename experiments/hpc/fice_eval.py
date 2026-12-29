"""Trained FICE checkpoints on the validation query sets of a root, one prediction per query in the order of its
queries.json (FICE itself logs its validation predictions shuffled, without the query). The root's graph is loaded once.
Runs in FICE's own environment, from one of the root's code copies; on the GPU only, as in training.

    cd ROOT/methods/fice/code/<variant> && PYTHONPATH=. python .../fice_eval.py --out DIR CHECKPOINT [CHECKPOINT ...]

Per checkpoint, so that no analysis needs another run:
- DIR/<query set>.jsonl.gz: one line per query, in file order: `row` (in queries.json), `triples`, `size`, `y`,
  `censored` (y is a lower bound), `pred_log` (FICE's output, log1p of its estimate, >= 0), `estimate`, `full` (a full
  query of the split, not a sub-query) and for those `query`, its text as in the split.
- DIR/<query set>.npz: pred_log, y, size, censored, full, the same rows.
- DIR/summary.json: a line with the smooth L1 loss, FICE's own validation loss: on the graph it was trained on it has to
  come out near the checkpoint's logged value.
FICE leaves out the last query of a set.
"""
import argparse
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
import train as T                                  # noqa: E402
from utils import data_helper                      # noqa: E402
from utils import multigraph                       # noqa: E402


class InOrder(multigraph.MultigraphLoader):
    def __init__(self, *args, **kwargs):
        kwargs["shuffle"] = False
        super().__init__(*args, **kwargs)


def evaluate(checkpoint, device, batches):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = T.Config(**saved["config"])
    val = [d for d in config.data if d.type == "validation"]
    assert len(val) == 1, val
    config.data = [val[0].model_copy(update={"type": "train"}), val[0]]          # prepare_data wants a train set
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    data = data_helper.prepare_data(config)
    data.neighbor_sampler = T.MultigraphNeighborSampler(num_neighbors=config.GNNNeighborhood)
    context = T.TrainingContext(config=config, device=device, run_dir=None, log_dir=None, checkpoint_dir=None,
                                use_wandb=False)
    model = T.initialize_model_components(context, total_training_steps=1,
                                          model_state_dict=saved["model_state_dict"]).model.to(device).eval()
    assert not isinstance(model, (T.FiceBinary, T.FiceIndependent))
    prepare = T.make_prepare_fn(config, data.neighbor_sampler, type(model))
    predictions, truths, start, total = [], [], time.time(), len(data.validation_loader)
    with torch.no_grad():                                                         # as their evaluate_model
        for i, b in enumerate(T.PrefetchLoader(data.validation_loader, prepare, prefetch=2)):
            if batches and i == batches:
                break
            graph = b.entity_graph.to(device) if b.entity_graph is not None else None
            batch = b.query_batch.to(device)
            size = torch.tensor([b.graph_num_edges], device=device)
            out = torch.relu(model(data=graph, relation_graph=graph, batch=batch, graph_size=size).to(torch.float32))
            predictions.append(out.cpu().numpy().ravel())
            truths.append(batch.y.float().cpu().numpy().ravel())
            if i % 500 == 0:
                print(f"{i:,} of {total:,} batches ({time.time() - start:.0f}s)", flush=True)
    log, y = np.concatenate(predictions), np.concatenate(truths)
    loss = torch.nn.functional.smooth_l1_loss(torch.tensor(log), torch.log1p(torch.tensor(y))).item()
    return val[0].queries, log, y, loss, saved.get("epoch")


def with_queries(name, log, y):
    """One record per prediction, with the query it belongs to (cwd = ROOT/methods/fice/code/<variant>)."""
    queries = json.loads((Path("data") / name / "raw" / "queries.json").read_text())[:len(y)]
    truths = np.array([float(q["y"]) for q in queries])
    if len(queries) != len(y) or not np.allclose(truths, y, rtol=1e-4, atol=1e-3):
        raise SystemExit(f"{name}: the predictions are not in the order of its queries.json")
    full = {}
    for f in sorted((Path("data").resolve().parents[2] / "splits" / "dataset_val" / "raw").glob("*.json")):
        for q in json.loads(f.read_text()):
            text = q["query"] if isinstance(q["query"], str) else q["query"][0]
            full.setdefault(tuple(sorted(tuple(t[:3]) for t in q["triples"])), " ".join(text.split()))
    for i, (q, p) in enumerate(zip(queries, log)):
        text = full.get(tuple(sorted(map(tuple, q["triples"]))))
        yield {"row": i, "size": len(q["triples"]), "full": text is not None, "censored": bool(q.get("censored", False)),
               "y": q["y"], "pred_log": float(p), "estimate": float(np.expm1(float(p))), "triples": q["triples"],
               **({"query": text} if text is not None else {})}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--batches", type=int, default=0, help="only the first n (tests)")
    p.add_argument("--allow-cpu", action="store_true", help="tests only")
    p.add_argument("checkpoints", nargs="+")
    a = p.parse_args()
    if not torch.cuda.is_available() and not a.allow_cpu:
        raise SystemExit("no GPU")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_helper.MultigraphLoader = InOrder
    a.out.mkdir(parents=True, exist_ok=True)
    for checkpoint in a.checkpoints:
        name, log, y, loss, epoch = evaluate(checkpoint, device, a.batches)
        np.savez(a.out / f"{name}.npz", pred_log=log, y=y)     # first: the rows below can be made again from it
        records = list(with_queries(name, log, y))
        with gzip.open(a.out / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        np.savez(a.out / f"{name}.npz", pred_log=log, y=y, **{k: np.array([r[k] for r in records]) for k in ("size", "censored", "full")})
        q = np.expm1(log).clip(1) / y.clip(1)
        q = np.maximum(q, 1 / q)
        line = {"checkpoint": str(checkpoint), "epoch": epoch, "query_set": name, "queries": len(y),
                "full": sum(r["full"] for r in records), "censored": sum(r["censored"] for r in records), "loss": loss,
                "device": str(device), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if device.type == "cuda" else None,
                "q_error_p50_p90_p95_p99": [round(float(v), 3) for v in np.percentile(q, [50, 90, 95, 99])]}
        summary = a.out / "summary.json"
        rows = json.loads(summary.read_text()) if summary.exists() else []
        summary.write_text(json.dumps([r for r in rows if r["query_set"] != name] + [line], indent=1))
        print(json.dumps(line), flush=True)
    if a.batches:
        os._exit(0)                                # their prefetch thread still runs and would abort the exit


if __name__ == "__main__":
    main()
