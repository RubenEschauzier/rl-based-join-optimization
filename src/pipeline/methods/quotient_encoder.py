"""prepare's steps for `ours` (PIPELINE_SPEC section 5.2): the quotient encoder's index and its features.

- qf_hcs: hierarchical characteristic sets (src.quotient_encoder.hierarchical_cs) with a budget of
  `ours.hcs_fraction` of the exact (characteristic set, degree bucket) supernodes; 0.1 is HCS10.
  -> methods/ours/hcs/entity_colour.npy
- qf_build: src.quotient_encoder.build with that colouring.
  -> methods/ours/index/{quotient_graph,entity_incidence,pred_pairs}.npz
- featurise_scalar: the hll_scalar features (prepare_pretraining_data.make_featurizer) of every split in splits/
  and of every external test, from stats/. QF replaces the embedding slot, so no rdf2vec is needed.
  -> methods/ours/features/<split>/{raw -> the split's queries, processed/}, <split> one of dataset_train,
     dataset_val, dataset_test(_heldout), external_<name>

The graph is read from graph.cache (graph.npz, built from graph.nt on first use, as the generator does). Each step
runs as a subprocess (this module's CLI), so the graph's memory is returned when it ends:

    python -m src.pipeline.methods.quotient_encoder hcs --nt NT --cache DIR --fraction 0.1 --out FILE
    python -m src.pipeline.methods.quotient_encoder build --nt NT --cache DIR --colouring FILE --out DIR
    python -m src.pipeline.methods.quotient_encoder featurise --root ROOT [--external NAME ...]

External test queries whose count was flagged (y null) are featurised with y = -1 and kept: nothing in prepare
reads test labels, and whether they count is decided at evaluation.

train (PIPELINE_SPEC section 7, build stage 8):
- train_ours: src.quotient_encoder.pretrain with `ours.train.base_config` (default the HCS10 YAGO config), its index
  and data paths replaced by this root's (methods/ours/index, methods/ours/features, labels/), its output under
  methods/ours/runs/, `ours.train.overrides` merged over it. The best epoch (lowest val_loss) goes to
  methods/ours/trained.json, with the last epoch's values next to it (the HCS10 reference, 1.090 / 0.623, is its
  last epoch; its best, epoch 48, is 1.0875 / 0.625).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

from src.pipeline.config import deep_merge, method_config, repo_path
from src.pipeline.trained import drop_trained, new_run_dir, record_trained, require_prepared, run_dirs

DEFAULTS = {
    "hcs_fraction": 0.1,
    "train": {
        "base_config": "experiments/experiment_configs/quotient_encoder/qf_hcs10_yago_fast_uncapped.yaml",
        "overrides": {},          # merged over the base config (e.g. {training: {n_epoch: 30}})
        # smoke tests only (pretrain's --epochs / --max-train / --max-steps); None for a real run
        "epochs": None, "max_train": None, "max_steps": None,
    },
}
INDEX_FILES = ("quotient_graph.npz", "entity_incidence.npz", "pred_pairs.npz")
NO_COUNT = -1                     # y of a flagged external test query in the features


def settings(cfg):
    return method_config(cfg, "ours", DEFAULTS)


def graph_paths(cfg):
    g = cfg["graph"]
    cache = repo_path(g["cache"]) if g.get("cache") else Path(cfg["root"]) / "graph"
    return (str(repo_path(g["nt"])) if g.get("nt") else None), cache


def _graph_args(cfg):
    nt, cache = graph_paths(cfg)
    if nt is None and not (cache / "graph.npz").exists():
        raise FileNotFoundError(f"no graph: graph.nt is not set and {cache / 'graph.npz'} does not exist")
    return ["--cache", cache] + (["--nt", nt] if nt else [])


def index_inputs(cfg):
    nt, cache = graph_paths(cfg)
    return {"ours": {"hcs_fraction": settings(cfg)["hcs_fraction"]}, "nt": nt, "cache": str(cache)}


def hcs_path(ctx):
    return ctx.method_dir("ours") / "hcs" / "entity_colour.npy"


# steps -----------------------------------------------------------------------------------------------------------

def run_hcs(ctx):
    out = hcs_path(ctx)
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.methods.quotient_encoder", "hcs", *_graph_args(ctx.cfg),
                 "--fraction", settings(ctx.cfg)["hcs_fraction"], "--out", out])


def check_hcs(ctx):
    import numpy as np
    colour = np.load(hcs_path(ctx))
    ctx.log(f"{len(colour):,} entities in {len(np.unique(colour)):,} supernodes")


def run_build(ctx):
    out = ctx.method_dir("ours") / "index"
    if out.exists():
        shutil.rmtree(out)
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.methods.quotient_encoder", "build", *_graph_args(ctx.cfg),
                 "--colouring", hcs_path(ctx), "--out", out])


def check_build(ctx):
    import numpy as np
    out = ctx.method_dir("ours") / "index"
    missing = [f for f in INDEX_FILES if not (out / f).exists()]
    if missing:
        raise RuntimeError(f"{out}: {missing} missing")
    q = np.load(out / "quotient_graph.npz")
    colour = np.load(hcs_path(ctx))
    if len(q["entity_super"]) != len(colour) or len(np.unique(q["entity_super"])) != len(np.unique(colour)):
        raise RuntimeError("the index's supernodes are not the colouring's")
    ctx.log(f"{len(q['super_x']):,} supernodes, {len(q['t_s']):,} quotient triples")


def feature_splits(root, external_names):
    """[(name, raw directory, external?)] of everything featurised."""
    root = Path(root)
    # an empty split (dataset_test_heldout with --heldout-templates 0) is skipped: PyG cannot collate zero graphs
    out = [(d.name, d / "raw", False) for d in sorted((root / "splits").glob("dataset_*"))
           if (d / "raw").is_dir() and _records(d / "raw")]
    out += [(f"external_{n}", root / "external_test" / n, True) for n in external_names]
    return out


def run_featurise(ctx):
    out = ctx.method_dir("ours") / "features"
    if out.exists():
        shutil.rmtree(out)                      # stale processed files would be kept by QueryCardinalityDataset
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.methods.quotient_encoder", "featurise", "--root", ctx.root,
                 "--external", *[t["name"] for t in ctx.cfg["external_test"]]])


def _records(raw):
    out = []
    for f in sorted(Path(raw).iterdir()):
        with open(f) as fh:
            out += json.load(fh)
    return out


def check_featurise(ctx):
    out = ctx.method_dir("ours") / "features"
    for name, raw, external in feature_splits(ctx.root, [t["name"] for t in ctx.cfg["external_test"]]):
        records = _records(raw)
        expected = len(records) if external else sum(1 for r in records if r["y"] != NO_COUNT)
        mappings = out / name / "processed" / "node_mappings.json"
        if not mappings.exists():
            raise RuntimeError(f"{name}: not featurised")
        got = len(json.loads(mappings.read_text()))
        if got != expected:
            raise RuntimeError(f"{name}: {got:,} featurised queries, expected {expected:,}")
        ctx.log(f"{name}: {got:,} queries")


# train (stage 8) -------------------------------------------------------------------------------------------------

PREPARED = ("qf_build", "featurise_scalar", "labels")


def train_inputs(cfg):
    t = settings(cfg)["train"]
    with open(repo_path(t["base_config"])) as f:
        return {"train": t, "base_config": yaml.safe_load(f)}


def runs_dir(root):
    return Path(root) / "methods" / "ours" / "runs"


def write_train_config(cfg, out_path):
    """The base QF config with this root's index, features and labels, and its output under methods/ours/runs/."""
    t = settings(cfg)["train"]
    root = Path(cfg["root"])
    with open(repo_path(t["base_config"])) as f:
        qf = yaml.safe_load(f)
    features = root / "methods" / "ours" / "features"
    qf["index"] = {"directory": str(root / "methods" / "ours" / "index")}
    qf["data"] = {"dataset_train": str(features / "dataset_train"), "dataset_val": str(features / "dataset_val"),
                  "subquery_labels_train": str(root / "labels" / "subquery_labels_train.json"),
                  "subquery_labels_val": str(root / "labels" / "subquery_labels_val.json")}
    qf["model_config"] = str(repo_path(qf["model_config"]))
    qf["training"]["output_root"] = str(runs_dir(root))
    qf = deep_merge(qf, t["overrides"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(qf, sort_keys=False))
    return out_path, qf


def best_epoch(progress):
    """(epoch, {metric: value at that epoch}) at the lowest val_loss of a train_progress.json."""
    losses = progress["val_loss"]
    epoch = min(range(len(losses)), key=lambda i: losses[i])
    return epoch, {k: v[epoch] for k, v in progress.items() if len(v) > epoch}


def run_train(ctx):
    require_prepared(ctx, PREPARED)
    drop_trained(ctx.root, "ours", "ours")
    t = settings(ctx.cfg)["train"]
    config, qf = write_train_config(ctx.cfg, runs_dir(ctx.root) / "train_config.yaml")
    name = qf["training"]["name"]
    before = run_dirs(runs_dir(ctx.root), f"{name}-*")
    cmd = [sys.executable, "-m", "src.quotient_encoder.pretrain", "--config", config]
    for flag, key in (("--epochs", "epochs"), ("--max-train", "max_train"), ("--max-steps", "max_steps")):
        if t[key]:
            cmd += [flag, t[key]]
    ctx.run_cmd(cmd)
    run = new_run_dir(runs_dir(ctx.root), before, f"{name}-*")
    progress = json.loads((run / "train_progress.json").read_text())
    epoch, values = best_epoch(progress)
    entry = record_trained(ctx.root, "ours", "ours", {
        "run_dir": str(run), "checkpoint": str(run / f"epoch-{epoch}" / "model"), "config": str(run / "config.yaml"),
        "best_epoch": epoch, "epochs": len(progress["val_loss"]), "val": values,
        "val_last_epoch": {k: v[-1] for k, v in progress.items() if v}})
    ctx.log(f"best epoch {epoch}: val_loss {values['val_loss']:.4f}, val_sub_loss {values.get('val_sub_loss')}"
            f" -> {entry['checkpoint']}")


def check_train(ctx):
    import math
    from src.pipeline.trained import read_trained
    entry = read_trained(ctx.root, "ours").get("ours")
    if entry is None:
        raise RuntimeError("no trained.json entry for ours")
    missing = [f for f in ("encoder.pt", "joint.pt", "embedding_model.pt") if not (Path(entry["checkpoint"]) / f).exists()]
    if missing:
        raise RuntimeError(f"{entry['checkpoint']}: {missing} missing")
    if not math.isfinite(entry["val"]["val_loss"]):
        raise RuntimeError(f"val_loss is {entry['val']['val_loss']}")


# CLI -------------------------------------------------------------------------------------------------------------

def _load_graph(args):
    from src.random_query_generation.statistics_based_generation.graph import load_graph
    return load_graph(args.nt, args.cache)


def hcs_main(args):
    import numpy as np
    from src.quotient_encoder.hierarchical_cs import hierarchical_cs
    colour = hierarchical_cs(_load_graph(args), fraction=args.fraction)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npy")
    np.save(tmp, colour.astype(np.int32))
    os.replace(tmp, out)


def build_main(args):
    import numpy as np
    from src.quotient_encoder.build import build
    build(_load_graph(args), args.out, entity_super=np.load(args.colouring))


def featurise_main(args):
    from prepare_pretraining_data import make_featurizer
    from src.datastructures.post_process_data import filter_failed_cardinality_queries
    from src.datastructures.prepare_feature_data import read_queries
    from src.datastructures.query_cardinality_dataset import QueryCardinalityDataset
    root = Path(args.root)
    splits = feature_splits(root, args.external)
    queries = [q for _, raw, _ in splits for q in read_queries(str(raw))]
    featurizer = make_featurizer(queries, root / "stats", features="hll_scalar")

    def keep_flagged(query):                    # a flagged external count: featurised with y = -1, kept
        return featurizer(query if query["cardinality"] is not None else {**query, "cardinality": NO_COUNT})

    out = root / "methods" / "ours" / "features"
    for name, raw, external in splits:
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        os.symlink(raw.resolve(), target / "raw")
        print(f"[featurise] {name}", flush=True)
        QueryCardinalityDataset(root=str(target), featurizer=keep_flagged if external else featurizer,
                                post_processor=None if external else filter_failed_cardinality_queries,
                                load_mappings=name != "dataset_train")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("hcs", "build"):
        s = sub.add_parser(name)
        s.add_argument("--nt", default=None)
        s.add_argument("--cache", required=True)
        s.add_argument("--out", required=True)
    sub.choices["hcs"].add_argument("--fraction", type=float, required=True)
    sub.choices["build"].add_argument("--colouring", required=True)
    s = sub.add_parser("featurise")
    s.add_argument("--root", required=True)
    s.add_argument("--external", nargs="*", default=[])
    args = p.parse_args(argv)
    {"hcs": hcs_main, "build": build_main, "featurise": featurise_main}[args.command](args)


if __name__ == "__main__":
    main()
