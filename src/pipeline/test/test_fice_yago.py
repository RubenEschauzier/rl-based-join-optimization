"""Stage 6 on real data: FICE on YAGO and BGPgen on yago.nt (PIPELINE_SPEC section 12).

- prepare --only fice on a YAGO validation sample: fice_setup, fice_graph (FICE builds its factor graph of all of
  yago.nt; peak memory in methods/fice/graph_build.json), fice_export (both variants);
- their loader reads every exported query set and ranking set (inside the training runs below, and counted);
- 20 training steps of their train.py per variant (regression sets), plus 20 on the censored ranking set;
- BGPgen makes 100 stars on yago.nt and generate's importer reads them.

Needs the local YAGO files: PIPELINE_YAGO_LOCAL=1. No QLever: the sample's splits, labels and pattern counts come
from the existing YAGO outputs. The root is kept between runs (PIPELINE_FICE_ROOT, default
data/pipeline/fice_yago_smoke) so FICE's processed graph, several GB, is built once.
"""
import json
import os
import random
import shutil
import time
from pathlib import Path

import pytest
import yaml

from src.pipeline import generate, prepare
from src.pipeline.config import REPO, load_config
from src.pipeline.importer import kept_path
from src.pipeline.methods import fice
from src.pipeline.runner import Runner
from src.utils.training_utils.query_loading_utils import Query

pytestmark = pytest.mark.skipif(os.environ.get("PIPELINE_YAGO_LOCAL") != "1",
                                reason="needs the local YAGO files: set PIPELINE_YAGO_LOCAL=1")

DATASET = REPO / "data/generated_queries/statistics_based_yago_fast_uncapped"
STATS = REPO / "data/term_occurrences/statistics_based_yago_fast_uncapped/tp_cardinalities.json"
LABELS_VAL = DATASET / "subquery_labels/subquery_labels_val.json"
NT = REPO / "data/qlever/qlever_yago/yago.nt"
ROOT = Path(os.environ.get("PIPELINE_FICE_ROOT", REPO / "data/pipeline/fice_yago_smoke"))
N_QUERIES = 1000
TRAIN_STEPS, BATCH = 20, 32


def make_sample(root, seed=0):
    """N_QUERIES labelled validation queries as train / val / test splits, their labels, their pattern counts."""
    with open(LABELS_VAL) as f:
        labels = json.load(f)
    records = []
    for path in sorted((DATASET / "dataset_val" / "raw").glob("*.json")):
        records += [(path.name, r) for r in json.load(open(path)) if fice._key(r["query"]) in labels]
    random.Random(seed).shuffle(records)
    chosen = records[:N_QUERIES]
    n = len(chosen)
    parts = {"train": chosen[:int(0.8 * n)], "val": chosen[int(0.8 * n):int(0.9 * n)], "test": chosen[int(0.9 * n):]}
    for d in ("splits", "labels", "stats"):
        shutil.rmtree(root / d, ignore_errors=True)
    for split, part in parts.items():
        raw = root / "splits" / f"dataset_{split}" / "raw"
        raw.mkdir(parents=True)
        by_file = {}
        for name, r in part:
            by_file.setdefault(name, []).append(r)
        for name, rs in by_file.items():
            (raw / name).write_text(json.dumps(rs))
    (root / "labels").mkdir()
    for split in ("train", "val"):
        keys = {fice._key(r["query"]) for _, r in parts[split]}
        (root / "labels" / f"subquery_labels_{split}.json").write_text(
            json.dumps({k: v for k, v in labels.items() if k in keys}))
    with open(STATS) as f:
        counts = json.load(f)
    patterns = {tp for _, r in chosen for tp in labels[fice._key(r["query"])]["triple_patterns"]}
    (root / "stats").mkdir()
    (root / "stats" / "tp_cardinalities.json").write_text(json.dumps({p: counts[p] for p in patterns if p in counts}))
    return {s: len(p) for s, p in parts.items()}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    ROOT.mkdir(parents=True, exist_ok=True)
    sizes = make_sample(ROOT)
    print(f"\nsample: queries {sizes}")
    path = tmp_path_factory.mktemp("fice_yago") / "yago_sample.yaml"
    path.write_text(yaml.safe_dump({"dataset": "yago_sample", "root": str(ROOT), "methods": ["fice"],
                                    "graph": {"nt": str(NT)}}))
    cfg = load_config(path)
    runner = Runner(cfg, prepare.build_registry())
    for name in ("splits", "external_test", "stats", "labels"):    # done: the sample is these
        runner._write_marker(runner.registry[name], time.time())
    started = time.time()
    ran = runner.run(only="fice")
    print(f"prepare --only fice: {ran} in {time.time() - started:.0f}s")
    return cfg, runner


def test_prepare_fice(prepared):
    cfg, runner = prepared
    assert all(reason is None for _, reason in runner.status(only="fice")), "a rerun would do something"
    build = json.loads((fice.method_dir(ROOT) / "graph_build.json").read_text())
    print("graph build:", build)
    assert build["ok"]
    summary = json.loads((fice.method_dir(ROOT) / "export" / "summary.json").read_text())
    print(json.dumps(summary, indent=1))
    drop, cens = summary["fice_drop/train"], summary["fice_censored/train"]
    assert cens["records"] == drop["records"] + drop["imputed_dropped"] and cens["imputed"] == drop["imputed_dropped"]
    assert drop["sibling_pairs"] > 0 and drop["singletons_missing"] == 0


def _train(cfg, variant, ranking, name):
    config = fice.write_train_config(
        cfg, variant, fice.method_dir(ROOT) / "runs" / f"{name}.yaml", ranking=ranking,
        overrides={"epochs": 1, "batch_size": BATCH, "device": "cpu"},
        num_queries=(TRAIN_STEPS * BATCH, 4 * BATCH))
    out = fice.method_dir(ROOT) / "runs" / variant
    before = set(out.glob("run_*")) if out.exists() else set()
    started = time.time()
    fice.run_train(cfg, variant, config)
    [run] = sorted(set(out.glob("run_*")) - before)
    print(f"{name}: {time.time() - started:.0f}s, {run}")
    return run


def _train_log(run):
    return "\n".join(p.read_text() for p in sorted((run / "logs").glob("*.log")))


@pytest.mark.parametrize("variant", list(fice.VARIANTS))
def test_twenty_training_steps(prepared, variant):
    cfg, _ = prepared
    run = _train(cfg, variant, ranking=False, name=f"{variant}_smoke")
    log = _train_log(run)
    steps = [line for line in log.splitlines() if "Train Loss" in line]
    print("\n".join(steps[-3:]))
    assert steps and "nan" not in steps[-1].lower()
    assert any((run / "checkpoints").iterdir())


def test_ranking_set_trains(prepared):
    """The censored ranking set through their ranking loss (num_queries does not cut ranking sets, so this is one
    epoch over the sample's 800 parents at 2 per step; it stops being a smoke test on a full split)."""
    cfg, _ = prepared
    data = fice.data_dir(ROOT)
    for variant in fice.VARIANTS:
        for split in fice.LABELLED:
            parents = json.loads((data / fice.query_set("yago_sample", variant, split, True) / "raw" /
                                  "queries.json").read_text())
            assert parents and all(p["subqueries"] for p in parents)
    run = _train(cfg, "fice_censored", ranking=True, name="fice_censored_ranking_smoke")
    log = _train_log(run)
    assert "ranking loss" in log and "nan" not in log.lower().split("ranking loss")[-1][:200]


def test_bgpgen_stars(tmp_path):
    root = tmp_path / "root"
    path = tmp_path / "bgpgen.yaml"
    path.write_text(yaml.safe_dump({"dataset": "yago_bgpgen", "root": str(root), "methods": ["fice"],
                                    "graph": {"nt": str(NT)},
                                    "generate": {"kind": "bgpgen", "shapes": ["star"], "per_shape": 100},
                                    "bgpgen": {"sizes": {"star": [2, 3, 4, 5]}}}))
    started = time.time()
    assert generate.main(["--config", str(path)]) == 0
    print(f"bgpgen: {time.time() - started:.0f}s")
    run = json.loads((root / "queries" / "bgpgen" / "star" / "run.json").read_text())
    print(json.dumps(run, indent=1))
    kept = json.loads(kept_path(root / "queries", "star").read_text())
    failed = root / "queries" / "failed" / "statistics_based_star_qlever_failed.json"
    n_failed = len(json.loads(failed.read_text())) if failed.exists() else 0
    print(f"{len(kept)} stars kept, {n_failed} over the counting budget")
    assert len(kept) + n_failed == 100
    assert {r["generation"]["source"] for r in kept} == {"bgpgen"}
    assert {r["generation"]["template"] for r in kept} <= {f"star|{n}" for n in (2, 3, 4, 5)}
    assert all(r["y"] >= 1 for r in kept)                     # BGPgen: every query has a result
    for r in kept:                                            # our query parser reads every one
        assert len(Query(r["query"]).string_tp) == r["generation"]["n_patterns"]
