"""Build stage 5's closing tests on real YAGO data:

1. prepare --only gnce on a YAGO sample: gnce_setup, gnce_export (both variants), gnce_rdf2vec (GNCE's own
   generate_embeddings.py over QLever) and the embedding check run end to end. The sample is drawn so that its
   queries hold ~1000 distinct entities, so the rdf2vec step is the timing of GNCE's walker on 1000 YAGO entities;
   its log has the seconds since the start on every line (methods/gnce rdf2vec log, printed at the end).
2. export round-trip with the real embeddings: their loader reads every exported train and val query (it runs
   inside 3).
3. 20 training steps of their train.py for both variants (640 train queries, batch 32, one epoch).

The sample: local YAGO validation queries (statistics_based_yago_fast_uncapped/dataset_val/raw) and their
sub-query labels, split 80/10/10 into train / val / test. Their labels are real counts, so no counting is needed;
the shared steps' markers are written as done.

Needs the local YAGO files, the GNCE env (prepare builds it) and a QLever serving YAGO:

    PIPELINE_YAGO_LOCAL=1 PIPELINE_YAGO_ENDPOINTS=http://localhost:7010 \\
        .venv/bin/python -m pytest src/pipeline/test/test_gnce_yago.py -s
"""
import json
import os
import random
import re
import time

import pytest
import yaml

from src.pipeline import prepare
from src.pipeline.config import REPO, load_config
from src.pipeline.methods import gnce
from src.pipeline.runner import Runner

ENDPOINTS = os.environ.get("PIPELINE_YAGO_ENDPOINTS")
pytestmark = pytest.mark.skipif(os.environ.get("PIPELINE_YAGO_LOCAL") != "1" or not ENDPOINTS,
                                reason="needs local YAGO files and a YAGO QLever: set PIPELINE_YAGO_LOCAL=1 and "
                                       "PIPELINE_YAGO_ENDPOINTS")

DATASET = REPO / "data/generated_queries/statistics_based_yago_fast_uncapped"
LABELS_VAL = DATASET / "subquery_labels/subquery_labels_val.json"
NT = REPO / "data/qlever/qlever_yago/yago.nt"
N_ENTITIES = 1000
TRAIN_STEPS, BATCH = 20, 32


def make_sample(root, seed=0):
    """Validation queries with labels, in random order, until their constants hold N_ENTITIES distinct entities."""
    with open(LABELS_VAL) as f:
        labels = json.load(f)
    records = []
    for path in sorted((DATASET / "dataset_val" / "raw").glob("*.json")):
        records += [(path.name, r) for r in json.load(open(path)) if gnce._key(r["query"]) in labels]
    random.Random(seed).shuffle(records)
    entities, chosen = set(), []
    for name, r in records:
        if len(entities) >= N_ENTITIES:
            break
        chosen.append((name, r))
        entities.update(t for tr in r["triples"] for t in (tr[0], tr[2]) if not gnce.is_variable(t))
    n = len(chosen)
    parts = {"train": chosen[:int(0.8 * n)], "val": chosen[int(0.8 * n):int(0.9 * n)], "test": chosen[int(0.9 * n):]}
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
        keys = {gnce._key(r["query"]) for _, r in parts[split]}
        (root / "labels" / f"subquery_labels_{split}.json").write_text(
            json.dumps({k: v for k, v in labels.items() if k in keys}))
    return len(entities), {s: len(p) for s, p in parts.items()}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gnce_yago")
    root = tmp / "root"
    n_entities, sizes = make_sample(root)
    print(f"\nsample: {n_entities} entities, queries {sizes}")
    path = tmp / "yago_sample.yaml"
    path.write_text(yaml.safe_dump({"dataset": "yago_sample", "root": str(root), "methods": ["gnce"],
                                    "graph": {"nt": str(NT), "endpoints": ENDPOINTS.split(",")}}))
    cfg = load_config(path)
    runner = Runner(cfg, prepare.build_registry())
    for name in ("splits", "external_test", "labels"):           # done: the sample is the splits and labels
        runner._write_marker(runner.registry[name], time.time())
    started = time.time()
    ran = runner.run(only="gnce")
    print(f"prepare --only gnce: {ran} in {time.time() - started:.0f}s")
    return cfg, runner, root


def test_prepare_gnce(prepared):
    cfg, runner, root = prepared
    assert all(reason is None for _, reason in runner.status(only="gnce")), "a rerun would do something"
    summary = json.loads((gnce.method_dir(root) / "export" / "summary.json").read_text())
    print(json.dumps(summary, indent=1))
    drop, cens = summary["gnce_drop/train"], summary["gnce_censored/train"]
    assert cens["records"] == drop["records"] + drop["imputed_dropped"] and cens["imputed"] == drop["imputed_dropped"]
    coverage = json.loads((gnce.method_dir(root) / "rdf2vec" / "coverage.json").read_text())
    assert all(c["missing_entities"] == 0 for c in coverage.values())
    log = (root / "logs" / "gnce_rdf2vec.log").read_text()
    phases = [line for line in log.splitlines() if re.match(r"\[\+ *\d", line) and "it/s" not in line]
    print("GNCE walker timing (seconds since start):\n" + "\n".join(phases[:40]))


@pytest.mark.parametrize("variant", list(gnce.VARIANTS))
def test_twenty_training_steps(prepared, variant):
    cfg, runner, root = prepared
    config = gnce.write_train_config(cfg, variant, gnce.method_dir(root) / "runs" / f"{variant}_smoke.yaml",
                                     overrides={"epochs": 1, "batch_size": BATCH, "device": "cpu"},
                                     num_queries=(TRAIN_STEPS * BATCH, 4 * BATCH))
    gnce.run_train(cfg, variant, config, "smoke")
    runs = sorted((gnce.method_dir(root) / "runs" / variant).glob("smoke_*"))
    assert len(runs) == 1
    progress = json.loads((runs[0] / "training_progress.json").read_text())
    print(variant, progress)
    assert len(progress) == 1 and progress[0]["train_loss"] == progress[0]["train_loss"]   # finite, not NaN
    assert (runs[0] / "checkpoints" / "final_model.pt").exists()
    train_log = (runs[0] / "logs" / "train.log").read_text()
    assert "Epoch 1:" in train_log
