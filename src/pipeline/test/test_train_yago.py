"""Build stage 8, locally: `train` end to end on a YAGO sample, a few steps per method.

The sample: N_QUERIES labelled YAGO validation queries split 80/10/10 into train / val / test, with their real
sub-query labels (no counting). What each method gets:
- ours: the local HCS10 index (data/quotient_encoder/yago_hcs10, equal to what qf_hcs + qf_build give; stage 4) and
  the local YAGO statistics; featurise_scalar runs for real.
- gnce: setup, export and the embedding check run for real; the rdf2vec embeddings are random stand-ins, so no
  QLever is needed (their own walker was tested in stage 5). train_gnce_env builds the CUDA torch env for real
  (external/envs/gnce_cuda, kept between runs).
- fice: a subgraph of yago.nt around the sample (every triple of each constant and predicate, capped per term),
  since their factor graph of all of YAGO must not be built on this machine (5.2). Counts do not match the subgraph:
  a smoke test only.
Then train runs every step: QF a few steps, GNCE and FICE 20 steps of one epoch per variant. A second run does
nothing, and --from train_gnce_env reruns the env and both GNCE variants only.

The root is kept (PIPELINE_TRAIN_ROOT, default data/pipeline/train_yago_smoke) so the subgraph is cut once.

    PIPELINE_YAGO_LOCAL=1 .venv/bin/python -m pytest src/pipeline/test/test_train_yago.py -s
"""
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.pipeline import prepare, train
from src.pipeline.config import REPO, load_config
from src.pipeline.methods import fice, gnce
from src.pipeline.runner import Runner
from src.pipeline.trained import read_trained

pytestmark = pytest.mark.skipif(os.environ.get("PIPELINE_YAGO_LOCAL") != "1",
                                reason="needs the local YAGO files: set PIPELINE_YAGO_LOCAL=1")

DATASET = REPO / "data/generated_queries/statistics_based_yago_fast_uncapped"
STATS = REPO / "data/term_occurrences/statistics_based_yago_fast_uncapped"
LABELS_VAL = DATASET / "subquery_labels/subquery_labels_val.json"
HCS10 = REPO / "data/quotient_encoder/yago_hcs10"
NT = REPO / "data/qlever/qlever_yago/yago.nt"
ROOT = Path(os.environ.get("PIPELINE_TRAIN_ROOT", REPO / "data/pipeline/train_yago_smoke"))
N_QUERIES = 600
TRAIN_STEPS, BATCH = 20, 32
PER_TERM_CAP = 2000
TRAIN_STEPS_DONE = ("train_ours", "train_gnce_env", "train_gnce_drop", "train_gnce_censored", "train_fice_drop",
                    "train_fice_censored")


def make_sample(root, seed=0):
    with open(LABELS_VAL) as f:
        labels = json.load(f)
    records = []
    for path in sorted((DATASET / "dataset_val" / "raw").glob("*.json")):
        records += [(path.name, r) for r in json.load(open(path)) if gnce._key(r["query"]) in labels]
    random.Random(seed).shuffle(records)
    chosen = records[:N_QUERIES]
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
    (root / "stats").symlink_to(STATS, target_is_directory=True)
    index = root / "methods" / "ours" / "index"
    index.parent.mkdir(parents=True)
    index.symlink_to(HCS10, target_is_directory=True)
    return [r for _, r in chosen], {s: len(p) for s, p in parts.items()}


def cut_subgraph(records, out):
    """Every triple of yago.nt with a constant of the sample as subject or object, or a predicate of the sample,
    at most PER_TERM_CAP per term."""
    terms = {t for r in records for tr in r["triples"] for t in (tr[0], tr[2]) if not gnce.is_variable(t)}
    preds = {tr[1] for r in records for tr in r["triples"] if not gnce.is_variable(tr[1])}
    seen = {}
    kept = 0
    with open(NT) as f, open(out, "w") as w:
        for line in f:
            parts = line.split(" ", 3)
            if len(parts) < 3:
                continue
            hit = [t for t in (parts[0], parts[2]) if t in terms] + ([parts[1]] if parts[1] in preds else [])
            if hit and any(seen.get(t, 0) < PER_TERM_CAP for t in hit):
                for t in hit:
                    seen[t] = seen.get(t, 0) + 1
                w.write(line)
                kept += 1
    return kept


def fake_embeddings(root, dataset):
    """GNCE's embedding JSON with a random 100-d vector for every term of every exported file."""
    rng = np.random.default_rng(0)
    terms = set()
    for path in gnce.exported_files(root, gnce.VARIANTS):
        for r in json.loads(Path(path).read_text()):
            terms.update(t.strip("<>") for tr in r["triples"] for t in tr[:3] if not gnce.is_variable(t))
    emb = {t: {"embedding": rng.normal(size=100).round(4).tolist(), "occurence": 1} for t in sorted(terms)}
    path = gnce.embeddings_path(root, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(emb))


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    nt = ROOT.parent / f"{ROOT.name}_subgraph.nt"
    for d in ("splits", "labels", "stats", "methods", ".done", "logs"):
        p = ROOT / d
        if p.is_symlink():
            p.unlink()
        shutil.rmtree(p, ignore_errors=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    records, sizes = make_sample(ROOT)
    if not nt.exists():
        started = time.time()
        print(f"\nsubgraph: {cut_subgraph(records, nt):,} triples in {time.time() - started:.0f}s")
    print(f"\nsample: queries {sizes}")
    path = tmp_path_factory.mktemp("train_yago") / "yago_sample.yaml"
    path.write_text(yaml.safe_dump({
        "dataset": "yago_sample", "root": str(ROOT), "methods": ["ours", "gnce", "fice"],
        "graph": {"nt": str(nt), "endpoints": ["http://unused:1"]},
        "ours": {"train": {"epochs": 1, "max_train": 200, "max_steps": 5}},
        "gnce": {"train": {"epochs": 1, "batch_size": BATCH, "num_queries": [TRAIN_STEPS * BATCH, 4 * BATCH]}},
        "fice": {"train": {"epochs": 1, "batch_size": BATCH, "num_queries": [TRAIN_STEPS * BATCH, 4 * BATCH]}}}))
    cfg = load_config(path)
    runner = Runner(cfg, prepare.build_registry())
    reg = runner.registry
    for name in ("splits", "external_test", "stats", "labels", "qf_hcs", "qf_build"):   # the sample is these
        runner._write_marker(reg[name], time.time())
    for name in ("featurise_scalar", "gnce_setup", "gnce_export"):
        runner._run_step(reg[name], "test")
    fake_embeddings(ROOT, cfg["dataset"])
    runner._write_marker(reg["gnce_rdf2vec"], time.time())
    for name in ("gnce_embeddings", "fice_setup", "fice_graph", "fice_export"):
        runner._run_step(reg[name], "test")
    return cfg


@pytest.fixture(scope="module")
def trained(prepared):
    cfg = prepared
    runner = Runner(cfg, train.build_registry(cfg))
    started = time.time()
    ran = runner.run()
    print(f"train: {ran} in {time.time() - started:.0f}s")
    return cfg, runner, ran


def test_every_step_runs(trained):
    _, _, ran = trained
    assert ran == list(TRAIN_STEPS_DONE)


def test_trained_json(trained):
    cfg, _, _ = trained
    ours = read_trained(ROOT, "ours")["ours"]
    print("ours:", json.dumps(ours, indent=1)[:1500])
    assert Path(ours["checkpoint"], "encoder.pt").exists() and ours["epochs"] == 1
    env = json.loads(gnce.train_env_path(ROOT).read_text())
    print("gnce env:", env)
    for variant in gnce.VARIANTS:
        e = read_trained(ROOT, "gnce")[variant]
        print(variant, e["device"], e["val"], e["val_qerror"]["full"])
        assert Path(e["checkpoint"]).exists() and e["device"] == env["device"]
        assert e["val_qerror"]["full"]["n"] > 0
    for variant in fice.VARIANTS:
        e = read_trained(ROOT, "fice")[variant]
        print(variant, {k: e[k] for k in ("epochs", "best_val_loss", "checkpoint")})
        assert Path(e["checkpoint"]).exists() and e["epochs"] == 1 and e["best_val_loss"] is not None


def test_gnce_uses_cuda_when_there_is_a_gpu(trained):
    import subprocess
    has_gpu = subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    env = json.loads(gnce.train_env_path(ROOT).read_text())
    if has_gpu:
        assert env["device"] == "cuda" and env["fallback"] is None, env


def test_rerun_does_nothing_and_from_reruns_dependents(trained):
    _, runner, _ = trained
    assert all(reason is None for _, reason in runner.status())
    plan = [s.name for s, reason in runner.status(from_step="train_gnce_env") if reason]
    assert plan == ["train_gnce_env", "train_gnce_drop", "train_gnce_censored"]


def test_train_refuses_without_prepare(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"dataset": "x", "root": str(tmp_path / "root"), "methods": ["ours"]}))
    assert train.main(["--config", str(path)]) == 1


def test_fice_best_checkpoint_is_the_newest(tmp_path):
    """Their save_checkpoint never overwrites: best_model.pt is the first best, best_model_<n>.pt the later ones."""
    from src.pipeline.methods.fice import best_checkpoint
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    for name in ["best_model.pt", "checkpoint_epoch_4.pt", "final_model.pt"]:
        (ckpt / name).touch()
    assert best_checkpoint(tmp_path).name == "best_model.pt"
    for n in [0, 1, 2, 9, 10]:
        (ckpt / f"best_model_{n}.pt").touch()
    assert best_checkpoint(tmp_path).name == "best_model_10.pt"
