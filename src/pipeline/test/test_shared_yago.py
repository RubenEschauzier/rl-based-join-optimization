"""Build stage 2's closing test: on a 500-query YAGO sample, the pipeline's splits, statistics and labels equal
what the existing scripts give on the same sample (same seed), and a rerun does nothing.

Needs a QLever serving YAGO, so it only runs when PIPELINE_YAGO_ENDPOINTS is set:

    PIPELINE_YAGO_ENDPOINTS=http://localhost:7010,http://127.0.0.1:7010 \\
        .venv/bin/python -m pytest src/pipeline/test/test_shared_yago.py -s

(Two spellings of one endpoint give two counting threads; the counters keep one thread per distinct URL.)
The sample is drawn from PIPELINE_YAGO_SAMPLE_SOURCE (default: the local fast-generator sample). The existing
scripts run as on the VW (yago_unc_split.sh, yago_unc_pipeline.sh): splits.py with --heldout-templates 0, the
statistics of the queries, then of the failed queries reusing those, and subquery_labels sample / count / merge.
"""
import base64
import glob
import gzip
import json
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.pipeline import generate, prepare
from src.pipeline.config import REPO, load_config
from src.pipeline.runner import Runner

ENDPOINTS = os.environ.get("PIPELINE_YAGO_ENDPOINTS")
SOURCE = Path(os.environ.get("PIPELINE_YAGO_SAMPLE_SOURCE",
                             REPO / "data/generated_queries/statistics_based_yago_fast_local_sample"))
N_KEPT, N_FAILED, TIMEOUT_S, SUBQUERY_TIMEOUT_S = 500, 100, 60, 15

pytestmark = pytest.mark.skipif(not ENDPOINTS, reason="needs a YAGO QLever: set PIPELINE_YAGO_ENDPOINTS")


def _sample(files, n, rng):
    """n records over the files, in proportion to their sizes, in file order."""
    pools = {f: json.load(open(f)) for f in files}
    total = sum(len(p) for p in pools.values())
    out, left = {}, n
    for i, (f, pool) in enumerate(pools.items()):
        k = left if i == len(pools) - 1 else round(n * len(pool) / total)
        idx = sorted(rng.sample(range(len(pool)), min(k, len(pool))))
        out[f] = [pool[j] for j in idx]
        left -= len(out[f])
    return out


def make_sample(out_dir, seed=0):
    rng = random.Random(seed)
    kept = sorted(f for f in glob.glob(str(SOURCE / "statistics_based_*.json")) if not f.endswith("_failed.json"))
    failed = sorted(glob.glob(str(SOURCE / "failed" / "statistics_based_*_qlever_failed.json")))
    for files, n, sub in ((kept, N_KEPT, ""), (failed, N_FAILED, "failed")):
        for f, records in _sample(files, n, rng).items():
            target = out_dir / sub / os.path.basename(f)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(records))


def _run(*cmd):
    subprocess.run([sys.executable, *map(str, cmd)], cwd=REPO, check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO), "TQDM_MININTERVAL": "60"})


def reference(sample, ref):
    """The existing scripts on the sample, in the layout they expect."""
    dataset, failed_dataset = ref / "generated_queries" / "sample", ref / "generated_queries" / "sample_failed"
    dataset.mkdir(parents=True)
    for f in sample.glob("*.json"):
        (dataset / f.name).write_text(f.read_text())
    (dataset / "failed").mkdir()
    failed_dataset.mkdir(parents=True)
    for f in (sample / "failed").glob("*.json"):
        (dataset / "failed" / f.name).write_text(f.read_text())
        (failed_dataset / f.name).write_text(f.read_text())
    _run("-m", "src.random_query_generation.statistics_based_generation.splits", dataset,
         "--failed-directory", dataset / "failed", "--heldout-templates", 0)
    (dataset / "splits").mkdir()                        # as yago_unc_split.sh: the stats read every top-level file
    (dataset / "splits_summary.json").rename(dataset / "splits" / "splits_summary.json")
    for name, reuse in (("sample", []), ("sample_failed", ["--reuse-stats", ref / "term_occurrences" / "sample"])):
        _run("prepare_pretraining_data.py", "--data-dir", ref, "--dataset", name, "--endpoints", ENDPOINTS,
             "--steps", "stats", "--timeout", TIMEOUT_S, *reuse)
    labels = dataset / "subquery_labels"
    _run("-m", "src.datastructures.subquery_labels", "sample", "--dataset", dataset, "--out", labels / "tasks.jsonl.gz")
    _run("-m", "src.datastructures.subquery_labels", "count", "--tasks", labels / "tasks.jsonl.gz",
         "--out", labels / "subquery_results.jsonl", "--endpoints", ENDPOINTS, "--timeout", SUBQUERY_TIMEOUT_S,
         "--qlever-env", "/dev/null")
    _run("-m", "src.datastructures.subquery_labels", "merge", "--tasks", labels / "tasks.jsonl.gz",
         "--results", labels / "subquery_results.jsonl", "--out-dir", labels)
    return dataset


def _json(path):
    return json.loads(Path(path).read_text())


def _registers(sketch):
    return {side: list(pickle.loads(base64.b64decode(sketch[side])).reg) for side in ("domain", "range")}


def test_shared_steps_equal_existing_scripts(tmp_path):
    sample = tmp_path / "sample"
    make_sample(sample)
    config = {"dataset": "yago_sample", "root": str(tmp_path / "pipe"), "methods": ["qlever"],
              "graph": {"endpoints": ENDPOINTS.split(",")},
              "generate": {"kind": "import", "source": str(sample)},
              "splits": {"heldout_templates": 0, "val": 0.1, "test": "generated", "seed": 0},
              "labels": {"subquery_timeout_s": SUBQUERY_TIMEOUT_S}, "timeout_s": TIMEOUT_S}
    path = tmp_path / "yago_sample.yaml"
    path.write_text(yaml.safe_dump(config))

    assert generate.main(["--config", str(path)]) == 0
    assert prepare.main(["--config", str(path)]) == 0
    root = tmp_path / "pipe"

    ref = reference(sample, tmp_path / "ref")

    # splits: every split file and the summary
    ours = sorted(p.relative_to(root / "splits") for p in (root / "splits").rglob("*.json"))
    theirs = sorted(p.relative_to(ref) for p in ref.rglob("dataset_*/raw/*.json"))
    assert [p for p in ours if p.name != "splits_summary.json"] == theirs
    for p in theirs:
        assert _json(root / "splits" / p) == _json(ref / p), p
    assert _json(root / "splits" / "splits_summary.json") == _json(ref / "splits" / "splits_summary.json")

    # statistics: ours cover queries and failed queries in one pass; the scripts in two
    stats_ref = [tmp_path / "ref" / "term_occurrences" / n for n in ("sample", "sample_failed")]
    for name in ("occurrences.json", "tp_cardinalities.json", "multiplicities.json", "hll_sketches.json"):
        expected = {**_json(stats_ref[0] / name), **_json(stats_ref[1] / name)}
        got = _json(root / "stats" / name)
        assert set(got) == set(expected), name
        if name == "hll_sketches.json":
            assert all(_registers(got[k]) == _registers(expected[k]) for k in got)
        else:
            assert got == expected, name

    # labels: the same sub-queries; the same counts where both runs counted (a count near the timeout can
    # finish in one run and time out in the other, and is then imputed by merge)
    with gzip.open(root / "labels" / "tasks.jsonl.gz", "rt") as a, gzip.open(ref / "subquery_labels" / "tasks.jsonl.gz", "rt") as b:
        assert a.read() == b.read()
    flaky = 0
    for split in ("train", "val"):
        got, expected = (_json(d / f"subquery_labels_{split}.json") for d in (root / "labels", ref / "subquery_labels"))
        assert set(got) == set(expected)
        for q in got:
            assert set(got[q]["counts"]) == set(expected[q]["counts"])
            for mask, value in got[q]["counts"].items():
                if mask in got[q]["imputed"] or mask in expected[q]["imputed"]:
                    flaky += (mask in got[q]["imputed"]) != (mask in expected[q]["imputed"])
                    continue
                assert value == expected[q]["counts"][mask], (q, mask)
    print(f"labels: {flaky} sub-queries timed out in one run only")
    assert not list((root / "labels").glob("*test*")), "nothing in prepare may label the test split"

    # a rerun does nothing
    cfg = load_config(path)
    assert Runner(cfg, generate.build_registry(cfg), echo=False).run() == []
    assert Runner(cfg, prepare.build_registry(), echo=False).run() == []
