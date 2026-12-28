"""prepare's shared steps (PIPELINE_SPEC section 5.1), as thin wrappers around the existing entry points.

- splits: src.random_query_generation.statistics_based_generation.splits on `queries/` (failed queries in
  `queries/failed/`) into `splits/`: dataset_{train,val,test[,test_heldout]}/raw, failed/dataset_*/raw and
  splits_summary.json.
- stats: prepare_pretraining_data.statistics over the queries of ALL splits, the failed queries and the external
  tests, into `stats/` (occurrences, tp_cardinalities, multiplicities, hll_sketches). It is called through this
  module's CLI because prepare_pretraining_data.py fixes its paths to data/generated_queries/<dataset>:

      python -m src.pipeline.shared stats --out <root>/stats --endpoints E1,E2 --timeout 60 --queries DIR [DIR ...]

- labels: src.datastructures.subquery_labels sample / count / merge on splits/ (train and val only) into `labels/`.
"""
import argparse
import glob
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

TEST_SHARE = 0.1          # splits.test: generated -> this share of the queries (splits.py's default, as on YAGO)
STATS_FILES = ("occurrences.json", "tp_cardinalities.json", "multiplicities.json", "hll_sketches.json")


def endpoints(cfg):
    eps = [str(e).rstrip("/") for e in cfg["graph"]["endpoints"]]
    if not eps:
        raise ValueError("graph.endpoints is empty: statistics and labels are counted on QLever")
    return eps


def _n_records(paths):
    n = 0
    for path in paths:
        with open(path) as f:
            n += len(json.load(f))
    return n


# splits ----------------------------------------------------------------------------------------------------------

def run_splits(ctx):
    queries, out = ctx.path("queries"), ctx.path("splits")
    if not glob.glob(str(queries / "statistics_based_*.json")):
        raise FileNotFoundError(f"no queries in {queries}: run src.pipeline.generate first")
    if out.exists():
        shutil.rmtree(out)                      # a shape that is gone must not leave its old split behind
    s = ctx.cfg["splits"]
    ctx.run_cmd([sys.executable, "-m", "src.random_query_generation.statistics_based_generation.splits", queries,
                 "--out", out, "--failed-directory", queries / "failed",
                 "--heldout-templates", s["heldout_templates"], "--val", s["val"],
                 "--test", TEST_SHARE if s["test"] == "generated" else 0.0, "--seed", s["seed"]])


def check_splits(ctx):
    queries, out = ctx.path("queries"), ctx.path("splits")
    summary = json.loads((out / "splits_summary.json").read_text())
    n_in = _n_records(glob.glob(str(queries / "statistics_based_*.json")) +
                      glob.glob(str(queries / "failed" / "statistics_based_*.json")))
    n_out = sum(summary["counts"].values())
    if n_in != n_out:
        raise RuntimeError(f"splits hold {n_out:,} queries, queries/ has {n_in:,}")
    ctx.log(f"{n_out:,} queries split")


# stats -----------------------------------------------------------------------------------------------------------

def stats_query_dirs(cfg):
    root = Path(cfg["root"])
    dirs = [root / "queries", root / "queries" / "failed"] + [root / "external_test" / t["name"]
                                                              for t in cfg["external_test"]]
    return [d for d in dirs if d.is_dir()]


def run_stats(ctx):
    big = ctx.cfg["stats"]["big_endpoint"]
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.shared", "stats", "--out", ctx.path("stats"),
                 "--endpoints", ",".join(endpoints(ctx.cfg)), "--timeout", ctx.cfg["timeout_s"],
                 *(["--big-endpoint", str(big).rstrip("/")] if big else []),
                 *(["--reuse", *map(str, ctx.cfg["stats"]["reuse"])] if ctx.cfg["stats"].get("reuse") else []),
                 "--queries", *stats_query_dirs(ctx.cfg)])


def check_stats(ctx):
    for name in STATS_FILES:
        path = ctx.path("stats", name)
        if not path.exists() or not json.loads(path.read_text()):
            raise RuntimeError(f"{path} missing or empty")


def stats_main(args):
    from prepare_pretraining_data import statistics
    from src.datastructures.prepare_feature_data import read_queries
    queries = []
    for directory in args.queries:
        part = read_queries(directory)
        print(f"[stats] {len(part):,} queries in {directory}", flush=True)
        queries += part
    # --reuse: another dataset's stats directory on the same graph; values found there are taken over after
    # recounting a sample (prepare_pretraining_data._take_over)
    options = argparse.Namespace(reuse_stats=[Path(d) for d in args.reuse], timeout=args.timeout,
                                 verify_reused=20 if args.reuse else 0, seed=0)
    statistics(queries, Path(args.out), options, [e for e in args.endpoints.split(",") if e], args.big_endpoint)


# labels ----------------------------------------------------------------------------------------------------------

def _tasks_digest(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:            # the content: the gzip header holds a time stamp
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_labels(ctx):
    out = ctx.path("labels")
    out.mkdir(parents=True, exist_ok=True)
    tasks, results, digest_file = out / "tasks.jsonl.gz", out / "subquery_results.jsonl", out / "tasks.sha256"
    module = [sys.executable, "-m", "src.datastructures.subquery_labels"]
    ctx.run_cmd(module + ["sample", "--dataset", ctx.path("splits"), "--out", tasks])
    # count resumes from subquery_results.jsonl, whose lines name tasks by position: only valid for the same tasks
    digest = _tasks_digest(tasks)
    if results.exists() and (not digest_file.exists() or digest_file.read_text().strip() != digest):
        ctx.log(f"tasks changed: removing the counts of the old tasks ({results})")
        results.unlink()
    digest_file.write_text(digest + "\n")
    ctx.run_cmd(module + ["count", "--tasks", tasks, "--out", results, "--endpoints", ",".join(endpoints(ctx.cfg)),
                          "--timeout", ctx.cfg["labels"]["subquery_timeout_s"], "--qlever-env", "/dev/null"])
    ctx.run_cmd(module + ["merge", "--tasks", tasks, "--results", results, "--out-dir", out])


def check_labels(ctx):
    for split in ("train", "val"):
        path = ctx.path("labels", f"subquery_labels_{split}.json")
        if not path.exists():
            raise RuntimeError(f"{path} missing")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--out", required=True)
    s.add_argument("--endpoints", required=True)
    s.add_argument("--timeout", type=float, default=60)
    s.add_argument("--big-endpoint", default=None, help="for multiplicities and HLL sketches; default the first endpoint")
    s.add_argument("--reuse", nargs="*", default=[], help="stats directories of the same graph to take values over from")
    s.add_argument("--queries", nargs="+", required=True, help="directories whose top-level files are query lists")
    args = p.parse_args(argv)
    stats_main(args)


if __name__ == "__main__":
    main()
