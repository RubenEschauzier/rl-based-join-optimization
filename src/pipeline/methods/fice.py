"""prepare's steps for `fice` (PIPELINE_SPEC sections 5.2 and 6): FICE from its official repo (external/fice).

We do not edit their code. Each variant runs from its own copy of the pinned tree (`git archive` of the submodule)
under methods/fice/code/<variant>/, with its patches from external/patches/ applied there. FICE reads every graph and
query set from `data/<name>/raw/` next to its code and caches what it builds in `data/<name>/processed/`; each copy's
`data` is a link to one shared methods/fice/data/, so the graph is processed once for both variants.

FICE has no lockfile. Ours is external/locks/fice/uv.lock, resolved from a copy of their pyproject.toml narrowed to
Linux and Python 3.12 (their own file cannot be locked: uv also resolves macOS arm64 / Python 3.14, where torch 2.8
has no wheels). The env installs their `pyg-extras` extra: fice/tasks.py imports torch_scatter.

Patches:
- fice-pipeline-datasets.patch (both variants): FICE knows graphs and query sets only by name, in hard-coded
  registries. The patch adds the ones listed in data/pipeline_datasets.json, which fice_setup writes.
- fice-low-memory-load.patch (both): their graph parse with the same output in less memory (streamed parse, 1-D unique).
- fice-streaming-factor-graph.patch (both): their training holds the factor graph's edge list, a CSC copy of it for
  PyG's NeighborSampler, and one more of each per data entry of the config; on YAGO that killed training at 31.7 GB
  (VW, 2026-12-11). The patch writes the CSC their sampler builds, and their edge_attr, once to disk from the triples
  and memory-maps it; graph, maps and factor graph are loaded once per name. The sampler is theirs (same pyg_lib
  call), so the sampled subgraphs are bit-identical (test_streaming_factor_graph_matches_theirs). Only memory changes.
- fice-resume.patch (both, only with fice.train.resume): their --checkpoint restarts at epoch 1 in a new run dir. With
  it, each epoch writes checkpoints/last.pt (model, optimizer, scheduler, epoch, best loss, metric history, RNG) and
  a rerun continues the newest unfinished run (no final_model.pt) after its last epoch: chained HPC jobs under a
  72 h walltime (WDBench, decided 2026-12-23). Off by default, so YAGO's finished runs keep their inputs.
- fice-large-graph.patch (both, only with fice.large_graph): their sampler fills a global -> local id array over every
  node of the factor graph for each batch (13 GB on WDBench) and ships its entity part to the GPU, unread. The patch
  looks the few hundred ids up in the sampled ids instead; batches are identical (test_large_graph_batches_match).
  FICE_FACTOR_STORE_DIR can point training at a copy of the factor graph files on faster storage.
- fice-full-literals.patch (both, only with fice.full_literals): their graph parse cuts a line at spaces, so
  "Secondary schools" becomes "Secondary and merges with every literal that starts the same, and a query's literal is
  not found (WDBench: 4.3% of the validation records, found 2026-12-28). The patch keeps the whole object, and
  reads tab-separated dumps (WatDiv), where theirs fails. Graphs
  whose literals have no spaces, or none at all (YAGO), come out the same.
- fice-censored-loss.patch (fice_censored): a query flagged `"censored": true` has a lower bound as y; its smooth L1
  is 0 when the prediction is at or above the bound, and ranking pairs whose smaller item is censored are left out.
Zero counts need no patch: FICE's target is log1p(y), so y = 0 is the target 0 (decided 2026-12-10).

Variants (5.2): timed-out sub-queries carry an imputed count, a lower bound, listed under `imputed` in labels/.
- fice_drop: imputed sub-queries left out.
- fice_censored: kept with `"censored": true`.

Steps:
- fice_setup: the uv environment, the code copies, the patches, data/pipeline_datasets.json.
  -> methods/fice/code/<variant>/, methods/fice/data/pipeline_datasets.json
- fice_graph: graph.nt linked into data/<graph>/raw/, then FICE's own loader builds its id maps, occurrences and
  factor graph (the cache every training run reads, data/<graph>/processed/<graph>_factor_csc/). Peak memory and
  time go to methods/fice/graph_build.json; a failure is recorded there too and is a result for the scaling claim
  (5.2). Workarounds are memory-only patches with output identical to theirs (above).
- fice_export: train and val, per variant, as two FICE query sets each:
  - `<dataset>_<variant>_<split>`: their query JSON (`triples`, `y`): full queries plus labelled sub-queries.
  - `<dataset>_<variant>_<split>_ranking`: their ranking JSON, one parent per full query. Items: its single patterns
    (counts from stats/tp_cardinalities.json, prefix_mask 0), its labelled sub-queries and the full query. The
    prefix_mask of an item of k patterns is a labelled item of k-1 patterns inside it, the one inside the most
    items of size k (ties: smallest mask), so items sharing it are FICE siblings; without one it is -mask, unique,
    and the item takes part in the regression loss only (decided 2026-12-10). No extra counting.
  -> methods/fice/data/<set>/raw/queries.json, methods/fice/export/summary.json

train (PIPELINE_SPEC section 7, build stage 8):
- train_fice_drop, train_fice_censored: their scripts/train.py (write_train_config, run_train) on the variant's
  regression sets. "FICE" is train_full.yaml with the embedding GNN switched back on (FICE as published; their file
  is the "ablation-no-embedding" run) and plain regression, no ranking loss (decided 2026-12-13). Their newest
  best_model*.pt (lowest validation loss) goes to methods/fice/trained.json: their save_checkpoint never overwrites,
  so best_model.pt is the first best and a later one is best_model_<n>.pt.

    python -m src.pipeline.methods.fice export --root ROOT --dataset NAME [--variants ...] [--seed 0]
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import yaml

from src.pipeline.config import REPO, method_config, repo_path
from src.pipeline.patching import apply_patch
from src.pipeline.spelling import graph_spelling
from src.pipeline.trained import (drop_trained, new_run_dir, read_trained, record_trained, require_prepared,
                                  run_dirs)

SUBMODULE = REPO / "external" / "fice"
PINNED = "172eb35"
LOCK = REPO / "external" / "locks" / "fice"
PATCHES = REPO / "external" / "patches"
MEMORY_PATCHES = ["fice-low-memory-load.patch", "fice-streaming-factor-graph.patch"]   # same output, less memory
VARIANTS = {"fice_drop": ["fice-pipeline-datasets.patch", *MEMORY_PATCHES],
            "fice_censored": ["fice-pipeline-datasets.patch", *MEMORY_PATCHES, "fice-censored-loss.patch"]}
LABELLED = ("train", "val")
GRAPH_TYPE = "factor"                 # relation_gnn.source of every config they ship

DEFAULTS = {
    "variants": list(VARIANTS),
    "env": "external/envs/fice",
    # false: use fice.env as it is, without uv sync. For an env built by hand: on the VW (glibc 2.31) the locked PyG
    # extension wheels do not load, so ~/fice_test/env has source builds that a sync would replace.
    "sync_env": True,
    "export_seed": 0,
    "train": {
        "base_config": "configs/train_full.yaml",   # in their tree; data, output and the keys below replace its own
        "ranking": False,                           # train on the ranking sets (their ranking loss) instead
        "epochs": 100, "batch_size": 32, "device": "auto", "seed": 42,
        "num_queries": [-1, -1],                    # first n train / val queries (smoke tests); -1 all
        # any other key of their Config. train_full.yaml has the embedding GNN off (its run name says
        # "ablation-no-embedding"); FICE as published has it on, and that is "FICE" (decided 2026-12-13).
        "overrides": {"disable_embedding_gnn": False},
    },
}


def variant_patches(s, variant):
    # optional ones only when the config asks for them: a new default would change the markers of finished datasets
    return (VARIANTS[variant] + (["fice-resume.patch"] if s["train"].get("resume") else [])
            + (["fice-large-graph.patch"] if s.get("large_graph") else [])
            + (["fice-full-literals.patch"] if s.get("full_literals") else []))


def settings(cfg):
    s = method_config(cfg, "fice", DEFAULTS)
    unknown = [v for v in s["variants"] if v not in VARIANTS]
    if unknown:
        raise ValueError(f"fice.variants: unknown {unknown}; known {list(VARIANTS)}")
    return s


def env_python(cfg):
    return repo_path(settings(cfg)["env"]) / "bin" / "python"


def method_dir(root):
    return Path(root) / "methods" / "fice"


def code_dir(root, variant):
    return method_dir(root) / "code" / variant


def data_dir(root):
    return method_dir(root) / "data"


def _name(text):
    """FICE looks processed files up under the lower-cased name: names are lower case."""
    return re.sub(r"[^a-z0-9_]+", "_", text.lower())


def graph_name(dataset):
    return f"{_name(dataset)}_kg"


def query_set(dataset, variant, split, ranking=False):
    return f"{_name(dataset)}_{variant}_{split}" + ("_ranking" if ranking else "")


def query_file(root, name):
    return data_dir(root) / name / "raw" / "queries.json"


def submodule_commit():
    return subprocess.run(["git", "-C", SUBMODULE, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def setup_inputs(cfg):
    s = settings(cfg)
    return {"variants": s["variants"], "env": s["env"], "sync_env": s["sync_env"], "lock": _digest(LOCK / "uv.lock"),
            "patches": {p: _digest(PATCHES / p) for v in s["variants"] for p in variant_patches(s, v)}}


def graph_source(cfg):
    """graph.nt, or graph.nt + ".zst" when only the compressed dump is there; None when neither is."""
    nt = cfg["graph"].get("nt")
    if not nt:
        return None
    path = repo_path(nt)
    return next((p for p in (path, path.with_name(path.name + ".zst")) if p.exists()), None)


def graph_inputs(cfg):
    nt, source = cfg["graph"].get("nt"), graph_source(cfg)
    st = source.stat() if source else None
    return {"nt": nt, "size": st.st_size if st else None, "mtime": int(st.st_mtime) if st else None}


# fice_setup ------------------------------------------------------------------------------------------------------

def ensure_env(cfg, run=None, log=print):
    """uv sync of our lock into fice.env, with their pyg-extras, without installing their package. With
    fice.sync_env false the env is used as it is (check_setup still tests its imports)."""
    env = repo_path(settings(cfg)["env"])
    if not settings(cfg)["sync_env"]:
        if not (env / "bin" / "python").exists():
            raise FileNotFoundError(f"fice.sync_env is false, but {env} has no bin/python")
        log(f"fice.sync_env false: using {env} as it is")
        return env
    cmd = ["uv", "sync", "--frozen", "--no-install-project", "--extra", "pyg-extras", "--project", LOCK]
    if run is not None:
        run(cmd, env={"UV_PROJECT_ENVIRONMENT": str(env)})
    else:
        log("$ " + " ".join(map(str, cmd)))
        subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(env)})
    return env


def make_code_copy(target, patches, shared_data, log=print):
    """Their pinned tree (fice/, scripts/, configs/) at `target`, `patches` applied, `data` linked to shared_data."""
    commit = submodule_commit()
    if not commit.startswith(PINNED):
        raise RuntimeError(f"external/fice is at {commit[:7]}, PIPELINE_SPEC pins {PINNED}: "
                           f"git -C external/fice checkout {PINNED}")
    target = Path(target)
    if target.is_symlink() or target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", SUBMODULE, "archive", "--format=tar", "HEAD", "fice", "scripts",
                              "configs"], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    for patch in patches:
        apply_patch(target, PATCHES / patch)
        log(f"{target.name}: applied {patch}")
    Path(shared_data).mkdir(parents=True, exist_ok=True)
    (target / "data").symlink_to(Path(shared_data).resolve(), target_is_directory=True)
    (target / "COMMIT").write_text(commit + "\n")
    return target


def pipeline_datasets(cfg):
    """data/pipeline_datasets.json: the graph and every query set of the config's variants."""
    dataset = cfg["dataset"]
    queries = {query_set(dataset, v, split, ranking): {"file": "queries.json", "ranking": ranking, "type": "mixed"}
               for v in settings(cfg)["variants"] for split in LABELLED for ranking in (False, True)}
    return {"graphs": {graph_name(dataset): f"{graph_name(dataset)}.nt"}, "queries": queries}


def write_pipeline_datasets(cfg):
    path = data_dir(cfg["root"]) / "pipeline_datasets.json"
    _write_json(path, pipeline_datasets(cfg))
    return path


def run_setup(ctx):
    ensure_env(ctx.cfg, run=ctx.run_cmd, log=ctx.log)
    s = settings(ctx.cfg)
    for variant in s["variants"]:
        make_code_copy(code_dir(ctx.root, variant), variant_patches(s, variant), data_dir(ctx.root), log=ctx.log)
    write_pipeline_datasets(ctx.cfg)


def check_setup(ctx):
    ctx.run_cmd([env_python(ctx.cfg), "-c", "import torch, torch_geometric, torch_scatter, torch_sparse; "
                 "print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"])
    for variant in settings(ctx.cfg)["variants"]:
        code = code_dir(ctx.root, variant)
        for f in ("scripts/train.py", "fice/datasets.py", "configs/train_full.yaml", "data/pipeline_datasets.json"):
            if not (code / f).exists():
                raise RuntimeError(f"{variant}: {f} missing")


# fice_graph ------------------------------------------------------------------------------------------------------

# Two processes: the parse (their NTDatasets.process) and the factor graph built from its cache, so memory the
# parse leaves behind is not counted against the factor graph. Training loads both caches.
LOAD_GRAPH = """
import sys, time
sys.path[:0] = ["scripts", "."]
from utils import data_helper
name, graph_type, phase = sys.argv[1], sys.argv[2], sys.argv[3]
t = time.time()
graph = data_helper.load_dataset(name)
print(f"[fice_graph] loaded {name}: {graph.num_nodes:,} entities, {graph.edge_index.size(1):,} triples, "
      f"{int(graph.num_relations):,} relations in {time.time() - t:.0f}s", flush=True)
if phase == "graph":
    t = time.time()
    built = data_helper.get_or_build_graph(graph, name, graph_type)
    print(f"[fice_graph] {graph_type} graph: {built.num_nodes:,} nodes, {built.num_edges:,} edges "
          f"in {time.time() - t:.0f}s", flush=True)
"""
GRAPH_PHASES = ("load", "graph")


def link_graph(cfg):
    """graph.nt linked as data/<graph>/raw/<graph>.nt; the processed cache cleared (FICE keys it on the name).
    A compressed dump is not linked but streamed into the parse (streamed_dump)."""
    source = graph_source(cfg)
    if source is None:
        raise ValueError(f"fice reads the graph from N-Triples: graph.nt {cfg['graph'].get('nt')!r} does not exist")
    graph = graph_name(cfg["dataset"])
    base = data_dir(cfg["root"]) / graph
    shutil.rmtree(base / "processed", ignore_errors=True)
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    link = raw / f"{graph}.nt"
    if link.is_symlink() or link.exists():
        link.unlink()
    if source.suffix == ".zst":
        link.touch()              # FICE only checks that it exists once the graph is parsed
    else:
        link.symlink_to(source.resolve())
    return link


@contextlib.contextmanager
def streamed_dump(link, source):
    """`link` as a pipe that `zstd -d` writes `source` into: their parse reads the file once, front to back, so the
    dump is never unpacked on disk. An empty file takes its place afterwards. Raises when zstd did not get to the
    end of the dump, whose checksum it verifies: the graph would be cut short."""
    with tempfile.TemporaryDirectory(prefix="fice_dump_") as tmp:   # a local pipe: link may be on NFS
        pipe = Path(tmp) / "dump.nt"
        os.mkfifo(pipe)
        link.unlink()
        link.symlink_to(pipe)
        # sh opens the pipe before zstd starts and waits there for the parse: no output is lost, a failure is an EOF
        zstd = subprocess.Popen(["sh", "-c", 'exec zstd -dcq -- "$1" > "$2"', "sh", str(source), str(pipe)])
        try:
            yield
            if zstd.wait(timeout=60) != 0:
                raise RuntimeError(f"zstd failed on {source} (exit {zstd.returncode}): the parsed graph is incomplete")
        finally:
            zstd.kill()
            zstd.wait()
            link.unlink()
            link.touch()


def parse_time_v(text):
    """Peak RSS (GB), wall seconds and exit status from GNU time -v output."""
    out = {}
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    if m:
        out["peak_rss_gb"] = round(int(m.group(1)) / 1024 ** 2, 2)
    m = re.search(r"Exit status: (\d+)", text)
    if m:
        out["exit_status"] = int(m.group(1))
    m = re.search(r"Command terminated by signal (\d+)", text)
    if m:
        out["signal"] = int(m.group(1))
    return out


def run_graph(ctx):
    link = link_graph(ctx.cfg)
    graph = graph_name(ctx.cfg["dataset"])
    code = code_dir(ctx.root, settings(ctx.cfg)["variants"][0])
    report = method_dir(ctx.root) / "graph_build.json"
    source = graph_source(ctx.cfg)
    compressed = source.suffix == ".zst"
    ctx.log(f"{link} {'streamed from' if compressed else '->'} {source}")
    result = {"graph": graph, "nt": str(source.resolve()), "graph_type": GRAPH_TYPE, "phases": {}}
    failure = None
    for phase in GRAPH_PHASES:
        timing = method_dir(ctx.root) / f"graph_build_{phase}.time"
        timing.unlink(missing_ok=True)
        started = time.time()
        stream = streamed_dump(link, source) if compressed and phase == "load" else contextlib.nullcontext()
        try:
            with stream:
                ctx.run_cmd(["/usr/bin/time", "-v", "-o", timing, env_python(ctx.cfg), "-c", LOAD_GRAPH,
                             graph, GRAPH_TYPE, phase], cwd=code, stamp=True)
        except Exception as e:                                     # recorded, then raised: the step failed
            failure = f"{phase}: {e}"
        result["phases"][phase] = {"seconds": round(time.time() - started, 1),
                                   **(parse_time_v(timing.read_text()) if timing.exists() else {})}
        if failure:
            break
    peaks = [p["peak_rss_gb"] for p in result["phases"].values() if "peak_rss_gb" in p]
    result.update(ok=failure is None, failure=failure, peak_rss_gb=max(peaks) if peaks else None,
                  seconds=round(sum(p["seconds"] for p in result["phases"].values()), 1))
    _write_json(report, result)
    ctx.log(f"graph build: {result}")
    if failure:
        raise RuntimeError(f"FICE could not build its graph (recorded in {report}): {failure}")


def check_graph(ctx):
    graph = graph_name(ctx.cfg["dataset"])
    processed = data_dir(ctx.root) / graph / "processed"
    for f in (f"{graph}.pt", f"{graph}_{GRAPH_TYPE}_csc/meta.json", "entity_to_id.json", "relation_occurrences.json"):
        if not (processed / f).exists():
            raise RuntimeError(f"{processed / f} missing")


# fice_export -----------------------------------------------------------------------------------------------------

def is_variable(term):
    return term.startswith(("?", "$"))


def _key(query):
    return " ".join((query if isinstance(query, str) else query[0]).split())


def split_pattern(pattern):
    """[s, p, o] of an "s p o ." pattern string; a literal object may contain spaces."""
    s, p, rest = pattern.split(" ", 2)
    return [s, p, rest[:-2] if rest.endswith(" .") else rest]


def _popcount(mask):
    return bin(mask).count("1")


def assign_prefixes(masks, n):
    """{mask: prefix_mask} for items `masks` of an n-pattern query: singletons get 0; an item of k >= 2 patterns
    gets an item of k-1 patterns inside it, the one inside the most items of size k (ties: smallest mask), or -mask
    when there is none."""
    present = set(masks)
    by_size = {}
    for m in present:
        by_size.setdefault(_popcount(m), []).append(m)
    out = {}
    for m in present:
        k = _popcount(m)
        if k == 1:
            out[m] = 0
            continue
        candidates = [m & ~(1 << i) for i in range(n) if m >> i & 1 and (m & ~(1 << i)) in present]
        if not candidates:
            out[m] = -m
            continue
        same = by_size[k]
        out[m] = min(candidates, key=lambda c: (-sum(1 for o in same if o & c == c), c))
    return out


def parent_items(record, entry, patterns_count, censored):
    """Ranking items of one full query: (items, counts). `entry` is its labels entry or None."""
    n_imp = {"imputed": 0, "imputed_dropped": 0, "singletons": 0, "singletons_missing": 0}
    patterns = entry["triple_patterns"] if entry else [" ".join(t[:3]) + " ." for t in record["triples"]]
    n = len(patterns)
    full = (1 << n) - 1
    counts, flags = {full: record["y"]}, {full: False}
    if entry:
        imputed = set(entry.get("imputed", []))
        for mask, count in entry["counts"].items():
            m = int(mask)
            if mask in imputed:
                if not censored:
                    n_imp["imputed_dropped"] += 1
                    continue
                n_imp["imputed"] += 1
            counts[m], flags[m] = count, mask in imputed
    for i, pattern in enumerate(patterns):
        m = 1 << i
        if m in counts:
            continue
        y = patterns_count.get(pattern)
        if y is None or y < 0:
            n_imp["singletons_missing"] += 1
            continue
        counts[m], flags[m] = y, False
        n_imp["singletons"] += 1
    prefixes = assign_prefixes(list(counts), n)
    patterns = graph_spelling(patterns, record["triples"])       # after the lookup in patterns_count
    items = []
    for m in sorted(counts):
        item = {"triples": [split_pattern(patterns[i]) for i in range(n) if m >> i & 1], "y": counts[m],
                "size": _popcount(m), "mask": m, "prefix_mask": prefixes[m]}
        if censored:
            item["censored"] = flags[m]
        items.append(item)
    return items, n_imp


def sibling_pairs(items):
    """Pairs FICE's ranking loss can use: same prefix_mask, different y."""
    groups = {}
    for it in items:
        groups.setdefault(it["prefix_mask"], []).append(it["y"])
    return sum(1 for ys in groups.values() for i in range(len(ys)) for j in range(i + 1, len(ys)) if ys[i] != ys[j])


def export_split(raw_records, labels, patterns_count, censored, seed=0):
    """(regression records, ranking parents, counts) of one split."""
    regression, parents = [], []
    n = {"full": 0, "sub": 0, "imputed": 0, "imputed_dropped": 0, "zero": 0, "singletons": 0,
         "singletons_missing": 0, "ranking_items": 0, "items_with_prefix": 0, "sibling_pairs": 0}
    for record in raw_records:
        y = record.get("y")
        if y is None or y == -1:
            continue
        entry = labels.get(_key(record["query"]))
        full = {"triples": [list(t[:3]) for t in record["triples"]], "y": y}
        if censored:
            full["censored"] = False
        regression.append(full)
        n["full"] += 1
        n["zero"] += y == 0
        items, counts = parent_items(record, entry, patterns_count, censored)
        for k, v in counts.items():
            n[k] += v
        full_mask = max(it["mask"] for it in items)
        for it in items:
            if 1 < it["size"] and it["mask"] != full_mask:
                rec = {"triples": it["triples"], "y": it["y"]}
                if censored:
                    rec["censored"] = it["censored"]
                regression.append(rec)
                n["sub"] += 1
                n["zero"] += it["y"] == 0
        n["ranking_items"] += len(items)
        n["items_with_prefix"] += sum(1 for it in items if it["prefix_mask"] >= 0)
        n["sibling_pairs"] += sibling_pairs(items)
        parents.append({"triples": full["triples"], "y": y, "n_triples": _popcount(full_mask), "subqueries": items})
    rng = random.Random(seed)
    rng.shuffle(regression)
    rng.shuffle(parents)
    return regression, parents, n


def _read_raw(raw_dir):
    records = []
    for f in sorted(Path(raw_dir).glob("*.json")):
        with open(f) as fh:
            records += json.load(fh)
    return records


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    tmp.replace(path)


def _write_query_set(root, name, records):
    """data/<name>/raw/queries.json, with FICE's processed cache of the set removed (it is keyed on the name)."""
    shutil.rmtree(data_dir(root) / name / "processed", ignore_errors=True)
    _write_json(query_file(root, name), records)


def export(root, dataset, variants, seed=0, log=print):
    root = Path(root)
    with open(root / "stats" / "tp_cardinalities.json") as f:
        patterns_count = json.load(f)
    summary = {}
    for split in LABELLED:
        raw = _read_raw(root / "splits" / f"dataset_{split}" / "raw")
        with open(root / "labels" / f"subquery_labels_{split}.json") as f:
            labels = json.load(f)
        for variant in variants:
            regression, parents, n = export_split(raw, labels, patterns_count, variant == "fice_censored", seed)
            _write_query_set(root, query_set(dataset, variant, split), regression)
            _write_query_set(root, query_set(dataset, variant, split, ranking=True), parents)
            summary[f"{variant}/{split}"] = {"records": len(regression), "parents": len(parents), **n}
            log(f"{variant}/{split}: {len(regression):,} queries, {len(parents):,} ranking parents ({n})")
    _write_json(method_dir(root) / "export" / "summary.json", summary)
    return summary


def run_export(ctx):
    s = settings(ctx.cfg)
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.methods.fice", "export", "--root", ctx.root,
                 "--dataset", ctx.cfg["dataset"], "--variants", *s["variants"], "--seed", s["export_seed"]])


def check_export(ctx):
    summary = json.loads((method_dir(ctx.root) / "export" / "summary.json").read_text())
    for variant in settings(ctx.cfg)["variants"]:
        for split in LABELLED:
            if summary[f"{variant}/{split}"]["records"] == 0:
                raise RuntimeError(f"{variant}/{split}: nothing exported")


# train (stage 8) -------------------------------------------------------------------------------------------------

def write_train_config(cfg, variant, out_path, overrides=None, num_queries=(-1, -1), ranking=None):
    """Their Config: `train.base_config` from their tree, our train split as `train` and our val split as
    `validation` (no train_ratio split), output under methods/fice/runs/<variant>/."""
    s = settings(cfg)
    t = {**s["train"], **(overrides or {})}
    ranking = t["ranking"] if ranking is None else ranking
    root, dataset = cfg["root"], cfg["dataset"]
    with open(code_dir(root, variant) / t["base_config"]) as f:
        config = yaml.safe_load(f)
    config["data"] = [{"dataset": graph_name(dataset), "queries": query_set(dataset, variant, split, ranking),
                       "batch_size": t["batch_size"], "num_queries": nq, "type": their}
                      for split, their, nq in (("train", "train", num_queries[0]),
                                               ("val", "validation", num_queries[1]))]
    config.update({"output_dir": str(method_dir(root) / "runs" / variant), "epochs": t["epochs"],
                   "device": t["device"], "seed": t["seed"], "wandb": False, "ranking_loss": bool(ranking)})
    if t.get("resume"):
        config["resume"] = True
    config.update(t.get("overrides") or {})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return out_path


def run_train(cfg, variant, config_path, run=None):
    """Their scripts/train.py in the variant's code copy (wandb off). The env does not install their package, so
    the copy goes on PYTHONPATH: each variant imports its own patched `fice`."""
    code = code_dir(cfg["root"], variant)
    cmd = [env_python(cfg), "scripts/train.py", "--config", Path(config_path).resolve()]
    env = {"MPLBACKEND": "Agg", "WANDB_MODE": "disabled", "PYTHONPATH": str(Path(code).resolve())}
    if run is not None:
        return run(cmd, cwd=code, env=env)
    subprocess.run([str(c) for c in cmd], cwd=code, env={**os.environ, **env}, check=True)


# train steps -----------------------------------------------------------------------------------------------------

PREPARED = ("fice_setup", "fice_graph", "fice_export")
BEST_LINE = re.compile(r"New best model saved with test loss: ([0-9.eE+-]+|nan|inf)")
EPOCH_LINE = re.compile(r"Epoch (\d+)/(\d+) - Train Loss: ([0-9.eE+-]+|nan), \S+ Loss: ([0-9.eE+-]+|nan)")


def runs_dir(root, variant):
    return method_dir(root) / "runs" / variant


def train_inputs(cfg):
    s = settings(cfg)
    return {"train": s["train"], "patches": setup_inputs(cfg)["patches"]}


def run_summary(run_dir):
    """Epoch losses and the best validation loss from their logs (their metric CSVs differ by version)."""
    text = "\n".join(p.read_text(errors="replace") for p in sorted((Path(run_dir) / "logs").glob("*.log")))
    by_epoch = {int(m.group(1)): {"epoch": int(m.group(1)), "train_loss": float(m.group(3)),
                                  "val_loss": float(m.group(4))}
                for m in EPOCH_LINE.finditer(text)}   # a resumed run logs an epoch again if it died before last.pt
    epochs = [by_epoch[e] for e in sorted(by_epoch)]
    best = [float(m.group(1)) for m in BEST_LINE.finditer(text)]
    out = {"epochs": len(epochs), "best_val_loss": min(best) if best else None}
    if epochs:
        b = min(epochs, key=lambda e: e["val_loss"])
        out.update(best_epoch=b["epoch"], val=b, last=epochs[-1])
    return out


def resumable_run(out):
    """What fice-resume.patch continues: the newest run_* with checkpoints/last.pt and no final_model.pt."""
    runs = sorted(p for p in run_dirs(out, "run_*")
                  if (p / "checkpoints" / "last.pt").exists() and not (p / "checkpoints" / "final_model.pt").exists())
    return runs[-1] if runs else None


def best_checkpoint(run_dir):
    """Their newest best model: save_checkpoint never overwrites, so best_model.pt is the first best and each later
    one is best_model_0.pt, best_model_1.pt, ..."""
    def rank(path):
        m = re.fullmatch(r"best_model(?:_(\d+))?\.pt", path.name)
        return -1 if m is None or m.group(1) is None else int(m.group(1))
    found = [p for p in (Path(run_dir) / "checkpoints").glob("best_model*.pt")
             if re.fullmatch(r"best_model(_\d+)?\.pt", p.name)]
    if not found:
        raise FileNotFoundError(f"no best_model*.pt in {run_dir}/checkpoints")
    return max(found, key=rank)


def make_train_run(variant):
    def run(ctx):
        require_prepared(ctx, PREPARED)
        drop_trained(ctx.root, "fice", variant)
        t = settings(ctx.cfg)["train"]
        out = runs_dir(ctx.root, variant)
        config = write_train_config(ctx.cfg, variant, out / "train_config.yaml", num_queries=tuple(t["num_queries"]))
        resumed = resumable_run(out) if t.get("resume") else None
        if resumed is not None:
            ctx.log(f"resuming {resumed}")
        before = run_dirs(out, "run_*")
        run_train(ctx.cfg, variant, config, run=ctx.run_cmd)
        run_dir = resumed or new_run_dir(out, before, "run_*")
        summary = run_summary(run_dir)
        entry = record_trained(ctx.root, "fice", variant, {
            "run_dir": str(run_dir), "checkpoint": str(best_checkpoint(run_dir)),
            "config": str(config), "ranking": bool(t["ranking"]), **summary})
        ctx.log(f"{summary['epochs']} epochs, best val loss {summary['best_val_loss']} -> {entry['checkpoint']}")
    return run


def make_train_check(variant):
    def check(ctx):
        entry = read_trained(ctx.root, "fice").get(variant)
        if entry is None or not Path(entry["checkpoint"]).exists():
            raise RuntimeError(f"{variant}: no trained checkpoint")
    return check


# CLI -------------------------------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("export")
    s.add_argument("--root", required=True)
    s.add_argument("--dataset", required=True)
    s.add_argument("--variants", nargs="+", default=list(VARIANTS))
    s.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    export(args.root, args.dataset, args.variants, seed=args.seed)


if __name__ == "__main__":
    main()
