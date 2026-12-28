"""prepare's steps for `gnce` (PIPELINE_SPEC sections 5.2 and 6): GNCE from its official repo (external/gnce).

We do not edit their code. Each variant runs from its own copy of the pinned tree (`git archive` of the submodule)
under methods/gnce/code/<variant>/, with its patches from external/patches/ applied there. The copies also keep
their dataset cache (`src/gnce_data/`, which GNCE writes next to its code) out of the submodule and apart per
dataset and variant. One uv environment, from their pyproject.toml and uv.lock, serves both variants.

Both variants: external/patches/gnce-empty-loss.patch. GNCE's loss clamps y at 1e-7, so an empty result would be a
log target of -16.1; patched, y = 0 costs max(0, prediction)^2 (below 1 is right), as in our own loss (decided
2026-12-10, so the variants' losses and ours measure the same thing).
Variants (5.2): timed-out sub-queries carry an imputed count, a lower bound, listed under `imputed` in labels/.
- gnce_drop: imputed sub-queries left out.
- gnce_censored: plus external/patches/gnce-censored-loss.patch; an imputed sub-query is exported with
  `"censored": true` and costs max(0, log y - prediction)^2.

Steps:
- gnce_setup: the uv environment (`gnce.env`, created on first use), the code copies, the patches.
  -> methods/gnce/code/<variant>/
- gnce_export: train and val in GNCE's JSON format (x, y, query, triples), full queries plus their labelled
  sub-queries (GNCE-sq), shuffled with a fixed seed; test splits and external tests without labels (y null), only
  for the embeddings. Empty results keep y = 0 (handled by the empty-result patch).
  -> methods/gnce/export/<variant>/{train,val}.json, methods/gnce/export/unlabelled/<split>.json
- gnce_rdf2vec: their scripts/generate_embeddings.py over the first QLever endpoint, on the entities of every
  exported file (`use_all_entities: false`). With `rdf2vec.walker: streaming` (WDBench, where theirs runs out of
  memory) the same settings streamed over several endpoints, resumable: src/pipeline/methods/gnce_walks.py.
  -> methods/gnce/rdf2vec/<dataset>/<dataset>_embeddings.json
- gnce_rdf2vec_inductive (only with `rdf2vec.inductive: true`, streaming walker; E4b, decided 2026-12-23): GNCE
  as deployed, knowing only the training queries. Word2Vec on the walks that start at a constant of the train
  exports (no new walks), then the same conversion over all roots: a constant outside that vocabulary gets the
  fixed random vector.
  -> methods/gnce/rdf2vec/inductive/, methods/gnce/rdf2vec/<dataset>/<dataset>_embeddings_inductive.json
- gnce_embeddings: every constant subject and object of every exported query has an embedding (GNCE raises
  KeyError otherwise; a predicate without one gets a fixed random vector there, which is only counted here).

train (PIPELINE_SPEC section 7, build stage 8):
- train_gnce_env: the environment training runs in. Their lockfile pins CPU torch 1.13.1; `gnce.train_env` syncs
  the same lock into a second env (external/envs/gnce_cuda) and swaps in the CUDA build of that same torch version
  (1.13.1+cu117), so prepare's env stays as locked. If the swap or a CUDA probe fails, training falls back to
  prepare's env on the CPU and the reason is recorded. `gnce.train_env.torch: null` skips the swap (CPU).
  -> methods/gnce/train_env.json
- train_gnce_drop, train_gnce_censored: their scripts/train.py (write_train_config, run_train) on the variant's
  export, on the device train_gnce_env found. Their best_model.pt (lowest validation loss over full and
  sub-queries) goes to methods/gnce/trained.json, with the q-error of the validation full queries at that epoch
  (from their val_predictions, in E1's definition) for the comparison with GNCE-sq in E1.
- train_gnce_drop_inductive, train_gnce_censored_inductive (with `rdf2vec.inductive`): the same on the inductive
  embeddings, -> methods/gnce/runs/<variant>_inductive/, trained.json[<variant>_inductive].

    python -m src.pipeline.methods.gnce export --root ROOT [--external NAME ...] [--seed 0]
    python -m src.pipeline.methods.gnce embeddings --root ROOT --dataset NAME
"""
import argparse
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

from src.pipeline.config import REPO, method_config, repo_path
from src.pipeline.patching import apply_patch
from src.pipeline.spelling import graph_spelling
from src.pipeline.trained import (drop_trained, format_qerror, new_run_dir, qerror_summary, read_trained,
                                  record_trained, require_prepared, run_dirs)

SUBMODULE = REPO / "external" / "gnce"
PINNED = "8111cbf"
PATCHES = REPO / "external" / "patches"
# patches in order; the censored-loss patch is written on top of the empty-result one
VARIANTS = {"gnce_drop": ["gnce-empty-loss.patch"],
            "gnce_censored": ["gnce-empty-loss.patch", "gnce-censored-loss.patch"]}
LABELLED = ("train", "val")          # splits exported with labels; every other split is exported unlabelled

DEFAULTS = {
    "variants": list(VARIANTS),
    "env": "external/envs/gnce",
    "endpoint": None,                # rdf2vec walks; default the first of graph.endpoints
    # walker "theirs": their generate_embeddings.py; "streaming": gnce_walks.py (same settings, WDBench scale) over
    # `endpoints` (default graph.endpoints), one walk process each, occurrences from the graph arrays in
    # `graph_arrays` (default <graph.cache>/graph), Word2Vec on `w2v_workers` threads
    # inductive: also embeddings from the training constants' walks only, and a training run per variant on them
    "rdf2vec": {"walker": "theirs", "endpoints": None, "graph_arrays": None, "w2v_workers": 8, "inductive": False},
    "export_seed": 0,
    # their configs/gnce_example.yaml, with our train / val split instead of train_ratio
    "train": {"epochs": 40, "learning_rate": 0.0001, "weight_decay": 0.0, "batch_size": 32, "seed": 42,
              "device": "auto", "random_embeddings": False, "use_occurrence": True, "max_occurrence": None,
              "save_every": 5,
              "num_queries": [-1, -1]},     # first n train / val queries (smoke tests); -1 all
    # train_gnce_env: their lock synced into `path`, then torch swapped for the CUDA build of the same version.
    # torch null: train in prepare's env (CPU torch).
    "train_env": {"path": "external/envs/gnce_cuda", "torch": "1.13.1+cu117",
                  "index": "https://download.pytorch.org/whl/cu117"},
}


def settings(cfg):
    s = method_config(cfg, "gnce", DEFAULTS)
    unknown = [v for v in s["variants"] if v not in VARIANTS]
    if unknown:
        raise ValueError(f"gnce.variants: unknown {unknown}; known {list(VARIANTS)}")
    return s


def env_python(cfg):
    return repo_path(settings(cfg)["env"]) / "bin" / "python"


def method_dir(root):
    return Path(root) / "methods" / "gnce"


def code_dir(root, variant):
    return method_dir(root) / "code" / variant


def export_path(root, variant, split):
    return method_dir(root) / "export" / variant / f"{split}.json"


def unlabelled_dir(root):
    return method_dir(root) / "export" / "unlabelled"


def embeddings_path(root, dataset, inductive=False):
    return method_dir(root) / "rdf2vec" / dataset / f"{dataset}_embeddings{'_inductive' if inductive else ''}.json"


INDUCTIVE = "_inductive"


def inductive(cfg):
    return bool(settings(cfg)["rdf2vec"].get("inductive"))


def rdf2vec_inputs(cfg):
    """gnce_rdf2vec's inputs: the graph and the gnce section, without rdf2vec.inductive (another step's)."""
    g = cfg.get("gnce")
    if isinstance(g, dict) and isinstance(g.get("rdf2vec"), dict) and "inductive" in g["rdf2vec"]:
        r = {k: v for k, v in g["rdf2vec"].items() if k != "inductive"}
        g = {**g, "rdf2vec": r} if r else {k: v for k, v in g.items() if k != "rdf2vec"}
    return {"graph": cfg["graph"], "gnce": g}


def submodule_commit():
    return subprocess.run(["git", "-C", SUBMODULE, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def setup_inputs(cfg):
    s = settings(cfg)
    return {"variants": s["variants"], "env": s["env"],
            "patches": {p: _digest(PATCHES / p) for v in s["variants"] for p in VARIANTS[v]}}


# gnce_setup ------------------------------------------------------------------------------------------------------

def ensure_env(cfg, log=print, run=None):
    """uv sync of their lockfile into gnce.env (without installing their package: `src` comes from a code copy).
    torch-scatter is left out: their code never imports it, and their lock builds it from source against a newer
    torch than the one it installs (it does not load where it builds, and gcc 9 on the VW cannot build it)."""
    env = repo_path(settings(cfg)["env"])
    cmd = ["uv", "sync", "--frozen", "--no-install-project", "--no-install-package", "torch-scatter",
           "--project", SUBMODULE]
    if run is not None:
        run(cmd, env={"UV_PROJECT_ENVIRONMENT": str(env)})
    else:
        log("$ " + " ".join(map(str, cmd)))
        subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(env)})
    return env


def make_code_copy(target, patches, log=print):
    """Their pinned tree (src/, scripts/) at `target`, with `patches` (file names in external/patches/) applied."""
    commit = submodule_commit()
    if not commit.startswith(PINNED):
        raise RuntimeError(f"external/gnce is at {commit[:7]}, PIPELINE_SPEC pins {PINNED}: "
                           f"git -C external/gnce checkout {PINNED}")
    target = Path(target)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", SUBMODULE, "archive", "--format=tar", "HEAD", "src", "scripts"],
                             capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    for patch in patches:
        apply_patch(target, PATCHES / patch)
        log(f"{target.name}: applied {patch}")
    (target / "COMMIT").write_text(commit + "\n")
    return target


def run_setup(ctx):
    ensure_env(ctx.cfg, run=ctx.run_cmd)
    for variant in settings(ctx.cfg)["variants"]:
        make_code_copy(code_dir(ctx.root, variant), VARIANTS[variant], log=ctx.log)


def check_setup(ctx):
    # torch_scatter is not installed (ensure_env): PyG falls back to torch's own scatter, and GNCE never imports it
    ctx.run_cmd([env_python(ctx.cfg), "-c", "import torch, torch_geometric, pyrdf2vec, gensim; "
                 "print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"])
    for variant in settings(ctx.cfg)["variants"]:
        for f in ("scripts/train.py", "scripts/generate_embeddings.py", "src/datasets.py"):
            if not (code_dir(ctx.root, variant) / f).exists():
                raise RuntimeError(f"{variant}: {f} missing")


# gnce_export -----------------------------------------------------------------------------------------------------

def is_variable(term):
    return term.startswith(("?", "$"))


def _key(query):
    return " ".join((query if isinstance(query, str) else query[0]).split())


def split_pattern(pattern):
    """[s, p, o] of an "s p o ." pattern string; a literal object may contain spaces."""
    s, p, rest = pattern.split(" ", 2)
    return [s, p, rest[:-2] if rest.endswith(" .") else rest]


def constants(triples):
    """`x`: constant subjects and objects without angle brackets, in order, with repeats (as GNCE's files and our
    generator write it; their embedding script reads it as entity names)."""
    return [t.strip("<>") for tr in triples for t in (tr[0], tr[2]) if not is_variable(t)]


def full_record(record, y):
    triples = [list(t[:3]) + ["."] for t in record["triples"]]
    return {"x": constants(triples), "y": y, "query": [_key(record["query"])], "triples": triples}


def sub_record(patterns, mask, y):
    triples = [split_pattern(p) + ["."] for i, p in enumerate(patterns) if mask >> i & 1]
    query = "SELECT * WHERE { " + " ".join(" ".join(t) for t in triples) + " }"
    return {"x": constants(triples), "y": y, "query": [query], "triples": triples}


def labelled_records(raw_records, labels, censored):
    """Full queries with a count, then their labelled sub-queries; imputed ones dropped, or flagged when
    `censored`. Returns (records, counts)."""
    out, n = [], {"full": 0, "sub": 0, "imputed": 0, "imputed_dropped": 0, "zero": 0}
    for record in raw_records:
        y = record.get("y")
        if y is None or y == -1:
            continue
        out.append(full_record(record, y))
        n["full"] += 1
        n["zero"] += y == 0
        entry = labels.get(_key(record["query"]))
        if entry is None:
            continue
        imputed = set(entry.get("imputed", []))
        patterns = graph_spelling(entry["triple_patterns"], record["triples"])
        for mask, count in entry["counts"].items():
            if mask in imputed:
                if not censored:
                    n["imputed_dropped"] += 1
                    continue
                n["imputed"] += 1
            rec = sub_record(patterns, int(mask), count)
            if censored:
                rec["censored"] = mask in imputed
            out.append(rec)
            n["sub"] += 1
            n["zero"] += count == 0
    if censored:
        for rec in out:
            rec.setdefault("censored", False)
    return out, n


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


def unlabelled_sources(root, external_names):
    """[(name, raw directory or file)] of the splits exported without labels."""
    root = Path(root)
    out = [(d.name[len("dataset_"):], d / "raw") for d in sorted((root / "splits").glob("dataset_*"))
           if d.name[len("dataset_"):] not in LABELLED and (d / "raw").is_dir()]
    out += [(f"external_{n}", root / "external_test" / n / "queries.json") for n in external_names]
    return out


def export(root, variants, external_names, seed=0, log=print):
    root = Path(root)
    summary = {}
    for split in LABELLED:
        raw = _read_raw(root / "splits" / f"dataset_{split}" / "raw")
        with open(root / "labels" / f"subquery_labels_{split}.json") as f:
            labels = json.load(f)
        for variant in variants:
            records, n = labelled_records(raw, labels, censored=variant == "gnce_censored")
            random.Random(seed).shuffle(records)
            _write_json(export_path(root, variant, split), records)
            summary[f"{variant}/{split}"] = {"records": len(records), **n}
            log(f"{variant}/{split}: {len(records):,} queries ({n})")
    for name, source in unlabelled_sources(root, external_names):
        raw = _read_raw(source) if Path(source).is_dir() else json.load(open(source))
        records = [full_record(r, None) for r in raw]
        _write_json(unlabelled_dir(root) / f"{name}.json", records)
        summary[f"unlabelled/{name}"] = {"records": len(records)}
        log(f"unlabelled/{name}: {len(records):,} queries")
    _write_json(method_dir(root) / "export" / "summary.json", summary)
    return summary


def exported_files(root, variants):
    root = Path(root)
    files = [export_path(root, v, s) for v in variants for s in LABELLED]
    return files + sorted(unlabelled_dir(root).glob("*.json"))


def run_export(ctx):
    s = settings(ctx.cfg)
    out = method_dir(ctx.root) / "export"
    if out.exists():
        shutil.rmtree(out)
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.methods.gnce", "export", "--root", ctx.root,
                 "--variants", *s["variants"], "--seed", s["export_seed"],
                 "--external", *[t["name"] for t in ctx.cfg["external_test"]]])


def check_export(ctx):
    summary = json.loads((method_dir(ctx.root) / "export" / "summary.json").read_text())
    for variant in settings(ctx.cfg)["variants"]:
        for split in LABELLED:
            if summary[f"{variant}/{split}"]["records"] == 0:
                raise RuntimeError(f"{variant}/{split}: nothing exported")


# gnce_rdf2vec ----------------------------------------------------------------------------------------------------

def rdf2vec_config(cfg, query_files):
    s = settings(cfg)
    endpoint = s["endpoint"] or (cfg["graph"]["endpoints"] or [None])[0]
    if not endpoint:
        raise ValueError("gnce rdf2vec walks over SPARQL: set graph.endpoints or gnce.endpoint")
    nt = cfg["graph"].get("nt")
    if not nt:
        raise ValueError("gnce rdf2vec counts occurrences in the N-Triples file: set graph.nt")
    return {"dataset_name": cfg["dataset"], "kg_file": str(repo_path(nt)), "sparql_endpoint": str(endpoint).rstrip("/"),
            "remote": True, "output_dir": str(method_dir(cfg["root"]) / "rdf2vec"), "use_all_entities": False,
            "query_files": [str(f) for f in query_files]}


def run_rdf2vec(ctx):
    if settings(ctx.cfg)["rdf2vec"]["walker"] == "streaming":
        return run_rdf2vec_streaming(ctx)
    variants = settings(ctx.cfg)["variants"]
    work = method_dir(ctx.root) / "rdf2vec"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    config = work / "embedding_config.yml"
    config.write_text(yaml.safe_dump(rdf2vec_config(ctx.cfg, exported_files(ctx.root, variants))))
    code = code_dir(ctx.root, variants[0])
    ctx.run_cmd([env_python(ctx.cfg), code / "scripts" / "generate_embeddings.py", "--config", config], cwd=work,
                env={"PYTHONPATH": str(code)}, stamp=True)


def run_rdf2vec_streaming(ctx):
    """gnce_walks.py: roots and predicates of the exported files, walks (kept across reruns while the roots stay the
    same: the walker resumes), Word2Vec, occurrences, their JSON."""
    from src.pipeline.methods import gnce_walks
    s = settings(ctx.cfg)
    r = s["rdf2vec"]
    work = method_dir(ctx.root) / "rdf2vec"
    walks = work / "walks"
    work.mkdir(parents=True, exist_ok=True)
    roots, predicates = gnce_walks.query_terms(exported_files(ctx.root, s["variants"]))
    roots_file, predicates_file = work / "roots.json", work / "predicates.json"
    if roots_file.exists() and json.loads(roots_file.read_text()) != roots and walks.exists():
        ctx.log("roots changed: walking again")
        shutil.rmtree(walks)
    roots_file.write_text(json.dumps(roots))
    predicates_file.write_text(json.dumps(predicates))
    ctx.log(f"{len(roots):,} roots ({sum(t.startswith(chr(34)) for t in roots):,} literals), "
            f"{len(predicates):,} predicates")
    endpoints = [str(e).rstrip("/") for e in (r["endpoints"] or ctx.cfg["graph"]["endpoints"])]
    w, v = gnce_walks.WALKER, gnce_walks.WORD2VEC
    ctx.run_cmd([env_python(ctx.cfg), REPO / "streaming_pyrdf2vec.py", "--endpoint", endpoints[0],
                 "--endpoints", ",".join(endpoints), "--entities_file", roots_file, "--output", walks, "--resume",
                 "--num_walks", w["num_walks"], "--depth", w["depth"], "--dimensions", v["dimensions"],
                 "--epochs", v["epochs"], "--window", v["window"], "--min_count", v["min_count"], "--sg", v["sg"],
                 "--workers", r["w2v_workers"], "--no_json"], cwd=REPO, stamp=True)
    graph = repo_path(r["graph_arrays"] or Path(ctx.cfg["graph"]["cache"]) / "graph")
    occ = work / "occurrences.json"
    script = Path(gnce_walks.__file__)
    ctx.run_cmd([sys.executable, script, "occurrences", "--graph", graph, "--terms", roots_file,
                 "--predicates", predicates_file, "--out", occ], stamp=True)
    ctx.run_cmd([env_python(ctx.cfg), script, "convert", "--model", walks / "embeddings.model",
                 "--terms", roots_file, "--predicates", predicates_file, "--occurrences", occ,
                 "--out", embeddings_path(ctx.root, ctx.cfg["dataset"]), "--report", work / "streaming_report.json"],
                stamp=True)


def check_rdf2vec(ctx):
    path = embeddings_path(ctx.root, ctx.cfg["dataset"])
    if not path.exists():
        raise RuntimeError(f"{path} missing")


def train_files(root, variants):
    return [export_path(root, v, "train") for v in variants]


def run_rdf2vec_inductive(ctx):
    """Deployed GNCE (E4b): Word2Vec on the walks of the training constants only, converted over all roots."""
    from src.pipeline.methods import gnce_walks
    s = settings(ctx.cfg)
    if s["rdf2vec"]["walker"] != "streaming":
        raise ValueError("gnce.rdf2vec.inductive needs walker: streaming (the walks file per root)")
    work = method_dir(ctx.root) / "rdf2vec"
    out = work / "inductive"
    if out.exists():
        shutil.rmtree(out)
    roots, _ = gnce_walks.query_terms(train_files(ctx.root, s["variants"]))
    train_roots = out / "train_roots.json"
    out.mkdir(parents=True)
    train_roots.write_text(json.dumps(roots))
    script = Path(gnce_walks.__file__)
    ctx.run_cmd([sys.executable, script, "subset", "--walks", work / "walks" / "walks.txt", "--roots", train_roots,
                 "--out", out], stamp=True)
    v = gnce_walks.WORD2VEC
    ctx.run_cmd([env_python(ctx.cfg), REPO / "streaming_pyrdf2vec.py", "--endpoint", "http://unused",
                 "--entities_file", train_roots, "--output", out, "--resume", "--dimensions", v["dimensions"],
                 "--epochs", v["epochs"], "--window", v["window"], "--min_count", v["min_count"], "--sg", v["sg"],
                 "--workers", s["rdf2vec"]["w2v_workers"], "--no_json"], cwd=REPO, stamp=True)
    ctx.run_cmd([env_python(ctx.cfg), script, "convert", "--model", out / "embeddings.model",
                 "--terms", work / "roots.json", "--predicates", work / "predicates.json",
                 "--occurrences", work / "occurrences.json",
                 "--out", embeddings_path(ctx.root, ctx.cfg["dataset"], inductive=True),
                 "--report", out / "report.json"], stamp=True)


def check_rdf2vec_inductive(ctx):
    path = embeddings_path(ctx.root, ctx.cfg["dataset"], inductive=True)
    if not path.exists():
        raise RuntimeError(f"{path} missing")


# gnce_embeddings -------------------------------------------------------------------------------------------------

def coverage(root, dataset, variants):
    """{file: {entities, missing_entities, predicates, missing_predicates, examples}} over the exported files."""
    with open(embeddings_path(root, dataset)) as f:
        emb = json.load(f)

    def has(term):
        entry = emb.get(term.replace("<", "").replace(">", ""))     # their utils.py's lookup
        return entry is not None and "embedding" in entry

    out = {}
    for path in exported_files(root, variants):
        with open(path) as f:
            records = json.load(f)
        ents = {t for r in records for tr in r["triples"] for t in (tr[0], tr[2]) if not is_variable(t)}
        preds = {tr[1] for r in records for tr in r["triples"] if not is_variable(tr[1])}
        missing = sorted(t for t in ents if not has(t))
        out[str(Path(path).relative_to(method_dir(root)))] = {
            "entities": len(ents), "missing_entities": len(missing), "predicates": len(preds),
            "missing_predicates": sum(not has(p) for p in preds), "examples": missing[:5]}
    return out


def run_embeddings(ctx):
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.methods.gnce", "embeddings", "--root", ctx.root,
                 "--dataset", ctx.cfg["dataset"], "--variants", *settings(ctx.cfg)["variants"]])


# train (stage 8) -------------------------------------------------------------------------------------------------

def write_train_config(cfg, variant, out_path, overrides=None, num_queries=(-1, -1), inductive=False):
    """Their training config: our train split as `train`, our val split as `validation` (no train_ratio split)."""
    s = settings(cfg)
    t = {**s["train"], **(overrides or {})}
    root, dataset = cfg["root"], cfg["dataset"]
    emb = str(embeddings_path(root, dataset, inductive=inductive))
    data = [{"dataset_name": f"{dataset}-{split}", "query_type": "mixed",
             "queries_path": str(export_path(root, variant, split)), "embeddings_path": emb,
             "batch_size": t["batch_size"], "split": their, "num_queries": n}
            for split, their, n in (("train", "train", num_queries[0]), ("val", "validation", num_queries[1]))]
    config = {"data": data, "output_dir": str(runs_dir(root, variant + (INDUCTIVE if inductive else ""))),
              **{k: t[k] for k in ("epochs", "learning_rate", "weight_decay", "seed", "device", "save_every",
                                   "random_embeddings", "use_occurrence", "max_occurrence")}}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return out_path


def run_train(cfg, variant, config_path, run_name, run=None, python=None):
    """Their scripts/train.py in the variant's code copy (with `python`, default prepare's env). The dataset cache is
    cleared first: GNCE keys it on file names only, so a changed export or embedding file would otherwise be read
    from the old cache."""
    code = code_dir(cfg["root"], variant)
    shutil.rmtree(code / "src" / "gnce_data", ignore_errors=True)
    cmd = [python or env_python(cfg), "scripts/train.py", "--config", config_path, "--run-name", run_name]
    env = {"PYTHONPATH": str(code), "MPLBACKEND": "Agg"}
    if run is not None:
        return run(cmd, cwd=code, env=env)
    subprocess.run([str(c) for c in cmd], cwd=code, env={**os.environ, **env}, check=True)


# train steps -----------------------------------------------------------------------------------------------------

PREPARED = ("gnce_setup", "gnce_export", "gnce_embeddings")
RUN_NAME = "train"
PROBE = """
import json, torch, torch_geometric
out = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda": False}
try:
    if torch.cuda.is_available():
        x = torch.ones(8, dtype=torch.float64, device="cuda")
        out["cuda"] = float((x * 2).sum()) == 16.0
        out["gpu"] = torch.cuda.get_device_name(0)
except Exception as e:
    out["cuda_error"] = repr(e)
print("GNCE_ENV " + json.dumps(out), flush=True)
"""


def train_env_inputs(cfg):
    return {"train_env": settings(cfg)["train_env"], "lock": _digest(SUBMODULE / "uv.lock")}


def train_env_path(root):
    return method_dir(root) / "train_env.json"


def probe_env(python, log):
    out = subprocess.run([str(python), "-c", PROBE], capture_output=True, text=True)
    for line in (out.stdout + out.stderr).splitlines():
        log(line)
    found = [line for line in out.stdout.splitlines() if line.startswith("GNCE_ENV ")]
    if out.returncode != 0 or not found:
        raise RuntimeError(f"{python}: torch does not import (exit {out.returncode})")
    return json.loads(found[-1][len("GNCE_ENV "):])


def build_cuda_env(cfg, run):
    """Their lock synced into train_env.path, then torch replaced by train_env.torch from train_env.index."""
    te = settings(cfg)["train_env"]
    env = repo_path(te["path"])
    run(["uv", "sync", "--frozen", "--no-install-project", "--no-install-package", "torch-scatter",
         "--project", SUBMODULE], env={"UV_PROJECT_ENVIRONMENT": str(env)})
    run(["uv", "pip", "install", "--python", env / "bin" / "python", "--no-deps", "--reinstall",
         f"torch=={te['torch']}", "--index-url", te["index"]])
    return env / "bin" / "python"


def run_train_env(ctx):
    te = settings(ctx.cfg)["train_env"]
    report = {"requested": te, "fallback": None}
    python = env_python(ctx.cfg)
    if te.get("torch"):
        try:
            cuda_python = build_cuda_env(ctx.cfg, ctx.run_cmd)
            probe = probe_env(cuda_python, ctx.log)
            if not probe["cuda"]:
                raise RuntimeError(f"CUDA does not work in {cuda_python}: {probe}")
            python = cuda_python
        except Exception as e:                      # the user's rule (2026-12-13): GPU if it loads, else CPU
            report["fallback"] = str(e)
            ctx.log(f"WARNING: no CUDA env for GNCE ({e}); training falls back to {python} on the CPU")
    probe = probe_env(python, ctx.log)
    report.update(python=str(python), device="cuda" if probe["cuda"] else "cpu", probe=probe)
    _write_json(train_env_path(ctx.root), report)
    ctx.log(f"GNCE trains with {python} on {report['device']} (torch {probe['torch']})")


def check_train_env(ctx):
    report = json.loads(train_env_path(ctx.root).read_text())
    if not Path(report["python"]).exists():
        raise RuntimeError(f"{report['python']} missing")


def runs_dir(root, variant):
    return method_dir(root) / "runs" / variant


def val_qerror(root, variant, pred_dir, n_val=None):
    """q-error at one epoch of their val_predictions: full queries, and every uncensored labelled (sub-)query of
    two or more patterns. Their validation loader keeps the export's order (one dataset, no shuffle); checked
    against the exported y."""
    import numpy as np
    root = Path(root)
    records = json.loads(export_path(root, variant, "val").read_text())
    preds, gts = np.load(Path(pred_dir) / "preds.npy"), np.load(Path(pred_dir) / "gts.npy")
    if n_val is not None and 0 <= n_val < len(records):        # num_queries: their loader keeps the first n
        records = records[:n_val]
    ys = np.array([r["y"] for r in records], dtype=np.float32)
    if len(preds) != len(records) or not np.allclose(gts, ys, rtol=1e-6):
        raise RuntimeError(f"{pred_dir}: predictions are not in the export's order ({len(preds)} vs {len(records)})")
    full_keys = {_key(r["query"]) for r in _read_raw(root / "splits" / "dataset_val" / "raw")}
    full = np.array([r["query"][0] in full_keys for r in records])
    size = np.array([len(r["triples"]) for r in records])
    censored = np.array([bool(r.get("censored")) for r in records])
    keep = (size >= 2) & ~censored
    return {"full": qerror_summary(preds[full], ys[full]), "all_size_ge2": qerror_summary(preds[keep], ys[keep])}


def train_inputs(cfg):
    s = settings(cfg)
    return {"train": s["train"], "patches": setup_inputs(cfg)["patches"]}


def make_train_run(variant, inductive=False):
    """The run of `variant`; inductive: on the inductive embeddings, recorded as <variant>_inductive."""
    name = variant + (INDUCTIVE if inductive else "")

    def run(ctx):
        require_prepared(ctx, PREPARED + (("gnce_rdf2vec_inductive",) if inductive else ()))
        drop_trained(ctx.root, "gnce", name)
        env = json.loads(train_env_path(ctx.root).read_text())
        t = settings(ctx.cfg)["train"]
        device = env["device"] if t["device"] == "auto" else t["device"]
        out = runs_dir(ctx.root, name)
        config = write_train_config(ctx.cfg, variant, out / "train_config.yaml", overrides={"device": device},
                                    num_queries=tuple(t["num_queries"]), inductive=inductive)
        before = run_dirs(out, f"{RUN_NAME}_*")
        run_train(ctx.cfg, variant, config, RUN_NAME, run=ctx.run_cmd, python=env["python"])
        run_dir = new_run_dir(out, before, f"{RUN_NAME}_*")
        progress = json.loads((run_dir / "training_progress.json").read_text())
        best = min(progress, key=lambda m: m["val_loss"])
        epoch = int(best["epoch"])
        qerr = val_qerror(ctx.root, variant, run_dir / "val_predictions" / f"epoch_{epoch:04d}",
                          n_val=t["num_queries"][1])
        record_trained(ctx.root, "gnce", name, {
            "run_dir": str(run_dir), "checkpoint": str(run_dir / "checkpoints" / "best_model.pt"),
            "config": str(config), "best_epoch": epoch, "epochs": len(progress), "device": device,
            "python": env["python"], "val": best, "val_qerror": qerr})
        ctx.log(f"best epoch {epoch}: val_loss {best['val_loss']:.4f}; full queries {format_qerror(qerr['full'])}")
    return run


def make_train_check(variant):
    def check(ctx):
        entry = read_trained(ctx.root, "gnce").get(variant)
        if entry is None or not Path(entry["checkpoint"]).exists():
            raise RuntimeError(f"{variant}: no trained checkpoint")
    return check


# CLI -------------------------------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("export")
    s.add_argument("--root", required=True)
    s.add_argument("--variants", nargs="+", default=list(VARIANTS))
    s.add_argument("--external", nargs="*", default=[])
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("embeddings")
    s.add_argument("--root", required=True)
    s.add_argument("--dataset", required=True)
    s.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = p.parse_args(argv)
    if args.command == "export":
        export(args.root, args.variants, args.external, seed=args.seed)
        return
    report = coverage(args.root, args.dataset, args.variants)
    for name, c in report.items():
        print(f"{name}: {c['entities']:,} entities, {c['missing_entities']:,} without embedding; "
              f"{c['predicates']:,} predicates, {c['missing_predicates']:,} without (GNCE: random vector)"
              + (f"; e.g. {c['examples']}" if c["examples"] else ""))
    _write_json(method_dir(args.root) / "rdf2vec" / "coverage.json", report)
    bad = {n: c["missing_entities"] for n, c in report.items() if c["missing_entities"]}
    if bad:
        print(f"entities without an embedding (GNCE raises KeyError on them): {bad}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
