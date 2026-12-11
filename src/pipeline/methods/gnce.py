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
  exported file (`use_all_entities: false`).
  -> methods/gnce/rdf2vec/<dataset>/<dataset>_embeddings.json
- gnce_embeddings: every constant subject and object of every exported query has an embedding (GNCE raises
  KeyError otherwise; a predicate without one gets a fixed random vector there, which is only counted here).

train (stage 8) uses `write_train_config` and `run_train`.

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
    "export_seed": 0,
    # their configs/gnce_example.yaml, with our train / val split instead of train_ratio
    "train": {"epochs": 40, "learning_rate": 0.0001, "weight_decay": 0.0, "batch_size": 32, "seed": 42,
              "device": "auto", "random_embeddings": False, "use_occurrence": True, "max_occurrence": None,
              "save_every": 5},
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


def embeddings_path(root, dataset):
    return method_dir(root) / "rdf2vec" / dataset / f"{dataset}_embeddings.json"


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
        subprocess.run(["git", "apply", "--whitespace=nowarn", PATCHES / patch], cwd=target, check=True)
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
        for mask, count in entry["counts"].items():
            if mask in imputed:
                if not censored:
                    n["imputed_dropped"] += 1
                    continue
                n["imputed"] += 1
            rec = sub_record(entry["triple_patterns"], int(mask), count)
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


def check_rdf2vec(ctx):
    path = embeddings_path(ctx.root, ctx.cfg["dataset"])
    if not path.exists():
        raise RuntimeError(f"{path} missing")


# gnce_embeddings -------------------------------------------------------------------------------------------------

def coverage(root, dataset, variants):
    """{file: {entities, missing_entities, predicates, missing_predicates, examples}} over the exported files."""
    with open(embeddings_path(root, dataset)) as f:
        emb = json.load(f)

    def has(term):
        entry = emb.get(term.strip("<>"))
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

def write_train_config(cfg, variant, out_path, overrides=None, num_queries=(-1, -1)):
    """Their training config: our train split as `train`, our val split as `validation` (no train_ratio split)."""
    s = settings(cfg)
    t = {**s["train"], **(overrides or {})}
    root, dataset = cfg["root"], cfg["dataset"]
    emb = str(embeddings_path(root, dataset))
    data = [{"dataset_name": f"{dataset}-{split}", "query_type": "mixed",
             "queries_path": str(export_path(root, variant, split)), "embeddings_path": emb,
             "batch_size": t["batch_size"], "split": their, "num_queries": n}
            for split, their, n in (("train", "train", num_queries[0]), ("val", "validation", num_queries[1]))]
    config = {"data": data, "output_dir": str(method_dir(root) / "runs" / variant),
              **{k: t[k] for k in ("epochs", "learning_rate", "weight_decay", "seed", "device", "save_every",
                                   "random_embeddings", "use_occurrence", "max_occurrence")}}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return out_path


def run_train(cfg, variant, config_path, run_name, run=None):
    """Their scripts/train.py in the variant's code copy. The dataset cache is cleared first: GNCE keys it on file
    names only, so a changed export or embedding file would otherwise be read from the old cache."""
    code = code_dir(cfg["root"], variant)
    shutil.rmtree(code / "src" / "gnce_data", ignore_errors=True)
    cmd = [env_python(cfg), "scripts/train.py", "--config", config_path, "--run-name", run_name]
    env = {"PYTHONPATH": str(code), "MPLBACKEND": "Agg"}
    if run is not None:
        return run(cmd, cwd=code, env=env)
    subprocess.run([str(c) for c in cmd], cwd=code, env={**os.environ, **env}, check=True)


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
