"""generate.kind: import (PIPELINE_SPEC section 2): read an existing query set into `<root>/queries/`.

`generate.source` is either
- a directory in our generator's layout: `statistics_based_<shape>.json`, failed queries in
  `statistics_based_<shape>_qlever_failed.json` (in the directory or its `failed/`); or
- a mapping shape -> file, e.g. `{star: data/generated_queries/star_yago_gnce/joined_queries_yago_star_gnce.json}`.
`generate.shapes`, when set, restricts the shapes.

Formats, told apart per record:
- ours: has `generation`; copied as is.
- GNCE: `x`, `y`, `query`, `triples`; gets `type` and a `generation` block (shape, pattern count, and the template
  `<shape>|<patterns>` that `splits` groups by).
- FICE: `triples`, `y`, no `query`; gets the `query` string and `x` (constants) the other formats carry, then as GNCE.
  BGPgen (generators/bgpgen.py) writes GNCE's fields; its records are tagged `source: bgpgen`.
A count of -1 (BGPgen: over its counting budget) or null means no count: such records go to failed/.
Records with a blank node (`_:label`, e.g. Wikidata's "unknown value") are dropped: in a SPARQL query a blank node is a
variable, so their count is not that of the query with the term as a constant, which the features describe.

Written as our generator writes them: `queries/statistics_based_<shape>.json` for queries with a count and
`queries/failed/statistics_based_<shape>_qlever_failed.json` for those without (failed files of the source, and
records whose `y` is null).
"""
import ast
import glob
import json
import os
from pathlib import Path

PREFIX, FAILED_SUFFIX = "statistics_based_", "_qlever_failed.json"


class ImportFormatError(ValueError):
    pass


def kept_path(queries_dir, shape):
    return Path(queries_dir) / f"{PREFIX}{shape}.json"


def failed_path(queries_dir, shape):
    return Path(queries_dir) / "failed" / f"{PREFIX}{shape}{FAILED_SUFFIX}"


def source_files(generate):
    """{shape: {"kept": [paths], "failed": [paths]}} of generate.source."""
    source, wanted = generate["source"], generate.get("shapes") or None
    files = {}
    if isinstance(source, dict):
        for shape, path in source.items():
            if not Path(path).is_file():
                raise FileNotFoundError(f"generate.source[{shape}]: no file {path}")
            files[shape] = {"kept": [path], "failed": []}
    else:
        if not Path(source).is_dir():
            raise FileNotFoundError(f"generate.source: no directory {source}")
        for path in sorted(glob.glob(os.path.join(source, f"{PREFIX}*.json"))):
            name = os.path.basename(path)
            if name.endswith(("_summary.json", FAILED_SUFFIX)):
                continue
            files.setdefault(name[len(PREFIX):-len(".json")], {"kept": [], "failed": []})["kept"].append(path)
        for directory in (source, os.path.join(source, "failed")):
            for path in sorted(glob.glob(os.path.join(directory, f"{PREFIX}*{FAILED_SUFFIX}"))):
                shape = os.path.basename(path)[len(PREFIX):-len(FAILED_SUFFIX)]
                files.setdefault(shape, {"kept": [], "failed": []})["failed"].append(path)
    if wanted:
        missing = sorted(set(wanted) - set(files))
        if missing:
            raise FileNotFoundError(f"generate.shapes {missing} not in generate.source {source}")
        files = {s: files[s] for s in wanted}
    if not files:
        raise FileNotFoundError(f"generate.source {source}: no query files")
    return files


def record_format(record):
    if "generation" in record:
        return "ours"
    if {"x", "y", "query", "triples"} <= set(record):
        return "gnce"
    if {"y", "triples"} <= set(record) and "query" not in record:
        return "fice"
    raise ImportFormatError(f"unknown query format (keys {sorted(record)}); read: ours (generation), "
                            f"GNCE (x, y, query, triples), FICE (triples, y)")


def _missing_count(y):
    if y is None or y == "None":
        return True
    try:
        return int(y) == -1
    except (TypeError, ValueError):
        return False


def _is_variable(term):
    return term.startswith(("?", "$"))


def from_fice(record):
    """GNCE's fields for a FICE record: the SPARQL string and the constants (without angle brackets)."""
    triples = [list(t[:3]) for t in record["triples"]]
    query = "SELECT * WHERE { " + " ".join(f"{s} {p} {o} ." for s, p, o in triples) + " }"
    x = [t.strip("<>") for tr in triples for t in (tr[0], tr[2]) if not _is_variable(t)]
    return {**record, "x": x, "query": query, "triples": triples}


def has_blank_node(record):
    triples = record["triples"]
    triples = ast.literal_eval(triples) if isinstance(triples, str) else triples
    return any(str(term).startswith("_:") for t in triples for term in t[:3])


def to_ours(record, shape, source=None):
    fmt = record_format(record)
    if fmt == "ours":
        return record
    if fmt == "fice":
        record = from_fice(record)
    triples = record["triples"]
    n_patterns = len(ast.literal_eval(triples) if isinstance(triples, str) else triples)
    return {**record, "type": f"imported_{shape}",
            "generation": {"shape": shape, "n_patterns": n_patterns, "template": f"{shape}|{n_patterns}",
                           "source": source or fmt}}


def import_shape(generate, shape, queries_dir, log=print, files=None, source=None):
    """`files` ({"kept": [...], "failed": [...]}) instead of generate.source; `source` tags the records."""
    files = files if files is not None else source_files(generate)[shape]
    kept, failed, blank = [], [], 0
    for kind, paths in files.items():
        for path in paths:
            with open(path) as f:
                records = json.load(f)
            for record in records:
                record = to_ours(record, shape, source)
                if has_blank_node(record):
                    blank += 1
                    continue
                (failed if kind == "failed" or _missing_count(record.get("y")) else kept).append(record)
            log(f"read {len(records):,} {kind} queries from {path}")
    if blank:
        log(f"{shape}: dropped {blank:,} queries with a blank node")
    for path, records in ((kept_path(queries_dir, shape), kept), (failed_path(queries_dir, shape), failed)):
        if path.exists():
            path.unlink()
        if records:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w") as f:
                json.dump(records, f)
            tmp.replace(path)
    log(f"{shape}: {len(kept):,} queries, {len(failed):,} failed -> {queries_dir}")
    return len(kept), len(failed)
