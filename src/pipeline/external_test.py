"""prepare's `external_test` step (PIPELINE_SPEC section 5.1): extra test sets, never trained or tuned on.

For each `external_test` entry of the config: read its source, filter, convert to our query format and count
every query with QLever (COUNT(*), QLever's own plan, `count_timeout_s`). Writes

    <root>/external_test/<name>/queries.json     the queries, in the format of queries/ (read by stats)
    <root>/external_test/<name>.counts.jsonl     one count per line, so an interrupted step resumes
    <root>/external_test/<name>.summary.json     how many lines were read, dropped (and why), counted, flagged

The query directory holds only queries.json: stats reads every file in it as queries.

Source format: WDBench's query files (MillenniumDB/WDBench, Queries/*.txt), one BGP per line as
`<id>,<s> <p> <o> . <s> <p> <o> . ...`. IRIs are kept as they are (no renumbering to example.com ids).

Filters, in this order:
- `min_patterns`: queries with fewer triple patterns are dropped;
- `drop_variable_predicates`: queries with a variable in a predicate position are dropped.

Count flags: a count that times out or runs out of memory leaves `y: null` with `count_failure` set to the
reason ("timeout", "memory", ...); the query stays in the set (whether such queries are censored or excluded is
decided at evaluation, PIPELINE_SPEC section 9). An endpoint that is down fails the step; the counts made so far
are kept and a rerun resumes.
"""
import hashlib
import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path

import requests

from src.datastructures.subquery_labels import count_query
from src.pipeline.shared import endpoints
from src.random_query_generation.statistics_based_generation.certificate import count_with_reason
from src.random_query_generation.statistics_based_generation.graph import TERM

_TOKEN = re.compile(rf"\s*({TERM}|\.)")
FLAGGED = ("timeout", "memory", "client_timeout", "server_died")   # the query's fault, not the endpoint's


class SourceFormatError(ValueError):
    pass


def parse_bgp(body):
    """The triple patterns of `<s> <p> <o> . <s> <p> <o> .` as lists of three terms (final dot optional)."""
    tokens, pos = [], 0
    body = body.rstrip()
    while pos < len(body):
        m = _TOKEN.match(body, pos)
        if not m:
            raise SourceFormatError(f"cannot read {body[pos:pos + 40]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    patterns, current = [], []
    for token in tokens:
        if token == ".":
            if len(current) != 3:
                raise SourceFormatError(f"a triple pattern needs three terms, got {current}")
            patterns.append(current)
            current = []
        else:
            current.append(token)
    if current:
        if len(current) != 3:
            raise SourceFormatError(f"a triple pattern needs three terms, got {current}")
        patterns.append(current)
    if not patterns:
        raise SourceFormatError("no triple patterns")
    return patterns


def read_source(path):
    """[(id, [[s, p, o], ...])] of a WDBench query file."""
    out = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            qid, sep, body = line.partition(",")
            if not sep or not qid.strip():
                raise SourceFormatError(f"{path}:{i}: expected '<id>,<triple patterns>'")
            try:
                out.append((qid.strip(), parse_bgp(body)))
            except SourceFormatError as e:
                raise SourceFormatError(f"{path}:{i}: {e}") from None
    return out


def select(queries, test):
    """The queries `test` keeps, and the count of each drop reason."""
    kept, dropped = [], {"too_few_patterns": 0, "variable_predicate": 0}
    for qid, patterns in queries:
        if len(patterns) < test["min_patterns"]:
            dropped["too_few_patterns"] += 1
        elif test["drop_variable_predicates"] and any(p[1].startswith("?") for p in patterns):
            dropped["variable_predicate"] += 1
        else:
            kept.append((qid, patterns))
    return kept, dropped


def to_record(name, qid, patterns):
    """A query in our format (as generate's records): x, y, query, triples, type, generation."""
    body = " ".join(f"{s} {p} {o} ." for s, p, o in patterns)
    return {
        "x": sorted({t.strip("<>") if t.startswith("<") else t for p in patterns for t in p if not t.startswith("?")}),
        "y": None,
        "query": f"SELECT * WHERE {{ {body} }}",
        "triples": [list(p) + ["."] for p in patterns],
        "type": f"external_{name}",
        "generation": {"shape": "external", "n_patterns": len(patterns), "template": f"external|{len(patterns)}",
                       "source": f"{name}:{qid}"},
        "external_id": qid,
    }


def _key(record):
    return hashlib.sha256(record["query"].encode()).hexdigest()[:16]


ACCESS_TOKEN_ENV = "QLEVER_ACCESS_TOKEN"  # sent as a Bearer header, so count_timeout_s may exceed the server's -s


class EndpointDown(RuntimeError):
    pass


def count_all(records, endpoints, timeout_s, counts_path, log):
    """COUNT(*) of each record on QLever, one thread per endpoint, appended to `counts_path` as they finish.
    Lines already there for the same query are reused: a count, or a failure under the same timeout.
    Returns {key: {"y", "error", "seconds", "timeout_s"}}."""
    done = {}
    if counts_path.exists():
        for line in counts_path.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                if entry["error"] is None or entry["timeout_s"] == timeout_s:
                    done[entry["key"]] = entry
    todo = [r for r in records if _key(r) not in done]
    log(f"{len(records) - len(todo)} of {len(records)} counts already done, {len(todo)} to count "
        f"on {len(endpoints)} endpoint(s), timeout {timeout_s}s")
    if not todo:
        return done
    jobs, lock, down = queue.Queue(), threading.Lock(), []
    for r in todo:
        jobs.put(r)
    progress = {"n": 0, "last": time.time()}
    access_token = os.environ.get(ACCESS_TOKEN_ENV) or None

    def worker(endpoint):
        session = requests.Session()
        while not down:
            try:
                r = jobs.get_nowait()
            except queue.Empty:
                return
            start = time.perf_counter()
            full = (1 << len(r["triples"])) - 1
            y, error = count_with_reason(session, endpoint, count_query([" ".join(t[:3]) for t in r["triples"]],
                                                                         full), timeout_s, access_token)
            if error is not None and error not in FLAGGED:
                down.append(f"{endpoint}: {error} on query {r['external_id']}")
                return
            entry = {"key": _key(r), "external_id": r["external_id"], "y": y, "error": error,
                     "seconds": round(time.perf_counter() - start, 3), "timeout_s": timeout_s}
            with lock:
                done[entry["key"]] = entry
                with open(counts_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")
                progress["n"] += 1
                if time.time() - progress["last"] > 60:
                    progress["last"] = time.time()
                    log(f"{progress['n']} of {len(todo)} counted")

    threads = [threading.Thread(target=worker, args=(e,), daemon=True) for e in endpoints]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if down:
        hint = (f" (a timeout above the server's default needs its access token in ${ACCESS_TOKEN_ENV})"
                if "http_403" in down[0] and not access_token else "")
        raise EndpointDown(f"counting stopped, {len(done)} of {len(records)} counts kept for a rerun: {down[0]}{hint}")
    return done


def paths(root, name):
    base = Path(root) / "external_test"
    return base / name / "queries.json", base / f"{name}.counts.jsonl", base / f"{name}.summary.json"


def import_test(test, endpoints, root, log):
    """Import, filter, convert and count one external test set; returns its summary."""
    queries_path, counts_path, summary_path = paths(root, test["name"])
    queries_path.parent.mkdir(parents=True, exist_ok=True)
    source = read_source(test["source"])
    kept, dropped = select(source, test)
    log(f"{test['name']}: {len(source)} queries in {test['source']}, {len(kept)} kept, dropped {dropped}")
    records = [to_record(test["name"], qid, patterns) for qid, patterns in kept]
    counts = count_all(records, endpoints, test["count_timeout_s"], counts_path, log)
    flagged = {}
    for r in records:
        entry = counts[_key(r)]
        r["y"] = entry["y"]
        if entry["error"] is not None:
            r["count_failure"] = entry["error"]
            flagged[entry["error"]] = flagged.get(entry["error"], 0) + 1
    tmp = queries_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(records))
    tmp.replace(queries_path)
    by_size = {}
    for r in records:
        n = r["generation"]["n_patterns"]
        by_size[n] = by_size.get(n, 0) + 1
    summary = {"source": test["source"], "lines": len(source), "kept": len(records), "dropped": dropped,
               "patterns": dict(sorted(by_size.items())), "count_timeout_s": test["count_timeout_s"],
               "flagged": flagged}
    summary_path.write_text(json.dumps(summary, indent=1))
    log(f"{test['name']}: {len(records)} queries -> {queries_path}, flagged counts {flagged or 'none'}")
    return summary


def source_digest(cfg):
    """The config slice and the content of each source: a changed query file reruns the step."""
    out = {"external_test": cfg["external_test"]}
    for t in cfg["external_test"]:
        try:
            out[t["name"]] = hashlib.sha256(Path(t["source"]).read_bytes()).hexdigest()
        except OSError:
            out[t["name"]] = None
    return out


def run(ctx):
    tests = ctx.cfg["external_test"]
    if not tests:
        ctx.log("no external test sets in the config")
        return
    eps = endpoints(ctx.cfg)
    names = {t["name"] for t in tests}
    base = ctx.path("external_test")
    if base.exists():                               # a set removed from the config must not stay behind for stats
        for d in base.iterdir():
            if d.is_dir() and d.name not in names:
                shutil.rmtree(d)
                ctx.log(f"removed {d}: not in the config any more")
    for t in tests:
        import_test(t, eps, ctx.cfg["root"], ctx.log)


def check(ctx):
    for t in ctx.cfg["external_test"]:
        queries_path, _, summary_path = paths(ctx.cfg["root"], t["name"])
        records = json.loads(queries_path.read_text())
        summary = json.loads(summary_path.read_text())
        if len(records) != summary["kept"] or not records:
            raise RuntimeError(f"{queries_path}: {len(records)} queries, summary says {summary['kept']}")
        missing = [r["external_id"] for r in records if r["y"] is None and "count_failure" not in r]
        if missing:
            raise RuntimeError(f"{t['name']}: queries without a count or a flag: {missing[:5]}")
