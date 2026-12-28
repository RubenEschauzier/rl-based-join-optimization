"""The non-learned baselines from G-CARE (paper/GCARE_SPEC.md): cset, sumrdf, impr, wj, jsub (bsk, cs optional).

G-CARE (Park et al., SIGMOD 2020) is C++, run from its official repo (external/gcare, pinned). We do not edit their
code: a copy of the pinned tree gets the patches below, then CMake builds it. The build is per machine
(external/envs/gcare/, gitignored), not per dataset.

Patches (external/patches/, in this order), none touches an estimator:
- gcare-private-shm.patch: each repetition's estimate comes back from a forked child through System V shared memory
  keyed by ftok("shmfile", 65). Without a file "shmfile", ftok returns -1, so every G-CARE process on the machine
  shares one segment and concurrent runs read each other's estimates (measured: two runs at once on queries with
  counts 1 and 4 both returned the same mixed vector). Patched: a private segment per process.
- gcare-timeout.patch: the per-repetition timeout from GCARE_TIMEOUT_MS (theirs: hardcoded 5 minutes).
- gcare-fast-poll.patch: the parent polls the child every 1 ms instead of 0.1 s. Their poll made each repetition
  take at least 0.1 s of wall time whatever the estimator's own time (which the child measures; unchanged).
- gcare-shard-workers.patch: with GCARE_SHARD_WORKERS=n one process loads graph and summary once (in huge pages, so
  the fork per repetition is cheap) and forks a worker per shard directory. Without it: their loop. Same estimates
  (YAGO, 2026-12-28: 96 of 96 identical to the unpatched run).

Build: their CMakeLists asks for CMake 2.8, which CMake 4 refuses; `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` instead of a
patch. CMake comes from PyPI through uv unless `gcare.cmake` names another.

Steps:
- gcare_setup: the patched copy under external/envs/gcare/src, the binaries under external/envs/gcare/build. Skips
  the build when the stamp (commit, patch digests) matches. -> external/envs/gcare/build/{gcare_graph,gcare_relation}

- gcare_graph: our graph cache (graph.cache) in G-CARE's text format; vertex = entity id, edge label = predicate id,
  vertex labels = the vertex's classes under gcare.type_predicate, numbered densely (1 + rank, 0 = untyped).
  -> methods/gcare/{graph.txt, classes.npy, graph.json}
- export_split (used by evaluate's export steps): one query file per full query and counted sub-query, with an
  index.jsonl back to (query, mask, true count).

Built later (GCARE_SPEC section 8): gcare_build_<estimator> (G3), evaluate's export and run steps.

    python -m src.pipeline.methods.gcare setup          # build or check the binaries on this machine
    python -m src.pipeline.methods.gcare graph --cache DIR [--nt NT] --type-predicate IRI --out DIR
"""
import argparse
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from src.pipeline.config import REPO, method_config, repo_path
from src.pipeline.patching import apply_patch

SUBMODULE = REPO / "external" / "gcare"
PATCHES = REPO / "external" / "patches"
PINNED = "d603d2b"                      # yspark-dblab/gcare master, 2022-10-31
PATCH_ORDER = ["gcare-private-shm.patch", "gcare-timeout.patch", "gcare-fast-poll.patch",
               "gcare-shard-workers.patch"]

# estimator -> binary; summaries run once, samplers `reps` times (GNCE's protocol)
ESTIMATORS = {"cset": "gcare_graph", "sumrdf": "gcare_graph", "impr": "gcare_graph", "wj": "gcare_graph",
              "jsub": "gcare_graph", "cs": "gcare_relation", "bsk": "gcare_relation"}
SINGLE_RUN = {"cset", "sumrdf", "bsk"}

DEFAULTS = {
    "home": "external/envs/gcare",       # code copy (src/) and build (build/), per machine
    "cmake": ["uvx", "--from", "cmake>=3.5,<5", "cmake"],
    "estimators": ["cset", "sumrdf", "wj", "jsub"],   # impr: no estimate (-1) at 5+ patterns, most of our queries
    "type_predicate": None,              # rdf:type of the dataset (G2)
    "ratio": "0.03",                     # a string: G-CARE names summary files with it as given
    "reps": 30,
    "seed": 0,
    "timeout_ms": 10000,                 # per repetition; GCARE_SPEC open decision 1
    "workers": 4,
    "memory_max": "14G",
    "bsk_budget": 4096,                  # only for bsk (GNCE's value)
    "sumrdf_threshold": 0.15,            # SumRDF's MinHash threshold on typed graphs (G-CARE's run-build.sh value)
}


def settings(cfg):
    s = method_config(cfg, "gcare", DEFAULTS)
    unknown = [e for e in s["estimators"] if e not in ESTIMATORS]
    if unknown:
        raise ValueError(f"gcare.estimators: unknown {unknown}; known {list(ESTIMATORS)}")
    return s


def home(s):
    return repo_path(s["home"])


def build_dir(s):
    return home(s) / "build"


def binary(s, estimator):
    return build_dir(s) / ESTIMATORS[estimator]


def reps_for(s, estimator):
    return 1 if estimator in SINGLE_RUN else int(s["reps"])


def submodule_commit():
    return subprocess.run(["git", "-C", SUBMODULE, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def stamp():
    return {"commit": submodule_commit(), "patches": {p: _digest(PATCHES / p) for p in PATCH_ORDER}}


def setup_inputs(cfg):
    s = settings(cfg)
    return {"home": s["home"], **stamp()}


# gcare_setup -----------------------------------------------------------------------------------------------------

def make_code_copy(target, log=print):
    commit = submodule_commit()
    if not commit.startswith(PINNED):
        raise RuntimeError(f"external/gcare is at {commit[:7]}, GCARE_SPEC pins {PINNED}: "
                           f"git -C external/gcare checkout {PINNED}")
    target = Path(target)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", SUBMODULE, "archive", "--format=tar", "HEAD"], capture_output=True,
                             check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    for patch in PATCH_ORDER:
        apply_patch(target, PATCHES / patch)
        log(f"gcare: applied {patch}")
    (target / "COMMIT").write_text(commit + "\n")
    return target


def is_built(s):
    stamp_file = build_dir(s) / "STAMP.json"
    if not stamp_file.exists() or any(not (build_dir(s) / b).exists() for b in set(ESTIMATORS.values())):
        return False
    return json.loads(stamp_file.read_text()) == stamp()


def build(s, run=None, log=print, force=False):
    """Code copy, patches, CMake configure and make. `run(cmd)` runs a command (the step's ctx.run_cmd)."""
    if not force and is_built(s):
        log(f"gcare: binaries in {build_dir(s)} match the pinned commit and patches")
        return build_dir(s)
    run = run or (lambda cmd: subprocess.run([str(c) for c in cmd], check=True))
    src = make_code_copy(home(s) / "src", log=log)
    out = build_dir(s)
    if out.exists():
        shutil.rmtree(out)
    run([*s["cmake"], "-S", src, "-B", out, "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"])
    run(["make", "-C", out, f"-j{os.cpu_count() or 4}"])
    (out / "STAMP.json").write_text(json.dumps(stamp(), indent=1) + "\n")
    return out


def run_setup(ctx):
    build(settings(ctx.cfg), run=ctx.run_cmd, log=ctx.log)


def check_setup(ctx):
    s = settings(ctx.cfg)
    if not is_built(s):
        raise RuntimeError(f"gcare: no binaries matching the stamp in {build_dir(s)}")


# running G-CARE --------------------------------------------------------------------------------------------------

def _env(s, timeout_ms=None):
    env = {**os.environ, "GCARE_TIMEOUT_MS": str(s["timeout_ms"] if timeout_ms is None else timeout_ms)}
    env["GCARE_BSK_BUDGET"] = str(s["bsk_budget"])      # their main() reads it unchecked for bsk
    env["GCARE_SUMRDF_THRESHOLD"] = str(s["sumrdf_threshold"])   # sumrdf.cc reads it unchecked on typed graphs
    return env


def build_summary(s, estimator, graph_txt, data, out, log_path=None):
    """G-CARE build mode: binary graph `data` (if missing) and the estimator's summary next to it. Returns the build
    time in ms that G-CARE reports."""
    cmd = [binary(s, estimator), "-b", "-m", estimator, "-i", graph_txt, "-d", data, "-p", s["ratio"],
           "-s", str(s["seed"]), "-o", out]
    _call(cmd, _env(s), log_path)
    return float(Path(out).read_text().split()[0])


def estimate_dir(s, estimator, query_dir, data, out, timeout_ms=None, reps=None, log_path=None):
    """G-CARE query mode over every *.txt below `query_dir` in one process. Returns parse_results(out)."""
    reps = reps_for(s, estimator) if reps is None else reps
    cmd = [binary(s, estimator), "-q", "-m", estimator, "-i", query_dir, "-d", data, "-p", s["ratio"],
           "-n", str(reps), "-s", str(s["seed"]), "-o", out]
    _call(cmd, _env(s, timeout_ms), log_path)
    return parse_results(out)


def _call(cmd, env, log_path):
    cmd = [str(c) for c in cmd]
    if log_path is None:
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    else:
        with open(log_path, "a") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            subprocess.run(cmd, check=True, env=env, stdout=f, stderr=subprocess.STDOUT)


def _number(text):
    v = float(text)
    return None if math.isnan(v) else v


def parse_results(out):
    """G-CARE's query-mode output: per query file, two lines on success (`file mean_est mean_ms variance`, then
    `n est_1 .. est_n`) and one line in `<out>.err` on failure (timeout = `error with code 1`, or a signal).
    Returns {file: {"est", "time_ms", "var", "ests", "error"}}; est is None when no repetition succeeded."""
    results = {}
    lines = Path(out).read_text().splitlines() if Path(out).exists() else []
    for head, tail in zip(lines[0::2], lines[1::2]):
        # the file name may contain spaces: the last three fields are numbers
        name, mean, ms, var = head.rsplit(" ", 3)
        n, *ests = tail.split()
        ests = [float(e) for e in ests]
        if int(n) != len(ests):
            raise ValueError(f"{out}: {name}: {n} estimates announced, {len(ests)} given")
        results[name] = {"est": _number(mean) if ests else None, "time_ms": _number(ms) if ests else None,
                         "var": _number(var) if ests else None, "ests": ests, "error": None}
    err = Path(str(out) + ".err")
    for line in (err.read_text().splitlines() if err.exists() else []):
        if " error with " not in line:
            continue
        name, what = line.rsplit(" error with ", 1)
        error = "timeout" if what.strip() == "code 1" else what.strip()
        results[name] = {"est": None, "time_ms": None, "var": None, "ests": [], "error": error}
    return results


# gcare_graph: our graph in G-CARE's text format (GCARE_SPEC section 3) ---------------------------------------

def graph_dir(root):
    return Path(root) / "methods" / "gcare"


def predicate_id(graph, iri):
    """Our predicate id of an IRI (N-Triples form, <...>), or None."""
    for i in range(graph.n_predicates):
        if graph.predicate_iri(i) == iri:
            return i
    return None


def write_graph(graph, type_pid, out_txt, chunk=1 << 20, log=print):
    """G-CARE's data graph from our graph: vertex = entity id (a vertex's id is its line's position, so lines go in
    id order), edge `e s o p` per triple (rdf:type triples too), vertex labels = the vertex's classes (objects of its
    type triples), numbered densely: label = 1 + rank among all classes, 0 = untyped (G-CARE's default label).
    Dense labels, not class entity ids, because G-CARE sizes per-label arrays by the largest label.
    Returns (info, classes): classes[label - 1] is the class's entity id."""
    import numpy as np
    n, out_ptr, out_p, out_o = graph.n_entities, graph.out_ptr, graph.out_p, graph.out_o
    out_txt = Path(out_txt)
    tmp = out_txt.with_suffix(".tmp")
    # type triples, in out-CSR order: sorted by subject
    if type_pid is None:
        t_s = t_o = np.zeros(0, np.int64)
    else:
        mask = out_p == out_p.dtype.type(type_pid)
        t_s = np.repeat(np.arange(n, dtype=np.int64), np.diff(out_ptr))[mask]
        t_o = out_o[mask].astype(np.int64)
        del mask
    classes = np.unique(t_o)
    t_label = np.searchsorted(classes, t_o) + 1
    t_ptr = np.searchsorted(t_s, np.arange(n + 1, dtype=np.int64))
    with open(tmp, "w") as f:
        f.write("t # 1\n")
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            lines = []
            ptr = t_ptr[a:b + 1].tolist()
            labels = t_label[ptr[0]:ptr[-1]].tolist()
            base = ptr[0]
            for v, (x, y) in enumerate(zip(ptr[:-1], ptr[1:]), start=a):
                lines.append(f"v {v} {' '.join(map(str, labels[x - base:y - base]))}\n" if y > x else f"v {v} 0\n")
            f.writelines(lines)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            lo, hi = int(out_ptr[a]), int(out_ptr[b])
            s = np.repeat(np.arange(a, b, dtype=np.int64), np.diff(out_ptr[a:b + 1])).tolist()
            f.writelines(f"e {x} {y} {z}\n" for x, y, z in zip(s, out_o[lo:hi].tolist(), out_p[lo:hi].tolist()))
            if log and b < n:
                log(f"gcare graph: edges of {b:,} / {n:,} vertices")
    os.replace(tmp, out_txt)
    labels_per = np.diff(t_ptr)
    info = {"vertices": int(n), "edges": int(graph.n_triples), "type_predicate_id": type_pid,
            "type_triples": int(len(t_s)), "classes": int(len(classes)),
            "typed_vertices": int((labels_per > 0).sum()), "max_labels": int(labels_per.max()) if n else 0}
    return info, classes


def escaped(term):
    """Non-ASCII characters as \\uXXXX: how an N-Triples dump may write what rdflib decodes in the queries."""
    return "".join(c if c.isascii() else f"\\u{ord(c):04X}" if ord(c) < 0x10000 else f"\\U{ord(c):08X}" for c in term)


class QueryConverter:
    """Our queries in G-CARE's query format, as GNCE's transform_query (GCARE_SPEC section 3), with one label per
    query vertex: G-CARE's parser reads `v <id> <label> <dvid>` and nothing more (GNCE writes every type, so a vertex
    with two type constraints had its second class read as a bound data vertex). Unlike GNCE, a bound vertex gets no
    label: with one, WanderJoin never completes a walk (estimate 0 on queries with 204 and 94 matches)."""

    def __init__(self, graph, classes, type_pid):
        import numpy as np
        self.graph, self.type_pid = graph, type_pid
        self.classes = np.asarray(classes)
        self.pred = {graph.predicate_iri(i): i for i in range(graph.n_predicates)}
        self._index = None                         # term -> entity id, dictionary-encoded graphs only

    def prepare(self, terms):
        """Look up these constants once (a dictionary-encoded graph has no reverse index)."""
        if self.graph.entity_terms is not None:
            from src.query_featurizers.row_store import term_index
            self._index = term_index(self.graph.entity_terms, {t for term in terms for t in (term, escaped(term))})

    def entity(self, term):
        from src.random_query_generation.statistics_based_generation.graph import IRI_PREFIX
        if self.graph.entity_terms is None:
            prefix = f"<{IRI_PREFIX}"
            if not (term.startswith(prefix) and term.endswith(">") and term[len(prefix):-1].isdigit()):
                return None
            e = int(term[len(prefix):-1])
            return e if e < self.graph.n_entities else None
        if self._index is None:
            raise RuntimeError("QueryConverter.prepare(terms) first")
        return self._index.get(term, self._index.get(escaped(term)))

    def label(self, entity):
        import numpy as np
        i = int(np.searchsorted(self.classes, entity))
        return i + 1 if i < len(self.classes) and self.classes[i] == entity else None

    def convert(self, patterns, qid=0):
        """patterns: [(s, p, o)] terms. Returns (text, None) or (None, reason): reason 'variable_predicate',
        'unknown_predicate' or 'unknown_constant' (a query with an unknown constant has no matches)."""
        vertex, terms = {}, []
        for s, _, o in patterns:
            for t in (s, o):
                if t not in vertex:
                    vertex[t] = len(terms)
                    terms.append(t)
        edges, label = [], {}
        for s, p, o in patterns:
            if p.startswith("?"):
                return None, "variable_predicate"
            if p not in self.pred:
                return None, "unknown_predicate"
            pid = self.pred[p]
            edges.append((vertex[s], vertex[o], pid))
            # label only free vertices: G-CARE's WanderJoin returns 0 for a bound vertex with a label (G2 test),
            # and the type edge already constrains it
            if pid == self.type_pid and not o.startswith("?") and s.startswith("?") and s not in label:
                e = self.entity(o)
                cls = None if e is None else self.label(e)
                if cls is not None:
                    label[s] = cls
        lines = [f"t # s {qid}"]
        for t in terms:
            if t.startswith("?"):
                dvid = -1
            else:
                dvid = self.entity(t)
                if dvid is None:
                    return None, "unknown_constant"
            lines.append(f"v {vertex[t]} {label.get(t, -1)} {dvid}")
        lines += [f"e {a} {b} {p}" for a, b, p in edges]
        return "\n".join(lines) + "\n", None


def split_pattern(pattern):
    from src.random_query_generation.statistics_based_generation.graph import pattern_terms
    terms = pattern_terms(pattern)
    if len(terms) != 3:
        raise ValueError(f"not a triple pattern: {pattern!r}")
    return tuple(terms)


def _count(y):
    return int(float(y))


def export_split(converter, records, labels, out_dir, shard_size=10000):
    """One G-CARE query file per full query and per counted sub-query (not imputed: no truth), under
    out_dir/<shard>/<query idx>_<mask>.txt. Masks are over the labels' `triple_patterns` (the full query: all bits).
    Writes out_dir/index.jsonl (file, query, mask, y, n_patterns) and returns a summary with the skipped counts."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    items = []
    for qi, rec in enumerate(records):
        entry = labels.get(rec["query"])
        patterns = entry["triple_patterns"] if entry else [" ".join(t[:3]) for t in rec["triples"]]
        full = (1 << len(patterns)) - 1
        counted = {full: _count(rec["y"])}                 # split records keep y as a string
        if entry:
            imputed = {str(m) for m in entry.get("imputed", [])}
            counted.update({int(m): _count(y) for m, y in entry["counts"].items()
                            if str(m) not in imputed and int(m) != full})
        items.append((qi, rec["query"], [split_pattern(p) for p in patterns], counted))
    converter.prepare({t for _, _, pats, _ in items for pat in pats for t in pat if not t.startswith("?")})
    skipped, n, index = {}, 0, []
    for qi, query, pats, counted in items:
        for mask in sorted(counted):
            sub = [pats[i] for i in range(len(pats)) if mask >> i & 1]
            text, reason = converter.convert(sub, qid=n)
            if reason is not None:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            rel = f"{n // shard_size:04d}/{qi}_{mask}.txt"
            path = out_dir / rel
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
            index.append({"file": rel, "query": query, "mask": mask, "y": counted[mask], "n_patterns": len(sub)})
            n += 1
    with open(out_dir / "index.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in index)
    return {"files": n, "queries": len(items), "skipped": skipped}


def run_graph(ctx):
    from src.pipeline.methods.quotient_encoder import _graph_args
    s = settings(ctx.cfg)
    if not s["type_predicate"]:
        raise ValueError("gcare.type_predicate is not set (YAGO: <http://example.com/13000179>)")
    ctx.run_cmd([sys.executable, "-m", "src.pipeline.methods.gcare", "graph", *_graph_args(ctx.cfg),
                 "--type-predicate", s["type_predicate"], "--out", graph_dir(ctx.root)], stamp=True)


def check_graph(ctx):
    d = graph_dir(ctx.root)
    info = json.loads((d / "graph.json").read_text())
    if not (d / "graph.txt").exists() or not (d / "classes.npy").exists():
        raise RuntimeError(f"{d}: graph.txt or classes.npy missing")
    if info["classes"] == 0:
        raise RuntimeError(f"{info['type_predicate']}: no type triples, so no vertex labels")


def graph_inputs(cfg):
    from src.pipeline.methods.quotient_encoder import graph_paths
    nt, cache = graph_paths(cfg)
    return {"type_predicate": settings(cfg)["type_predicate"], "nt": nt, "cache": str(cache)}


def graph_main(args):
    import resource
    import time
    import numpy as np
    from src.random_query_generation.statistics_based_generation.graph import load_graph
    start = time.time()
    graph = load_graph(args.nt, args.cache)
    pid = predicate_id(graph, args.type_predicate)
    if pid is None:
        raise SystemExit(f"type predicate {args.type_predicate} is not a predicate of the graph")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info, classes = write_graph(graph, pid, out / "graph.txt")
    np.save(out / "classes.npy", classes)
    info.update(type_predicate=args.type_predicate, seconds=round(time.time() - start, 1),
                peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2))
    (out / "graph.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("setup", help="build the patched binaries on this machine (skipped if up to date)")
    b.add_argument("--force", action="store_true")
    g = sub.add_parser("graph", help="our graph cache in G-CARE's text format")
    g.add_argument("--nt", default=None)
    g.add_argument("--cache", required=True)
    g.add_argument("--type-predicate", required=True)
    g.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "setup":
        print(build(settings({}), force=args.force))
    elif args.cmd == "graph":
        graph_main(args)


if __name__ == "__main__":
    main()
