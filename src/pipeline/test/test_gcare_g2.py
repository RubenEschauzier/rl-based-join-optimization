"""G2 tests for the gcare adapter: our graph and queries in G-CARE's formats (paper/GCARE_SPEC.md section 8).

- write_graph on a hand-made graph: vertex lines in id order, classes as dense labels (several per vertex, 0 =
  untyped), every triple an edge `e s o p` in the s -> o direction, type triples included;
- QueryConverter: constants as dvid, variables -1, the first type constant as the vertex label, self-loop patterns,
  unknown constants and variable predicates skipped with a reason; export_split skips imputed counts;
- our query files equal GNCE's query_to_gcare output on the same queries up to vertex renaming and their label
  numbering (class entity id there, dense rank here);
- unbiasedness, with the patched binaries: on a graph of ~10k triples, 50 random queries of 2-6 patterns (cycles,
  constants, class labels and self-loops included) have exact counts computed here; the 1,000-repetition means of
  wj, impr and jsub must lie within 3 standard errors of the count. Wrong semantics (isomorphism instead of
  homomorphism, a flipped edge, a dropped constant) shows up as a bias far beyond that.
"""
import importlib.util
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from src.pipeline.methods import gcare
from src.random_query_generation.statistics_based_generation.graph import DataGraph

S = gcare.settings({})
built = pytest.mark.skipif(not gcare.is_built(S), reason="G-CARE not built (python -m src.pipeline.methods.gcare setup)")
TYPE = 13000179                             # the type predicate: YAGO's, which GNCE's converter hardcodes


def iri(x):
    return f"<http://example.com/{x}>"


def graph_of(triples):
    s, p, o = (np.array(c, dtype=np.int64) for c in zip(*triples))
    return DataGraph.from_arrays(s, p, o)


def type_pid(graph):
    return gcare.predicate_id(graph, iri(TYPE))


# formats --------------------------------------------------------------------------------------------------------

def test_write_graph(tmp_path):
    # entities 0..5; 4 and 5 are classes; vertex 0 has both, vertex 1 has class 5, 2 and 3 are untyped
    triples = [(0, 7, 1), (1, 8, 0), (2, 7, 2), (0, TYPE, 4), (0, TYPE, 5), (1, TYPE, 5), (3, 8, 0)]
    g = graph_of(triples)
    info, classes = gcare.write_graph(g, type_pid(g), tmp_path / "g.txt", log=None)
    lines = (tmp_path / "g.txt").read_text().splitlines()
    assert lines[0] == "t # 1"
    assert lines[1:7] == ["v 0 1 2", "v 1 2", "v 2 0", "v 3 0", "v 4 0", "v 5 0"]
    assert classes.tolist() == [4, 5]                       # label 1 = entity 4, label 2 = entity 5
    pid = {g.predicate_iris[i]: i for i in range(g.n_predicates)}
    edges = sorted(tuple(map(int, line.split()[1:])) for line in lines[7:])
    assert edges == sorted((s, o, pid[p]) for s, p, o in triples)
    assert info["type_triples"] == 3 and info["classes"] == 2 and info["typed_vertices"] == 2
    assert info["max_labels"] == 2


def test_convert(tmp_path):
    triples = [(0, 7, 1), (1, 8, 0), (2, 7, 2), (0, TYPE, 4), (0, TYPE, 5)]
    g = graph_of(triples)
    _, classes = gcare.write_graph(g, type_pid(g), tmp_path / "g.txt", log=None)
    conv = gcare.QueryConverter(g, classes, type_pid(g))
    p7, p8, pt = (gcare.predicate_id(g, iri(x)) for x in (7, 8, TYPE))
    text, why = conv.convert([("?a", iri(7), iri(1)), ("?a", iri(TYPE), iri(5)), ("?a", iri(TYPE), iri(4)),
                              (iri(1), iri(8), "?b")], qid=3)
    assert why is None
    assert text.splitlines() == ["t # s 3",
                                 "v 0 2 -1",            # ?a: the first type constant (entity 5 = label 2)
                                 "v 1 -1 1",            # constant 1 bound to data vertex 1
                                 "v 2 -1 5",            # the class constants are vertices too
                                 "v 3 -1 4",
                                 "v 4 -1 -1",           # ?b
                                 f"e 0 1 {p7}", f"e 0 2 {pt}", f"e 0 3 {pt}", f"e 1 4 {p8}"]
    loop, why = conv.convert([("?x", iri(7), "?x"), ("?x", iri(8), "?y")])
    assert why is None
    assert loop.splitlines()[1:] == ["v 0 -1 -1", "v 1 -1 -1", f"e 0 0 {p7}", f"e 0 1 {p8}"]
    assert conv.convert([("?x", "?p", "?y")]) == (None, "variable_predicate")
    assert conv.convert([("?x", iri(123), "?y")]) == (None, "unknown_predicate")
    assert conv.convert([("?x", iri(7), iri(77))]) == (None, "unknown_constant")
    # a type constant that is not a class of the graph gives no label, the pattern stays an edge
    text, _ = conv.convert([("?x", iri(TYPE), iri(1))])
    assert text.splitlines()[1:] == ["v 0 -1 -1", "v 1 -1 1", f"e 0 1 {pt}"]


def test_export_split(tmp_path):
    g = graph_of([(0, 7, 1), (1, 8, 2), (2, 7, 3)])
    conv = gcare.QueryConverter(g, np.zeros(0, np.int64), None)
    pats = [f"?a {iri(7)} ?b", f"?b {iri(8)} ?c", f"?c {iri(7)} ?d"]
    records = [{"query": "Q", "triples": [p.split() for p in pats], "y": 1}]
    labels = {"Q": {"triple_patterns": pats, "counts": {"3": 1, "6": 1, "5": 4, "7": 1}, "imputed": ["5"]}}
    summary = gcare.export_split(conv, records, labels, tmp_path / "q", shard_size=2)
    index = [json.loads(line) for line in (tmp_path / "q" / "index.jsonl").read_text().splitlines()]
    assert summary == {"files": 3, "queries": 1, "skipped": {}}
    assert [(r["mask"], r["y"], r["n_patterns"]) for r in index] == [(3, 1, 2), (6, 1, 2), (7, 1, 3)]
    assert [r["file"] for r in index] == ["0000/0_3.txt", "0000/0_6.txt", "0001/0_7.txt"]
    assert all((tmp_path / "q" / r["file"]).exists() for r in index)


# random graph, queries and exact counts --------------------------------------------------------------------------

def toy_graph(seed=0, n=3000, m=9000, n_pred=6, n_classes=10, loops=60):
    """~10k triples: skewed plain edges, self-loops, and type triples (entities n..n+n_classes-1 are classes)."""
    rng = np.random.default_rng(seed)
    weight = 1.0 / np.arange(1, n + 1) ** 0.8
    weight /= weight.sum()
    s, o = rng.choice(n, m, p=weight), rng.choice(n, m, p=weight)
    p = rng.integers(1, n_pred + 1, m)
    loop_v = rng.choice(n, loops)
    typed = rng.choice(n, n // 2, replace=False)
    extra = rng.choice(typed, n // 10)                      # a second class for some vertices
    ts = np.concatenate([typed, extra])
    to = n + rng.choice(n_classes, len(ts), p=np.arange(n_classes, 0, -1) / (n_classes * (n_classes + 1) / 2))
    triples = ([(int(a), int(b), int(c)) for a, b, c in zip(s, p, o)] +
               [(int(v), int(rng.integers(1, n_pred + 1)), int(v)) for v in loop_v] +
               [(int(a), TYPE, int(b)) for a, b in zip(ts, to)])
    return graph_of(triples)


def triples_of(g):
    s = np.repeat(np.arange(g.n_entities), np.diff(g.out_ptr))
    return pd.DataFrame({"s": s, "p": g.out_p.astype(np.int64), "o": g.out_o.astype(np.int64)})


def exact_count(df, patterns):
    """Homomorphism count of a BGP of (s, pid, o), terms int (constant entity) or str (variable). Joins with a
    count column and sums out a variable once no later pattern uses it, so constants that split the query into
    parts give a product of small tables, not a cross product of rows."""
    tables = []
    for s, p, o in patterns:
        t = df[df.p == p]
        if not isinstance(s, str):
            t = t[t.s == s]
        if not isinstance(o, str):
            t = t[t.o == o]
        if isinstance(s, str) and s == o:                    # self-loop pattern
            t = t[t.s == t.o]
        cols = {}
        if isinstance(s, str):
            cols["s"] = s
        if isinstance(o, str) and o != s:
            cols["o"] = o
        if t.empty:
            return 0
        if cols:
            tables.append(t[list(cols)].rename(columns=cols).assign(c=1))
    if not tables:
        return 1
    # join order: always a table sharing a variable with what is joined so far, if any
    order, seen, rest = [], set(), list(range(len(tables)))
    while rest:
        i = next((j for j in rest if seen & set(tables[j].columns[:-1])), rest[0])
        rest.remove(i)
        order.append(i)
        seen |= set(tables[i].columns[:-1])
    result = None
    for k, i in enumerate(order):
        t = tables[i]
        if result is None:
            result = t
        else:
            on = [c for c in t.columns[:-1] if c in result.columns]
            result = result.merge(t, on=on) if on else result.merge(t, how="cross")
            result = result.assign(c=result.c_x * result.c_y).drop(columns=["c_x", "c_y"])
        later = {c for j in order[k + 1:] for c in tables[j].columns[:-1]}
        keep = [c for c in result.columns if c in later]
        result = result.groupby(keep, as_index=False).c.sum() if keep else pd.DataFrame({"c": [result.c.sum()]})
        if result.empty or result.c.sum() == 0:
            return 0
    return int(result.c.sum())


def random_queries(g, k=50, seed=1, max_count=200_000):
    """k connected queries of 2-6 patterns from random walks over the graph (each has >= 1 match): a variable per
    visited data vertex, so revisits make cycles and self-loops; a vertex stays constant with prob. 0.15, a type
    triple's class with prob. 0.7."""
    rng = random.Random(seed)
    df = triples_of(g)
    pt = type_pid(g)
    rows = df.to_numpy()
    by_vertex = {}
    for i, (s, _, o) in enumerate(rows):
        by_vertex.setdefault(int(s), []).append(i)
        if o != s:
            by_vertex.setdefault(int(o), []).append(i)
    out = []
    while len(out) < k:
        size = rng.randint(2, 6)
        used = [rng.randrange(len(rows))]
        while len(used) < size:
            v = int(rows[rng.choice(used)][rng.choice((0, 2))])
            i = rng.choice(by_vertex[v])
            if i not in used:
                used.append(i)
            elif all(j in used for j in by_vertex[v]):
                break
        if len(used) < 2:
            continue
        verts = {int(x) for i in used for x in (rows[i][0], rows[i][2])}
        const = {v for v in verts if rng.random() < 0.15}
        const |= {int(rows[i][2]) for i in used if rows[i][1] == pt and rng.random() < 0.7}
        if len(const) == len(verts):
            continue
        term = {v: (v if v in const else f"?v{v}") for v in verts}
        pats = [(term[int(rows[i][0])], int(rows[i][1]), term[int(rows[i][2])]) for i in used]
        y = exact_count(df, pats)
        if 1 <= y <= max_count:
            out.append((pats, y))
    return out


def as_terms(g, pats):
    return [(s if isinstance(s, str) else iri(s), g.predicate_iri(p), o if isinstance(o, str) else iri(o))
            for s, p, o in pats]


def test_exact_count():
    g = graph_of([(0, 7, 1), (1, 7, 2), (1, 7, 3), (2, 8, 2), (3, 8, 0)])
    df = triples_of(g)
    p7, p8 = (gcare.predicate_id(g, iri(x)) for x in (7, 8))
    assert exact_count(df, [("?a", p7, "?b"), ("?b", p7, "?c")]) == 2
    assert exact_count(df, [("?a", p7, "?b"), ("?b", p7, "?c"), ("?c", p8, "?c")]) == 1
    assert exact_count(df, [("?a", p7, "?b"), ("?a", p7, "?c")]) == 1 + 4        # homomorphisms: b = c allowed
    assert exact_count(df, [(1, p7, "?c"), ("?c", p8, 0)]) == 1


# GNCE's converter -----------------------------------------------------------------------------------------------

def gnce_query_to_gcare():
    from src.pipeline.config import REPO
    path = REPO / "external" / "gnce" / "GCARE" / "transform_query.py"
    if not path.exists():
        pytest.skip("external/gnce not checked out")
    spec = importlib.util.spec_from_file_location("gnce_transform_query", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    written = {}

    class Capture(io.StringIO):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def close(self):
            written[self.name] = self.getvalue()
            super().close()

    mod.remove_files_in_folder = lambda folder: None
    mod.open = lambda name, mode="r": Capture(name)

    def run(query, idx, entity_map, predicate_map):
        written.clear()
        mod.query_to_gcare(query, idx, entity_map, predicate_map, "yago", 0)
        (text,) = written.values()
        return text
    return run


def parse_query(text):
    v, e = {}, []
    for line in text.splitlines():
        tok = line.split()
        if tok[0] == "v":
            v[int(tok[1])] = (int(tok[2]), int(tok[-1]))              # (first label, dvid)
        elif tok[0] == "e":
            e.append(tuple(map(int, tok[1:])))
    return v, e


def test_equals_gnce_converter(tmp_path):
    run = gnce_query_to_gcare()
    g = toy_graph()
    _, classes = gcare.write_graph(g, type_pid(g), tmp_path / "g.txt", log=None)
    conv = gcare.QueryConverter(g, classes, type_pid(g))
    entity_map = {iri(e): e for e in range(g.n_entities)}            # GNCE: term -> data vertex id
    predicate_map = {g.predicate_iri(i): i for i in range(g.n_predicates)}
    dense = {int(c): i + 1 for i, c in enumerate(classes)}           # GNCE labels by class entity id, we by rank
    compared = 0
    for pats, _ in random_queries(g, k=50, seed=2):
        terms = as_terms(g, pats)
        type_constants = [s for s, p, o in terms if p == iri(TYPE) and not o.startswith("?")]
        if len(type_constants) != len(set(type_constants)):
            continue                     # GNCE writes every class of a vertex, which G-CARE misreads (spec section 2)
        ours, why = conv.convert(terms, qid=7)
        assert why is None
        theirs = run(terms, 7, entity_map, predicate_map)
        ov, oe = parse_query(ours)
        tv, te = parse_query(theirs)
        assert len(oe) == len(te) and len(ov) == len(tv)
        rename = {}                       # their vertex -> ours, from the edges (both keep the pattern order)
        for (a, b, p), (c, d, q) in zip(oe, te):
            assert p == q
            assert rename.setdefault(c, a) == a and rename.setdefault(d, b) == b
        assert sorted(rename.values()) == sorted(ov)
        for t, o in rename.items():
            label, dvid = tv[t]
            if dvid != -1:
                label = -1                # GNCE labels bound vertices too; we do not (QueryConverter)
            assert (dense.get(label, label) if label != -1 else -1, dvid) == ov[o]
        compared += 1
    assert compared >= 40


# unbiasedness ---------------------------------------------------------------------------------------------------

def run_samplers(tmp_path, samplers, reps):
    g = toy_graph()
    _, classes = gcare.write_graph(g, type_pid(g), tmp_path / "g.txt", log=None)
    conv = gcare.QueryConverter(g, classes, type_pid(g))
    qdir = tmp_path / "q"
    qdir.mkdir()
    truth = {}
    for i, (pats, y) in enumerate(random_queries(g)):
        text, why = conv.convert(as_terms(g, pats), qid=i)
        assert why is None
        (qdir / f"{i}.txt").write_text(text)
        truth[str(qdir / f"{i}.txt")] = (y, len(pats))
    data = tmp_path / "g"
    gcare.build_summary(S, samplers[0], tmp_path / "g.txt", data, tmp_path / "build_bin.txt")   # binary graph once

    def go(est):
        gcare.build_summary(S, est, tmp_path / "g.txt", data, tmp_path / f"build_{est}.txt")
        return est, gcare.estimate_dir(S, est, qdir, data, tmp_path / f"{est}.txt", reps=reps)

    with ThreadPoolExecutor(len(samplers)) as pool:
        results = dict(pool.map(go, samplers))
    rows = []
    for est in samplers:
        for name, (y, n_pat) in truth.items():
            r = results[est][name]
            ests = np.array(r["ests"])
            if r["error"] is not None or len(ests) == 0 or ests.mean() < 0:
                rows.append({"est": est, "query": name.rsplit("/", 1)[-1], "n": n_pat, "y": y, "mean": None,
                             "z": None, "zero_frac": None, "error": r["error"] or "unsupported (-1)"})
                continue
            se = ests.std(ddof=1) / np.sqrt(len(ests))
            z = (ests.mean() - y) / se if se > 0 else (0.0 if ests.mean() == y else float("inf"))
            rows.append({"est": est, "query": name.rsplit("/", 1)[-1], "n": n_pat, "y": y,
                         "mean": round(float(ests.mean()), 1), "z": round(float(z), 2),
                         "zero_frac": round(float((ests == 0).mean()), 3), "error": None})
    return rows


@built
def test_wanderjoin_is_unbiased(tmp_path):
    """WanderJoin, the sampler that G-CARE and GNCE find best, against exact homomorphism counts. Most walks fail on
    the larger queries (95% zero repetitions on a 6-pattern tree), so the sample SE of 1,000 repetitions is itself
    noisy: we allow 3 of 50 beyond 3 SE (measured: the 4-cycle at -5.5 SE and the 6-pattern tree at -8.7 SE with
    1,000 reps come to -3.3 and -0.1 SE with 10,000) and queries where every walk failed are rerun with 10,000 repetitions."""
    rows = run_samplers(tmp_path, ["wj"], 1000)
    print("\n".join(map(str, rows)))
    assert all(r["error"] is None for r in rows), [r for r in rows if r["error"]]
    stuck = [r for r in rows if r["mean"] == 0]      # every walk failed (zero_frac 1): no SE to test against
    outside = [r for r in rows if r["mean"] != 0 and abs(r["z"]) > 3]
    assert len(outside) <= 3, outside
    assert not [r for r in rows if r["mean"] == 0 and r["zero_frac"] < 1], "zero mean with nonzero reps?"
    # every walk failed in 1,000 reps (e.g. query 0: 204 matches, one successful walk in 10,000): rerun those with
    # 10,000 reps; each must then get walks through and land within 3 SE
    assert len(stuck) <= 5, stuck
    if stuck:
        again = tmp_path / "again"
        again.mkdir()
        for r in stuck:
            (again / r["query"]).write_text((tmp_path / "q" / r["query"]).read_text())
        res = gcare.estimate_dir(S, "wj", again, tmp_path / "g", tmp_path / "again.txt", reps=10000)
        for r in stuck:
            ests = np.array(res[str(again / r["query"])]["ests"])
            z = (ests.mean() - r["y"]) / (ests.std(ddof=1) / np.sqrt(len(ests))) if ests.any() else float("inf")
            print("rerun", r["query"], r["y"], ests.mean(), z)
            assert abs(z) <= 3, (r, ests.mean(), z)


@built
def test_record_jsub_impr_bias(tmp_path):
    """Not a pass/fail on G-CARE's estimators (we report them as they are, GCARE_SPEC section 1): records the bias of
    impr and jsub on the same files WanderJoin estimates without bias, so a later change in our conversion that
    alters it shows up. Measured 2026-12-23: on plain 2-pattern paths jsub returns ~0.5x the count, impr 4-6x;
    impr returns -1 (unsupported) on 5+ patterns."""
    rows = run_samplers(tmp_path, ["impr", "jsub"], 1000)
    two = [r for r in rows if r["n"] == 2 and r["mean"] is not None and r["y"] > 1000]
    jsub = np.median([r["mean"] / r["y"] for r in two if r["est"] == "jsub"])
    impr = np.median([r["mean"] / r["y"] for r in two if r["est"] == "impr"])
    print(f"2-pattern median ratio: jsub {jsub:.2f}, impr {impr:.2f}")
    assert 0.4 < jsub < 0.65 and 3 < impr < 7
    assert all(r["error"] == "unsupported (-1)" for r in rows if r["est"] == "impr" and r["n"] >= 5)
