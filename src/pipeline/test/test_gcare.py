"""G1 tests for the gcare adapter (src/pipeline/methods/gcare.py, paper/GCARE_SPEC.md section 8).

- parse_results on hand-written G-CARE output: successes, a timeout, a signal, all repetitions failed;
- with the patched binaries (skipped when not built: `python -m src.pipeline.methods.gcare setup`):
  - their bundled toy graph and query run for the five estimators and parse; SumRDF is exact there (1);
  - gcare-timeout.patch: a 5 ms timeout makes a ~40 ms SumRDF repetition fail as a timeout, the default does not;
  - gcare-private-shm.patch: two processes at once on queries with counts 1 and 4 each get their own estimates
    (unpatched, both returned the same mixed vector of 1s and 4s).
"""
import random
import subprocess
import threading

import numpy as np
import pytest

from src.pipeline.methods import gcare

S = gcare.settings({})
built = pytest.mark.skipif(not gcare.is_built(S), reason="G-CARE not built (python -m src.pipeline.methods.gcare setup)")
TOY = gcare.home(S) / "src" / "data"
FIVE = ["cset", "sumrdf", "impr", "wj", "jsub"]


def test_parse_results(tmp_path):
    out = tmp_path / "r.txt"
    out.write_text("q/a b.txt 2.5 0.1 0.25\n"
                   "2 2 3\n"
                   "q/empty.txt nan nan nan\n"
                   "0\n")
    (tmp_path / "r.txt.err").write_text("q/slow.txt error with code 1\n"
                                        "q/crash.txt error with the signal 6\n")
    r = gcare.parse_results(out)
    assert r["q/a b.txt"] == {"est": 2.5, "time_ms": 0.1, "var": 0.25, "ests": [2.0, 3.0], "error": None}
    assert r["q/empty.txt"]["est"] is None and r["q/empty.txt"]["ests"] == []
    assert r["q/slow.txt"]["error"] == "timeout" and r["q/slow.txt"]["est"] is None
    assert r["q/crash.txt"]["error"] == "the signal 6"


def test_parse_results_count_mismatch(tmp_path):
    out = tmp_path / "r.txt"
    out.write_text("q/a.txt 2.5 0.1 0.25\n3 2 3\n")
    with pytest.raises(ValueError):
        gcare.parse_results(out)


def _build(tmp_path, estimator, graph_txt, name="g"):
    data = tmp_path / name
    gcare.build_summary(S, estimator, graph_txt, data, tmp_path / f"build_{estimator}.txt")
    return data


@built
@pytest.mark.parametrize("estimator", FIVE)
def test_toy_runs(tmp_path, estimator):
    data = _build(tmp_path, estimator, TOY / "dataset" / "toy" / "toy.txt", "toy")
    r = gcare.estimate_dir(S, estimator, TOY / "queryset" / "toy", data, tmp_path / "out.txt")
    (res,) = r.values()
    assert res["error"] is None
    assert len(res["ests"]) == gcare.reps_for(S, estimator)
    assert res["est"] is not None and res["est"] >= 0
    if estimator == "sumrdf":
        assert res["est"] == 1                 # the toy query's only match is the path 2 -> 1 -> 0


def _random_graph(path, n=20000, m=200000, labels=3, seed=0):
    rng = random.Random(seed)
    with open(path, "w") as f:
        f.write("t # 1\n")
        f.writelines(f"v {v} 0\n" for v in range(n))
        f.writelines(f"e {rng.randrange(n)} {rng.randrange(n)} {rng.randrange(labels)}\n" for _ in range(m))


@built
def test_timeout(tmp_path):
    _random_graph(tmp_path / "g.txt")
    data = _build(tmp_path, "sumrdf", tmp_path / "g.txt")
    q = tmp_path / "q"
    q.mkdir()
    (q / "p4.txt").write_text("t # s 1\n" + "".join(f"v {i} -1 -1\n" for i in range(5)) +
                              "e 0 1 0\ne 1 2 1\ne 2 3 2\ne 3 4 0\n")
    ok = gcare.estimate_dir(S, "sumrdf", q, data, tmp_path / "ok.txt")
    assert ok[str(q / "p4.txt")]["error"] is None
    assert ok[str(q / "p4.txt")]["time_ms"] > 5        # else the timeout below proves nothing
    slow = gcare.estimate_dir(S, "sumrdf", q, data, tmp_path / "slow.txt", timeout_ms=5)
    assert slow[str(q / "p4.txt")]["error"] == "timeout"


@built
def test_concurrent_runs_keep_their_estimates(tmp_path):
    data = _build(tmp_path, "sumrdf", TOY / "dataset" / "toy" / "toy.txt", "toy")
    qa, qb = tmp_path / "qa", tmp_path / "qb"
    qa.mkdir(), qb.mkdir()
    (qa / "a.txt").write_text((TOY / "queryset" / "toy" / "toy.txt").read_text())   # count 1
    (qb / "b.txt").write_text("t # s 2\nv 0 0 -1\nv 1 0 -1\ne 0 1 0\n")             # every edge: 4
    results = {}

    def go(name, qdir):
        results[name] = gcare.estimate_dir(S, "sumrdf", qdir, data, tmp_path / f"{name}.txt", reps=200)

    threads = [threading.Thread(target=go, args=a) for a in (("a", qa), ("b", qb))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results["a"][str(qa / "a.txt")]["ests"] == [1.0] * 200
    assert results["b"][str(qb / "b.txt")]["ests"] == [4.0] * 200


def test_constants_escaped_in_the_dump():
    """The dump writes é as \\u00E9, the queries as é: the constant is found in both forms."""
    import types
    from src.random_query_generation.statistics_based_generation.graph import Terms
    terms = ['"G\\u00E9rard"', '"plain"', '"\\U0001F6B9"', '"raw é"']
    data = [t.encode() for t in terms]
    offsets = np.concatenate([[0], np.cumsum([len(t) for t in data])])
    graph = types.SimpleNamespace(entity_terms=Terms(np.frombuffer(b"".join(data), np.uint8), offsets),
                                  n_predicates=1, predicate_iri=lambda i: "<p>")
    conv = gcare.QueryConverter(graph, [], None)
    asked = ['"Gérard"', '"plain"', '"\U0001F6B9"', '"raw é"', '"G\\u00E9rard"', '"é"']
    conv.prepare(asked)
    assert [conv.entity(t) for t in asked] == [0, 1, 2, 3, 0, None]
