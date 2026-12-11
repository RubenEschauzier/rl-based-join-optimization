"""Stage 3: the external_test step (PIPELINE_SPEC section 12): WDBench parsing and filter, counts, resume."""
import http.server
import json
import threading
from pathlib import Path

import pytest
import yaml

from src.pipeline import external_test, prepare
from src.pipeline.config import REPO, load_config
from src.pipeline.runner import Runner, StepFailed

WDBENCH = REPO / "external/wdbench/Queries/multiple_bgps.txt"

# ten lines of WDBench's multiple_bgps.txt (ids 1, 4, 8, 13, 16, 17, 107, 670, 671, 674)
TEN = [
    '1,<http://www.wikidata.org/entity/Q8337> <http://www.wikidata.org/prop/direct/P50> ?x1 . <http://www.wikidata.org/entity/Q8337> <http://www.wikidata.org/prop/direct/P674> ?x2 . ',
    '4,?x1 <http://www.wikidata.org/prop/direct/P1010> ?x2 . ?x3 <http://www.wikidata.org/prop/direct/P18> ?x4 . ',
    '8,?x1 <http://www.wikidata.org/prop/direct/P102> ?x2 . ?x1 <http://www.wikidata.org/prop/direct/P19> ?x3 . ?x4 <http://www.wikidata.org/prop/direct/P27> <http://www.wikidata.org/entity/Q30> . ?x1 <http://www.wikidata.org/prop/direct/P27> <http://www.wikidata.org/entity/Q30> . ',
    '13,?x1 <http://www.wikidata.org/prop/direct/P105> <http://www.wikidata.org/entity/Q7432> . ?x1 <http://www.wikidata.org/prop/direct/P1843> ?x2 . ?x1 <http://www.wikidata.org/prop/direct/P627> ?x3 . ',
    '16,?x1 <http://www.wikidata.org/prop/direct/P105> <http://www.wikidata.org/entity/Q7432> . ?x2 <http://www.wikidata.org/prop/direct/P171> ?x3 . ?x2 <http://www.wikidata.org/prop/direct/P1843> ?x4 . ?x2 <http://www.wikidata.org/prop/direct/P225> ?x5 . ?x1 <http://www.wikidata.org/prop/direct/P31> <http://www.wikidata.org/entity/Q16521> . ',
    '17,?x1 <http://www.wikidata.org/prop/direct/P105> ?x2 . ?x3 <http://www.wikidata.org/prop/direct/P105> ?x4 . ?x1 <http://www.wikidata.org/prop/direct/P171> ?x3 . ?x1 <http://www.wikidata.org/prop/direct/P31> <http://www.wikidata.org/entity/Q16521> . ?x3 <http://www.wikidata.org/prop/direct/P31> <http://www.wikidata.org/entity/Q16521> . ?x4 <http://www.wikidata.org/prop/direct/P361> ?x2 . ',
    '107,?x1 <http://www.wikidata.org/prop/direct/P106> <http://www.wikidata.org/entity/Q593644> . ?x1 <http://www.wikidata.org/prop/direct/P18> ?x2 . ?x1 <http://www.wikidata.org/prop/direct/P19> ?x3 . ?x1 <http://www.wikidata.org/prop/direct/P21> <http://www.wikidata.org/entity/Q6581072> . ?x1 <http://www.wikidata.org/prop/direct/P31> <http://www.wikidata.org/entity/Q5> . ?x1 <http://www.wikidata.org/prop/direct/P569> ?x4 . ?x5 <http://www.wikidata.org/prop/direct/P625> ?x6 . ',
    '670,?x1 ?x2 <http://www.wikidata.org/entity/Q11631> . ?x1 <http://www.wikidata.org/prop/direct/P18> ?x3 . ?x1 <http://www.wikidata.org/prop/direct/P569> ?x4 . ?x5 <http://www.wikidata.org/prop/direct/P625> ?x6 . ',
    '671,?x1 ?x2 <http://www.wikidata.org/entity/Q155223> . ?x1 <http://www.wikidata.org/prop/direct/P569> ?x3 . ?x4 <http://www.wikidata.org/prop/direct/P625> ?x5 . ',
    '674,?x1 ?x2 <http://www.wikidata.org/entity/Q187432> . ?x1 ?x2 <http://www.wikidata.org/entity/Q899523> . ',
]
N_PATTERNS = {"1": 2, "4": 2, "8": 4, "13": 3, "16": 5, "17": 6, "107": 7, "670": 4, "671": 3, "674": 2}
VARIABLE_PREDICATE = {"670", "671", "674"}
WD = "http://www.wikidata.org/"


def _ten(tmp_path):
    path = tmp_path / "ten.txt"
    path.write_text("\n".join(TEN) + "\n")
    return path


def test_ten_wdbench_lines(tmp_path):
    queries = external_test.read_source(_ten(tmp_path))
    assert {qid: len(p) for qid, p in queries} == N_PATTERNS
    assert all(len(t) == 3 for _, p in queries for t in p)
    kept, dropped = external_test.select(queries, {"min_patterns": 3, "drop_variable_predicates": True})
    assert [qid for qid, _ in kept] == ["8", "13", "16", "17", "107"]
    assert dropped == {"too_few_patterns": 3, "variable_predicate": 2}      # 674 has 2 patterns: dropped for that
    kept_all, _ = external_test.select(queries, {"min_patterns": 3, "drop_variable_predicates": False})
    assert [qid for qid, _ in kept_all] == ["8", "13", "16", "17", "107", "670", "671"]

    record = external_test.to_record("wd", *kept[0])                     # id 8
    assert record["triples"][2] == ["?x4", f"<{WD}prop/direct/P27>", f"<{WD}entity/Q30>", "."]
    assert record["query"] == ("SELECT * WHERE { " + TEN[2].split(",", 1)[1].strip() + " }")
    assert record["x"] == sorted({f"{WD}prop/direct/P102", f"{WD}prop/direct/P19", f"{WD}prop/direct/P27",
                                  f"{WD}entity/Q30"})                    # IRIs kept, no example.com ids
    assert record["generation"]["n_patterns"] == 4 and record["external_id"] == "8"
    assert "example.com" not in json.dumps([external_test.to_record("wd", *q) for q in kept])


def test_bad_lines_are_refused(tmp_path):
    for line in ["no id here", "3,?a <p> .", "3,?a <p> ?b ?c ."]:
        (tmp_path / "bad.txt").write_text(line + "\n")
        with pytest.raises(external_test.SourceFormatError):
            external_test.read_source(tmp_path / "bad.txt")


@pytest.mark.skipif(not WDBENCH.exists(), reason="external/wdbench submodule not checked out")
def test_real_wdbench_file():
    queries = external_test.read_source(WDBENCH)
    assert len(queries) == 681
    three_plus, _ = external_test.select(queries, {"min_patterns": 3, "drop_variable_predicates": False})
    kept, dropped = external_test.select(queries, {"min_patterns": 3, "drop_variable_predicates": True})

    def sizes(qs):
        out = {}
        for _, p in qs:
            out[min(len(p), 6)] = out.get(min(len(p), 6), 0) + 1
        return dict(sorted(out.items()))
    # 321 queries have 3 or more patterns (3: 162, 4: 82, 5: 49, 6+: 28); 7 of them have a
    # variable predicate (3: 3, 4: 4), so the filter of the WDBench config keeps 314
    assert len(three_plus) == 321 and sizes(three_plus) == {3: 162, 4: 82, 5: 49, 6: 28}
    assert len(kept) == 314 and sizes(kept) == {3: 159, 4: 78, 5: 49, 6: 28}
    assert dropped == {"too_few_patterns": 360, "variable_predicate": 7}


class FakeQLever:
    """A QLever stand-in: COUNT(*) is the number of patterns, a query with `slow` in it times out (HTTP 429)."""

    def __init__(self, slow="Q30"):
        self.requests, fake = [], self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                query = self.rfile.read(int(self.headers["Content-Length"])).decode()
                fake.requests.append(query)
                if slow in query:
                    self.send_response(429)
                    self.end_headers()
                    self.wfile.write(b"Operation timed out")
                    return
                body = json.dumps({"results": {"bindings": [{"count": {"value": str(query.count(" ."))}}]}})
                self.send_response(200)
                self.send_header("Content-Type", "application/sparql-results+json")
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def qlever():
    q = FakeQLever()
    yield q
    q.close()


def _cfg(tmp_path, source, endpoints, **test):
    cfg = {"dataset": "toy", "root": str(tmp_path / "root"), "methods": ["qlever"],
           "graph": {"endpoints": endpoints},
           "external_test": [{"name": "wd", "source": str(source), "min_patterns": 3, **test}]}
    path = tmp_path / "toy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_step_counts_flags_and_resumes(tmp_path, qlever):
    path = _cfg(tmp_path, _ten(tmp_path), [qlever.url], count_timeout_s=5)
    runner = Runner(load_config(path), prepare.build_registry(), echo=False)
    runner._run_step(runner.registry["external_test"], "test")
    root = tmp_path / "root"
    assert sorted(p.name for p in (root / "external_test" / "wd").iterdir()) == ["queries.json"]   # stats reads all
    records = json.loads((root / "external_test" / "wd" / "queries.json").read_text())
    by_id = {r["external_id"]: r for r in records}
    assert list(by_id) == ["8", "13", "16", "17", "107"]
    assert by_id["8"]["y"] is None and by_id["8"]["count_failure"] == "timeout"       # Q30 -> 429: flagged, kept
    assert all(by_id[q]["y"] == N_PATTERNS[q] and "count_failure" not in by_id[q] for q in ["13", "16", "17", "107"])
    assert qlever.requests[0].startswith("SELECT (COUNT(*) AS ?count) WHERE { ")
    summary = json.loads((root / "external_test" / "wd.summary.json").read_text())
    assert summary["kept"] == 5 and summary["flagged"] == {"timeout": 1} and summary["patterns"] == {
        "3": 1, "4": 1, "5": 1, "6": 1, "7": 1}

    # a rerun of the step reuses every count; a longer timeout recounts only the flagged query
    n = len(qlever.requests)
    runner._run_step(runner.registry["external_test"], "test")
    assert len(qlever.requests) == n
    path = _cfg(tmp_path, tmp_path / "ten.txt", [qlever.url], count_timeout_s=10)
    runner = Runner(load_config(path), prepare.build_registry(), echo=False)
    runner._run_step(runner.registry["external_test"], "test")
    assert len(qlever.requests) == n + 1 and "Q30" in qlever.requests[-1]


def test_endpoint_down_fails_and_keeps_counts(tmp_path, qlever):
    path = _cfg(tmp_path, _ten(tmp_path), [qlever.url, "http://127.0.0.1:9"], count_timeout_s=5)
    runner = Runner(load_config(path), prepare.build_registry(), echo=False)
    with pytest.raises(StepFailed, match="counting stopped"):
        runner._run_step(runner.registry["external_test"], "test")
    counts = (tmp_path / "root" / "external_test" / "wd.counts.jsonl").read_text().splitlines()
    assert not (tmp_path / "root" / ".done" / "external_test").exists()
    # the live endpoint went on until the dead one was found; the rest is counted on a rerun with one endpoint
    path = _cfg(tmp_path, tmp_path / "ten.txt", [qlever.url], count_timeout_s=5)
    runner = Runner(load_config(path), prepare.build_registry(), echo=False)
    n = len(qlever.requests)
    runner._run_step(runner.registry["external_test"], "test")
    assert len(qlever.requests) - n == 5 - len(counts)


def test_marker_reruns_on_source_change(tmp_path, qlever):
    """Through Runner.run: a rerun does nothing; a changed query file reruns external_test."""
    from src.pipeline.steps import Registry
    source = _ten(tmp_path)
    path = _cfg(tmp_path, source, [qlever.url], count_timeout_s=5)
    reg = Registry()
    reg.add(prepare.build_registry()["external_test"])
    cfg = load_config(path)
    assert Runner(cfg, reg, echo=False).run() == ["external_test"]
    assert Runner(cfg, reg, echo=False).run() == []
    source.write_text("\n".join(TEN[:4]) + "\n")                        # ids 1, 4, 8, 13: two kept
    assert Runner(cfg, reg, echo=False).run() == ["external_test"]
    records = json.loads((tmp_path / "root" / "external_test" / "wd" / "queries.json").read_text())
    assert [r["external_id"] for r in records] == ["8", "13"]
