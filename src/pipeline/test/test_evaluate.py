"""src.pipeline.evaluate: planners on demand (direct = rounds = search_ladder), stored estimates, the worker protocol, and
the executor against a local HTTP server that fails in every way QLever can."""
import json
import random
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.pipeline.evaluate import plan as planning
from src.pipeline.evaluate.estimates import MISSING_ROWS, Context, EstimateStore
from src.pipeline.evaluate.execute import CRASH, MEMORY, NATIVE, OK, TIMEOUT, Executor
from src.pipeline.evaluate.queries import Query, sample
from src.pipeline.evaluate.worker import Worker
from src.supervised_value_estimation.amortized_dp import search_ladder

PLANNERS = ["greedy", "beam-8", "dp"]


def random_query(n, rng, key):
    patterns, nv = [], 1
    for i in range(n):
        a = f"?v{rng.randrange(nv)}"
        if rng.random() < 0.6 or nv < 2:
            b, nv = f"?v{nv}", nv + 1
        else:
            b = f"?v{rng.randrange(nv)}"
        patterns.append(f"{a} <http://p/{i}> {b} .")
    return Query(key, patterns, [10 ** rng.uniform(1, 7) for _ in range(n)])


class Random:
    """Estimates that only depend on the query and the sub-query."""
    id = "random"

    def __init__(self):
        self.asked, self.calls = Counter(), 0

    def value(self, key, m):
        return 10 ** random.Random(f"{key} {m}").uniform(0, 8)

    def estimate(self, batch):
        self.calls += 1
        self.asked.update((k, m) for k, _, masks in batch for m in masks)
        return [[self.value(k, m) for m in masks] for k, _, masks in batch]


@pytest.fixture
def queries():
    planning.set_cost("yago")
    rng = random.Random(3)
    return [random_query(n, rng, f"q{i}") for i, n in enumerate([2, 3, 4, 5, 6, 7, 8, 9, 10] * 3)]


def by_key(records):
    return {r["key"]: r for r in records}


def test_direct_and_rounds_give_the_plans_of_the_search_ladder(tmp_path, queries):
    direct, rounds = Random(), Random()
    a = by_key(planning.plan_direct(queries, direct, EstimateStore(tmp_path / "a", "random"), PLANNERS, 60))
    b = by_key(planning.plan_rounds(queries, rounds, EstimateStore(tmp_path / "b", "random"), PLANNERS, 60, chunk=50))
    assert a == b and len(a) == len(queries)
    assert direct.asked == rounds.asked and max(direct.asked.values()) == 1        # nothing is asked twice
    assert {("dp" in r["tree"]) for r in a.values()} == {True, False}
    for q in queries:
        cards = {m: direct.value(q.key, m) for m in q.subqueries()}
        c = search_ladder.CardCtx(q.patterns, q.nb, q.sizes, cards, q.key)
        reference = search_ladder.ladder(c, [8], 10 ** 6, None)
        for name, tree in a[q.key]["tree"].items():
            assert tree == reference["tree"][name]
            assert a[q.key]["cost"][name] == pytest.approx(reference["cost"][name])
        if "dp" not in a[q.key]["tree"]:                         # a large query: only what the planners look at
            assert sum(k == q.key for k, _ in direct.asked) < len(cards)


def test_stored_estimates_are_reused_and_belong_to_one_model(tmp_path, queries):
    path = tmp_path / "estimates.jsonl"
    first = by_key(planning.plan_direct(queries, Random(), EstimateStore(path, "random"), PLANNERS, 60))
    with open(path, "a") as f:
        f.write('{"key": "q1", "ro')                              # killed while writing
    again = Random()
    assert by_key(planning.plan_direct(queries, again, EstimateStore(path, "random"), PLANNERS, 60)) == first
    assert again.calls == 0
    with pytest.raises(ValueError, match="holds estimates of random"):
        EstimateStore(path, "another model")


def test_missing_estimates_are_counted_and_single_patterns_stay_exact():
    q = random_query(3, random.Random(0), "q")
    m = q.subqueries()[0]
    c = Context(q, {m: None, 1: 5.0})
    assert c.P[m] == MISSING_ROWS and c.missing == {m} and c.P[1] == q.sizes[0]


def test_a_question_mark_in_a_literal_is_not_a_variable():
    q = Query("q", ['?a <http://p> "who ?b" .', "?a <http://p> ?c .", "?b <http://p> ?c ."], [1, 1, 1])
    assert q.nb == [0b010, 0b101, 0b010]


def test_sample_is_fixed_and_needs_the_counts(tmp_path):
    records = [{"query": f"SELECT * WHERE {{ ?a <http://p/{i}> ?b . ?b <http://p/x> ?c . }}"} for i in range(20)]
    (tmp_path / "a.json").write_text(json.dumps(records + records[:5]))
    counts = {f"?a <http://p/{i}> ?b .": i for i in range(20)} | {"?b <http://p/x> ?c .": 7}
    block = sample(tmp_path, 8, 7, counts)
    assert block == sample(tmp_path, 8, 7, counts) and len({r["key"] for r in block}) == 8
    assert all(r["sizes"] == [counts[p] for p in r["patterns"]] for r in block)
    with pytest.raises(KeyError, match="without a count"):
        sample(tmp_path, 8, 7, {})


WORKER = """
import sys
sys.path.insert(0, {repo!r})
from src.pipeline.evaluate.worker import serve
def load():
    print("loading, on stdout")
    def estimate(batch):
        print("noise on stdout")
        if batch[0][0] == "bad":
            raise ValueError("no such query")
        return [[None if m == 3 else m * 2 for m in masks] for _, _, masks in batch]
    return "model 1", estimate
serve(load)
"""


def test_worker_protocol(tmp_path):
    from src.pipeline.config import REPO
    script = tmp_path / "worker.py"
    script.write_text(WORKER.format(repo=str(REPO)))
    w = Worker([sys.executable, script])
    assert w.id == "model 1"
    assert w.estimate([("é", ["?a <p> ?b ."], [3, 5]), ("q", [], [6])]) == [[None, 10.0], [12.0]] and w.ms >= 0
    with pytest.raises(RuntimeError, match="no such query"):
        w.estimate([("bad", [], [1])])
    assert w.estimate([("q", [], [1])]) == [[2.0]]                 # an error does not end the worker
    w.close()


def test_time_query_adds_up():
    planning.set_cost("yago")

    class Slow(Random):
        ms = 5.0                                                   # as a worker reports it: without the protocol

        def estimate(self, batch):
            time.sleep(0.02)
            return super().estimate(batch)
    q = random_query(6, random.Random(1), "q")
    r = planning.time_query(q, Slow(), "greedy")
    assert 1 <= len(r["calls"]) <= 5 and r["estimate_ms"] == 5.0 * len(r["calls"])
    assert r["total_ms"] == pytest.approx(r["search_ms"] + r["estimate_ms"]) and r["search_ms"] < 20


# ------------------------------------------------------------------------------------------------------- execution
@pytest.fixture
def qlever():
    """Starts fake endpoints: qlever(behave) -> (url, texts run), behave(text) -> (status, body) or None to hang up."""
    servers = []

    def start(behave):
        ran = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                text = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
                if text.startswith("SELECT ?s WHERE"):
                    answer = 200, {"results": {"bindings": [{"s": {"type": "uri", "value": "http://x/s"}}]}}
                elif "?p ?o" in text:
                    answer = 200, {}
                else:
                    ran.append(text)
                    answer = behave(text)
                if answer is None:
                    self.close_connection = True
                    self.connection.close()
                    return
                body = json.dumps(answer[1]).encode()
                self.send_response(answer[0])
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}", ran
    yield start
    for s in servers:
        s.shutdown()


PATTERNS = ['?a <http://p> "日本" .', "?a <http://p> ?c ."]


def scan(text):
    return {"description": f"IndexScan PSO {text}", "status": "fully materialized", "result_rows": 50, "children": []}


def join(rows, *children, status="fully materialized"):
    return {"description": "Join on ?a", "status": status, "result_rows": rows, "total_time": 12, "children": children}


def answer(tree):
    return 200, {"runtimeInformation": {"query_execution_tree": tree, "meta": {"time_query_planning": 1}}}


def fine(text):
    return answer(join(7, scan("?a <http://p> <x>"), scan("?a <http://p> ?c")))


def test_failures_keep_their_reason(tmp_path, qlever):
    def behave(text):
        if "memory" in text:
            return 500, {"exception": "Tried to allocate 800 kB, but only 1 kB were available", "query": "timeout"}
        if "slow" in text:
            return 429, {"exception": "Operation timed out."}
        return None if "crash" in text else fine(text)
    url, ran = qlever(behave)
    ex = Executor(tmp_path / "exec.jsonl", [url], timeout_s=1, recover_s=1)
    plans = {k: ([p.replace("http://p", f"http://{k}") for p in PATTERNS], [NATIVE]) for k in
             ("ok", "memory", "slow", "crash")}
    assert ex.run(plans, log=lambda s: None) == []
    assert {k: ex.result(k, NATIVE) for k in plans} == {"ok": (12.0, OK), "memory": (1000.0, MEMORY),
                                                       "slow": (1000.0, TIMEOUT), "crash": (1000.0, CRASH)}
    assert sum("http://ok" in t for t in ran) == 3 and sum("http://slow" in t for t in ran) == 1
    assert any("日本" in t for t in ran)


def test_a_query_stays_on_its_endpoint_and_nothing_runs_twice(tmp_path, qlever):
    ends = [qlever(fine) for _ in range(3)]
    urls = [u for u, _ in ends]
    count = lambda: sum(len(ran) for _, ran in ends)
    plans = {f"q{i}": ([p.replace("http://p", f"http://p{i}/") for p in PATTERNS], [NATIVE, "[0, 1]"]) for i in range(30)}
    first = {k: (p, t[:1]) for k, (p, t) in plans.items()}
    assert Executor(tmp_path / "e", urls).run(first, log=lambda s: None) == [] and count() == 90
    assert Executor(tmp_path / "e", urls).run(plans, log=lambda s: None) == [] and count() == 180
    ex = Executor(tmp_path / "e", urls)
    assert ex.run(plans, log=lambda s: None) == [] and count() == 180
    for i in range(30):
        assert sum(any(f"http://p{i}/" in t for t in ran) for _, ran in ends) == 1
    assert len(ex.noise(floor_ms=1)) == 60


def test_a_dead_endpoint_hands_its_queries_over(tmp_path, qlever):
    url, ran = qlever(fine)
    dead = "http://127.0.0.1:9"
    plans = {f"q{i}": (PATTERNS, [NATIVE]) for i in range(5)}
    ex = Executor(tmp_path / "e", [dead, url], recover_s=1)
    assert ex.run(plans, log=lambda s: None) == [] and len(ran) == 15
    assert set(ex.home.values()) == {url}
    alone = Executor(tmp_path / "f", [dead], recover_s=1)
    assert sorted(alone.run(plans, log=lambda s: None)) == sorted(plans)              # reported, not recorded
    assert not (tmp_path / "f").exists()


THREE = ["?a <http://p1> ?b .", "?a <http://p2> ?c .", "?a <http://p3> ?d ."]
SCANS = [scan(p[:-2]) for p in THREE]


def test_a_plan_found_twice_runs_once_and_keeps_its_join_sizes(tmp_path, qlever):
    url, ran = qlever(lambda text: answer(join(5, join(40, SCANS[0], SCANS[1]), SCANS[2])))
    tree = search_ladder.canon(((0, 1), 2))
    assert tree == search_ladder.canon((2, (1, 0)))                                # the same plan of another planner
    Executor(tmp_path / "e", [url]).run({"q": (THREE, [NATIVE, tree, tree])}, log=lambda s: None)
    ex = Executor(tmp_path / "e", [])                                                    # from disk, without an endpoint
    assert len(ran) == 6 and ex.cout("q", tree) == ex.cout("q", NATIVE) == 45
    assert ex.runs["q"][tree][0]["rows"] == {0b011: 40, 0b111: 5} and ex.result("q", tree) == (12.0, OK)


def test_a_skipped_join_leaves_the_total_unknown(tmp_path, qlever):
    url, _ = qlever(lambda text: answer(join(0, join(None, SCANS[0], SCANS[1], status="optimized out"), SCANS[2])))
    ex = Executor(tmp_path / "e", [url])
    ex.run({"q": (THREE, ["[[0, 1], 2]"])}, log=lambda s: None)
    assert ex.cout("q", "[[0, 1], 2]") is None and ex.result("q", "[[0, 1], 2]") == (12.0, OK)


def test_no_repeat_after_a_timeout_in_a_later_run(tmp_path, qlever):
    n = []

    def behave(text):
        n.append(text)
        return fine(text) if len(n) == 1 else (429, {"exception": "Operation timed out."})
    url, ran = qlever(behave)
    Executor(tmp_path / "e", [url]).run({"q": (PATTERNS, [NATIVE])}, log=lambda s: None)
    Executor(tmp_path / "e", [url]).run({"q": (PATTERNS, [NATIVE])}, log=lambda s: None)
    assert len(ran) == 2


def every_tree(q, m):
    if not m & (m - 1):
        return [m.bit_length() - 1]
    ok = {1 << i for i in range(q.n)} | set(q.subqueries())
    parts = [a for a in range(1, m) if a & m == a and a < m ^ a and a in ok and m ^ a in ok]
    return [(x, y) for a in parts for x in every_tree(q, a) for y in every_tree(q, m ^ a)]


def test_p_error_against_every_plan():
    from src.pipeline.evaluate.quality import best_cout, p_error, plan_cout
    for seed in range(30):
        q = random_query(2 + seed % 4, random.Random(seed), f"q{seed}")
        counts = {m: random.Random(f"{seed} {m}").choice([0, 3, 50, 1000, 10 ** 5]) for m in q.subqueries()}
        costs = {search_ladder.canon(t): plan_cout(search_ladder.canon(t), counts) for t in every_tree(q, q.full)}
        assert best_cout(q, counts) == (min(costs.values()), 0)
        assert min(p_error(c, min(costs.values())) for c in costs.values()) == 1.0
    q = Query("q", THREE, [1, 1, 1])
    counts = {0b011: 10, 0b101: None, 0b110: 100, 0b111: 5}
    assert best_cout(q, counts) == (15.0, 1)
    assert plan_cout("[[0, 2], 1]", counts) is None and plan_cout("[[0, 2], 1]", counts, executed=45) == 45
    assert best_cout(q, {0b011: 10}) is None
