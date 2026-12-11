"""plan_counting: one forced execution -> every join's size from the runtime tree; per-query timeouts."""
from src.supervised_value_estimation.amortized_dp.online import plan_counting as pc

PATTERNS = ["?a <http://x/p> ?b .", "?b <http://x/q> ?c .", "?c <http://x/r> ?d ."]
TREE = ((0, 1), 2)                                      # joins 0b011, then 0b111


def _scan(i):
    return {"description": f"IndexScan PSO {PATTERNS[i][:-2]}", "status": "fully materialized completed",
            "result_rows": 10, "children": []}


def _join(children, rows, status="fully materialized completed"):
    return {"description": "Join on ?b", "status": status, "result_rows": rows, "total_time": 3, "children": children}


class _Response:
    def __init__(self, body, status=200, text=""):
        self.body, self.status_code, self.text = body, status, text

    def json(self):
        return self.body

    def raise_for_status(self):
        pass


class _Session:
    """Answers the eviction lookup and the dummy; the plan with a fixed runtime tree and status."""

    def __init__(self, tree, status=200, text=""):
        self.tree, self.status, self.text, self.posts = tree, status, text, []

    def post(self, endpoint, params=None, headers=None, data=None, timeout=None):
        self.posts.append((data, params))
        if data.startswith("SELECT ?s WHERE"):
            return _Response({"results": {"bindings": [{"s": {"type": "uri", "value": "http://x/s1"}}]}})
        if "?p ?o" in data:
            return _Response({})
        return _Response({"runtimeInformation": {"query_execution_tree": self.tree}}, self.status, self.text)


def test_one_execution_reads_every_join():
    tree = {"description": "GroupBy (implicit)", "status": "fully materialized completed", "result_rows": 1,
            "children": [_join([_join([_scan(0), _scan(1)], 7, "lazily materialized completed"), _scan(2)], 40)]}
    session = _Session(tree)
    task = pc.PlanTask(TREE, PATTERNS, timeout_s=4.2)
    out = pc.PlanTask.run(task, session, "http://e", 60)
    assert out["ok"] and out["rows"] == {0b011: 7, 0b111: 40} and out["timeout_s"] == 5 and out["error"] is None
    plan_post = session.posts[-1]
    assert plan_post[0].startswith("SELECT (COUNT(*) AS ?count) WHERE") and plan_post[1] == {"timeout": "5s"}
    assert "?p ?o" in session.posts[-2][0]                # the eviction dummy right before it


def test_a_failed_execution_keeps_only_completed_joins():
    tree = _join([_join([_scan(0), _scan(1)], 7), _join([], 0, "lazily materialized in progress")], 999,
                 "lazily materialized")
    tree["children"][1] = _scan(2)
    tree["status"] = "lazily materialized"                # cut off by the failure: not completed
    out = pc.PlanTask(TREE, PATTERNS).run(_Session(tree, 500, "Tried to allocate 800 kB"), "http://e", 30)
    assert not out["ok"] and out["error"] == "memory" and out["rows"] == {0b011: 7}


def test_merge_plan_result():
    task = pc.PlanTask(TREE, PATTERNS)
    table = {0b011: None}
    assert pc.merge_plan_result(table, task, {"ok": True, "rows": {0b011: 7}}) == [0b111]   # optimized out
    assert table == {0b011: 7}
    table = {}
    assert pc.merge_plan_result(table, task, {"ok": False, "rows": {0b011: 7}}) == [0b111]  # unfinished: fallback
    assert table == {0b011: 7}
    table = {0b111: 12}
    assert pc.merge_plan_result(table, task, None) == [0b011]                                # nothing known overwritten
    assert table == {0b111: 12}
    table = {0b011: None, 0b111: None}
    assert pc.merge_plan_result(table, task, {"ok": True, "rows": {0b011: 7, 0b111: 40}}) == []
    assert table == {0b011: 7, 0b111: 40}                 # a later success replaces failures
    table = {0b011: None}
    assert pc.merge_plan_result(table, task, {"ok": False, "rows": {}}) == [0b111]          # failed both ways: kept


def test_timeouts_tighten_only_on_success():
    t = pc.QueryTimeouts(60, min_s=1, multiplier=3)
    assert t.timeout("q") == 60
    t.update("q", 0.1, False)
    assert t.timeout("q") == 60                           # a failure never tightens
    t.update("q", 5.0, True)
    assert t.timeout("q") == 15
    t.update("q", 9.0, True)
    assert t.timeout("q") == 15                           # the fastest success counts
    t.update("q", 0.1, True)
    assert t.timeout("q") == 1                            # floor
    t.update("r", 30.0, True)
    assert t.timeout("r") == 60                           # cap
