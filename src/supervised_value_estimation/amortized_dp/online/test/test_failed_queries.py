from types import SimpleNamespace

from src.supervised_value_estimation.amortized_dp.online import failed_queries as fq

PATTERNS = ["?a <p> ?b .", "?b <q> ?c .", "?c <r> ?d ."]
LEFT, RIGHT = ((0, 1), 2), (0, (1, 2))                # joins 0b011 then 0b111; 0b110 then 0b111


def test_new_query_split():
    assert fq.new_query_split(100, 0.25) == (75, 25)
    assert fq.new_query_split(3, 0.25) == (2, 1)
    assert fq.new_query_split(10, 0.0) == (10, 0) and fq.new_query_split(10, 1.0) == (0, 10)


def test_all_plans_failed_ignores_the_whole_query():
    counts = {0b011: None, 0b110: 5, 0b111: None}     # the root failed: shared by every plan, not a failure
    assert not fq.all_plans_failed(3, [LEFT, RIGHT], counts)
    assert fq.all_plans_failed(3, [LEFT], counts)
    assert fq.all_plans_failed(3, [LEFT, RIGHT], {0b011: None, 0b111: 9})     # 0b110 never counted
    assert not fq.all_plans_failed(3, [], counts)


def test_retirement_after_k_failed_executions():
    r = fq.Retirement(3)
    failed, fine = {0b011: None, 0b110: None}, {0b011: 4, 0b110: None}
    assert [r.update("q", 3, [LEFT, RIGHT], failed) for _ in range(2)] == [False, False]
    assert not r.update("q", 3, [LEFT], fine) and "q" not in r       # a counted plan: no strike
    assert r.update("q", 3, [LEFT, RIGHT], failed) and "q" in r      # the third failed execution (not consecutive)
    assert not r.update("q", 3, [LEFT], failed)                       # retired once
    off = fq.Retirement(0)
    assert not any(off.update("q", 3, [LEFT], failed) for _ in range(5)) and "q" not in off


def test_forced_tasks_count_each_distinct_plan_once():
    q = SimpleNamespace(key="k", patterns=PATTERNS)
    plans = {"k": {"value beam-8": LEFT, "GNCE beam-8": ((1, 0), 2), "est beam-8": RIGHT}}
    tasks = fq.forced_tasks([q], plans, ["value beam-8", "GNCE beam-8", "est beam-8"], {})
    assert len(tasks) == 2                             # LEFT and its mirror are one canonical plan
    sparql = dict(tasks)[("k", fq.plan_id(LEFT))]
    assert sparql.startswith("SELECT (COUNT(*) AS ?count) WHERE") and sparql.count("{") == 6
    known = {("k", fq.plan_id(LEFT)): 7}
    assert [t for t, _ in fq.forced_tasks([q], plans, ["value beam-8", "est beam-8"], known)] == [("k", fq.plan_id(RIGHT))]


def test_saved_summary_against_the_reference():
    qs = [SimpleNamespace(key=k, patterns=PATTERNS) for k in ("a", "b", "c")]
    plans = {k: {"value beam-8": LEFT, "GNCE beam-8": RIGHT} for k in "abc"}
    known = {("a", fq.plan_id(LEFT)): 1, ("a", fq.plan_id(RIGHT)): 1, ("b", fq.plan_id(LEFT)): 2,
             ("b", fq.plan_id(RIGHT)): None, ("c", fq.plan_id(LEFT)): None, ("c", fq.plan_id(RIGHT)): 3}
    out = fq.saved_summary(qs, plans, ["value beam-8", "GNCE beam-8"], known, "GNCE beam-8")
    assert out["value beam-8"] == {"saved": 2, "of": 3, "both": 1, "only_this": 1, "only_reference": 1}
    assert out["GNCE beam-8"] == {"saved": 2, "of": 3}
