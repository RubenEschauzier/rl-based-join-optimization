from src.supervised_value_estimation.amortized_dp.online.count_memo import CountMemo

P = ["?a <p> ?b .", "?b <q> ?c .", "?c <r> ?d ."]


def test_successful_counts_survive_a_new_run(tmp_path):
    path = tmp_path / "memo.pkl"
    run1 = CountMemo(path)
    assert run1.known("q1", P) == {}
    run1.save({"q1": {0b011: 10, 0b110: None, 0b111: 0}})          # None: failed / timed out, not kept
    run2 = CountMemo(path)
    assert run2.known("q1", P) == {0b011: 10, 0b111: 0} and len(run2) == 2


def test_other_pattern_order_is_not_taken_and_replaces_the_entry(tmp_path):
    path = tmp_path / "memo.pkl"
    run1 = CountMemo(path)
    run1.known("q1", P)
    run1.save({"q1": {0b011: 10}})
    run2 = CountMemo(path)
    assert run2.known("q1", P[::-1]) == {}
    run2.save({"q1": {0b001: 5}})
    assert CountMemo(path).known("q1", P[::-1]) == {0b001: 5} and CountMemo(path).known("q1", P) == {}


def test_saves_of_two_runs_merge(tmp_path):
    path = tmp_path / "memo.pkl"
    a, b = CountMemo(path), CountMemo(path)
    a.known("q1", P)
    b.known("q1", P)
    b.known("q2", P)
    a.save({"q1": {0b011: 10}})
    b.save({"q1": {0b110: 7}, "q2": {0b001: 3}})                   # b loaded before a saved: still merged
    memo = CountMemo(path)
    assert memo.known("q1", P) == {0b011: 10, 0b110: 7} and memo.known("q2", P) == {0b001: 3}


def test_only_queries_seen_this_run_are_saved(tmp_path):
    path = tmp_path / "memo.pkl"
    memo = CountMemo(path)
    memo.known("q1", P)
    memo.save({"q1": {0b011: 10}, "unseen": {0b001: 1}})
    assert set(CountMemo(path).table) == {"q1"}
