"""src.pipeline.evaluate.gnce and fice_estimates: the parts that need neither method's environment."""
from pathlib import Path

import pytest

from src.pipeline.evaluate import fice_estimates, gnce

PATTERNS = ['?x <p> <a> .', '<a> ?q "two words"@en .', '?x <p> ?y .']


def test_split_pattern():
    assert gnce.split_pattern(PATTERNS[1]) == ["<a>", "?q", '"two words"@en', "."]
    assert fice_estimates.split_pattern(PATTERNS[1]) == ["<a>", "?q", '"two words"@en']


def test_constants():
    assert fice_estimates.constants(PATTERNS) == (["<a>", '"two words"@en'], ["<p>"])


def test_look_up_finds_the_graphs_spelling(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(fice_estimates.__file__).resolve().parent.parent))
    ids = {"<a>": 0, '"caf\\u00E9"': 1, '"th\u00e9"': 2}
    assert fice_estimates.look_up(["<a>", '"caf\u00e9"', '"th\u00e9"', "<b>", '"\u00fc"'], ids) == {
        "<a>": "<a>", '"caf\u00e9"': '"caf\\u00E9"', '"th\u00e9"': '"th\u00e9"'}


def test_a_constant_without_a_vector_is_an_error():
    fice = object.__new__(fice_estimates.Fice)
    fice.encoded = {"<a>", "<p>"}
    with pytest.raises(KeyError, match="two words"):
        fice.estimate([("q", PATTERNS, [1])])


def test_node_batches_hold_the_terms_of_a_training_batch():
    queries = [PATTERNS, ["?x <p> <b> ."], ["?x ?p ?y ."], ["<a> <q> <c> ."]]
    entities, relations = {"<a>": 0, "<b>": 1, "<c>": 2}, {"<p>": 10, "<q>": 11}     # the literal is not in the graph
    assert fice_estimates.node_batches(queries, entities, relations, 2) == [[0, 1, 10], [0, 2, 11]]
    assert fice_estimates.node_batches(queries, entities, relations, 1) == [[0, 10], [1, 10], [0, 2, 11]]


def test_gcare_puts_every_estimate_at_its_sub_query(monkeypatch):
    from src.pipeline.evaluate import gcare as adapter
    method = object.__new__(adapter.Gcare)
    method.s, method.estimator, method.data, method.workers = adapter.gcare.settings({}), "wj", Path("g"), 2

    class Converter:                                   # the "file" of a sub-query is its number of patterns
        def convert(self, patterns, qid):
            for reason, term in (("unknown_constant", "<none>"), ("variable_predicate", "?q")):
                if any(term in p for p in patterns):
                    return None, reason
            return f"{len(patterns)} {patterns[0][2]}", None
    method.converter = Converter()

    def binary(cmd, env, log_path):
        queries, out = Path(cmd[cmd.index("-i") + 1]), Path(cmd[cmd.index("-o") + 1])
        assert env["GCARE_SHARD_WORKERS"] == "2" and cmd[cmd.index("-n") + 1] == 30
        for shard in queries.iterdir():
            good, bad = "", ""
            for f in shard.iterdir():
                size, last = f.read_text().split()
                if last == "<slow>":
                    bad += f"{f} error with code 1\n"
                else:
                    good += f"{f} {-1 if last == '<odd>' else 10 * int(size)} 0.1 0\n1 1\n"
            (out / f"{shard.name}.txt").write_text(good)
            (out / f"{shard.name}.txt.err").write_text(bad)
            (out / f"{shard.name}.done").write_text('{"wall_s": 1}')
    monkeypatch.setattr(adapter.gcare, "_call", binary)
    a = ["?x <p> ?y .", "?x <p> <none> .", "?x ?q ?z ."]
    b = ["?x <p> <slow> .", "?x <p> <odd> .", "?x <p> ?y ."]
    assert method.estimate([("a", a, [1, 3, 5]), ("b", b, [3, 6, 4]), ("c", a, [])]) == [
        [10.0, 0.0, None], [None, None, 10.0], []]
    many = method.estimate([(str(i), a[:1] * 3, [7, 1, 3]) for i in range(40)])
    assert many == [[30.0, 10.0, 20.0]] * 40
