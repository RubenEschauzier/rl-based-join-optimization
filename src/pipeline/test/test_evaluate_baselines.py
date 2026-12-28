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
