"""Label fixes of train_forest_value: zero counts left out of the L1 (l1_excluded, build_query_data l1_exclude) and
the pretraining labels replayed (pretrain_labels)."""
import json
import math
from types import SimpleNamespace

import numpy as np
import torch

from src.supervised_value_estimation.amortized_dp import forest_value as fv
from src.supervised_value_estimation.amortized_dp.online.train_forest_value import l1_excluded, pretrain_labels


def test_impossible_zero_is_excluded():
    # 0b011 is empty but its superset 0b111 has rows: the zero cannot be true
    counts = {0b011: 0, 0b111: 5, 0b110: 7}
    assert l1_excluded(counts) == {0b011}
    assert l1_excluded(counts, impossible=False) == frozenset()


def test_redundant_zeros_keep_the_minimal_one():
    # 0b0011 empty; its supersets 0b0111 and 0b1111 are empty too: only 0b0011 stays a target
    counts = {0b0011: 0, 0b0111: 0, 0b1111: 0, 0b0110: 4}
    assert l1_excluded(counts) == frozenset()
    assert l1_excluded(counts, redundant=True) == {0b0111, 0b1111}


def test_redundant_ignores_impossible_zeros_as_reasons():
    # 0b011 is an impossible zero: it must not make the (possible) zero 0b1011 redundant
    counts = {0b0011: 0, 0b0111: 3, 0b1011: 0}
    assert l1_excluded(counts, redundant=True) == {0b0011}


def test_failed_and_single_patterns_untouched():
    counts = {0b01: 0, 0b11: None, 0b110: 0}
    assert l1_excluded(counts, redundant=True) == frozenset()


def test_build_query_data_leaves_excluded_masks_out_of_raw_targets_only():
    patterns = ["?a <http://x/p> ?b .", "?b <http://x/q> ?c .", "?c <http://x/r> ?d ."]
    nbr = [0b010, 0b101, 0b010]
    degrees = {}
    plans = [((0, 1), 2)]
    counts = {0b011: 0, 0b111: 5, 0b110: 7}
    full = fv.build_query_data(3, nbr, patterns, degrees, plans, counts, 100)
    cut = fv.build_query_data(3, nbr, patterns, degrees, plans, counts, 100, l1_exclude=l1_excluded(counts))
    masks = full["masks"].tolist()
    raw_full = {masks[i] for i in full["raw_index"].tolist()}
    raw_cut = {masks[i] for i in cut["raw_index"].tolist()}
    assert 0b011 in raw_full and 0b011 not in raw_cut and 0b111 in raw_cut
    assert torch.equal(torch.nan_to_num(full["node_true"]), torch.nan_to_num(cut["node_true"]))
    assert torch.equal(torch.nan_to_num(full["g_true"]), torch.nan_to_num(cut["g_true"]))


def test_pretrain_labels(tmp_path):
    q1 = SimpleNamespace(query="SELECT * WHERE { ?a <p> ?b . ?b <q> ?c . }", triple_patterns=["?a <p> ?b .", "?b <q> ?c ."],
                         y=torch.tensor([42.0]))
    q2 = SimpleNamespace(query="SELECT * WHERE { ?x <r> ?y . }", triple_patterns=["?x <r> ?y ."], y=torch.tensor([3.0]))
    q3 = SimpleNamespace(query="SELECT  *  WHERE { ?a <s> ?b . ?b <t> ?c . ?c <u> ?d . }",
                         triple_patterns=["?a <s> ?b .", "?b <t> ?c .", "?c <u> ?d ."], y=torch.tensor([0.0]))
    labels = {
        "SELECT * WHERE { ?a <p> ?b . ?b <q> ?c . }": {"triple_patterns": q1.triple_patterns,
                                                       "counts": {"1": 10, "3": 40}, "imputed": []},
        # string-encoded fields, an imputed and a single-pattern label (left out)
        "SELECT * WHERE { ?a <s> ?b . ?b <t> ?c . ?c <u> ?d . }": {
            "triple_patterns": str(q3.triple_patterns), "counts": "{'3': 7, '6': 9, '2': 5}", "imputed": "[6]"},
        "missing query": {"triple_patterns": [], "counts": {}, "imputed": []},
    }
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(labels))
    index, masks, targets = pretrain_labels(str(path), [q1, q2, q3], [0, 1, 2])
    assert index == [0, 2]
    assert masks[0].tolist() == [3] and np.allclose(targets[0], [math.log1p(42.0)])   # full query: dataset y
    assert masks[1].tolist() == [3, 7] and np.allclose(targets[1], [math.log1p(7), math.log1p(0.0)])
