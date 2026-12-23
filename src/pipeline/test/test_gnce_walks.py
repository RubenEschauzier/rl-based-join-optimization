"""gnce.rdf2vec.walker: streaming (src/pipeline/methods/gnce_walks.py): roots and predicates of the exported files,
occurrences from the graph arrays as their count of triples per term, the conversion to their JSON, and the configs
without the setting (YAGO) keeping their step inputs."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.pipeline.config import REPO, load_config
from src.pipeline.methods import gnce, gnce_walks
from src.pipeline.runner import _digest

E = "http://example.com/"
TRIPLES = [(f"<{E}a>", f"<{E}p1>", f"<{E}b>"), (f"<{E}b>", f"<{E}p2>", f"<{E}a>"),
           (f"<{E}a>", f"<{E}p2>", '"x y"@en'), (f"<{E}c>", f"<{E}p1>", f"<{E}a>")]


def write_arrays(directory, triples):
    """The generator's streaming graph format (manifest.json + raw .bin arrays) of `triples`."""
    ents = sorted({t for s, _, o in triples for t in (s, o)})
    preds = sorted({p for _, p, _ in triples})
    eid, pid = {t: i for i, t in enumerate(ents)}, {t: i for i, t in enumerate(preds)}
    s = np.array([eid[t[0]] for t in triples]); o = np.array([eid[t[2]] for t in triples])
    p = np.array([pid[t[1]] for t in triples])

    def strings(terms):
        data = b"".join(t.encode() for t in terms)
        return np.frombuffer(data, np.uint8), np.concatenate([[0], np.cumsum([len(t.encode()) for t in terms])])

    def ptr(keys, n):
        return np.concatenate([[0], np.cumsum(np.bincount(keys, minlength=n))])

    ed, eo = strings(ents)
    pd, po = strings(preds)
    arrays = {"entity_data": ed.astype("|u1"), "entity_offsets": eo.astype("<i8"),
              "predicate_data": pd.astype("|u1"), "predicate_offsets": po.astype("<i8"),
              "predicate_iris": np.arange(len(preds), dtype="<i8"),
              "out_ptr": ptr(s, len(ents)).astype("<i8"), "in_ptr": ptr(o, len(ents)).astype("<i8"),
              "pool_ptr": ptr(p, len(preds)).astype("<i8")}
    directory.mkdir(parents=True)
    for name, a in arrays.items():
        a.tofile(directory / f"{name}.bin")
    (directory / "manifest.json").write_text(json.dumps(
        {"arrays": {n: {"dtype": a.dtype.str, "length": len(a)} for n, a in arrays.items()}}))
    return directory


def test_query_terms(tmp_path):
    f = tmp_path / "train.json"
    f.write_text(json.dumps([{"triples": [["?v0", f"<{E}p1>", f"<{E}b>", "."], ["?v0", f"<{E}p2>", '"x y"@en', "."],
                                          [f"<{E}c>", "?p", "?v0", "."]]}]))
    roots, preds = gnce_walks.query_terms([f])
    assert roots == ['"x y"@en', f"{E}b", f"{E}c"] and preds == [f"{E}p1", f"{E}p2"]


def test_occurrences_count_triples_per_term(tmp_path):
    graph = write_arrays(tmp_path / "graph", TRIPLES)
    occ = gnce_walks.occurrences(graph, [f"{E}a", f"{E}b", '"x y"@en', f"{E}missing"], [f"{E}p1", f"{E}p2", f"{E}p9"],
                                 block=2, log=lambda m: None)
    # their count: one per position a term takes in a triple
    expected = {}
    for tr in TRIPLES:
        for t in tr:
            k = gnce_walks.key(t)
            expected[k] = expected.get(k, 0) + 1
    assert occ == {f"{E}a": expected[f"{E}a"], f"{E}b": expected[f"{E}b"], '"x y"@en': 1, f"{E}missing": 0,
                   f"{E}p1": 2, f"{E}p2": 2, f"{E}p9": 0}


def test_literal_token_matches_the_walker():
    tree = ast.parse((REPO / "streaming_pyrdf2vec.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "literal_token")
    scope = {}
    exec("import hashlib\n" + ast.unparse(fn), scope)
    for lit in ['"x y"@en', '"1"^^<http://www.w3.org/2001/XMLSchema#integer>']:
        assert scope["literal_token"](lit) == gnce_walks.literal_token(lit)


def test_convert(tmp_path):
    gensim = pytest.importorskip("gensim")
    walks = [[f"{E}a", f"{E}p1", f"{E}b"], [gnce_walks.literal_token('"x y"@en'), f"{E}p2", f"{E}a"]] * 5
    model = gensim.models.Word2Vec(walks, vector_size=gnce_walks.DIM, min_count=0, epochs=1, seed=0, workers=1)
    model.save(str(tmp_path / "m.model"))
    occ = {f"{E}a": 3, '"x y"@en': 1}
    out, report = gnce_walks.convert(tmp_path / "m.model", [f"{E}a", '"x y"@en', f"{E}lonely"],
                                     [f"{E}p1", f"{E}p9"], occ)
    assert out[f"{E}a"] == {"embedding": model.wv[f"{E}a"].tolist(), "occurence": 3}
    assert out['"x y"@en']["embedding"] == model.wv[gnce_walks.literal_token('"x y"@en')].tolist()
    assert out[f"{E}lonely"] == {"embedding": gnce_walks.fixed_random(f"{E}lonely"), "occurence": 0}
    assert f"{E}p1" in out and f"{E}p9" not in out
    assert report["roots_without_walks"] == 1 and report["predicates_without_vector"] == 1


def test_inputs_without_the_setting_unchanged():
    """YAGO's gnce_export and gnce_rdf2vec inputs are what they were before the streaming walker existed."""
    from src.pipeline import prepare
    cfg = load_config(REPO / "experiments/experiment_configs/pipeline/yago.yaml")
    steps = prepare.build_registry()._steps
    assert steps["gnce_export"].inputs(cfg) == {"gnce": cfg.get("gnce")}
    assert steps["gnce_rdf2vec"].inputs(cfg) == {"graph": cfg["graph"], "gnce": cfg.get("gnce")}
    wd = load_config(REPO / "experiments/experiment_configs/pipeline/wdbench.yaml")
    assert steps["gnce_export"].inputs(wd) == {"gnce": None}     # WDBench's section holds only rdf2vec


def test_subset_walks(tmp_path):
    lit = '"x y"@en'
    walks = tmp_path / "walks.txt"
    walks.write_text(f"{E}a {E}p1 {E}b\n{E}b {E}p1 {E}c\n{gnce_walks.literal_token(lit)} {E}p2 {E}a\n{E}a {E}p2 {E}d\n",
                     encoding="utf-8")
    n = gnce_walks.subset_walks(walks, [f"{E}a", lit], tmp_path / "out")
    assert n == {"roots": 2, "walks": 4, "kept": 3}
    kept = (tmp_path / "out" / "walks.txt").read_text(encoding="utf-8").splitlines()
    assert [w.split()[0] for w in kept] == [f"{E}a", gnce_walks.literal_token(lit), f"{E}a"]
    assert (tmp_path / "out" / "walked_entities.txt").read_text(encoding="utf-8").splitlines() == [f"{E}a", lit]


def test_inductive_steps_only_with_the_setting():
    """rdf2vec.inductive adds gnce_rdf2vec_inductive and two train steps, without touching gnce_rdf2vec's inputs."""
    import copy
    from src.pipeline import prepare, train
    wd = load_config(REPO / "experiments/experiment_configs/pipeline/wdbench.yaml")
    assert gnce.inductive(wd)
    off = copy.deepcopy(wd)
    del off["gnce"]["rdf2vec"]["inductive"]
    steps = prepare.build_registry(wd)._steps
    assert steps["gnce_rdf2vec"].inputs(wd) == steps["gnce_rdf2vec"].inputs(off) == \
        {"graph": off["graph"], "gnce": off["gnce"]}
    assert "gnce_rdf2vec_inductive" not in prepare.build_registry(off)._steps
    assert "gnce_rdf2vec_inductive" not in prepare.build_registry()._steps
    names = set(train.build_registry(wd)._steps)
    assert {"train_gnce_drop_inductive", "train_gnce_censored_inductive", "train_gnce_drop"} <= names
    assert "train_gnce_drop_inductive" not in train.build_registry(off)._steps
    yago = load_config(REPO / "experiments/experiment_configs/pipeline/yago.yaml")
    assert not any(n.endswith("_inductive") for n in train.build_registry(yago)._steps)


def test_inductive_train_config(tmp_path):
    wd = load_config(REPO / "experiments/experiment_configs/pipeline/wdbench.yaml")
    wd = {**wd, "root": str(tmp_path)}
    c = yaml.safe_load(gnce.write_train_config(wd, "gnce_drop", tmp_path / "c.yaml", inductive=True).read_text())
    assert all(d["embeddings_path"].endswith("_embeddings_inductive.json") for d in c["data"])
    assert c["output_dir"].endswith("runs/gnce_drop_inductive")
    assert all("/export/gnce_drop/" in d["queries_path"] for d in c["data"])
    c = yaml.safe_load(gnce.write_train_config(wd, "gnce_drop", tmp_path / "d.yaml").read_text())
    assert c["output_dir"].endswith("runs/gnce_drop") and c["data"][0]["embeddings_path"].endswith("_embeddings.json")


def test_convert_keys_typed_literals_as_gnce(tmp_path):
    gensim = pytest.importorskip("gensim")
    lit = '"+0"^^<http://www.w3.org/2001/XMLSchema#decimal>'
    walks = [[gnce_walks.literal_token(lit), f"{E}p1", f"{E}a"]] * 5
    gensim.models.Word2Vec(walks, vector_size=gnce_walks.DIM, min_count=0, epochs=1, workers=1).save(str(tmp_path / "m"))
    out, report = gnce_walks.convert(tmp_path / "m", [lit, f"{E}a"], [f"{E}p1"], {lit: 2})
    assert set(out) == {'"+0"^^http://www.w3.org/2001/XMLSchema#decimal', f"{E}a", f"{E}p1"}
    assert out['"+0"^^http://www.w3.org/2001/XMLSchema#decimal']["occurence"] == 2
    assert report["roots_without_walks"] == 0
