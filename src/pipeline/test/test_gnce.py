"""Stage 5 unit tests for the gnce adapter (src/pipeline/methods/gnce.py).

- export on a toy root: full queries and labelled sub-queries, imputed sub-queries dropped (gnce_drop) or flagged
  (gnce_censored), test splits and external tests without labels, literal objects with spaces;
- in GNCE's own environment (skipped when it is not built: prepare's gnce_setup builds it):
  - the patched loss: the MSE on counted queries, max(0, prediction)^2 on empty ones, and (gnce_censored) 0 above
    the bound and the MSE below it on censored ones;
  - their loader (GNCEQueries) reads every exported query of both variants, with the censored flag.
"""
import json
import subprocess
import textwrap

import pytest

from src.pipeline.config import REPO, load_config
from src.pipeline.methods import gnce

ENV_PYTHON = REPO / gnce.DEFAULTS["env"] / "bin" / "python"
needs_env = pytest.mark.skipif(not ENV_PYTHON.exists(), reason=f"GNCE env not built ({ENV_PYTHON})")

E = "http://example.com/"
P1, P2, P3 = f"<{E}p1>", f"<{E}p2>", f"<{E}p3>"
A, B = f"<{E}a>", f"<{E}b>"
LIT = '"two words"@en'


def _query(patterns):
    return "SELECT * WHERE { " + " ".join(patterns) + " }"


def _record(patterns, y):
    triples = [p[:-2].split(" ", 2) + ["."] for p in patterns]
    consts = [t.strip("<>") for tr in triples for t in (tr[0], tr[2]) if not t.startswith("?")]
    return {"x": consts, "y": y, "query": _query(patterns), "triples": triples, "type": "statistics_based_path",
            "generation": {"shape": "path"}}


Q1 = [f"?v0 {P1} {A} .", f"?v0 {P2} ?v1 .", f"?v1 {P3} ?v2 ."]
Q2 = [f"?v0 {P1} ?v1 .", f"?v1 {P2} {LIT} ."]
Q3 = [f"{B} {P1} ?v0 .", f"?v0 {P2} ?v1 ."]


def toy_root(tmp_path):
    root = tmp_path / "root"
    for split, records in (("train", [_record(Q1, 7), _record(Q2, 0)]), ("val", [_record(Q3, 3)]),
                           ("test", [_record(Q3, 99)])):
        raw = root / "splits" / f"dataset_{split}" / "raw"
        raw.mkdir(parents=True)
        (raw / "statistics_based_path.json").write_text(json.dumps(records))
    labels = root / "labels"
    labels.mkdir()
    # masks over triple_patterns (the labels' own order); "3" in Q1 timed out and carries an imputed count
    (labels / "subquery_labels_train.json").write_text(json.dumps({
        _query(Q1): {"triple_patterns": Q1, "counts": {"3": 40, "6": 0}, "imputed": ["3"]},
        _query(Q2): {"triple_patterns": Q2, "counts": {"3": 0}, "imputed": []}}))
    (labels / "subquery_labels_val.json").write_text(json.dumps({
        _query(Q3): {"triple_patterns": Q3, "counts": {"3": 5}, "imputed": []}}))
    ext = root / "external_test" / "ext"
    ext.mkdir(parents=True)
    (ext / "queries.json").write_text(json.dumps([{**_record(Q1, None)}]))
    return root


def _load(root, variant, split):
    return json.loads(gnce.export_path(root, variant, split).read_text())


def test_export(tmp_path):
    root = toy_root(tmp_path)
    summary = gnce.export(root, list(gnce.VARIANTS), ["ext"], log=lambda m: None)

    drop = _load(root, "gnce_drop", "train")
    assert len(drop) == 2 + 2                         # two full queries, sub-queries 6 (Q1) and 3 (Q2)
    assert all("censored" not in r for r in drop)    # the official format, untouched
    by_query = {r["query"][0]: r for r in drop}
    assert set(by_query) >= {_query(Q1), _query(Q2)}
    sub = by_query[f"SELECT * WHERE {{ ?v0 {P2} ?v1 . ?v1 {P3} ?v2 . }}"]      # mask 6 = patterns 1 and 2
    assert sub["y"] == 0 and sub["x"] == [] and sub["triples"] == [["?v0", P2, "?v1", "."], ["?v1", P3, "?v2", "."]]
    lit = by_query[_query(Q2)]
    assert lit["triples"][1] == ["?v1", P2, LIT, "."] and lit["x"] == [LIT] and lit["y"] == 0

    cens = _load(root, "gnce_censored", "train")
    assert len(cens) == 5
    flagged = [r for r in cens if r["censored"]]
    assert len(flagged) == 1 and flagged[0]["y"] == 40
    assert flagged[0]["triples"] == [["?v0", P1, A, "."], ["?v0", P2, "?v1", "."]] and flagged[0]["x"] == [A.strip("<>")]
    assert summary["gnce_drop/train"]["imputed_dropped"] == 1 and summary["gnce_censored/train"]["imputed"] == 1

    assert len(_load(root, "gnce_drop", "val")) == 2
    for name in ("test", "external_ext"):
        records = json.loads((gnce.unlabelled_dir(root) / f"{name}.json").read_text())
        assert len(records) == 1 and records[0]["y"] is None
    assert {p.name for p in gnce.exported_files(root, ["gnce_drop"])} == {"train.json", "val.json", "test.json",
                                                                          "external_ext.json"}


def test_train_config(tmp_path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"dataset: toy\nroot: {tmp_path / 'root'}\ngnce:\n  train: {{epochs: 3}}\n")
    cfg = load_config(cfg_path)
    out = gnce.write_train_config(cfg, "gnce_censored", tmp_path / "t.yaml", num_queries=(64, 16))
    import yaml
    c = yaml.safe_load(out.read_text())
    assert c["epochs"] == 3 and c["learning_rate"] == 0.0001 and c["seed"] == 42
    assert [d["split"] for d in c["data"]] == ["train", "validation"]
    assert [d["num_queries"] for d in c["data"]] == [64, 16]
    assert c["data"][0]["queries_path"].endswith("export/gnce_censored/train.json")


def _in_env(code, script, tmp_path):
    path = tmp_path / "check.py"
    path.write_text(textwrap.dedent(script))
    proc = subprocess.run([str(ENV_PYTHON), str(path)], cwd=code, env={"PYTHONPATH": str(code)},
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


@needs_env
@pytest.mark.parametrize("variant", list(gnce.VARIANTS))
def test_loss_patches(tmp_path, variant):
    code = gnce.make_code_copy(tmp_path / "code", gnce.VARIANTS[variant], log=lambda m: None)
    censored = variant == "gnce_censored"
    out = _in_env(code, f"""
        import torch, torch.nn.functional as F
        from scripts.train import gnce_loss
        f64 = lambda *v: torch.tensor(v, dtype=torch.float64)
        loss = lambda pred, y, *a, **k: gnce_loss(pred, y, torch.log(torch.clamp(y, min=1e-7)), *a, **k)

        # counted, non-empty: the official MSE
        pred, y = f64(3.0, 0.5, -1.0), f64(7.0, 20.0, 1.0)
        assert torch.equal(loss(pred, y), F.mse_loss(pred, torch.log(y)))
        # empty (y = 0): 0 at or below log 1 = 0, pred^2 above
        z = f64(0.0)
        assert float(loss(f64(-3.0), z)) == 0.0 and float(loss(f64(0.0), z)) == 0.0
        assert float(loss(f64(2.0), z)) == 4.0
        if {censored}:
            # censored: 0 at or above the bound, the MSE below it
            bound, flag = f64(2.0 ** 3), torch.tensor([True])
            lb = torch.log(bound)
            assert float(loss(lb + 1, bound, flag)) == 0.0 and float(loss(lb, bound, flag)) == 0.0
            assert torch.isclose(loss(lb - 1.5, bound, flag), F.mse_loss(lb - 1.5, lb))
            # unflagged: as without the flag
            none = torch.tensor([False, False, False])
            assert torch.equal(loss(pred, y, none), loss(pred, y))
            mixed = torch.tensor([True, True, False])         # 3.0 > log 7: no loss; 0.5 < log 20: MSE
            want = (0.5 - torch.log(f64(20.0))) ** 2 + (-1.0 - 0.0) ** 2
            assert torch.isclose(loss(pred, y, mixed, reduction="sum"), want[0])
        print("ok")
    """, tmp_path)
    assert out.strip() == "ok"


@needs_env
def test_their_loader_reads_export(tmp_path):
    root = toy_root(tmp_path)
    gnce.export(root, list(gnce.VARIANTS), ["ext"], log=lambda m: None)
    terms = [A, B, LIT, P1, P2, P3]
    emb = {t.strip("<>"): {"embedding": [0.1 * i] * 100, "occurence": i} for i, t in enumerate(terms)}
    emb_path = tmp_path / "emb.json"
    emb_path.write_text(json.dumps(emb))
    for variant, patches in gnce.VARIANTS.items():
        code = gnce.make_code_copy(tmp_path / variant, patches, log=lambda m: None)
        files = [str(gnce.export_path(root, variant, s)) for s in gnce.LABELLED]
        out = _in_env(code, f"""
            import json
            from src.datasets import GNCEQueries
            for i, f in enumerate({files!r}):
                ds = GNCEQueries(f, {str(emb_path)!r}, dataset_name=f"toy{{i}}", query_type="mixed",
                                 root={str(tmp_path / ('cache_' + variant))!r} + f"/{{i}}")
                records = json.load(open(f))
                assert len(ds) == len(records), (len(ds), len(records))
                assert [float(g.y) for g in ds] == [float(r["y"]) for r in records]
                if hasattr(ds[0], "censored"):
                    assert [bool(g.censored) for g in ds] == [r["censored"] for r in records]
                print(len(ds), hasattr(ds[0], "censored"))
        """, tmp_path)
        lines = out.split()
        assert lines[1] == lines[3] == str(variant == "gnce_censored")


def test_sub_queries_keep_the_graphs_spelling():
    """The dump and the split write é as \\u00E9, labels/ hold it decoded: sub-queries get the dump's spelling."""
    escaped, decoded = '"G\\u00E9rard \\U0001F6B9 V"@fr', '"Gérard \U0001F6B9 V"@fr'
    graph = [f"?v0 {P1} {escaped} .", f"?v0 {P2} ?v1 .", f"?v1 {P3} ?v2 ."]
    label = [p.replace(escaped, decoded) for p in (graph[1], graph[0], graph[2])]          # labels: another order
    records, _ = gnce.labelled_records([_record(graph, 7)], {_query(graph): {"triple_patterns": label, "counts": {"3": 4}}},
                                       censored=False)
    assert [r["triples"] for r in records] == [[t[:-2].split(" ", 2) + ["."] for t in graph],
                                               [["?v0", P2, "?v1", "."], ["?v0", P1, escaped, "."]]]
    assert records[1]["x"] == [escaped]
