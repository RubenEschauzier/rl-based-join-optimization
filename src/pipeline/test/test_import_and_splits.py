"""generate.kind: import and the splits step, on toy queries (no QLever needed)."""
import json

import pytest
import yaml

from src.pipeline import generate, prepare
from src.pipeline.config import load_config
from src.pipeline.importer import ImportFormatError, import_shape, source_files
from src.pipeline.runner import Runner
from src.pipeline.steps import Registry


def _ours(shape, i, y="5", n=2):
    patterns = " ".join(f"?v{k} <http://example.com/p{k}> ?v{k + 1} ." for k in range(n))
    return {"x": "[]", "y": y, "query": f"SELECT * WHERE {{ {patterns} <http://example.com/{i}> <http://example.com/p> ?v0 . }}",
            "triples": "[]", "type": f"statistics_based_{shape}",
            "generation": {"shape": shape, "n_patterns": n + 1, "template": f"{shape}|{n + 1}|t{i % 3}"}}


def _gnce(i, y="7"):
    return {"x": "['http://example.com/1']", "y": y,
            "query": f"SELECT * WHERE {{ ?s <http://example.com/p> <http://example.com/{i}> . ?s <http://example.com/q> ?o . }}",
            "triples": f"[['?s', '<http://example.com/p>', '<http://example.com/{i}>'], ['?s', '<http://example.com/q>', '?o']]"}


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records))


@pytest.fixture
def source(tmp_path):
    d = tmp_path / "source"
    _write(d / "statistics_based_star.json", [_ours("star", i) for i in range(40)])
    _write(d / "statistics_based_path.json", [_ours("path", i) for i in range(30)])
    _write(d / "failed" / "statistics_based_path_qlever_failed.json", [_ours("path", i, y="None") for i in range(12)])
    _write(d / "statistics_based_star_summary.json", {"not": "queries"})
    return d


def _config(tmp_path, **extra):
    cfg = {"dataset": "toy", "root": str(tmp_path / "root"), "methods": ["qlever"],
           "generate": {"kind": "import", "source": str(tmp_path / "source")}, **extra}
    path = tmp_path / "toy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_source_files_of_our_layout(source):
    files = source_files({"source": str(source)})
    assert sorted(files) == ["path", "star"]
    assert files["path"]["failed"] and not files["star"]["failed"]
    assert list(source_files({"source": str(source), "shapes": ["star"]})) == ["star"]
    with pytest.raises(FileNotFoundError):
        source_files({"source": str(source), "shapes": ["cycle"]})


def test_import_gnce_format(tmp_path):
    src = tmp_path / "star_gnce.json"
    _write(src, [_gnce(i) for i in range(5)] + [_gnce(9, y=None)])
    out = tmp_path / "queries"
    assert import_shape({"source": {"star": str(src)}}, "star", out, log=lambda m: None) == (5, 1)
    kept = json.loads((out / "statistics_based_star.json").read_text())
    assert kept[0]["generation"] == {"shape": "star", "n_patterns": 2, "template": "star|2", "source": "gnce"}
    assert kept[0]["query"] == _gnce(0)["query"] and kept[0]["y"] == "7"
    assert len(json.loads((out / "failed" / "statistics_based_star_qlever_failed.json").read_text())) == 1


def test_import_unknown_format(tmp_path):
    src = tmp_path / "other.json"
    _write(src, [{"query": "SELECT ...", "cardinality": 3}])
    with pytest.raises(ImportFormatError, match="unknown query format"):
        import_shape({"source": {"star": str(src)}}, "star", tmp_path / "q", log=lambda m: None)


def test_import_fice_and_missing_counts(tmp_path):
    a, p, q = "<http://example.com/a>", "<http://example.com/p>", "<http://example.com/q>"
    src = tmp_path / "fice.json"
    _write(src, [{"triples": [["?v1", p, a], ["?v1", q, "?v2"]], "y": 4},
                 {"triples": [["?v1", p, "?v2"]], "y": -1},                 # over BGPgen's budget: no count
                 {"triples": [["?v1", q, "?v2"]], "y": 0}])
    out = tmp_path / "queries"
    assert import_shape({"source": {"star": str(src)}}, "star", out, log=lambda m: None) == (2, 1)
    kept = json.loads((out / "statistics_based_star.json").read_text())
    assert kept[0]["query"] == f"SELECT * WHERE {{ ?v1 {p} {a} . ?v1 {q} ?v2 . }}"
    assert kept[0]["x"] == ["http://example.com/a"] and kept[1]["y"] == 0
    assert kept[0]["generation"] == {"shape": "star", "n_patterns": 2, "template": "star|2", "source": "fice"}


def test_generate_import_then_splits(tmp_path, source):
    path = _config(tmp_path)
    assert generate.main(["--config", str(path)]) == 0
    root = tmp_path / "root"
    assert json.loads((root / "queries" / "statistics_based_star.json").read_text()) == \
        json.loads((source / "statistics_based_star.json").read_text())
    assert (root / ".done" / "generate_star").exists() and (root / ".done" / "generate_path").exists()
    cfg = load_config(path)
    assert Runner(cfg, generate.build_registry(cfg), echo=False).run() == []      # a rerun does nothing

    registry = Registry()
    registry.add(prepare.build_registry()["splits"])
    runner = Runner(cfg, registry, echo=False)
    assert runner.run() == ["splits"]
    summary = json.loads((root / "splits" / "splits_summary.json").read_text())
    assert sum(summary["counts"].values()) == 40 + 30 + 12
    assert sum(n for k, n in summary["counts"].items() if k.startswith("failed_")) == 12
    for name in ("dataset_train", "dataset_val", "dataset_test", "failed/dataset_train"):
        assert (root / "splits" / name / "raw").is_dir()
    assert runner.run() == []

    # a shape imported again is newer than the split: splits reruns
    assert generate.main(["--config", str(path), "--from", "generate_star"]) == 0
    assert runner.status()[0][1] == "'generate_star' is newer"
    assert runner.run() == ["splits"]


def test_splits_test_none_and_seed(tmp_path, source):
    path = _config(tmp_path, splits={"test": "none", "seed": 3})
    assert generate.main(["--config", str(path)]) == 0
    cfg = load_config(path)
    registry = Registry()
    registry.add(prepare.build_registry()["splits"])
    Runner(cfg, registry, echo=False).run()
    counts = json.loads((tmp_path / "root" / "splits" / "splits_summary.json").read_text())["counts"]
    assert sum(n for k, n in counts.items() if k.startswith(("test/", "failed_test/"))) == 0
