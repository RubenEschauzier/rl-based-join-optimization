"""Stage 6 unit tests for the fice adapter (src/pipeline/methods/fice.py).

- prefix assignment: singletons 0, a labelled one-smaller subset shared by the most siblings, else -mask;
- export on a toy root: regression sets (full + labelled sub-queries), ranking sets (singletons from stats, labelled
  sub-queries, the full query), imputed sub-queries dropped (fice_drop) or flagged (fice_censored);
- in FICE's own environment (skipped when it is not built: prepare's fice_setup builds it):
  - the patched loss: 0 for a censored example at or above its bound, their smooth L1 below it; ranking pairs whose
    smaller item is censored left out;
  - their loader (through the patched registries) reads a toy graph and every exported set of both variants.
"""
import json
import shutil
import subprocess
import textwrap

import pytest
import yaml

from src.pipeline.config import REPO, load_config
from src.pipeline.methods import fice

ENV_PYTHON = REPO / fice.DEFAULTS["env"] / "bin" / "python"
needs_env = pytest.mark.skipif(not ENV_PYTHON.exists(), reason=f"FICE env not built ({ENV_PYTHON})")

E = "http://example.com/"
P1, P2, P3 = f"<{E}p1>", f"<{E}p2>", f"<{E}p3>"
A, B = f"<{E}a>", f"<{E}b>"


def _query(patterns):
    return "SELECT * WHERE { " + " ".join(patterns) + " }"


def _record(patterns, y):
    triples = [p[:-2].split(" ", 2) + ["."] for p in patterns]
    return {"y": y, "query": _query(patterns), "triples": triples, "type": "statistics_based_path"}


# Q1: ?v0 -p1-> a, ?v0 -p2-> ?v1, ?v1 -p3-> ?v2 (a path), labels over this order
Q1 = [f"?v0 {P1} {A} .", f"?v0 {P2} ?v1 .", f"?v1 {P3} ?v2 ."]
Q2 = [f"{B} {P1} ?v0 .", f"?v0 {P2} ?v1 ."]
TP_COUNTS = {Q1[0]: 3, Q1[1]: 50, Q1[2]: 70, Q2[0]: 2, Q2[1]: 50}


def toy_root(tmp_path):
    root = tmp_path / "root"
    for split, records in (("train", [_record(Q1, 7)]), ("val", [_record(Q2, 3)]), ("test", [_record(Q2, 9)])):
        raw = root / "splits" / f"dataset_{split}" / "raw"
        raw.mkdir(parents=True)
        (raw / "statistics_based_path.json").write_text(json.dumps(records))
    (root / "labels").mkdir()
    # mask 3 = patterns 0,1 (timed out: imputed lower bound), mask 6 = patterns 1,2 (empty)
    (root / "labels" / "subquery_labels_train.json").write_text(json.dumps({
        _query(Q1): {"triple_patterns": Q1, "counts": {"3": 40, "6": 0}, "imputed": ["3"]}}))
    (root / "labels" / "subquery_labels_val.json").write_text(json.dumps({}))
    (root / "stats").mkdir()
    (root / "stats" / "tp_cardinalities.json").write_text(json.dumps(TP_COUNTS))
    return root


def _load(root, name):
    return json.loads(fice.query_file(root, name).read_text())


def test_assign_prefixes():
    # 4 patterns; pairs 3 (0,1) and 5 (0,2) both extend singleton 1 (pattern 0); 6 (1,2) extends 2 or 4
    assert fice.assign_prefixes([1, 2, 4, 3, 5, 6], 3) == {1: 0, 2: 0, 4: 0, 3: 1, 5: 1, 6: 2}
    # 7 has labelled subsets 3 and 6 of size 2 inside it; 3 is inside 7 and 11, 6 only inside 7
    assert fice.assign_prefixes([3, 6, 7, 11], 4)[7] == 3
    assert fice.assign_prefixes([3, 6, 7, 11], 4)[11] == 3
    # no labelled subset one pattern smaller: unique negative prefix, regression only
    assert fice.assign_prefixes([3, 15], 4) == {3: -3, 15: -15}


def test_export(tmp_path):
    root = toy_root(tmp_path)
    summary = fice.export(root, "Toy", list(fice.VARIANTS), log=lambda m: None)
    drop = _load(root, "toy_fice_drop_train")
    assert sorted((len(r["triples"]), r["y"]) for r in drop) == [(2, 0), (3, 7)]   # imputed mask 3 dropped
    assert all(len(t) == 3 for r in drop for t in r["triples"]) and all("censored" not in r for r in drop)

    [parent] = _load(root, "toy_fice_drop_train_ranking")
    assert parent["n_triples"] == 3 and parent["y"] == 7
    items = {it["mask"]: it for it in parent["subqueries"]}
    assert sorted(items) == [1, 2, 4, 6, 7]
    assert [items[m]["y"] for m in (1, 2, 4)] == [3, 50, 70]                       # singletons from stats
    assert {m: items[m]["prefix_mask"] for m in items} == {1: 0, 2: 0, 4: 0, 6: 2, 7: 6}
    assert items[6]["triples"] == [["?v0", P2, "?v1"], ["?v1", P3, "?v2"]] and items[6]["size"] == 2

    cens = _load(root, "toy_fice_censored_train")
    assert sorted((len(r["triples"]), r["y"], r["censored"]) for r in cens) == \
        [(2, 0, False), (2, 40, True), (3, 7, False)]
    [cparent] = _load(root, "toy_fice_censored_train_ranking")
    citems = {it["mask"]: it for it in cparent["subqueries"]}
    assert citems[3]["censored"] and citems[3]["prefix_mask"] in (1, 2) and not citems[7]["censored"]
    assert summary["fice_drop/train"]["imputed_dropped"] == 1 and summary["fice_censored/train"]["imputed"] == 1
    assert summary["fice_drop/train"]["singletons"] == 3

    [vparent] = _load(root, "toy_fice_drop_val_ranking")                         # no labels: singletons + full
    assert [(it["mask"], it["prefix_mask"]) for it in vparent["subqueries"]] == [(1, 0), (2, 0), (3, 1)]
    assert not fice.query_file(root, "toy_fice_drop_test").exists()              # test labels are never read


def test_train_config(tmp_path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"dataset: Toy\nroot: {tmp_path / 'root'}\nfice:\n  train: {{epochs: 3}}\n")
    cfg = load_config(cfg_path)
    base = fice.code_dir(cfg["root"], "fice_censored") / "configs"
    base.mkdir(parents=True)
    (base / "train_full.yaml").write_text("learning_rate: 1.0e-4\nwandb: true\ndisable_embedding_gnn: true\n"
                                          "data: []\n")
    c = yaml.safe_load(fice.write_train_config(cfg, "fice_censored", tmp_path / "t.yaml", num_queries=(64, 16),
                                               ranking=True).read_text())
    assert c["epochs"] == 3 and c["learning_rate"] == 1e-4 and c["wandb"] is False and c["ranking_loss"] is True
    assert c["disable_embedding_gnn"] is False
    assert [(d["queries"], d["type"], d["num_queries"]) for d in c["data"]] == [
        ("toy_fice_censored_train_ranking", "train", 64), ("toy_fice_censored_val_ranking", "validation", 16)]
    assert {d["dataset"] for d in c["data"]} == {"toy_kg"}


def _in_env(code, script, tmp_path, env=None):
    path = tmp_path / "check.py"
    path.write_text(textwrap.dedent(script))
    proc = subprocess.run([str(ENV_PYTHON), str(path)], cwd=code,
                          env={"PYTHONPATH": f"{code}:{code / 'scripts'}", "WANDB_MODE": "disabled", **(env or {})},
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


@needs_env
def test_censored_loss_patch(tmp_path):
    code = fice.make_code_copy(tmp_path / "code", fice.VARIANTS["fice_censored"], tmp_path / "data",
                               log=lambda m: None)
    out = _in_env(code, """
        import torch, torch.nn.functional as F
        from train import censored_smooth_l1, pairwise_margin_ranking_loss
        pred, true = torch.tensor([3.0, 0.5, -1.0]), torch.tensor([2.0, 3.0, 0.0])
        assert torch.equal(censored_smooth_l1(pred, true, None), F.smooth_l1_loss(pred, true))
        none = torch.tensor([False, False, False])
        assert torch.equal(censored_smooth_l1(pred, true, none), F.smooth_l1_loss(pred, true))
        # censored: 0 at or above the bound, their smooth L1 below it
        c = torch.tensor([True, True, False])
        per = F.smooth_l1_loss(pred, true, reduction="none")
        assert torch.isclose(censored_smooth_l1(pred, true, c), (per[1] + per[2]) / 3)
        assert float(censored_smooth_l1(torch.tensor([2.0]), torch.tensor([2.0]), torch.tensor([True]))) == 0.0
        # ranking: item 0 (true 1) below item 1 (true 5); predicted the wrong way round
        p, t, g = torch.tensor([4.0, 1.0]), torch.tensor([1.0, 5.0]), torch.tensor([0, 0])
        kw = dict(loss_type="hinge", margin=0.0)
        assert float(pairwise_margin_ranking_loss(p, t, g, **kw)) == 3.0
        assert float(pairwise_margin_ranking_loss(p, t, g, censored=torch.tensor([False, True]), **kw)) == 3.0
        assert float(pairwise_margin_ranking_loss(p, t, g, censored=torch.tensor([True, False]), **kw)) == 0.0
        print("ok")
    """, tmp_path)
    assert out.strip() == "ok"


TOY_NT = [(A, P1, B), (B, P2, A), (A, P2, f"<{E}c>"), (f"<{E}c>", P3, f"<{E}d>"), (B, P1, A)]


@needs_env
def test_their_loader_reads_export(tmp_path):
    root = toy_root(tmp_path)
    cfg_path = tmp_path / "c.yaml"
    nt = tmp_path / "toy.nt"
    nt.write_text("".join(f"{s} {p} {o} .\n" for s, p, o in TOY_NT))
    cfg_path.write_text(yaml.safe_dump({"dataset": "Toy", "root": str(root), "graph": {"nt": str(nt)}}))
    cfg = load_config(cfg_path)
    fice.export(root, "Toy", list(fice.VARIANTS), log=lambda m: None)
    fice.write_pipeline_datasets(cfg)
    fice.link_graph(cfg)
    for variant, patches in fice.VARIANTS.items():
        code = fice.make_code_copy(fice.code_dir(root, variant), patches, fice.data_dir(root), log=lambda m: None)
        sets = [fice.query_set("Toy", variant, s, r) for s in fice.LABELLED for r in (False, True)]
        out = _in_env(code, f"""
            import json
            from utils import data_helper
            from fice import datasets
            graph, _, _ = data_helper.load_data("toy_kg", {sets[0]!r})
            assert graph.edge_index.size(1) == {len(TOY_NT)}
            for name in {sets!r}:
                _, _, qs = data_helper.load_data("toy_kg", name)
                raw = json.load(open(f"data/{{name}}/raw/queries.json"))
                if name.endswith("_ranking"):
                    assert isinstance(qs, datasets.NTRankingQueries)
                    items = [it for p in raw for it in p["subqueries"]]
                    assert len(qs) == len(items) and len(qs.group_boundaries) == len(raw)
                    assert [int(d.prefix_mask) for d in qs] == [it["prefix_mask"] for it in items]
                else:
                    items = raw
                    assert len(qs) == len(items)
                assert [float(d.y) for d in qs] == [float(it["y"]) for it in items]
                if hasattr(qs[0], "censored"):
                    assert [bool(d.censored) for d in qs] == [it["censored"] for it in items]
                # constants resolve to the graph's ids
                ent = json.load(open("data/toy_kg/processed/entity_to_id.json"))
                for d, it in zip(qs, items):
                    consts = [t for tr in it["triples"] for t in (tr[0], tr[2]) if not t.startswith("?")]
                    assert all(c in ent for c in consts)
                print(name, len(qs), hasattr(qs[0], "censored"))
        """, tmp_path)
        assert all(line.split()[2] == str(variant == "fice_censored") for line in out.strip().splitlines())


@needs_env
def test_low_memory_load_matches_theirs(tmp_path):
    """fice-low-memory-load changes memory only: their unpatched parse and ours give the same tensors and maps."""
    nt = tmp_path / "toy.nt"
    nt.write_text("".join(f"{s} {p} {o} .\n" for s, p, o in TOY_NT + [(B, P3, A)]))
    script = f"""
        import json, sys, torch
        from fice.datasets import NTDatasets
        root = sys.argv[1]
        d = NTDatasets(url="file://{nt}", root=root, dataset_name="toy")
        g = d[0]
        torch.save({{k: g[k] for k in ("edge_index", "edge_type")}} | {{"rel": g.relation_graph.edge_index,
                    "rel_type": g.relation_graph.edge_type}}, root + "/out.pt")
        print(g.num_nodes, g.num_relations)
    """
    outs = {}
    for name, patches in (("theirs", []), ("ours", ["fice-low-memory-load.patch"])):
        code = fice.make_code_copy(tmp_path / name, patches, tmp_path / f"data_{name}", log=lambda m: None)
        path = tmp_path / f"{name}.py"
        path.write_text(textwrap.dedent(script))
        root = tmp_path / f"root_{name}"
        (root / "raw").mkdir(parents=True)
        (root / "raw" / "toy.nt").symlink_to(nt)
        proc = subprocess.run([str(ENV_PYTHON), str(path), str(root)], cwd=code,
                              env={"PYTHONPATH": f"{code}:{code / 'scripts'}"}, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        outs[name] = (root, proc.stdout.strip())
    (a, sa), (b, sb) = outs["theirs"], outs["ours"]
    assert sa == sb
    for f in ("entity_to_id.json", "relation_to_id.json", "entity_occurrences.json", "relation_occurrences.json"):
        assert (a / "processed" / f).read_bytes() == (b / "processed" / f).read_bytes(), f
    check = f"""
        import torch
        x, y = torch.load("{a}/out.pt"), torch.load("{b}/out.pt")
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) and x[k].dtype == y[k].dtype for k in x)
        print("ok")
    """
    assert _in_env(tmp_path / "ours", check, tmp_path).strip() == "ok"
    # the 1-D unique against theirs on random rows with duplicates, relation count not a power of two
    check = """
        import torch
        from fice.tasks import _unique_rows
        g = torch.Generator().manual_seed(0)
        nodes, rels = torch.randint(0, 50_000, (400_000,), generator=g), torch.randint(0, 93, (400_000,), generator=g)
        a, b = torch.vstack([nodes, rels]).T.unique(dim=0), _unique_rows(nodes, rels, 93)
        assert a.dtype == b.dtype and torch.equal(a, b) and len(a) < len(nodes)
        print("ok")
    """
    assert _in_env(tmp_path / "ours", check, tmp_path).strip() == "ok"


@needs_env
def test_streaming_factor_graph_matches_theirs(tmp_path):
    """fice-streaming-factor-graph changes memory only: the files on disk are the CSC their NeighborSampler builds from
    make_factor_graph and their edge_attr; their sampler over them gives bit-identical subgraphs. Graphs above
    pyg_lib's radix-sort size (~50k edges; below it their CSC sort is unstable, i.e. implementation-defined), with
    self-loops and duplicate triples."""
    code = fice.make_code_copy(tmp_path / "code", fice.VARIANTS["fice_drop"], tmp_path / "data", log=lambda m: None)
    out = _in_env(code, f"""
        import torch
        from torch_geometric.data import Data
        from torch_geometric.sampler.utils import to_csc
        from utils import data_helper as dh
        from utils.neighborhood_sampler import MultigraphNeighborSampler
        for N, R, T, seed in [(2000, 7, 20000, 0), (300, 3, 40000, 1), (50000, 40, 30000, 2)]:
            g = torch.Generator().manual_seed(seed)
            ei, et = torch.randint(0, N, (2, T), generator=g), torch.randint(0, R, (T,), generator=g)
            ei[1, :T // 50] = ei[0, :T // 50]
            ei[:, -100:], et[-100:] = ei[:, :100], et[:100]
            d = Data(edge_index=ei, edge_type=et, num_nodes=N)
            d.dataset_name = "toy"
            full = dh.make_factor_graph(d)
            colptr, row, _ = to_csc(full, device="cpu")
            dh.build_factor_store(d, "{tmp_path}/store_%d" % seed, chunk=4096)
            st = dh.load_factor_store("{tmp_path}/store_%d" % seed)
            c2, r2, _ = st.adj_t.csr()
            assert torch.equal(colptr, c2) and torch.equal(row, r2) and torch.equal(full.edge_attr, st.edge_attr)
            for k in ("num_nodes", "original_num_nodes", "original_num_relations", "dataset_name"):
                assert getattr(st, k) == getattr(full, k), k
            a, b = MultigraphNeighborSampler([10, 10, 10, 10]), MultigraphNeighborSampler([10, 10, 10, 10])
            for k in range(10):
                seeds = torch.randint(0, N + R, (32,), generator=torch.Generator().manual_seed(k)).unique()
                torch.manual_seed(k); x, gx = a.sample(full, seeds)
                torch.manual_seed(k); y, gy = b.sample(st.to("cpu"), seeds)
                assert all(torch.equal(getattr(x, f), getattr(y, f)) for f in ("edge_index", "n_id", "edge_attr"))
                assert torch.equal(gx, gy)
        print("ok")
    """, tmp_path)
    assert out.strip().splitlines()[-1] == "ok"


def test_sync_env_false_uses_env_as_is(tmp_path):
    """fice.sync_env false: no uv sync (it would replace a hand-built env's packages); a missing env is an error."""
    env = tmp_path / "env"
    cfg = {"fice": {"env": str(env), "sync_env": False}}
    calls = []
    with pytest.raises(FileNotFoundError):
        fice.ensure_env(cfg, run=calls.append, log=lambda m: None)
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").touch()
    assert fice.ensure_env(cfg, run=calls.append, log=lambda m: None) == env
    assert calls == []


@needs_env
def test_resume_continues_the_unfinished_run(tmp_path, monkeypatch):
    """fice-resume.patch: a run stopped after epoch 2 continues in its own run dir at epoch 3, and its losses are
    those of an uninterrupted run."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")   # their device check fails on "cpu" with a GPU present
    root = toy_root(tmp_path)
    # their preprocess_data cuts the last query at num_queries -1: two validation queries leave one
    (root / "splits" / "dataset_val" / "raw" / "statistics_based_path.json").write_text(
        json.dumps([_record(Q2, 3), _record(Q1, 7)]))
    nt = tmp_path / "toy.nt"
    nt.write_text("".join(f"{s} {p} {o} .\n" for s, p, o in TOY_NT))
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({"dataset": "Toy", "root": str(root), "graph": {"nt": str(nt)},
                                        "fice": {"train": {"epochs": 3, "device": "cpu", "batch_size": 1, "resume": True}}}))
    cfg = load_config(cfg_path)
    assert "fice-resume.patch" in fice.variant_patches(fice.settings(cfg), "fice_drop")
    fice.export(root, "Toy", ["fice_drop"], log=lambda m: None)
    fice.write_pipeline_datasets(cfg)
    fice.link_graph(cfg)
    code = fice.make_code_copy(fice.code_dir(root, "fice_drop"), fice.variant_patches(fice.settings(cfg), "fice_drop"),
                               fice.data_dir(root), log=lambda m: None)
    out = fice.runs_dir(root, "fice_drop")
    config = fice.write_train_config(cfg, "fice_drop", out / "train_config.yaml")
    assert yaml.safe_load(config.read_text())["resume"] is True

    # stopped after epoch 2, as a walltime kill would leave it
    _in_env(code, f"""
        import sys
        sys.argv = ["train.py", "--config", {str(config)!r}]
        import train
        save_last = train.save_last
        def stop(state):
            save_last(state)
            if state.training_context.current_epoch == 2:
                sys.exit(0)
        train.save_last = stop
        train.main()
    """, tmp_path, env={"CUDA_VISIBLE_DEVICES": ""})
    (stopped,) = fice.run_dirs(out, "run_*")
    assert fice.resumable_run(out) == stopped and fice.run_summary(stopped)["epochs"] == 2

    fice.run_train(cfg, "fice_drop", config)
    assert fice.run_dirs(out, "run_*") == {stopped} and fice.resumable_run(out) is None
    assert (stopped / "checkpoints" / "final_model.pt").exists()
    resumed = fice.run_summary(stopped)
    assert "Resuming" in "".join(p.read_text() for p in (stopped / "logs").glob("*.log"))

    stopped.rename(tmp_path / "resumed_run")
    fice.run_train(cfg, "fice_drop", config)
    (straight,) = fice.run_dirs(out, "run_*")
    whole = fice.run_summary(straight)
    assert resumed["epochs"] == whole["epochs"] == 3
    assert resumed["last"] == pytest.approx(whole["last"], rel=1e-5)
    assert resumed["best_val_loss"] == pytest.approx(whole["best_val_loss"], rel=1e-5)


@needs_env
def test_large_graph_batches_match(tmp_path):
    """fice-large-graph.patch: the batches prepare_batch hands to the model are bit-identical to those without it (only
    the two unread index arrays are gone), also from a copy of the factor graph files (FICE_FACTOR_STORE_DIR)."""
    script = f"""
        import json, os, shutil, sys, torch
        from types import SimpleNamespace as NS
        from torch_geometric.data import Batch, Data
        import train
        from utils import data_helper as dh
        from utils.neighborhood_sampler import MultigraphNeighborSampler
        N, R, T = 5000, 9, 40000
        g = torch.Generator().manual_seed(0)
        d = Data(edge_index=torch.randint(0, N, (2, T), generator=g), edge_type=torch.randint(0, R, (T,), generator=g),
                 num_nodes=N)
        d.dataset_name = "toy"
        d.factor_graph = dh.get_or_build_factor_store(d, "toy_kg")
        config = NS(entity_gnn=NS(source="factor"), relation_gnn=NS(source="factor"), random_walk_pe=0,
                    GNNNeighborhood=[10, 10, 10, 10])
        sampler, out = MultigraphNeighborSampler(config.GNNNeighborhood), []
        for k in range(12):
            queries = []
            for _ in range(8):   # 3 patterns; -1 = variable or unknown term, id 0 and the last id included
                nodes = torch.randint(-1, N, (4,), generator=g)
                nodes[0], nodes[1] = -1, (0 if k % 2 else N - 1)
                queries.append(Data(x=torch.zeros(4, 3), edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
                                    node_embedding_indices=nodes,
                                    edge_embedding_indices=torch.randint(-1, R, (3,), generator=g)))
            torch.manual_seed(k)
            p = train.prepare_batch(d, Batch.from_data_list(queries), config, sampler, train.FICE)
            graph = {{a: v for a, v in p.entity_graph.to_dict().items() if not a.startswith("mapped_")}}
            out.append((graph, p.query_batch.to_dict(), p.graph_num_edges, torch.rand(1)))
        torch.save((out, "mapped_entity_indices" in p.entity_graph), sys.argv[1])
        store = dh.factor_store_dir("toy_kg")
        if os.environ.get("FICE_FACTOR_STORE_DIR") is None:
            shutil.copytree(store, "{tmp_path}/copy/" + store.name, dirs_exist_ok=True)
    """
    path = tmp_path / "batches.py"
    path.write_text(textwrap.dedent(script))
    results = {}
    for name, extra, env in (("before", [], {}), ("after", ["fice-large-graph.patch"], {}),
                             ("copy", ["fice-large-graph.patch"], {"FICE_FACTOR_STORE_DIR": str(tmp_path / "copy")})):
        code = fice.make_code_copy(tmp_path / f"code_{name}", fice.VARIANTS["fice_censored"] + ["fice-resume.patch"] + extra,
                                   tmp_path / "data", log=lambda m: None)
        if name == "copy":           # only the copy can still be read
            (tmp_path / "data" / "toy_kg" / "processed" / "toy_kg_factor_csc" / "row.npy").unlink()
        proc = subprocess.run([str(ENV_PYTHON), str(path), str(tmp_path / f"{name}.pt")], cwd=code, text=True,
                              capture_output=True, env={"PYTHONPATH": f"{code}:{code / 'scripts'}", "WANDB_MODE": "disabled",
                                                        "CUDA_VISIBLE_DEVICES": "", **env})
        assert proc.returncode == 0, proc.stdout + proc.stderr
        results[name] = tmp_path / f"{name}.pt"
    out = _in_env(code, f"""
        import torch
        def same(a, b):
            if torch.is_tensor(a):
                return a.dtype == b.dtype and torch.equal(a, b)
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
            if isinstance(a, (list, tuple)):
                return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
            return a == b
        (a, had), *others = [torch.load(p, weights_only=False) for p in {[str(p) for p in results.values()]!r}]
        assert had and all(g["edge_index"].numel() > 0 for g, *_ in a)
        for b, has in others:
            assert not has and same(a, b)
        print("ok")
    """, tmp_path)
    assert out.strip() == "ok"


@needs_env
@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd not installed")
def test_graph_from_compressed_dump(tmp_path):
    """Only graph.nt.zst there: fice_graph streams it, with the same graph as from graph.nt; a broken dump fails
    even when the parse itself saw nothing wrong."""
    class Ctx:
        def __init__(self, cfg):
            self.cfg, self.root, self.log = cfg, cfg["root"], lambda m: None

        def run_cmd(self, cmd, cwd=None, stamp=False):
            subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, capture_output=True, timeout=120,
                           env={"PATH": "/usr/bin:/bin", "WANDB_MODE": "disabled", "CUDA_VISIBLE_DEVICES": ""})

    lines = [f"<{E}s{i * 7919 % 30011}> <{E}p{i % 5}> <{E}o{i * 104729 % 20011}> .\n" for i in range(60000)]
    (tmp_path / "plain").mkdir()
    (tmp_path / "zst").mkdir()
    (tmp_path / "cut").mkdir()
    (tmp_path / "plain" / "g.nt").write_text("".join(lines))
    packed = tmp_path / "zst" / "g.nt.zst"
    subprocess.run(["zstd", "-q", str(tmp_path / "plain" / "g.nt"), "-o", str(packed)], check=True)
    (tmp_path / "cut" / "g.nt.zst").write_bytes(packed.read_bytes() + b"broken")   # fails after whole lines only
    cfgs = {}
    for name in ("plain", "zst", "cut"):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"dataset": "Toy", "root": str(tmp_path / f"root_{name}"),
                                        "graph": {"nt": str(tmp_path / name / "g.nt")},
                                        "fice": {"variants": ["fice_drop"], "large_graph": True}}))
        cfg = cfgs[name] = load_config(path)
        fice.write_pipeline_datasets(cfg)
        fice.make_code_copy(fice.code_dir(cfg["root"], "fice_drop"), fice.variant_patches(fice.settings(cfg), "fice_drop"),
                            fice.data_dir(cfg["root"]), log=lambda m: None)
        if name == "cut":
            with pytest.raises(RuntimeError, match="zstd failed"):
                fice.run_graph(Ctx(cfg))
        else:
            fice.run_graph(Ctx(cfg))
            fice.check_graph(Ctx(cfg))
    a, b = (fice.data_dir(cfgs[n]["root"]) / "toy_kg" / "processed" for n in ("plain", "zst"))
    for f in ("entity_to_id.json", "relation_to_id.json", "entity_occurrences.json", "relation_occurrences.json",
              "toy_kg_factor_csc/colptr.npy", "toy_kg_factor_csc/row.npy", "toy_kg_factor_csc/edge_attr.npy"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    assert fice.graph_inputs(cfgs["zst"])["size"] == packed.stat().st_size
    assert not (b.parent / "raw" / "toy_kg.nt").is_symlink()


def test_optional_patches_leave_other_configs_alone():
    """The YAGO markers hold the patch list: it must not change unless a config asks for the optional patches."""
    s = fice.settings({})
    assert "large_graph" not in s and fice.variant_patches(s, "fice_drop") == fice.VARIANTS["fice_drop"]
    s = fice.settings({"fice": {"large_graph": True}})
    assert fice.variant_patches(s, "fice_drop")[-1] == "fice-large-graph.patch"
    s = fice.settings({"fice": {"full_literals": True}})
    assert fice.variant_patches(s, "fice_drop")[-1] == "fice-full-literals.patch"


def test_sub_queries_keep_the_graphs_spelling():
    """As for GNCE; the single patterns' counts are still looked up by the labels' (decoded) spelling."""
    escaped, decoded = '"G\\u00E9rard V"', '"Gérard V"'
    graph = [f"?v0 {P1} {escaped} .", f"?v0 {P2} ?v1 .", f"?v1 {P3} ?v2 ."]
    label = [p.replace(escaped, decoded) for p in graph]
    regression, parents, n = fice.export_split(
        [_record(graph, 7)], {_query(graph): {"triple_patterns": label, "counts": {"3": 4}}},
        {p: 5 for p in label}, censored=False)
    objects = [t[2] for r in regression + parents[0]["subqueries"] for t in r["triples"] if t[1] == P1]
    assert set(objects) == {escaped} and len(regression) == 2 and n["singletons"] == 3 and n["singletons_missing"] == 0


@needs_env
def test_full_literals(tmp_path):
    """fice-full-literals: literals with spaces stay whole and apart; a graph without them comes out the same."""
    literals = ['"Secondary schools"@en', '"Secondary roads"@en', '"a . "', '"x"']
    spaced = TOY_NT + [(A, P3, o) for o in literals]
    order = ["fice-low-memory-load.patch"]
    script = """
        import json, sys
        from fice.datasets import NTDatasets
        for name in sys.argv[2:]:
            NTDatasets(url=f"file:///{name}.nt", root=f"{sys.argv[1]}/{name}", dataset_name=name)
    """
    path = tmp_path / "load.py"
    path.write_text(textwrap.dedent(script))
    maps = {}
    for version, patches in (("theirs", order), ("whole", order + ["fice-full-literals.patch"])):
        code = fice.make_code_copy(tmp_path / version, patches, tmp_path / f"data_{version}", log=lambda m: None)
        sets = [("plain", TOY_NT, " "), ("spaced", spaced, " ")] + ([("tabs", spaced, "\t")] if version == "whole" else [])
        for name, triples, sep in sets:
            raw = tmp_path / f"root_{version}" / name / "raw"
            raw.mkdir(parents=True)
            (raw / f"{name}.nt").write_text("".join(sep.join(t) + " .\n" for t in triples))
        proc = subprocess.run([str(ENV_PYTHON), str(path), str(tmp_path / f"root_{version}"), *(t[0] for t in sets)], cwd=code,
                              env={"PYTHONPATH": f"{code}:{code / 'scripts'}"}, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        for name, *_ in sets:
            maps[version, name] = (tmp_path / f"root_{version}" / name / "processed" / "entity_to_id.json").read_text()
    assert maps["theirs", "plain"] == maps["whole", "plain"]
    assert set(literals) <= set(json.loads(maps["whole", "spaced"]))
    assert maps["whole", "tabs"] == maps["whole", "spaced"]
    assert '"Secondary' in json.loads(maps["theirs", "spaced"]) and '"Secondary schools"@en' not in json.loads(maps["theirs", "spaced"])
