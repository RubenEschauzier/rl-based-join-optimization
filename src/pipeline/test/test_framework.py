"""Stage 1: config defaults, dependency order, markers and resume, --from, --only, --dry-run, logs."""
import json
import sys

import pytest
import yaml

from src.pipeline import prepare
from src.pipeline.config import REPO, ConfigError, load_config, method_config
from src.pipeline.runner import Runner, StepFailed
from src.pipeline.steps import PlanError, Registry, Step


def _config(tmp_path, **extra):
    cfg = {"dataset": "toy", "root": str(tmp_path / "root"), "methods": ["ours", "gnce", "qlever"], **extra}
    path = tmp_path / "toy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


class Toy:
    """Records which steps ran; `fail` makes a step raise once."""

    def __init__(self):
        self.ran, self.fail = [], set()

    def fn(self, name):
        def run(ctx):
            if name in self.fail:
                self.fail.discard(name)
                raise RuntimeError("boom")
            ctx.log(f"working on {name}")
            self.ran.append(name)
        return run

    def registry(self):
        r = Registry()
        # registered out of dependency order on purpose
        r.add(Step("ours_b", self.fn("ours_b"), needs=("ours_a", "labels"), method="ours"))
        r.add(Step("stats", self.fn("stats"), needs=("splits",), inputs=lambda c: c["timeout_s"]))
        r.add(Step("splits", self.fn("splits"), inputs=lambda c: c["splits"]))
        r.add(Step("labels", self.fn("labels"), needs=("splits",)))
        r.add(Step("ours_a", self.fn("ours_a"), needs=("stats",), method="ours", inputs=lambda c: c.get("ours")))
        r.add(Step("gnce_x", self.fn("gnce_x"), needs=("labels",), method="gnce"))
        r.add(Step("gnce_y", self.fn("gnce_y"), needs=("gnce_x",), method="gnce"))
        r.add(Step("fice_z", self.fn("fice_z"), needs=("labels",), method="fice"))
        return r


@pytest.fixture
def toy(tmp_path):
    t = Toy()
    cfg = load_config(_config(tmp_path))
    return t, Runner(cfg, t.registry(), echo=False)


def _pos(seq):
    return {n: i for i, n in enumerate(seq)}


# config ----------------------------------------------------------------------------------------------------------
def test_config_defaults_and_overrides(tmp_path):
    cfg = load_config(_config(tmp_path, splits={"val": 0.2}, external_test=[{"name": "w", "source": "x.txt"}]))
    assert cfg["splits"] == {"heldout_templates": 0, "val": 0.2, "test": "generated", "seed": 0}
    assert cfg["labels"]["subquery_timeout_s"] == 15
    assert cfg["external_test"][0]["count_timeout_s"] == 300 and cfg["external_test"][0]["source"] == str(REPO / "x.txt")
    assert method_config(cfg, "gnce", {"epochs": 40, "lr": 1e-4}) == {"epochs": 40, "lr": 1e-4}
    cfg2 = load_config(_config(tmp_path, gnce={"epochs": 5}))
    assert method_config(cfg2, "gnce", {"epochs": 40, "lr": 1e-4}) == {"epochs": 5, "lr": 1e-4}


@pytest.mark.parametrize("bad", [{"methods": ["ours", "nope"]}, {"generate": {"kind": "magic"}},
                                 {"generate": {"kind": "import"}}, {"root": ""},
                                 {"external_test": [{"name": "a", "source": "x"}, {"name": "a", "source": "y"}]}])
def test_config_rejects(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(_config(tmp_path, **bad))


# plan ------------------------------------------------------------------------------------------------------------
def test_dependency_order(toy):
    t, runner = toy
    order = [s.name for s, _ in runner.status()]
    assert set(order) == {"splits", "stats", "labels", "ours_a", "ours_b", "gnce_x", "gnce_y"}   # no fice
    pos = _pos(order)
    for s, _ in runner.status():
        for n in s.needs:
            assert pos[n] < pos[s.name], (n, s.name)
    ran = runner.run()
    assert ran == order and t.ran == order


def test_unknown_need_and_cycle():
    r = Registry()
    r.add(Step("a", lambda c: None, needs=("missing",)))
    with pytest.raises(PlanError, match="unknown"):
        r.plan(["ours"])
    r = Registry()
    r.add(Step("a", lambda c: None, needs=("b",)))
    r.add(Step("b", lambda c: None, needs=("a",)))
    with pytest.raises(PlanError, match="cycle"):
        r.plan(["ours"])
    with pytest.raises(PlanError, match="twice"):
        r.add(Step("a", lambda c: None))


def test_rerun_does_nothing(toy):
    t, runner = toy
    runner.run()
    t.ran.clear()
    assert runner.run() == [] and t.ran == []
    assert all(reason is None for _, reason in runner.status())


def test_resume_after_failed_step(toy):
    t, runner = toy
    t.fail.add("labels")
    with pytest.raises(StepFailed, match="labels"):
        runner.run()
    assert t.ran == ["splits", "stats"]                    # stopped at the failure
    assert runner.read_marker("labels") is None
    log = (runner.root / "logs" / "labels.log").read_text()
    assert "FAILED" in log and "RuntimeError: boom" in log
    t.ran.clear()
    ran = runner.run()
    assert "splits" not in ran and "stats" not in ran      # done before the failure: not rerun
    assert ran[0] == "labels" and set(ran) == {"labels", "ours_a", "ours_b", "gnce_x", "gnce_y"}


def test_failed_forced_step_is_not_done_afterwards(toy):
    t, runner = toy
    runner.run()
    t.ran.clear()
    t.fail.add("labels")
    with pytest.raises(StepFailed):
        runner.run(from_step="labels")
    assert runner.read_marker("labels") is None            # the old marker does not survive a failed rerun
    ran = runner.run()
    assert ran == ["labels", "ours_b", "gnce_x", "gnce_y"]


def test_from_reruns_step_and_dependents_only(toy):
    t, runner = toy
    runner.run()
    t.ran.clear()
    before = {n: runner.read_marker(n)["finished"] for n in ("splits", "stats", "ours_a")}
    ran = runner.run(from_step="labels")
    assert ran == ["labels", "ours_b", "gnce_x", "gnce_y"] == t.ran
    assert {n: runner.read_marker(n)["finished"] for n in before} == before
    with pytest.raises(PlanError):
        runner.run(from_step="nope")
    with pytest.raises(PlanError, match="not in this plan"):
        runner.run(from_step="fice_z")                     # fice is not among the config's methods


def test_only_skips_other_methods(toy):
    t, runner = toy
    ran = runner.run(only="gnce")
    assert ran == ["splits", "labels", "gnce_x", "gnce_y"]  # the shared steps gnce needs; stats only feeds ours
    t.ran.clear()
    ran = runner.run(only="ours")
    assert ran == ["stats", "ours_a", "ours_b"]
    assert runner.run(only="qlever") == []                 # a method without steps
    with pytest.raises(PlanError, match="--only fice"):
        runner.run(only="fice")


def test_only_with_from(toy):
    t, runner = toy
    runner.run()
    assert runner.run(only="gnce", from_step="labels") == ["labels", "gnce_x", "gnce_y"]
    # ours_b depends on labels, which is now newer: it reruns the next time ours is prepared
    assert dict((s.name, r) for s, r in runner.status())["ours_b"] == "'labels' is newer"
    assert runner.run(only="ours") == ["ours_b"]


def test_inputs_change_reruns(tmp_path):
    t = Toy()
    path = _config(tmp_path)
    Runner(load_config(path), t.registry(), echo=False).run()
    t.ran.clear()
    runner = Runner(load_config(_config(tmp_path, timeout_s=300)), t.registry(), echo=False)
    reasons = dict((s.name, r) for s, r in runner.status())
    assert reasons["stats"] == "inputs changed" and reasons["splits"] is None and reasons["labels"] is None
    assert runner.run() == ["stats", "ours_a", "ours_b"]
    marker = runner.read_marker("stats")
    assert marker["inputs"] == 300 and marker["config"].endswith("toy.yaml") and "git_commit" in marker


def test_check_failure_leaves_no_marker(toy):
    t, runner = toy
    def bad_check(ctx):
        raise AssertionError("output missing")
    r = Registry()
    r.add(Step("splits", t.fn("splits"), check=bad_check))
    runner.registry = r
    with pytest.raises(StepFailed, match="output missing"):
        runner.run()
    assert runner.read_marker("splits") is None


def test_run_cmd_logs_and_fails(toy):
    _, runner = toy
    r = Registry()
    r.add(Step("ok", lambda ctx: ctx.run_cmd([sys.executable, "-c", "print('hello from child')"])))
    r.add(Step("bad", lambda ctx: ctx.run_cmd([sys.executable, "-c", "import sys; sys.exit(3)"]), needs=("ok",)))
    runner.registry = r
    with pytest.raises(StepFailed, match="exited with 3"):
        runner.run()
    assert "hello from child" in (runner.root / "logs" / "ok.log").read_text()
    assert runner.read_marker("ok") is not None and runner.read_marker("bad") is None


# CLI -------------------------------------------------------------------------------------------------------------
def test_cli_dry_run_runs_nothing(tmp_path, capsys):
    t = Toy()
    path = _config(tmp_path)
    assert prepare.main(["--config", str(path), "--dry-run"], registry=t.registry()) == 0
    out = capsys.readouterr().out
    assert t.ran == [] and "run   splits" in out and "not done" in out
    assert not (tmp_path / "root" / ".done").exists()
    assert prepare.main(["--config", str(path), "--only", "gnce"], registry=t.registry()) == 0
    capsys.readouterr()
    assert prepare.main(["--config", str(path), "--dry-run", "--from", "labels"], registry=t.registry()) == 0
    out = capsys.readouterr().out
    assert "done  splits" in out and "run   labels" in out and "--from" in out
    assert prepare.main(["--config", str(path), "--only", "fice"], registry=t.registry()) == 1


def test_real_step_graph_plans(tmp_path, capsys):
    """The declared prepare graph has no cycles or unknown needs, and --only selects as the spec says."""
    path = _config(tmp_path, methods=["ours", "gnce", "fice", "qlever", "e8f"],
                   external_test=[{"name": "t", "source": "x.txt"}])
    assert prepare.main(["--config", str(path), "--dry-run"]) == 0
    runner = Runner(load_config(path), prepare.build_registry(), echo=False)
    names = [s.name for s, _ in runner.status(only="gnce")]
    assert names == ["splits", "external_test", "labels", "gnce_setup", "gnce_export", "gnce_rdf2vec",
                     "gnce_embeddings"]
    assert all(s.method in (None, "fice") for s, _ in runner.status(only="fice"))
    with pytest.raises(StepFailed, match="run src.pipeline.generate first"):
        runner.run()                                    # splits, before anything was generated
    with pytest.raises(StepFailed, match="not built yet"):
        runner._run_step(runner.registry["e8f_slim"], "test")
