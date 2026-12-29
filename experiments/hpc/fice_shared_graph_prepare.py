"""FICE prepare for a second workload on a graph that another pipeline root already processed (WDBench BGPgen, E5):
only fice_setup and fice_export run here, never fice_graph.

fice_graph's link_graph deletes data/<graph>/processed before it rebuilds, so it must not run in a root that shares
the graph. Here data/<graph> is a directory of this root whose `processed` is a link to --graph-root's (deleting a
link with shutil.rmtree fails, a second guard), and --graph-root's fice_graph marker and graph_build.json are copied,
so train finds the graph prepared.

    python experiments/hpc/fice_shared_graph_prepare.py --config CONFIG --graph-root data/pipeline/wdbench
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pipeline import prepare  # noqa: E402
from src.pipeline.config import load_config, repo_path  # noqa: E402
from src.pipeline.methods import fice  # noqa: E402
from src.pipeline.runner import Runner  # noqa: E402
from src.pipeline.steps import Registry  # noqa: E402


def registry(cfg, names):
    full, r = prepare.build_registry(cfg), Registry()
    for name in names:
        r.add(full[name])
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--graph-root", required=True, help="pipeline root whose fice_graph is done")
    a = p.parse_args()
    cfg = load_config(a.config)
    root, other = Path(cfg["root"]), repo_path(a.graph_root).resolve()
    if root.resolve() == other:
        raise SystemExit("--graph-root is this config's root")
    graph = fice.graph_name(cfg["dataset"])
    source = fice.data_dir(other) / graph / "processed"
    if not (other / ".done" / "fice_graph").exists() or not source.is_dir():
        raise SystemExit(f"{other}: fice_graph is not done")

    if prepare.main(["--config", a.config], registry=registry(cfg, ["fice_setup"])) != 0:
        return 1
    target = fice.data_dir(root) / graph
    target.mkdir(parents=True, exist_ok=True)
    link = target / "processed"
    if link.is_symlink():
        if link.resolve() != source.resolve():
            raise SystemExit(f"{link} points to {link.resolve()}, not {source}")
    elif link.exists():
        raise SystemExit(f"{link} is a real directory: this root built its own graph, nothing to share")
    else:
        link.symlink_to(source.resolve(), target_is_directory=True)
    raw = target / "raw" / f"{graph}.nt"        # their loader downloads the dump when this file is missing, even though
    raw.parent.mkdir(exist_ok=True)             # it only reads `processed`; empty, as link_graph leaves it
    if not raw.exists():
        raw.touch()
    (root / ".done").mkdir(exist_ok=True)
    for src, dst in ((other / ".done" / "fice_graph", root / ".done" / "fice_graph"),
                     (fice.method_dir(other) / "graph_build.json", fice.method_dir(root) / "graph_build.json")):
        if not dst.exists():
            shutil.copy2(src, dst)
    print(f"{link} -> {source}; fice_graph marker taken over from {other}", flush=True)
    fice.check_graph(type("Ctx", (), {"cfg": cfg, "root": root})())

    # the shared steps must be done (adopted markers): they are in the plan only because fice_export needs them
    names = ["splits", "external_test", "stats", "labels", "fice_setup", "fice_export"]
    runs = [step.name for step, reason in Runner(cfg, registry(cfg, names)).status() if reason is not None]
    if set(runs) - {"fice_export"}:
        raise SystemExit(f"would also run {sorted(set(runs) - {'fice_export'})}: adopt the copied markers first "
                         "(experiments/hpc/adopt_markers.py)")
    return prepare.main(["--config", a.config], registry=registry(cfg, names))


if __name__ == "__main__":
    sys.exit(main())
