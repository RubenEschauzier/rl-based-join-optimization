"""FICE's graph and query sets of a dataset again, with whole literals (fice.full_literals), in a root of their own, so
the runs in the dataset's root (code, graph, query sets, markers) stay as they are.

The new root links the splits, external_test, stats and labels of the config's root and takes their markers over; then
fice_setup, fice_graph and fice_export run there. The FICE env is used as it is (a training may be running in it).

    python experiments/hpc/fice_literals_prepare.py --config CONFIG --root data/pipeline/wdbench_literals \
        --out-config wdbench_literals.yaml [--dry-run]
"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pipeline import prepare  # noqa: E402
from src.pipeline.config import load_config, repo_path  # noqa: E402
from src.pipeline.runner import Runner  # noqa: E402
from src.pipeline.steps import Registry  # noqa: E402

SHARED = ["splits", "external_test", "stats", "labels"]
STEPS = ["fice_setup", "fice_graph", "fice_export"]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--root", required=True, help="the new root")
    p.add_argument("--out-config", required=True, help="where the new root's config is written")
    p.add_argument("--dry-run", action="store_true", help="links, markers and config only; prints the plan")
    a = p.parse_args()
    other, root = Path(load_config(a.config)["root"]).resolve(), repo_path(a.root)
    if root.resolve() == other:
        raise SystemExit("--root is this config's root")
    raw = yaml.safe_load(open(a.config))
    raw["root"] = a.root
    raw["fice"] = {**(raw.get("fice") or {}), "full_literals": True, "sync_env": False}
    Path(a.out_config).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_config).write_text(yaml.safe_dump(raw, sort_keys=False))

    (root / ".done").mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        link = root / name
        if link.is_symlink():
            if link.resolve() != (other / name).resolve():
                raise SystemExit(f"{link} points to {link.resolve()}, not {other / name}")
        else:
            link.symlink_to(other / name, target_is_directory=True)      # fails if a real directory is there
        shutil.copy2(other / ".done" / name, root / ".done" / name)

    cfg = load_config(a.out_config)
    full, registry = prepare.build_registry(), Registry()
    for name in SHARED + STEPS:
        registry.add(full[name])
    runs = [step.name for step, reason in Runner(cfg, registry).status() if reason is not None]
    if set(runs) & set(SHARED):                  # they would write through the links into the other root
        raise SystemExit(f"would also run {sorted(set(runs) & set(SHARED))}: {other}'s markers do not match the config")
    return prepare.main(["--config", a.out_config] + (["--dry-run"] if a.dry_run else []), registry=registry)


if __name__ == "__main__":
    sys.exit(main())
