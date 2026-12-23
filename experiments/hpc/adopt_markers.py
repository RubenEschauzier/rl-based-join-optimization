"""Adopt the done-markers of a pipeline root that was copied from another checkout (e.g. the VW to the HPC).

Markers store each step's inputs, and those hold absolute paths, so after a copy every step looks changed. This
rewrites a marker only if its inputs equal the current ones once the old checkout path is replaced by this one;
anything else is left alone (and reported), so a step with really different inputs still reruns.

    python experiments/hpc/adopt_markers.py --config CONFIG --old-repo /users/reschauz/wdbench_prepare
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pipeline import prepare, train  # noqa: E402
from src.pipeline.config import REPO, load_config  # noqa: E402
from src.pipeline.runner import Runner, _digest, _jsonable  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--old-repo", required=True, help="absolute path of the checkout the markers were written in")
    a = p.parse_args()
    cfg = load_config(a.config)
    old, new = a.old_repo.rstrip("/"), str(REPO)
    steps = {**prepare.build_registry(cfg)._steps, **train.build_registry(cfg)._steps}
    runner = Runner(cfg, prepare.build_registry(cfg), echo=False)
    for marker_path in sorted((runner.root / ".done").iterdir()):
        step = steps.get(marker_path.name)
        if step is None:
            continue
        marker = json.loads(marker_path.read_text())
        now = json.loads(json.dumps(_jsonable(runner._inputs(step))))
        if marker.get("inputs_digest") == _digest(runner._inputs(step)):
            print(f"  ok       {step.name}")
            continue
        moved = json.loads(json.dumps(marker.get("inputs")).replace(old, new))
        if moved != now:
            print(f"  CHANGED  {step.name}: inputs differ beyond the path, left as is (the step reruns)")
            continue
        marker.update(inputs=now, inputs_digest=_digest(runner._inputs(step)), adopted_from=old)
        marker_path.write_text(json.dumps(marker, indent=2) + "\n")
        print(f"  adopted  {step.name}")


if __name__ == "__main__":
    main()
