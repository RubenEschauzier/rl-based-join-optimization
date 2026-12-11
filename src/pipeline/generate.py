"""generate: the dataset's queries into `<root>/queries/` (PIPELINE_SPEC section 4), one step per shape.

    python -m src.pipeline.generate --config experiments/experiment_configs/pipeline/yago.yaml [--dry-run] [--from STEP]

Built so far: `generate.kind: import` (importer.py) and `bgpgen` (generators/bgpgen.py). `ours` (VW hosts,
--local, --yes) is build stage 9.
"""
import argparse
import sys

from src.pipeline.config import ConfigError, load_config
from src.pipeline.generators import bgpgen
from src.pipeline.importer import ImportFormatError, kept_path, failed_path, import_shape, source_files
from src.pipeline.runner import Runner, StepFailed
from src.pipeline.steps import PlanError, Registry, Step


def _inputs(cfg):
    return {"generate": cfg["generate"]}


def _import_step(shape):
    def run(ctx):
        import_shape(ctx.cfg["generate"], shape, ctx.path("queries"), log=ctx.log)

    def check(ctx):
        if not kept_path(ctx.path("queries"), shape).exists() and not failed_path(ctx.path("queries"), shape).exists():
            raise RuntimeError(f"no queries written for {shape}")

    return Step(f"generate_{shape}", run, check=check, inputs=_inputs)


def _bgpgen_step(shape):
    return Step(f"generate_{shape}", lambda ctx: bgpgen.generate_shape(ctx, shape),
                check=lambda ctx: bgpgen.check_shape(ctx, shape), inputs=bgpgen.inputs)


def _not_built(stage):
    def run(ctx):
        raise NotImplementedError(f"generate.kind '{ctx.cfg['generate']['kind']}' is not built yet "
                                  f"(PIPELINE_SPEC build stage {stage})")
    return run


def build_registry(cfg):
    r = Registry()
    kind = cfg["generate"]["kind"]
    if kind == "import":
        for shape in source_files(cfg["generate"]):
            r.add(_import_step(shape))
    elif kind == "bgpgen":
        for shape in cfg["generate"]["shapes"]:
            r.add(_bgpgen_step(shape))
    else:
        for shape in cfg["generate"]["shapes"]:
            r.add(Step(f"generate_{shape}", _not_built(9), inputs=_inputs))
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate or import a dataset's queries.")
    p.add_argument("--config", required=True, help="dataset config, experiments/experiment_configs/pipeline/*.yaml")
    p.add_argument("--dry-run", action="store_true", help="print the step plan and what is done, run nothing")
    p.add_argument("--from", dest="from_step", help="rerun this step and every step that depends on it")
    args = p.parse_args(argv)
    try:
        cfg = load_config(args.config)
        runner = Runner(cfg, build_registry(cfg))
        print(runner.describe(from_step=args.from_step))
        if args.dry_run:
            return 0
        ran = runner.run(from_step=args.from_step)
        print(f"generate: {len(ran)} step(s) run" + (f": {', '.join(ran)}" if ran else ", everything was done"))
        return 0
    except (ConfigError, PlanError, StepFailed, ImportFormatError, FileNotFoundError) as e:
        print(f"generate: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
