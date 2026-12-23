"""prepare: shared steps, then each method's steps (PIPELINE_SPEC section 5).

    python -m src.pipeline.prepare --config experiments/experiment_configs/pipeline/yago.yaml [--dry-run]
        [--from STEP] [--only METHOD]
"""
import argparse
import sys

from src.pipeline import external_test, shared
from src.pipeline.methods import fice, gcare, gnce
from src.pipeline.methods import quotient_encoder as qf
from src.pipeline.config import ConfigError, load_config
from src.pipeline.runner import Runner, StepFailed
from src.pipeline.steps import PlanError, Registry, Step


def _not_built(stage):
    def run(ctx):
        raise NotImplementedError(f"step '{ctx.step.name}' is not built yet (PIPELINE_SPEC build stage {stage})")
    return run


def _section(*keys):
    return lambda cfg: {k: cfg.get(k) for k in keys}


def _export_inputs(cfg):
    """The gnce section without its rdf2vec settings: they only change the embeddings, not the export."""
    g = cfg.get("gnce")
    if isinstance(g, dict) and "rdf2vec" in g:
        g = {k: v for k, v in g.items() if k != "rdf2vec"} or None   # only rdf2vec: as without a gnce section
    return {"gnce": g}


def build_registry(cfg=None):
    """The step graph. Step bodies are filled in by the build stages of PIPELINE_SPEC section 12. cfg: only for the
    steps a setting adds (gnce.rdf2vec.inductive); without it, the steps every config has."""
    r = Registry()
    add = r.add
    # shared (5.1)
    add(Step("splits", shared.run_splits, check=shared.check_splits, inputs=_section("generate", "splits"),
             after=("generate_*",)))
    add(Step("external_test", external_test.run, check=external_test.check, inputs=external_test.source_digest))
    add(Step("stats", shared.run_stats, needs=("splits", "external_test"), check=shared.check_stats,
             inputs=_section("timeout_s")))
    add(Step("labels", shared.run_labels, needs=("splits",), check=shared.check_labels, inputs=_section("labels")))
    # ours: the quotient encoder (src/pipeline/methods/quotient_encoder.py)
    add(Step("qf_hcs", qf.run_hcs, method="ours", check=qf.check_hcs,
             inputs=qf.index_inputs))
    add(Step("qf_build", qf.run_build, needs=("qf_hcs",), method="ours", check=qf.check_build,
             inputs=qf.index_inputs))
    add(Step("featurise_scalar", qf.run_featurise, needs=("stats", "labels"), method="ours",
             check=qf.check_featurise))
    # gnce
    # gnce: official code, two variants (src/pipeline/methods/gnce.py)
    add(Step("gnce_setup", gnce.run_setup, method="gnce", check=gnce.check_setup, inputs=gnce.setup_inputs))
    add(Step("gnce_export", gnce.run_export, needs=("labels", "external_test"), method="gnce",
             check=gnce.check_export, inputs=_export_inputs))
    add(Step("gnce_rdf2vec", gnce.run_rdf2vec, needs=("gnce_setup", "gnce_export"), method="gnce",
             check=gnce.check_rdf2vec, inputs=gnce.rdf2vec_inputs))
    add(Step("gnce_embeddings", gnce.run_embeddings, needs=("gnce_export", "gnce_rdf2vec"), method="gnce"))
    if cfg is not None and gnce.inductive(cfg):        # E4b: deployed GNCE, embeddings from the training constants' walks only
        add(Step("gnce_rdf2vec_inductive", gnce.run_rdf2vec_inductive, needs=("gnce_rdf2vec",), method="gnce",
                 check=gnce.check_rdf2vec_inductive, inputs=gnce.rdf2vec_inputs))
    # fice: official code, two variants (src/pipeline/methods/fice.py)
    add(Step("fice_setup", fice.run_setup, method="fice", check=fice.check_setup, inputs=fice.setup_inputs))
    add(Step("fice_graph", fice.run_graph, needs=("fice_setup",), method="fice", check=fice.check_graph,
             inputs=fice.graph_inputs))
    add(Step("fice_export", fice.run_export, needs=("fice_setup", "labels", "stats"), method="fice",
             check=fice.check_export, inputs=_section("fice")))
    # gcare: G-CARE's non-learned estimators, official code (src/pipeline/methods/gcare.py, paper/GCARE_SPEC.md)
    add(Step("gcare_setup", gcare.run_setup, method="gcare", check=gcare.check_setup, inputs=gcare.setup_inputs))
    add(Step("gcare_graph", gcare.run_graph, method="gcare", check=gcare.check_graph, inputs=gcare.graph_inputs))
    # e8f (optional, internal ablation)
    add(Step("e8f_rdf2vec", _not_built("e8f"), needs=("splits", "external_test"), method="e8f",
             inputs=_section("e8f")))
    add(Step("e8f_slim", _not_built("e8f"), needs=("e8f_rdf2vec",), method="e8f"))
    add(Step("e8f_profiles", _not_built("e8f"), needs=("stats",), method="e8f"))
    add(Step("e8f_contextualizer", _not_built("e8f"), needs=("e8f_slim", "e8f_profiles"), method="e8f",
             inputs=_section("e8f")))
    add(Step("e8f_featurise", _not_built("e8f"), needs=("e8f_contextualizer", "labels"), method="e8f"))
    return r


def common_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="dataset config, experiments/experiment_configs/pipeline/*.yaml")
    p.add_argument("--dry-run", action="store_true", help="print the step plan and what is done, run nothing")
    p.add_argument("--from", dest="from_step", help="rerun this step and every step that depends on it")
    p.add_argument("--only", help="only this method's steps (and the shared steps they need)")
    return p


def main(argv=None, registry=None):
    args = common_args("Prepare a dataset for every method in its config.").parse_args(argv)
    try:
        cfg = load_config(args.config)
        runner = Runner(cfg, registry or build_registry(cfg))
        print(runner.describe(only=args.only, from_step=args.from_step))
        if args.dry_run:
            return 0
        ran = runner.run(only=args.only, from_step=args.from_step)
        print(f"prepare: {len(ran)} step(s) run" + (f": {', '.join(ran)}" if ran else ", everything was done"))
        return 0
    except (ConfigError, PlanError, StepFailed) as e:
        print(f"prepare: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
