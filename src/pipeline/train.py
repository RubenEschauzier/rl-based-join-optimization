"""train: one step per trained model (PIPELINE_SPEC section 7, build stage 8).

    python -m src.pipeline.train --config experiments/experiment_configs/pipeline/yago.yaml [--dry-run]
        [--from STEP] [--only METHOD]

Same registry, markers, logs and --from / --only as prepare; markers and logs share <root>/.done and <root>/logs, so
train steps carry a `train_` prefix. A train step reruns when one of prepare's steps it reads finished after it (its
`after` markers), and refuses to run while one of them is not done.

| Step | Method | Writes |
|---|---|---|
| train_ours | ours | methods/ours/runs/, methods/ours/trained.json["ours"] |
| train_gnce_env | gnce | methods/gnce/train_env.json (CUDA torch env, or CPU fallback) |
| train_gnce_drop, train_gnce_censored | gnce | methods/gnce/runs/<variant>/, methods/gnce/trained.json[<variant>] |
| train_gnce_{drop,censored}_inductive | gnce | with gnce.rdf2vec.inductive (E4b): runs/<variant>_inductive/ |
| train_fice_drop, train_fice_censored | fice | methods/fice/runs/<variant>/, methods/fice/trained.json[<variant>] |

Only the variants in the config's `gnce.variants` / `fice.variants` get a step. `qlever` trains nothing.
"""
import sys

from src.pipeline.config import ConfigError, load_config
from src.pipeline.methods import fice, gnce
from src.pipeline.methods import quotient_encoder as qf
from src.pipeline.prepare import common_args
from src.pipeline.runner import Runner, StepFailed
from src.pipeline.steps import PlanError, Registry, Step


def build_registry(cfg):
    r = Registry()
    add = r.add
    add(Step("train_ours", qf.run_train, method="ours", check=qf.check_train, inputs=qf.train_inputs,
             after=qf.PREPARED))
    add(Step("train_gnce_env", gnce.run_train_env, method="gnce", check=gnce.check_train_env,
             inputs=gnce.train_env_inputs, after=("gnce_setup",)))
    for variant in gnce.settings(cfg)["variants"]:
        add(Step(f"train_{variant}", gnce.make_train_run(variant), needs=("train_gnce_env",), method="gnce",
                 check=gnce.make_train_check(variant), inputs=gnce.train_inputs, after=gnce.PREPARED))
    if gnce.inductive(cfg):        # E4b, after the transductive runs
        for variant in gnce.settings(cfg)["variants"]:
            name = variant + gnce.INDUCTIVE
            add(Step(f"train_{name}", gnce.make_train_run(variant, inductive=True), needs=("train_gnce_env",),
                     method="gnce", check=gnce.make_train_check(name), inputs=gnce.train_inputs,
                     after=gnce.PREPARED + ("gnce_rdf2vec_inductive",)))
    for variant in fice.settings(cfg)["variants"]:
        add(Step(f"train_{variant}", fice.make_train_run(variant), method="fice",
                 check=fice.make_train_check(variant), inputs=fice.train_inputs, after=fice.PREPARED))
    return r


def main(argv=None, registry=None):
    args = common_args("Train every method in a dataset's config.").parse_args(argv)
    try:
        cfg = load_config(args.config)
        runner = Runner(cfg, registry or build_registry(cfg))
        print(runner.describe(only=args.only, from_step=args.from_step))
        if args.dry_run:
            return 0
        ran = runner.run(only=args.only, from_step=args.from_step)
        print(f"train: {len(ran)} step(s) run" + (f": {', '.join(ran)}" if ran else ", everything was done"))
        return 0
    except (ConfigError, PlanError, StepFailed) as e:
        print(f"train: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
