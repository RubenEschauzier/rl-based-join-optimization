"""The monitor of plan_loss_offline on the fine-tuning queries (FIT) as well as the held-out ones (MONITOR), per
saved epoch: does the fine-tuning lower the plan regret on the queries it trains on?

    PYTHONPATH=. python -m src.supervised_value_estimation.amortized_dp.plan_loss_offline_eval RUN [RUN ...]
        [--epochs 0 2 4 6 8]

Same split as plan_loss_offline (its --seed and --monitor from args.json). -> OUT/eval_fit_vs_monitor.txt (appended).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from src.models.model_instantiator import ModelFactory
from src.supervised_value_estimation.amortized_dp.plan_loss_offline import BINS, OUT, load_items, monitor, summarise


def load_epoch(config, run, epoch, device):
    model = ModelFactory(config).load_gine_conv()
    d = run / f"epoch-{epoch}" / "model"
    model.embedding_model.load_state_dict(torch.load(d / "embedding_model.pt", map_location="cpu"))
    model.heads[0].load_state_dict(torch.load(d / "head_cardinality.pt", map_location="cpu"))
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--epochs", type=int, nargs="+", default=[0, 2, 4, 6, 8])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, _ = load_items(device, print)
    out = open(OUT / "eval_fit_vs_monitor.txt", "a")

    def say(s):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    split = None
    for name in a.runs:
        run = OUT / name
        args = json.load(open(run / "args.json"))
        order = np.random.default_rng(args["seed"]).permutation(len(items))
        if split != (args["seed"], args["monitor"]):
            split = (args["seed"], args["monitor"])
        held = [items[i] for i in order[:args["monitor"]]]
        fit = [items[i] for i in order[args["monitor"]:]]
        say(f"== {name} (alpha {args['alpha']}, l2sp {args['l2sp']}, replay {args['replay']}): "
            f"fit {len(fit)}, monitor {len(held)}; DP regret gm [by size] > 2x, plan loss, family L1")
        for e in a.epochs:
            if not (run / f"epoch-{e}").exists():
                continue
            model = load_epoch(args["config"], run, e, device)
            for label, part in (("FIT", fit), ("MONITOR", held)):
                m = summarise(monitor(model, part, device, args["tau"]))
                bins = " ".join(f"{lo}-{hi} {m[f'monitor_gm_{lo}_{hi}']:.3f}" for lo, hi in BINS)
                say(f"  epoch {e} {label:7s} gm {m['monitor_gm']:.4f} [{bins}] > 2x {m['monitor_gt2x']:.3f} "
                    f"plan {m['monitor_plan_loss']:.4f} L1 {m['monitor_l1']:.4f}")


if __name__ == "__main__":
    main()
