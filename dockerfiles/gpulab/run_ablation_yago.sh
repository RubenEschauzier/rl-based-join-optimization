#!/usr/bin/env bash
# Retrained ablation of our model on YAGO (EVALUATION_PLAN E3) in one GPULab job. Submitted by
# submit_budgets_yago.sh ablation.
#   run_ablation_yago.sh no_graph|no_blocks 1000
# Same data, index, seed, epochs and learning rate as run_budgets_yago.sh's run of that block budget; no_graph replaces both
# GNNs by one learned vector per predicate and one for all constants, and keeps every exact statistic. no_blocks removes only
# the block graph and its GNN: the constants' local graphs stay, with every entity in the same block.
# The code is in repo_ablation, so that a budget job that is running keeps its own.
set -euo pipefail

VARIANT=${1:?no_graph or no_blocks}; BUDGET=${2:?block budget}
case $VARIANT in
    no_graph) FLAG=statistics_only ;;
    no_blocks) FLAG=neighbourhood_only ;;
    *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
WORK=${WORK:-/project_ghent/ours_yago}
NAME=yago_${VARIANT}_$BUDGET
LOG=$WORK/logs/train_${VARIANT}_$BUDGET.log
mkdir -p "$WORK/logs" "$WORK/configs" "$WORK/runs"
cd "$WORK/repo_ablation"
PY=${PY:-$WORK/uv/train-env/bin/python}            # built by run_budgets_yago.sh
export PYTHONUNBUFFERED=1 PYTHONPATH=.

# GPULab halts a job with SIGUSR1 and queues it again if it answers with exit code 123 within 15 s.
PID=
trap 'echo "== $(date) halted by GPULab"; [ -z "$PID" ] || kill -TERM "$PID" || true; exit 123' USR1

CFG=$WORK/configs/$NAME.yaml
"$PY" - experiments/experiment_configs/quotient_encoder/qf_hcs10_local_codes_yago.yaml "$CFG" <<PYTHON
import sys, yaml
fix = lambda v: v.replace("/users/reschauz/rl-based-join-optimization", "$WORK/repo_ablation") if isinstance(v, str) else v
walk = lambda d: {k: walk(v) if isinstance(v, dict) else fix(v) for k, v in d.items()}
cfg = walk(yaml.safe_load(open(sys.argv[1])))
cfg["index"]["directory"] = "$WORK/repo_ablation/data/pipeline/yago/methods/ours/index_budgets/blocks_$BUDGET"
cfg["encoder"]["local"]["$FLAG"] = True
cfg["training"].update(name="$NAME", output_root="$WORK/runs", subquery_fraction=1.0)
yaml.safe_dump(cfg, open(sys.argv[2], "w"), sort_keys=False)
PYTHON

args=(--config "$CFG")
run=$(ls -dt "$WORK/runs/$NAME"-* 2>/dev/null | head -1 || true)
if [ -n "$run" ] && [ -f "$run/train_progress.json" ]; then
    read -r done_epochs all < <("$PY" -c "import json,sys,yaml; print(len(json.load(open(sys.argv[1]))['val_loss']), yaml.safe_load(open(sys.argv[2]))['training']['n_epoch'])" "$run/train_progress.json" "$CFG")
    if [ "$done_epochs" -ge "$all" ]; then echo "$run has all $all epochs"; exit 0; fi
    args+=(--resume "$run")
fi
echo "== $(date) job ${GPULAB_JOB_ID:-local} on $(hostname): ${args[*]}" | tee -a "$LOG"
"$PY" -m src.quotient_encoder.pretrain "${args[@]}" >> "$LOG" 2>&1 &
PID=$!
code=0; wait "$PID" || code=$?
echo "== $(date) $NAME done, exit $code" | tee -a "$LOG"
exit $code
