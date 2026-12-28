#!/usr/bin/env bash
# Block-budget curve of our model on YAGO (EVALUATION_PLAN E4) inside one GPULab job. Submitted by submit_budgets_yago.sh,
# which explains the steps.
#   run_budgets_yago.sh "BUDGETS"      e.g. run_budgets_yago.sh "1000 3000 10000 50000"
# Builds the index for every budget once (local_encoder.build_index on YAGO's graph.npz), then trains
# qf_hcs10_local_codes_yago.yaml per budget with index.directory = blocks_<budget>, all sub-queries every epoch. As many
# budgets train at the same time as the job has GPUs, the rest after them. A budget whose run already has all epochs is
# skipped; an unfinished one continues from its last full epoch.
set -euo pipefail

BUDGETS=${1:?budgets, e.g. "1000 3000 10000 50000"}
WORK=${WORK:-/project_ghent/ours_yago}
TRAINER_REPO=/users/reschauz/rl-based-join-optimization   # the paths in the configs
mkdir -p "$WORK/logs" "$WORK/configs" "$WORK/runs"
exec > >(tee -a "$WORK/logs/budgets.log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} budgets $BUDGETS on $(hostname)"
cd "$WORK/repo"

PIDS=()
# GPULab halts a job with SIGUSR1 and queues it again if it answers with exit code 123 within 15 s.
halt() {
    echo "== $(date) halted by GPULab"
    for p in "${PIDS[@]}"; do pkill -TERM -s "$p" || true; done
    exit 123
}
trap halt USR1

export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
export UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=$WORK/uv/python PATH=$WORK/uv/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/uv/bin" UV_NO_MODIFY_PATH=1 sh
TENV=$WORK/uv/train-env
if [ ! -e "$TENV/complete" ]; then
    uv venv --clear --python 3.10 "$TENV"
    uv pip install --python "$TENV/bin/python" -r experiments/hpc/train-requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
    touch "$TENV/complete"
fi
PY=$TENV/bin/python
export PYTHONUNBUFFERED=1 PYTHONPATH=.
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
NGPU=$($PY -c "import torch; print(torch.cuda.device_count())")
echo "$NGPU GPUs"

# The index of every budget in one pass; finished stages are skipped on a rerun. block_merge.c needs gcc.
GRAPH=$WORK/repo/data/statistics_based_generation/yago/graph.npz
INDEX=$WORK/repo/data/pipeline/yago/methods/ours/index_budgets
command -v gcc >/dev/null || { echo "gcc missing"; exit 1; }
echo "$(date) build_index"
setsid "$PY" -m src.local_encoder.build_index --graph "$GRAPH" --out "$INDEX" --budgets $BUDGETS --D-min 64 \
    --workers "$(nproc)" > "$WORK/logs/build_index.log" 2>&1 &
PIDS=($!); wait "${PIDS[0]}"; PIDS=()
echo "$(date) index built: $(du -sh "$INDEX" | cut -f1)"

BASE=experiments/experiment_configs/quotient_encoder/qf_hcs10_local_codes_yago.yaml
budget_config() {   # BUDGET -> path of its config
    $PY - "$BASE" "$1" "$WORK/configs/yago_budget_$1.yaml" <<PYTHON
import sys, yaml
base, budget, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
fix = lambda v: v.replace("$TRAINER_REPO", "$WORK/repo") if isinstance(v, str) else v
walk = lambda d: {k: walk(v) if isinstance(v, dict) else fix(v) for k, v in d.items()}
cfg = walk(yaml.safe_load(open(base)))
cfg["index"]["directory"] = f"$INDEX/blocks_{budget}"
cfg["training"]["name"] = f"yago_budget_{budget}"
cfg["training"]["output_root"] = "$WORK/runs"
cfg["training"]["subquery_fraction"] = 1.0      # all sub-queries every epoch, as on WDBench (user, 2026-12-24)
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
print(out)
PYTHON
}
latest_run() { ls -dt "$WORK/runs/yago_budget_$1"-* 2>/dev/null | head -1 || true; }     # no run yet: ls fails, and pipefail + set -e would end the job
epochs_done() { [ -f "$1/train_progress.json" ] && $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['val_loss']))" "$1/train_progress.json" || echo 0; }
N_EPOCH=$($PY -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['training']['n_epoch'])" "$BASE")

code=0
queue=($BUDGETS)
while [ ${#queue[@]} -gt 0 ]; do
    wave=("${queue[@]:0:$NGPU}"); queue=("${queue[@]:$NGPU}")
    gpu=0; PIDS=()
    for budget in "${wave[@]}"; do
        cfg=$(budget_config "$budget")
        run=$(latest_run "$budget"); done_epochs=0; [ -n "$run" ] && done_epochs=$(epochs_done "$run")
        if [ "$done_epochs" -ge "$N_EPOCH" ]; then echo "budget $budget: $run has all $N_EPOCH epochs, skipped"; continue; fi
        args=(--config "$cfg"); [ "$done_epochs" -gt 0 ] && args+=(--resume "$run")
        echo "$(date) budget $budget on GPU $gpu: ${args[*]}"
        CUDA_VISIBLE_DEVICES=$gpu setsid "$PY" -m src.quotient_encoder.pretrain "${args[@]}" \
            > "$WORK/logs/train_budget_${budget}.log" 2>&1 &
        PIDS+=($!); gpu=$((gpu + 1))
    done
    for p in "${PIDS[@]}"; do wait "$p" || code=$?; done
done
echo "== $(date) budgets $BUDGETS done, exit $code"
exit $code
