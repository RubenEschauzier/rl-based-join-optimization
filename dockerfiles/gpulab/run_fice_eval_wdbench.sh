#!/usr/bin/env bash
# The trained FICE models of WDBench on the validation set, inside a GPULab job (submit_fice_wdbench.sh eval explains it):
# on the graph they were trained on, then on the rebuilt one with whole literals. A rerun skips finished graphs.
set -euo pipefail

WORK=${WORK:-/project_ghent/fice_wdbench}
STORE_DIR=${STORE_DIR:-/store}                  # tmpfs or the node's local disk: one factor graph at a time
GRAPHS=${GRAPHS:-wdbench wdbench_literals}
VARIANTS=${VARIANTS:-fice_drop fice_censored}
mkdir -p "$WORK/logs" "$STORE_DIR"
exec > >(tee -a "$WORK/logs/fice_eval.log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} eval on $(hostname)"
cd "$WORK/repo"
halt() { echo "== $(date) halted by GPULab"; [ -n "${PID:-}" ] && { pkill -TERM -s "$PID" || true; }; exit 123; }
trap halt USR1
run() { setsid "$@" & PID=$!; wait "$PID"; }

REPO=$PWD; FICE_PY=$REPO/external/envs/fice/bin/python
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg WANDB_MODE=disabled PYTHONPATH=.
[ -n "${ALLOW_CPU:-}" ] || "$FICE_PY" -c "import torch; print(torch.cuda.get_device_name(0)); torch.ones(1, device='cuda')"

checkpoints=()
for v in $VARIANTS; do                          # the newest best_model*.pt: FICE numbers them, best_model.pt is the first
    c=$(ls data/pipeline/wdbench/methods/fice/runs/"$v"/run_*/checkpoints/best_model*.pt | sort -V | grep -v '/best_model.pt$' | tail -1)
    [ -n "$c" ] || { echo "$v: no best_model_<n>.pt" >&2; exit 1; }
    echo "$v: $c"; checkpoints+=("$REPO/$c")
done
for g in $GRAPHS; do
    M=$REPO/data/pipeline/$g/methods/fice; OUT=$WORK/eval/$g
    if [ -e "$OUT/done" ]; then echo "$g: done before"; continue; fi
    STORE=$M/data/wdbench_kg/processed/wdbench_kg_factor_csc
    rm -rf "$STORE_DIR"/wdbench_kg_factor_csc
    echo "$(date) $g: copying $(du -sh "$STORE" | cut -f1) to $STORE_DIR"
    run cp -r "$STORE" "$STORE_DIR/"
    echo "$(date) $g: evaluating"
    cd "$M/code/fice_drop"                      # the variants' code differs in the training loss only
    FICE_FACTOR_STORE_DIR=$STORE_DIR run "$FICE_PY" "$REPO/experiments/hpc/fice_eval.py" --out "$OUT" ${ALLOW_CPU:+--allow-cpu} "${checkpoints[@]}"
    cd "$REPO"; touch "$OUT/done"
done
rm -rf "$STORE_DIR"/wdbench_kg_factor_csc
echo "== $(date) eval done"
