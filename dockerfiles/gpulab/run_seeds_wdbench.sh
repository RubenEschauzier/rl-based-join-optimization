#!/usr/bin/env bash
# Seeds of our WDBench (or WatDiv) model inside one GPULab job, one GPU per seed. Submitted by submit_seeds_wdbench.sh, which
# explains the steps.
#   run_seeds_wdbench.sh BUDGET "SEEDS"     e.g. run_seeds_wdbench.sh 10k "1 2 3 4"
# Each seed trains qf_hcs_<BUDGET>_local_codes_wdbench.yaml with training.seed = the seed, everything else unchanged.
# WORKLOAD=bgpgen (E5): the same model and index, trained on the BGPgen workload's queries and labels
# (data/pipeline/wdbench_bgpgen); runs, logs and validation graphs get a _bgpgen suffix.
# WORKLOAD=watdiv: WatDiv's own graph, index and workload (qf_hcs_<BUDGET>_local_codes_watdiv.yaml), everything in
# /project_ghent/ours_watdiv.
# VARIANT=no_blocks (EVALUATION_PLAN E3): without the block graph and its GNN, constants from their local graphs alone;
# runs, logs and validation graphs get a _no_blocks suffix. WORKERS: another number of data workers than the config's.
# EPOCHS: another epoch cap than the config's. Jobs on the same node may share STORE_DIR (STORE=scratch): the graph is
# copied once, under a lock; the environment too. The validation graphs are per budget: one job per budget.
# A seed whose run already has all epochs is skipped; an unfinished one continues from its last full epoch.
set -euo pipefail

BUDGET=${1:?budget, e.g. 10k}
SEEDS=${2:?seeds, e.g. "1 2 3 4"}
STORE_DIR=${STORE_DIR:-/store}               # the job's tmpfs, or the node's local disk (STORE=scratch)
WORKLOAD=${WORKLOAD:-wdbench}                # wdbench (our generator), bgpgen (WDBench, BGPgen's queries) or watdiv
case $WORKLOAD in
    wdbench) SUFFIX="" DS=wdbench GRAPH_NAME=wdbench ;;
    bgpgen) SUFFIX=_bgpgen DS=wdbench GRAPH_NAME=wdbench ;;
    watdiv) SUFFIX="" DS=watdiv GRAPH_NAME=watdiv_stream ;;
    *) echo "WORKLOAD: wdbench, bgpgen or watdiv"; exit 1 ;;
esac
case ${VARIANT:=} in
    "") ;;
    no_blocks) SUFFIX=${SUFFIX}_no_blocks ;;
    *) echo "VARIANT: no_blocks or nothing"; exit 1 ;;
esac
WORK=${WORK:-/project_ghent/ours_$DS}
TRAINER_REPO=/users/reschauz/rl-based-join-optimization   # the paths in the configs
mkdir -p "$WORK/logs" "$WORK/configs" "$WORK/runs"
exec > >(tee -a "$WORK/logs/seeds_${BUDGET}${SUFFIX}.log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} budget $BUDGET workload $WORKLOAD ${VARIANT:+variant $VARIANT }seeds $SEEDS on $(hostname)"
cd "$WORK/repo"

PIDS=()
# GPULab halts a job with SIGUSR1 and queues it again if it answers with exit code 123 within 15 s. Every seed
# continues from its last full epoch in the next job.
halt() {
    echo "== $(date) halted by GPULab"
    for p in "${PIDS[@]}"; do pkill -TERM -s "$p" || true; done
    exit 123
}
trap halt USR1

export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
export UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=$WORK/uv/python PATH=$WORK/uv/bin:$PATH
mkdir -p "$WORK/uv"; exec 8>"$WORK/uv/train-env.lock"      # several jobs may start at the same time
flock 8 & wait $! || echo "no lock on $WORK, going on without"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/uv/bin" UV_NO_MODIFY_PATH=1 sh
TENV=$WORK/uv/train-env
if [ ! -e "$TENV/complete" ]; then
    uv venv --clear --python 3.10 "$TENV"
    uv pip install --python "$TENV/bin/python" -r experiments/hpc/train-requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
    touch "$TENV/complete"
fi
flock -u 8 || true
PY=$TENV/bin/python
export PYTHONUNBUFFERED=1 PYTHONPATH=.
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
$PY -c "import torch; n = torch.cuda.device_count(); print(n, 'GPUs'); [torch.ones(1, device=f'cuda:{i}') for i in range(n)]"

# The local graph is read at random places all the time: from memory or local disk, not over NFS.
GRAPH=$WORK/repo/data/statistics_based_generation/$GRAPH_NAME/graph
exec 9>"$STORE_DIR/graph.lock"; flock 9 & wait $!
if [ ! -e "$STORE_DIR/graph/manifest.json" ]; then
    echo "$(date) copying $(du -sh "$GRAPH" | cut -f1) graph to $STORE_DIR"
    rm -rf "$STORE_DIR/graph.partial"; cp -r "$GRAPH" "$STORE_DIR/graph.partial"; mv "$STORE_DIR/graph.partial" "$STORE_DIR/graph"
    echo "$(date) copied"
fi
HUB_ROWS=$WORK/repo/data/pipeline/$DS/methods/ours/index/no_blocks/hub_rows.npz
if [ "$VARIANT" = no_blocks ] && [ ! -e "$HUB_ROWS" ]; then       # once: the hubs' rows by feature only
    mkdir -p "$(dirname "$HUB_ROWS")"
    $PY -m src.local_encoder.neighbourhood_only --graph "$STORE_DIR/graph" --out "$HUB_ROWS" --workers 4 & PIDS+=($!); wait $!
    PIDS=()
fi
flock -u 9

BASE=experiments/experiment_configs/quotient_encoder/qf_hcs_${BUDGET}_local_codes_$DS.yaml
VAL_GRAPHS=$STORE_DIR/val_graphs_$BUDGET$SUFFIX   # shared by the seeds of this job: seed one builds it, the others wait
seed_config() {   # SEED -> path of its config: the base config with this job's paths, the seed and its own run name
    $PY - "$BASE" "$1" "$WORK/configs/qf_hcs_${BUDGET}${SUFFIX}_seed$1.yaml" <<PYTHON
import sys, yaml
base, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
fix = lambda v: v.replace("$TRAINER_REPO", "$WORK/repo") if isinstance(v, str) else v
walk = lambda d: {k: walk(v) if isinstance(v, dict) else fix(v) for k, v in d.items()}
cfg = walk(yaml.safe_load(open(base)))
if "$WORKLOAD" == "bgpgen":                       # the BGPgen workload: its queries and labels, the same graph and index
    cfg["data"] = {k: v.replace("/data/pipeline/wdbench/", "/data/pipeline/wdbench_bgpgen/") for k, v in cfg["data"].items()}
cfg["encoder"]["local"]["graph"] = "$STORE_DIR/graph"
cfg["encoder"]["local"]["val_graphs"] = "$VAL_GRAPHS"
if "$VARIANT" == "no_blocks":
    cfg["encoder"]["local"].update(neighbourhood_only=True, hub_rows="$HUB_ROWS")
if "${WORKERS:-}":
    cfg["training"]["num_workers"] = int("${WORKERS:-0}")
cfg["training"]["seed"] = seed
if "${EPOCHS:-}":
    cfg["training"]["n_epoch"] = int("${EPOCHS:-0}")
cfg["training"]["name"] = f"{cfg['training']['name']}$SUFFIX" + f"_seed{seed}"
cfg["training"]["output_root"] = "$WORK/runs"
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
print(out)
PYTHON
}
latest_run() { ls -dt "$WORK/runs/qf_hcs_${BUDGET}_local_codes_${DS}${SUFFIX}_seed$1"-* 2>/dev/null | head -1 || true; }     # no run yet: ls fails, and pipefail + set -e would end the job
epochs_done() { [ -f "$1/train_progress.json" ] && $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['val_loss']))" "$1/train_progress.json" || echo 0; }
N_EPOCH=$($PY -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['training']['n_epoch'])" "$BASE")
N_EPOCH=${EPOCHS:-$N_EPOCH}

gpu=0; first=1
for seed in $SEEDS; do
    cfg=$(seed_config "$seed")
    run=$(latest_run "$seed"); done_epochs=0; [ -n "$run" ] && done_epochs=$(epochs_done "$run")
    if [ "$done_epochs" -ge "$N_EPOCH" ]; then echo "seed $seed: $run has all $N_EPOCH epochs, skipped"; continue; fi
    args=(--config "$cfg"); [ "$done_epochs" -gt 0 ] && args+=(--resume "$run")
    if [ $first -eq 0 ]; then
        # graphs.json is written last, once the validation graphs are complete; if the seed building them dies
        # first, this seed builds them instead. Short sleeps: bash runs the halt trap only between commands.
        until [ -f "$VAL_GRAPHS/graphs.json" ] || ! kill -0 "$builder" 2>/dev/null; do sleep 10 & wait $!; done
    fi
    builder_next=$([ -f "$VAL_GRAPHS/graphs.json" ] && echo "${builder:-}" || echo new)
    echo "$(date) seed $seed on GPU $gpu: ${args[*]}"
    CUDA_VISIBLE_DEVICES=$gpu setsid "$PY" -m src.quotient_encoder.pretrain "${args[@]}" \
        > "$WORK/logs/train_${BUDGET}${SUFFIX}_seed${seed}.log" 2>&1 &
    PIDS+=($!); gpu=$((gpu + 1)); first=0
    [ "$builder_next" = new ] && builder=$!
done
code=0
for p in "${PIDS[@]}"; do wait "$p" || code=$?; done
echo "== $(date) budget $BUDGET workload $WORKLOAD seeds $SEEDS done, exit $code"
exit $code
