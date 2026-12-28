#!/usr/bin/env bash
# GNCE on WDBench inside a GPULab job: every variant of the config one after the other (drop, censored, and with
# gnce.rdf2vec.inductive their deployed versions, E4b). Submitted by submit_gnce_wdbench.sh, which explains the steps.
#   run_gnce_wdbench.sh            CONFIG (env) default the BGPgen workload, experiments/.../wdbench_bgpgen.yaml
# Prepare ran on the VW (walks need the QLever endpoints); this job only trains. A finished variant is skipped
# (its marker), an unfinished one starts again from epoch 1 (GNCE has no resume).
set -euo pipefail

WORK=${WORK:-/project_ghent/gnce_wdbench}
CONFIG=${CONFIG:-experiments/experiment_configs/pipeline/wdbench_bgpgen.yaml}
MARKERS_REPO=${MARKERS_REPO:-/users/reschauz/bgpgen_prepare}   # where the copied root was prepared (VW .224)
mkdir -p "$WORK/logs"
exec > >(tee -a "$WORK/logs/gnce_$(basename "$CONFIG" .yaml).log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} config $CONFIG on $(hostname)"
cd "$WORK/repo"

# GPULab halts a job with SIGUSR1 and queues it again if it answers with exit code 123 within 15 s.
halt() {
    echo "== $(date) halted by GPULab"
    [ -n "${PID:-}" ] && { pkill -TERM -s "$PID" || true; }
    exit 123
}
trap halt USR1
run() {                       # in the background and its own session: bash only handles signals while it waits
    setsid "$@" & PID=$!
    wait "$PID"
}

# GNCE's CUDA env is torch 1.13.1+cu117 (gnce.train_env, as on the VW V100): no kernels for compute capability 9.0
# and newer (H200, Blackwell). Refuse those instead of failing in the first batch.
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
if [ -z "${ALLOW_NEW_GPU:-}" ] && awk -v c="$cap" 'BEGIN { exit !(c >= 9.0) }'; then
    echo "compute capability $cap: torch 1.13.1+cu117 has no kernels for it; submit to a cluster with A100/V100-class"
    echo "GPUs (CLUSTER_ID), or set ALLOW_NEW_GPU=1 to try anyway"
    exit 1
fi

export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
export UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=$WORK/uv/python PATH=$WORK/uv/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/uv/bin" UV_NO_MODIFY_PATH=1 sh
PENV=$WORK/uv/pipeline-env
if [ ! -e "$PENV/complete" ]; then
    uv venv --clear --python 3.12 "$PENV"
    uv pip install --python "$PENV/bin/python" -r experiments/hpc/pipeline-requirements.txt \
        --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
    touch "$PENV/complete"
fi
PY=$PENV/bin/python
export PYTHONUNBUFFERED=1

$PY experiments/hpc/adopt_markers.py --config "$CONFIG" --old-repo "$MARKERS_REPO"
# train_gnce_env builds the CUDA env (their lock + torch cu117) into external/envs/gnce_cuda on first use
run "$PY" -m src.pipeline.train --config "$CONFIG" --only gnce
echo "== $(date) done"
