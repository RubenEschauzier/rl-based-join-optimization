#!/usr/bin/env bash
# FICE on WDBench inside a GPULab job. Submitted by submit_fice_wdbench.sh, which explains the steps.
#   run_fice_wdbench.sh prepare   environments, FICE's graph (once), query export; no GPU
#   run_fice_wdbench.sh train     fice_drop, then fice_censored; continues an unfinished run from its last full epoch
set -euo pipefail

STAGE=${1:?prepare or train}
WORK=${WORK:-/project_ghent/fice_wdbench}
CONFIG=${CONFIG:-experiments/experiment_configs/pipeline/wdbench.yaml}
MARKERS_REPO=${MARKERS_REPO:-/users/reschauz/hpc_stage/repo}   # where the copied splits, labels and stats were made
STORE_DIR=${STORE_DIR:-/store}                                  # the job's tmpfs
# BGPgen workload (E5, CONFIG=.../wdbench_bgpgen.yaml): GRAPH_ROOT=data/pipeline/wdbench_literals shares that root's factor
# graph (prepare runs only fice_setup + fice_export, experiments/hpc/fice_shared_graph_prepare.py); VARIANT=fice_drop
# or fice_censored trains only that variant, so both can run as separate jobs; TAG names this job's log.
GRAPH_ROOT=${GRAPH_ROOT:-}
VARIANT=${VARIANT:-}
TAG=${TAG:-}
mkdir -p "$WORK/logs" "$WORK/configs"
exec > >(tee -a "$WORK/logs/fice_$STAGE$TAG.log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} stage $STAGE on $(hostname)"
cd "$WORK/repo"

# GPULab halts a job with SIGUSR1 and queues it again if it answers with exit code 123 within 15 s. Everything after
# the last full epoch is redone by the next job (fice-resume.patch).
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

if ! command -v zstd >/dev/null || [ ! -x /usr/bin/time ]; then
    apt-get update -qq && apt-get install -y -qq zstd time >/dev/null
fi
# the files on /project_ghent belong to another user id than the container's root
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
if [ -n "$VARIANT" ]; then      # the config with only this variant (fice.variants), saved next to the logs
    one=$WORK/configs/$(basename "$CONFIG" .yaml)_$VARIANT.yaml
    $PY - "$CONFIG" "$VARIANT" "$one" <<'PYTHON'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg.setdefault("fice", {})["variants"] = [sys.argv[2]]
yaml.safe_dump(cfg, open(sys.argv[3], "w"), sort_keys=False)
PYTHON
    CONFIG=$one
fi
read -r ROOT GRAPH FICE_PY < <($PY - "$CONFIG" <<'PYTHON'
import sys
sys.path.insert(0, ".")
from src.pipeline.config import load_config
from src.pipeline.methods import fice
cfg = load_config(sys.argv[1])
print(cfg["root"], fice.graph_name(cfg["dataset"]), fice.env_python(cfg))
PYTHON
)

case $STAGE in
    prepare)
        if [ -n "$GRAPH_ROOT" ]; then
            run "$PY" experiments/hpc/fice_shared_graph_prepare.py --config "$CONFIG" --graph-root "$GRAPH_ROOT"
        else
            run "$PY" -m src.pipeline.prepare --config "$CONFIG" --only fice
        fi
        echo "graph build (time, peak memory):"; cat "$ROOT/methods/fice/graph_build.json"; echo ;;
    train)
        if [ -z "${ALLOW_CPU:-}" ]; then
            "$FICE_PY" -c "import torch; print(torch.cuda.get_device_name(0)); torch.ones(1, device='cuda')"
        fi
        # FICE reads the factor graph at random places all the time: from memory, not over NFS
        STORE=$ROOT/methods/fice/data/$GRAPH/processed/${GRAPH}_factor_csc
        if [ -f "$STORE_DIR/.copied_$(basename "$STORE")" ]; then      # a restarted job on the node's disk
            echo "$(date) factor graph already in $STORE_DIR"
        else
            echo "$(date) copying $(du -sh "$STORE" | cut -f1) to $STORE_DIR"
            mkdir -p "$STORE_DIR"; rm -rf "$STORE_DIR/$(basename "$STORE")"
            run cp -r "$STORE" "$STORE_DIR/"; touch "$STORE_DIR/.copied_$(basename "$STORE")"
            echo "$(date) copied"
        fi
        export FICE_FACTOR_STORE_DIR=$STORE_DIR
        run "$PY" -m src.pipeline.train --config "$CONFIG" --only fice ;;
    *) echo "stage must be prepare or train"; exit 1 ;;
esac
echo "== $(date) stage $STAGE done"
