#!/usr/bin/env bash
# G-CARE's estimators on the WDBench validation split inside a GPULab CPU job, submitted by submit_gcare_wdbench.sh,
# which explains the stages. Everything is resumable: finished builds and shards are skipped.
set -euo pipefail

STAGE=${1:?build, estimate or sumrdf}
WORK=${WORK:-/project_ghent/gcare_wdbench}
mkdir -p "$WORK/logs"
exec > >(tee -a "$WORK/logs/gcare_$STAGE.log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} on $(hostname), $(nproc) cpus visible, stage $STAGE"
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

apt-get update -qq
apt-get install -y -qq time cmake libboost-program-options-dev libboost-regex-dev >/dev/null
git config --global --add safe.directory '*'      # G-CARE's sources come from the copied submodule's git

export UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=$WORK/uv/python PATH=$WORK/uv/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/uv/bin" UV_NO_MODIFY_PATH=1 sh
PENV=$WORK/uv/gcare-env
if [ ! -e "$PENV/complete" ]; then
    uv venv --clear --python 3.12 "$PENV"
    uv pip install --python "$PENV/bin/python" numpy==2.5.5 pyyaml==6.0.5
    touch "$PENV/complete"
fi
export PYTHONUNBUFFERED=1

case $STAGE in
    build)    args=(--estimators cset,wj,jsub --build-only) ;;
    estimate) args=(--estimators cset,wj,jsub) ;;
    sumrdf)   args=(--estimators sumrdf) ;;
    *) echo "stage must be build, estimate or sumrdf" >&2; exit 1 ;;
esac
R=data/pipeline/wdbench
run "$PENV/bin/python" paper/scripts/gcare_eval.py \
    --cache "$WORK/gcare_graph" --split-raw $R/splits/dataset_val/raw --labels $R/labels/subquery_labels_val.json \
    --type-predicate '<http://www.wikidata.org/prop/direct/P31>' --out "$WORK/out" \
    --workers "${WORKERS:-16}" --timeout-ms "${TIMEOUT_MS:-10000}" --cmake cmake "${args[@]}"
echo "== $(date) $STAGE done; results in $WORK/out/report.json"
