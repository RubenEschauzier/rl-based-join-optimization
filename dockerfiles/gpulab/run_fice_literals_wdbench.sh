#!/usr/bin/env bash
# FICE's WDBench graph again with whole literals, inside a GPULab CPU job (submit_fice_wdbench.sh rebuild explains it).
# Its own root, repo/data/pipeline/wdbench_literals: the first graph and the runs on it are not touched. Uses the
# environments that prepare built. A rerun skips finished steps; a graph build that was cut off starts again.
set -euo pipefail

WORK=${WORK:-/project_ghent/fice_wdbench}
mkdir -p "$WORK/logs" "$WORK/configs"
exec > >(tee -a "$WORK/logs/fice_rebuild.log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} rebuild on $(hostname)"
cd "$WORK/repo"

# GPULab halts a job with SIGUSR1 and queues it again if it answers with exit code 123 within 15 s.
halt() {
    echo "== $(date) halted by GPULab"
    [ -n "${PID:-}" ] && { pkill -TERM -s "$PID" || true; }
    exit 123
}
trap halt USR1

if ! command -v zstd >/dev/null || [ ! -x /usr/bin/time ]; then
    apt-get update -qq && apt-get install -y -qq zstd time >/dev/null
fi
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*' PYTHONUNBUFFERED=1
PY=$WORK/uv/pipeline-env/bin/python
setsid "$PY" experiments/hpc/fice_literals_prepare.py --config experiments/experiment_configs/pipeline/wdbench.yaml \
    --root data/pipeline/wdbench_literals --out-config "$WORK/configs/wdbench_literals.yaml" ${DRY_RUN:+--dry-run} & PID=$!
wait "$PID"
[ -n "${DRY_RUN:-}" ] || { echo "graph build (time, peak memory):"; cat data/pipeline/wdbench_literals/methods/fice/graph_build.json; echo; }
echo "== $(date) rebuild done"
