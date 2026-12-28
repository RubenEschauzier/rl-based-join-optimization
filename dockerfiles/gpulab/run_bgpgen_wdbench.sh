#!/usr/bin/env bash
# BGPgen's workload inside a GPULab CPU job (generate only): WDBench by default, submitted by submit_bgpgen_wdbench.sh;
# WatDiv or YAGO with the variables submit_bgpgen.sh sets. Those scripts explain the steps.
# Finished shapes are skipped, so a new job continues.
set -euo pipefail

WORK=${WORK:-/project_ghent/bgpgen_wdbench}
CONFIG=${CONFIG:-experiments/experiment_configs/pipeline/wdbench_bgpgen.yaml}
DUMP=${DUMP:-/project_ghent/fice_wdbench/repo/data/qlever/qlever_wdbench/input/truthy_direct_properties.nt.zst}
NT_DIR=${NT_DIR:-/project_scratch/bgpgen_store}   # BGPgen maps the file: unpacked, on the node's local disk
NT_BYTES=${NT_BYTES:-156232256541}                # the dump on .214 the QLever index was built from
LINK=${LINK:-data/qlever/qlever_wdbench/input/truthy_direct_properties.nt}   # graph.nt of the config
ROOT=${ROOT:-data/pipeline/wdbench_bgpgen}        # root of the config
mkdir -p "$WORK/logs"
exec > >(tee -a "$WORK/logs/bgpgen_generate.log") 2>&1
echo "== $(date) job ${GPULAB_JOB_ID:-local} on $(hostname), $(nproc) cpus visible"
cd "$WORK/repo"

# GPULab halts a job with SIGUSR1 and queues it again if it answers with exit code 123 within 15 s. The shape that
# was running is redone by the next job.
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

# The N-Triples file, unpacked once per node (a job on another node unpacks again)
NT=$NT_DIR/$(basename "$LINK")
mkdir -p "$NT_DIR"
df -h "$NT_DIR"
if [ ! -e "$NT.done" ]; then
    [ -r "$DUMP" ] || { echo "no dump at $DUMP (see the submit script)"; exit 1; }
    echo "$(date) unpacking $DUMP to $NT"
    run zstd -d -q -f -T0 "$DUMP" -o "$NT.partial"
    size=$(stat -c %s "$NT.partial")
    [ "$size" = "$NT_BYTES" ] || { echo "unpacked $size bytes, expected $NT_BYTES"; exit 1; }
    mv "$NT.partial" "$NT"
    touch "$NT.done"
    echo "$(date) unpacked"
fi
mkdir -p "$(dirname "$LINK")"
ln -sfn "$NT" "$LINK"

run "$PY" -m src.pipeline.generate --config "$CONFIG"

echo "per shape (seconds, peak memory):"
for f in "$ROOT"/queries/bgpgen/*/run.json; do echo "$f"; cat "$f"; echo; done
ls -la "$ROOT/queries" "$ROOT/queries/failed" 2>/dev/null || true
echo "== $(date) generate done"
