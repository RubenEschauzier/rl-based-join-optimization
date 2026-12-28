#!/usr/bin/env bash
# BGPgen's workload on WatDiv (218 million triples) or YAGO (58 million) on GPULab (EVALUATION_PLAN E5): generate only,
# no GPU. Runs run_bgpgen_wdbench.sh with the dataset's paths and <dataset>_bgpgen.yaml. WDBench: submit_bgpgen_wdbench.sh.
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_bgpgen.sh watdiv|yago copy         1. a small job that only waits, to copy code and dump into
#   dockerfiles/gpulab/submit_bgpgen.sh watdiv|yago generate     2. the workload
#   DRY_RUN=1 ... prints the job, submits nothing.
# Other resources: CLUSTER_ID (default any: every cluster that mounts /project_ghent will do), CPUS (the config's
# bgpgen.threads is 16), CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION.
#
# Copying (step 1), from this repository on your own machine. JOB: an ssh command to any running job of the project
# that mounts /project_ghent, or to the copy job, which can be cancelled afterwards.
#   D=/project_ghent/bgpgen_<dataset>
#   $JOB "mkdir -p $D/repo"
#   tar -cf - src experiments/experiment_configs experiments/hpc dockerfiles | $JOB "tar -C $D/repo --no-same-owner -xf -"
#   $JOB "cat > $D/dataset.nt.zst.partial && mv $D/dataset.nt.zst.partial $D/dataset.nt.zst" < <dump>.nt.zst
#
# Everything lives in /project_ghent/bgpgen_<dataset>. Log: logs/bgpgen_generate.log there. Queries:
# repo/data/pipeline/<dataset>_bgpgen/queries/ (as for WDBench, see submit_bgpgen_wdbench.sh).
#
# Time: no limit is set, so GPULab's defaults hold: never halted in the first week, cancelled after two. BGPgen stops a
# shape by itself when a pass over the graph gives fewer than 5 new queries (YAGO's cycle: 37). If a job is halted, GPULab
# queues it again; if it fails, submit generate again: finished shapes are skipped.
#
# Memory (CPU_MEMORY_GB; the limit includes the tmpfs with the unpacked dump). The real peak is peak_rss_gb in run.json.
# WatDiv, 96: the dump is 29.5 GiB. BGPgen's heap grows by ~0.82 GiB per GiB read (local test 2026-12-28, killed at its
#   20 GB cap at ~80% of the dump), so ~24 GiB once read; building the graph adds to that. WDBench stayed under 1.6x its
#   value at that point: at most ~39 GiB here, ~69 GiB with the tmpfs.
# YAGO, 32: 10.6 GiB peak including the mapped 4.9 GiB dump (local tests 2026-12-28, flower and cycle, 8 threads).
set -euo pipefail

DATASET=${1:?watdiv or yago}
STAGE=${2:?copy or generate}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # curl and a recent glibc; the run script installs the rest
CLUSTER_ID="${CLUSTER_ID:-any}"
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
WORK=/project_ghent/bgpgen_${DATASET}

case $DATASET in
    watdiv) nt_bytes=31647284064; link=data/qlever/qlever_watdiv/input/dataset.nt; generate_memory=96; store=35 ;;
    yago)   nt_bytes=5270586386;  link=data/qlever/qlever_yago/yago.nt;            generate_memory=32; store=8 ;;
    *) echo "dataset must be watdiv or yago" >&2; exit 1 ;;
esac

restartable=true; durations=""; storage=""; environment="{}"
case $STAGE in
    copy)
        cpus=2; memory=4; restartable=false
        MIN_DURATION=${MIN_DURATION:-12 hours}; MAX_DURATION=${MAX_DURATION:-12 hours}
        command_json='["sleep", "infinity"]' ;;
    generate)
        cpus=16; memory=$generate_memory
        storage=', {"hostPath": "tmpfs", "containerPath": "/store", "sizeGb": '$store'}'   # the unpacked dump
        environment=$(cat <<EOF
{
        "WORK": "${WORK}",
        "CONFIG": "experiments/experiment_configs/pipeline/${DATASET}_bgpgen.yaml",
        "DUMP": "${WORK}/dataset.nt.zst",
        "NT_DIR": "/store",
        "NT_BYTES": "${nt_bytes}",
        "LINK": "${link}",
        "ROOT": "data/pipeline/${DATASET}_bgpgen"
      }
EOF
)
        # exec: the run script has to receive GPULab's halt signal itself
        command_json="[\"bash\", \"-c\", \"exec bash ${WORK}/repo/dockerfiles/gpulab/run_bgpgen_wdbench.sh\"]" ;;
    *) echo "stage must be copy or generate" >&2; exit 1 ;;
esac

[[ -z ${MIN_DURATION:-} ]] || durations+=", \"minDuration\": \"${MIN_DURATION}\""
[[ -z ${MAX_DURATION:-} ]] || durations+=", \"maxDuration\": \"${MAX_DURATION}\""

job_json=$(cat <<EOF
{
  "name": "bgpgen-${DATASET}-${STAGE}",
  "description": "BGPgen query generation on ${DATASET}, CPU only: ${STAGE}.",
  "request": {
    "docker": {
      "image": "${IMAGE}",
      "command": ${command_json},
      "environment": ${environment},
      "portMappings": [],
      "storage": [{"hostPath": "/project_ghent", "containerPath": "/project_ghent"}${storage}]
    },
    "resources": {
      ${cluster_json}
      "gpus": 0,
      "cpus": ${CPUS:-$cpus},
      "cpuMemoryGb": ${CPU_MEMORY_GB:-$memory}
    },
    "scheduling": {
      "interactive": false,
      "restartable": ${restartable}${durations}
    },
    "extra": {
      "sshPubKeys": ["${SSH_PUB_KEY}"]
    }
  }
}
EOF
)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "${job_json}"
    exit 0
fi
[[ -r "${GPULAB_CERT}" ]] || { echo "GPULAB_CERT does not point to a readable file: ${GPULAB_CERT}" >&2; exit 1; }
gpulab-cli --cert "${GPULAB_CERT}" submit --project "${PROJECT}" <<< "${job_json}"
