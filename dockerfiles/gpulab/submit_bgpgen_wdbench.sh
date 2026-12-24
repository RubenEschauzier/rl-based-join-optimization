#!/usr/bin/env bash
# BGPgen's workload on WDBench on GPULab (PIPELINE_SPEC section 10, EVALUATION_PLAN E5): generate only, no GPU.
# BGPgen holds the whole graph in memory, more than a Virtual Wall node has (> 28 GB, .214 2026-12-24).
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_bgpgen_wdbench.sh copy        1. a small job that only waits, to copy the code into (below)
#   dockerfiles/gpulab/submit_bgpgen_wdbench.sh generate    2. the eight shapes, 21k queries each
#   DRY_RUN=1 ... prints the job, submits nothing.
# Other resources: CLUSTER_ID (default 11, whose nodes have the local disk /project_scratch), CPUS (the config's
# bgpgen.threads is 32), CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION.
#   STORE=scratch|project  where the unpacked 156 GB N-Triples file goes: the node's local disk (default,
#                          /project_scratch/bgpgen_store, kept after the job: remove it when generate is done), or
#                          /project_ghent/bgpgen_wdbench/nt (any cluster, NFS: slower to load, remove it after too)
#
# The graph is the zstd dump the FICE jobs already use (/project_ghent/fice_wdbench/repo/data/qlever/qlever_wdbench/
# input/truthy_direct_properties.nt.zst), so only the code has to be copied. Copying (step 1), from this repository on
# your own machine, after committing; JOB is the ssh name `gpulab-cli ssh <job id> --show` gives:
#   D=/project_ghent/bgpgen_wdbench
#   ssh $JOB "mkdir -p $D/repo"
#   git archive HEAD src experiments dockerfiles | ssh $JOB "tar -C $D/repo --no-same-owner -xf -"
# then cancel the copy job. Any running job of the project that mounts /project_ghent works as well (the FICE one).
#
# Everything lives in /project_ghent/bgpgen_wdbench. Log: logs/bgpgen_generate.log there. Queries:
# repo/data/pipeline/wdbench_bgpgen/queries/ (statistics_based_<shape>.json, failed/), with BGPgen's raw output, time
# and peak memory per shape in queries/bgpgen/<shape>/. Copy queries/ back to vw-trainer for splits and labels.
#
# If a job is halted, GPULab queues it again; if it fails or hits MAX_DURATION, submit generate again: finished
# shapes are skipped. Memory: unknown until the first shape; > 28 GB, YAGO's 30 bytes per triple gives ~40 GB, the
# .214 test's growth more like 60-100 GB. Default 192 GB (CPU_MEMORY_GB); peak_rss_gb in run.json after a shape.
set -euo pipefail

STAGE=${1:?copy or generate}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # curl and a recent glibc; the run script installs the rest
STORE=${STORE:-scratch}
if [[ $STAGE == copy || $STORE == project ]]; then CLUSTER_ID="${CLUSTER_ID:-any}"; else CLUSTER_ID="${CLUSTER_ID:-11}"; fi
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
RUN=/project_ghent/bgpgen_wdbench/repo/dockerfiles/gpulab/run_bgpgen_wdbench.sh

restartable=true; storage=""; environment="{}"
case $STAGE in
    copy)
        cpus=2; memory=4; duration="12 hours"; restartable=false
        command_json='["sleep", "infinity"]' ;;
    generate)
        cpus=32; memory=192; duration="3 days"
        # exec: the run script has to receive GPULab's halt signal itself
        command_json="[\"bash\", \"-c\", \"exec bash $RUN\"]"
        case $STORE in
            scratch) storage=', {"hostPath": "/project_scratch", "containerPath": "/project_scratch"}' ;;
            project) environment='{"NT_DIR": "/project_ghent/bgpgen_wdbench/nt"}' ;;
            *) echo "STORE must be scratch or project" >&2; exit 1 ;;
        esac ;;
    *) echo "stage must be copy or generate" >&2; exit 1 ;;
esac

job_json=$(cat <<EOF
{
  "name": "bgpgen-wdbench-${STAGE}",
  "description": "BGPgen query generation on WDBench (1.25 billion triples), CPU only: ${STAGE}.",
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
      "restartable": ${restartable},
      "minDuration": "${MIN_DURATION:-$duration}",
      "maxDuration": "${MAX_DURATION:-$duration}"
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
