#!/usr/bin/env bash
# FICE on WDBench on GPULab: the full graph, FICE's own sampling. One job at a time, in this order:
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_fice_wdbench.sh copy       1. a small job that only waits, to copy the data into (below)
#   dockerfiles/gpulab/submit_fice_wdbench.sh prepare    2. FICE's graph, once; no GPU, took 2.6 h (CLUSTER_ID=any: any free node)
#   dockerfiles/gpulab/submit_fice_wdbench.sh train      3. H200: fice_drop, then fice_censored
#   DRY_RUN=1 ... prints the job, submits nothing.
#
# Everything lives in /project_ghent/fice_wdbench (~250 GB). Logs: logs/fice_prepare.log, logs/fice_train.log there.
# Results: repo/data/pipeline/wdbench/methods/fice/{graph_build.json,trained.json,runs/}. There is no backup.
#
# Copying (step 1), from this repository on your own machine; JOB is the ssh name `gpulab-cli ssh <job id> --show` gives:
#   VW="ssh -J vw-bastion"; D=/project_ghent/fice_wdbench
#   ssh $JOB "mkdir -p $D"
#   $VW reschauz@10.2.32.224 'tar -C hpc_stage -cf - repo' | ssh $JOB "tar -C $D --no-same-owner -xf -"
#   git archive HEAD src experiments dockerfiles external/patches external/locks | ssh $JOB "tar -C $D/repo --no-same-owner -xf -"
#   $VW reschauz@10.2.32.214 'cat hpc_stage/truthy_direct_properties.nt.zst' | ssh $JOB \
#     "mkdir -p $D/repo/data/qlever/qlever_wdbench/input && cat > $D/repo/data/qlever/qlever_wdbench/input/truthy_direct_properties.nt.zst"
# then cancel the copy job. The git archive line brings the committed code over the copy staged for the HPC. A broken dump
# copy is caught in step 2 (zstd checksum).
#
# If a job is halted, GPULab queues it again; if it fails or hits MAX_DURATION, submit the same step again: it
# continues (prepare: finished steps are skipped, train: from the last full epoch).
#
# Memory (estimates, scaled from YAGO and from a sample of WDBench's terms): prepare ~190 GB; train ~170 GB, plus 133 GB
# of factor graph in the tmpfs, which GPULab counts on top of cpuMemoryGb.
set -euo pipefail

STAGE=${1:?copy, prepare or train}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # git, curl, a recent glibc; the run script installs the rest
# 11 = H200. "any": GPULab picks a free node (copy does this by default; prepare can too, neither needs a GPU).
[[ $STAGE == copy ]] && CLUSTER_ID="${CLUSTER_ID:-any}" || CLUSTER_ID="${CLUSTER_ID:-11}"
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
RUN=/project_ghent/fice_wdbench/repo/dockerfiles/gpulab/run_fice_wdbench.sh

gpus=0; restartable=true; tmpfs=""
command_json="[\"bash\", \"$RUN\", \"$STAGE\"]"
case $STAGE in
    copy)
        cpus=2; memory=4; duration="12 hours"; restartable=false
        command_json='["sleep", "infinity"]' ;;
    prepare)
        cpus=8; memory=260; duration="1 day" ;;
    train)
        gpus=1; cpus=8; memory=240; duration="2 weeks"
        tmpfs=', {"hostPath": "tmpfs", "containerPath": "/store", "sizeGb": 150}' ;;
    *) echo "stage must be copy, prepare or train" >&2; exit 1 ;;
esac

job_json=$(cat <<EOF
{
  "name": "fice-wdbench-${STAGE}",
  "description": "FICE (cardinality estimation baseline) on WDBench, 1.25 billion triples: ${STAGE}.",
  "request": {
    "docker": {
      "image": "${IMAGE}",
      "command": ${command_json},
      "environment": {},
      "portMappings": [],
      "storage": [{"hostPath": "/project_ghent", "containerPath": "/project_ghent"}${tmpfs}]
    },
    "resources": {
      ${cluster_json}
      "gpus": ${gpus},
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
