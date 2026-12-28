#!/usr/bin/env bash
# GNCE on WDBench on GPULab: train only (prepare, with its walks over the QLever endpoints, ran on the VW). Default the
# BGPgen workload (E5): gnce_drop, gnce_censored and their deployed (inductive) versions, one after the other in one
# job (~2-3 h each on the VW's V100). Two steps:
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_gnce_wdbench.sh copy                1. a small job that only waits, to copy the data into (below)
#   CLUSTER_ID=<id> dockerfiles/gpulab/submit_gnce_wdbench.sh train   2. one GPU
#   DRY_RUN=1 ... prints the job, submits nothing.
# CLUSTER_ID has no default for train: GNCE's CUDA env is torch 1.13.1+cu117, which has no kernels for H200 (cluster 11)
# or Blackwell (13); pick a cluster with A100/V100-class GPUs (the job checks and stops otherwise; ALLOW_NEW_GPU=1 tries
# anyway). Other resources: CPUS, CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION. CONFIG: another pipeline config.
#
# Everything lives in /project_ghent/gnce_wdbench (~5 GB). Log: logs/gnce_wdbench_bgpgen.log there. Results:
# repo/data/pipeline/wdbench_bgpgen/methods/gnce/{trained.json,runs/}.
#
# Copying (step 1), from this repository on your own machine, after committing; JOB is the ssh name
# `gpulab-cli ssh <job id> --show` gives:
#   VW="ssh -J vw-bastion"; D=/project_ghent/gnce_wdbench
#   ssh $JOB "mkdir -p $D/repo/data/pipeline $D/repo/external/gnce"
#   git archive HEAD src experiments dockerfiles external/patches external/locks | ssh $JOB "tar -C $D/repo --no-same-owner -xf -"
#   tar -C external/gnce -cf - pyproject.toml uv.lock | ssh $JOB "tar -C $D/repo/external/gnce --no-same-owner -xf -"
#   $VW reschauz@10.2.32.224 "tar -C bgpgen_prepare/data/pipeline -cf - --exclude=wdbench_bgpgen/methods/ours \
#       --exclude=wdbench_bgpgen/queries/bgpgen wdbench_bgpgen" | ssh $JOB "tar -C $D/repo/data/pipeline --no-same-owner -xf -"
# then cancel the copy job.
#
# WORKLOAD=watdiv: GNCE on WatDiv (our workload, prepared on VW .227 in ~/watdiv_prepare), in /project_ghent/gnce_watdiv,
# log logs/gnce_watdiv.log. The same two steps with WORKLOAD=watdiv in front; copy D=/project_ghent/gnce_watdiv, the same
# git archive and uv.lock lines, then
#   $VW reschauz@10.2.32.227 "tar -C watdiv_prepare/data/pipeline -cf - --exclude=watdiv/methods/ours watdiv" \
#     | ssh $JOB "tar -C $D/repo/data/pipeline --no-same-owner -xf -"
set -euo pipefail

STAGE=${1:?copy or train}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # curl and a recent glibc; uv brings Python and torch
if [[ $STAGE == copy ]]; then
    CLUSTER_ID="${CLUSTER_ID:-any}"
else
    : "${CLUSTER_ID:?Set CLUSTER_ID to a cluster with A100/V100-class GPUs (see the top of this script)}"
fi
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
WORKLOAD=${WORKLOAD:-bgpgen}
case $WORKLOAD in
    bgpgen) DS=wdbench; CONFIG=${CONFIG:-experiments/experiment_configs/pipeline/wdbench_bgpgen.yaml} ;;
    watdiv) DS=watdiv; CONFIG=${CONFIG:-experiments/experiment_configs/pipeline/watdiv.yaml} ;;
    *) echo "WORKLOAD must be bgpgen or watdiv" >&2; exit 1 ;;
esac
RUN=/project_ghent/gnce_$DS/repo/dockerfiles/gpulab/run_gnce_wdbench.sh

gpus=0; restartable=true
env_pairs=("\"CONFIG\": \"$CONFIG\"")
[[ $DS == watdiv ]] && env_pairs+=('"WORK": "/project_ghent/gnce_watdiv"' '"MARKERS_REPO": "/users/reschauz/watdiv_prepare"')
[[ -n "${ALLOW_NEW_GPU:-}" ]] && env_pairs+=('"ALLOW_NEW_GPU": "1"')
case $STAGE in
    copy)
        cpus=2; memory=4; duration="12 hours"; restartable=false
        command_json='["sleep", "infinity"]' ;;
    train)
        # the VW trainer (31 GB) trained GNCE on WDBench; their loader holds every record and embedding in memory
        gpus=1; cpus=8; memory=64; duration="3 days"
        command_json="[\"bash\", \"-c\", \"exec bash $RUN\"]" ;;    # exec: the run script receives GPULab's halt signal
    *) echo "stage must be copy or train" >&2; exit 1 ;;
esac
environment="{$(IFS=,; echo "${env_pairs[*]}")}"

job_json=$(cat <<EOF
{
  "name": "gnce-${DS}-${STAGE}-$(basename "$CONFIG" .yaml)",
  "description": "GNCE (cardinality estimation baseline) on ${DS}: ${STAGE}, $(basename "$CONFIG" .yaml).",
  "request": {
    "docker": {
      "image": "${IMAGE}",
      "command": ${command_json},
      "environment": ${environment},
      "portMappings": [],
      "storage": [{"hostPath": "/project_ghent", "containerPath": "/project_ghent"}]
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
