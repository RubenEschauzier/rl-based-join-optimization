#!/usr/bin/env bash
# FICE on WDBench on GPULab: the full graph, FICE's own sampling. One job at a time, in this order:
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_fice_wdbench.sh copy       1. a small job that only waits, to copy the data into (below)
#   dockerfiles/gpulab/submit_fice_wdbench.sh prepare    2. FICE's graph, once; no GPU, took 2.6 h (CLUSTER_ID=any: any free node)
#   dockerfiles/gpulab/submit_fice_wdbench.sh train      3. H200: fice_drop, then fice_censored
#   DRY_RUN=1 ... prints the job, submits nothing.
# Other resources: CLUSTER_ID, CPUS, CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION. The cluster needs /project_ghent.
#   CLUSTER_ID=13 ... train    RTX PRO 6000 (96 GB), 503 GB RAM: STORE=scratch by default there
#   STORE=tmpfs|scratch        where train copies the factor graph: memory, or the node's local disk (/project_scratch,
#                              kept after the job: remove /project_scratch/fice_store when training is finished)
# Only ever one train job, queued ones included: they write to the same run folders.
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
# Memory: cpuMemoryGb is the limit for everything, the tmpfs included (12-23: killed at the limit while loading).
# prepare peaked at 154 GB. train, estimated: ~200-230 GB for FICE (entity maps, held during training, and the graph),
# plus 133 GB of factor graph in the tmpfs, plus growth during training (3.5 GB/day on YAGO).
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

gpus=0; restartable=true; storage=""; environment="{}"
command_json="[\"bash\", \"$RUN\", \"$STAGE\"]"
case $STAGE in
    copy)
        cpus=2; memory=4; duration="12 hours"; restartable=false
        command_json='["sleep", "infinity"]' ;;
    prepare)
        cpus=8; memory=260; duration="1 day" ;;
    train)
        gpus=1; cpus=8; memory=450; duration="2 weeks"
        [[ $CLUSTER_ID == 13 ]] && STORE="${STORE:-scratch}" || STORE="${STORE:-tmpfs}"
        case $STORE in
            tmpfs) storage=', {"hostPath": "tmpfs", "containerPath": "/store", "sizeGb": 150}' ;;
            scratch)
                memory=320
                storage=', {"hostPath": "/project_scratch", "containerPath": "/project_scratch"}'
                environment='{"STORE_DIR": "/project_scratch/fice_store"}'
                # exec: the run script has to receive GPULab's halt signal itself
                command_json="[\"bash\", \"-c\", \"df -h /project_scratch && mkdir -p /project_scratch/fice_store && exec bash $RUN train\"]" ;;
            *) echo "STORE must be tmpfs or scratch" >&2; exit 1 ;;
        esac ;;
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
      "environment": ${environment},
      "portMappings": [],
      "storage": [{"hostPath": "/project_ghent", "containerPath": "/project_ghent"}${storage}]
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
