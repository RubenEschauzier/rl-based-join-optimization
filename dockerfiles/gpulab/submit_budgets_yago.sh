#!/usr/bin/env bash
# Block-budget curve of our model on YAGO on GPULab (EVALUATION_PLAN E4): one job builds the index for every budget and
# trains one model per budget, as many at a time as it has GPUs. Two steps:
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_budgets_yago.sh copy          1. a small job that only waits, to copy the data into (below)
#   dockerfiles/gpulab/submit_budgets_yago.sh train         2. the budgets (default "1000 3000 10000 50000", 4 GPUs at once)
#   dockerfiles/gpulab/submit_budgets_yago.sh ablation      the 1k budget without its GNNs (run_ablation_yago.sh; BUDGET=... another
#                                                           budget), 1 V100; needs the index and environment of step 2.
#                                                           VARIANT=no_blocks removes only the block graph
#   DRY_RUN=1 ... prints the job, submits nothing.
# BUDGETS="..." other block budgets; GPUS=1 trains them one after the other in the same job (about 4x as long).
# Other resources: CLUSTER_ID (default 11 = H200; torch 2.3.1+cu121 does not run on Blackwell, so not 13), CPUS,
# CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION.
#
# Everything lives in /project_ghent/ours_yago (~3 GB + the index + 1 GB per run). Logs: logs/budgets.log,
# logs/build_index.log, logs/train_budget_<b>.log; runs in runs/yago_budget_<b>-<time>/; index in
# repo/data/pipeline/yago/methods/ours/index_budgets/blocks_<b>.
#
# Copying (step 1), from this repository on your own machine, after committing (the job runs the committed code and
# configs); JOB is the ssh name `gpulab-cli ssh <job id> --show` gives:
#   D=/project_ghent/ours_yago; T="env SSH_AUTH_SOCK=$HOME/.ssh/vw-agent.sock ssh -o BatchMode=yes vw-trainer"
#   R=rl-based-join-optimization/data
#   ssh $JOB "mkdir -p $D/repo"
#   git archive HEAD src experiments dockerfiles | ssh $JOB "tar -C $D/repo --no-same-owner -xf -"
#   $T "tar -C $R -chf - pipeline/yago/methods/ours/features/dataset_train pipeline/yago/methods/ours/features/dataset_val \
#       pipeline/yago/labels/subquery_labels_train.json pipeline/yago/labels/subquery_labels_val.json \
#       statistics_based_generation/yago/graph.npz" \
#     | ssh $JOB "mkdir -p $D/repo/data && tar -C $D/repo/data --no-same-owner -xf -"
# (~2 GB), then cancel the copy job.
#
# Memory: the YAGO graph is 1.1 GB and the local run fitted in vw-trainer's 31 GB, so 16 GB per GPU plus 16 GB (estimate; raise CPU_MEMORY_GB if a training is killed).
set -euo pipefail

STAGE=${1:?copy, train or ablation}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # curl, gcc and a recent glibc; the torch wheels bring CUDA
case $STAGE in copy) CLUSTER_ID="${CLUSTER_ID:-any}" ;; ablation) CLUSTER_ID="${CLUSTER_ID:-6}" ;; *) CLUSTER_ID="${CLUSTER_ID:-11}" ;; esac
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
BUDGETS=${BUDGETS:-1000 3000 10000 50000}
RUN=/project_ghent/ours_yago/repo/dockerfiles/gpulab/run_budgets_yago.sh

gpus=0; restartable=true
case $STAGE in
    copy)
        cpus=2; memory=4; duration="12 hours"; restartable=false
        command_json='["sleep", "infinity"]' ;;
    train)
        gpus=${GPUS:-$(wc -w <<< "$BUDGETS")}; cpus=$((4 * gpus)); duration="1 week"
        memory=$((16 + 16 * gpus))
        # exec: the run script has to receive GPULab's halt signal itself
        command_json="[\"bash\", \"-c\", \"exec bash $RUN '$BUDGETS'\"]" ;;
    ablation)
        gpus=1; cpus=2; memory=32; duration="2 days"; BUDGETS=${BUDGET:-1000}; VARIANT=${VARIANT:-no_graph}
        command_json="[\"bash\", \"-c\", \"exec bash /project_ghent/ours_yago/repo_ablation/dockerfiles/gpulab/run_ablation_yago.sh ${VARIANT} ${BUDGETS}\"]" ;;
    *) echo "stage must be copy, train or ablation" >&2; exit 1 ;;
esac

job_json=$(cat <<EOF
{
  "name": "ours-yago-budgets-${STAGE}${VARIANT:+-$VARIANT}",
  "description": "Learned cardinality estimator on YAGO: ${STAGE}, block budgets ${BUDGETS}.",
  "request": {
    "docker": {
      "image": "${IMAGE}",
      "command": ${command_json},
      "environment": {},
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
