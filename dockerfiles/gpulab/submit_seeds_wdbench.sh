#!/usr/bin/env bash
# Extra seeds of our WDBench model on GPULab (EVALUATION_PLAN, main table: seed 0 is the vw-trainer run). One job, one
# H200 per seed, all seeds at the same time. Two steps:
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_seeds_wdbench.sh copy             1. a small job that only waits, to copy the data into (below)
#   BUDGET=10k SEEDS="1 2 3 4" dockerfiles/gpulab/submit_seeds_wdbench.sh train    2. the seeds (default 10k, 1 2 3 4)
#   DRY_RUN=1 ... prints the job, submits nothing.
# Other resources: CLUSTER_ID (default 11 = H200; torch 2.3.1+cu121 does not run on Blackwell, so not 13), CPUS,
# CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION.
#   STORE=tmpfs|scratch   where the job puts the 45 GB local graph and the 35 GB validation graphs: memory (default),
#                         or the node's local disk (/project_scratch/ours_store, kept after the job: remove it after)
# Fewer GPUs free: split the seeds over jobs (SEEDS="1 2", then SEEDS="3 4"); each job copies the graph itself.
# Only one job per seed, queued ones included: they write to the same run folder.
#
# Everything lives in /project_ghent/ours_wdbench (~60 GB + 1 GB per run). Logs: logs/seeds_<budget>.log and
# logs/train_<budget>_seed<s>.log there; runs in runs/qf_hcs_<budget>_local_codes_wdbench_seed<s>-<time>/.
#
# Copying (step 1), from this repository on your own machine, after committing (the job runs the committed code and
# configs); JOB is the ssh name `gpulab-cli ssh <job id> --show` gives, B the budget's block count (10000, 20000, ...):
#   D=/project_ghent/ours_wdbench; T="env SSH_AUTH_SOCK=$HOME/.ssh/vw-agent.sock ssh -o BatchMode=yes vw-trainer"
#   R=rl-based-join-optimization/data
#   ssh $JOB "mkdir -p $D/repo"
#   git archive HEAD src experiments dockerfiles | ssh $JOB "tar -C $D/repo --no-same-owner -xf -"
#   $T "tar -C $R --exclude=val_graphs -chf - pipeline/wdbench/methods/ours/features/dataset_train \
#       pipeline/wdbench/methods/ours/features/dataset_val pipeline/wdbench/labels/subquery_labels_train.json \
#       pipeline/wdbench/labels/subquery_labels_val.json pipeline/wdbench/methods/ours/index/blocks_$B \
#       statistics_based_generation/wdbench/graph" \
#     | ssh $JOB "mkdir -p $D/repo/data && tar -C $D/repo/data --no-same-owner -xf -"
# (-h copies pred_pairs.npz, a link in blocks_*, as a file), then cancel the copy job. ~55 GB through your machine.
#
# Memory (cpuMemoryGb is the limit for everything, the tmpfs included): per seed ~25 GB (estimate; the 10k run fits
# next to the OS in vw-trainer's 31 GB with the graph memory-mapped), plus 45 GB graph and 35 GB validation graphs in
# the tmpfs: 4 seeds ~ 200 GB, default 60 + 35 per seed + the tmpfs. STORE=scratch: no tmpfs.
set -euo pipefail

STAGE=${1:?copy or train}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # curl and a recent glibc; the torch wheels bring CUDA
[[ $STAGE == copy ]] && CLUSTER_ID="${CLUSTER_ID:-any}" || CLUSTER_ID="${CLUSTER_ID:-11}"
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
RUN=/project_ghent/ours_wdbench/repo/dockerfiles/gpulab/run_seeds_wdbench.sh
BUDGET=${BUDGET:-10k}
SEEDS=${SEEDS:-1 2 3 4}
n_seeds=$(wc -w <<< "$SEEDS")

gpus=0; restartable=true; storage=""; environment="{}"
case $STAGE in
    copy)
        cpus=2; memory=4; duration="12 hours"; restartable=false
        command_json='["sleep", "infinity"]' ;;
    train)
        gpus=$n_seeds; cpus=$((8 * n_seeds)); duration="1 week"
        memory=$((60 + 35 * n_seeds))
        STORE=${STORE:-tmpfs}
        # exec: the run script has to receive GPULab's halt signal itself
        case $STORE in
            tmpfs)
                memory=$((memory + 85))
                storage=', {"hostPath": "tmpfs", "containerPath": "/store", "sizeGb": 85}'
                command_json="[\"bash\", \"-c\", \"exec bash $RUN $BUDGET '$SEEDS'\"]" ;;
            scratch)
                storage=', {"hostPath": "/project_scratch", "containerPath": "/project_scratch"}'
                environment='{"STORE_DIR": "/project_scratch/ours_store"}'
                command_json="[\"bash\", \"-c\", \"df -h /project_scratch && mkdir -p /project_scratch/ours_store && exec bash $RUN $BUDGET '$SEEDS'\"]" ;;
            *) echo "STORE must be tmpfs or scratch" >&2; exit 1 ;;
        esac ;;
    *) echo "stage must be copy or train" >&2; exit 1 ;;
esac

job_json=$(cat <<EOF
{
  "name": "ours-wdbench-${STAGE}${BUDGET:+-$BUDGET}",
  "description": "Learned cardinality estimator on WDBench (1.25 billion triples): ${STAGE}, budget ${BUDGET}, seeds ${SEEDS}.",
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
