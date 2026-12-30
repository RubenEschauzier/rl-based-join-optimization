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
#   WORKLOAD=bgpgen       train on the BGPgen workload instead (E5; copy its features and labels too, below)
#   WORKLOAD=watdiv       WatDiv instead of WDBench: its own folder /project_ghent/ours_watdiv, copy below. There is no
#                         vw-trainer seed 0 on WatDiv, so give it all seeds, e.g. SEEDS="0 1 2"
#   SITE=antwerp          the storage of clusters 101-104 (/project_antwerp instead of /project_ghent, everywhere below)
#   VARIANT=no_blocks     ablation without the block graph (E3): constants from their local graphs alone. GPU memory
#                           measured 2026-12-30, 538 steps: median 4.7 GB, 99% 12.1, largest 17.6; needs a V100 (cluster 6),
#                           not cluster 4 (11 GB)
#   WORKERS=2             another number of data workers than the config's 1
#   EPOCHS=60             another epoch cap than the config's 35 (new runs and continued ones)
#   STORE=tmpfs|scratch   where the job puts the 45 GB local graph and the 35 GB validation graphs: memory (default),
#                         or the node's local disk (/project_scratch/ours_store, kept after the job: remove it after)
#                         Never the job's own disk: GPULab kills a job that writes over 10 GB there
# The budget curve, one job per budget, each from scratch, on the smallest GPU that should fit: V100 32 GB (cluster 103)
# for 10k, 20k and 50k (50k not measured; if it runs out of memory, cluster 101), A100 80 GB (cluster 101) for 200k:
#   for r in "103 10k" "103 20k" "103 50k" "101 200k"; do set -- $r; SITE=antwerp CLUSTER_ID=$1 BUDGET=$2 CPUS=4 \
#     STORE=scratch EPOCHS=60 SEEDS=0 dockerfiles/gpulab/submit_seeds_wdbench.sh train; done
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
# WORKLOAD=bgpgen also needs the BGPgen workload's features and labels (prepared on VW .224, ~/bgpgen_prepare):
#   $VW reschauz@10.2.32.224 "tar -C bgpgen_prepare/data -cf - pipeline/wdbench_bgpgen/methods/ours/features \
#       pipeline/wdbench_bgpgen/labels/subquery_labels_train.json pipeline/wdbench_bgpgen/labels/subquery_labels_val.json" \
#     | ssh $JOB "tar -C $D/repo/data --no-same-owner -xf -"          (VW="ssh -J vw-bastion")
# WORKLOAD=watdiv: D=/project_ghent/ours_watdiv, the same git archive into $D/repo, then everything from VW .227
# (~/watdiv_prepare, prepared 2026-12-28/29):
#   $VW reschauz@10.2.32.227 "tar -C watdiv_prepare/data -chf - --exclude=val_graphs pipeline/watdiv/methods/ours/features/dataset_train \
#       pipeline/watdiv/methods/ours/features/dataset_val pipeline/watdiv/labels/subquery_labels_train.json \
#       pipeline/watdiv/labels/subquery_labels_val.json pipeline/watdiv/methods/ours/index/blocks_10000 \
#       statistics_based_generation/watdiv_stream/graph" | ssh $JOB "mkdir -p $D/repo/data && tar -C $D/repo/data --no-same-owner -xf -"
#
# Memory (cpuMemoryGb is the limit for everything, the tmpfs included): per seed ~25 GB (estimate; the 10k run fits
# next to the OS in vw-trainer's 31 GB with the graph memory-mapped), plus 45 GB graph and 35 GB validation graphs in
# the tmpfs: 4 seeds ~ 200 GB, default 60 + 35 per seed + the tmpfs. STORE=scratch: no tmpfs.
set -euo pipefail

STAGE=${1:?copy or train}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # curl and a recent glibc; the torch wheels bring CUDA
SITE=${SITE:-ghent}
case $SITE in
    ghent) [[ $STAGE == copy ]] && CLUSTER_ID="${CLUSTER_ID:-any}" || CLUSTER_ID="${CLUSTER_ID:-11}" ;;
    antwerp) [[ $STAGE == copy ]] && CLUSTER_ID="${CLUSTER_ID:-102}" || CLUSTER_ID="${CLUSTER_ID:-101}" ;;
    *) echo "SITE must be ghent or antwerp" >&2; exit 1 ;;
esac
PROJECT_DIR=/project_$SITE
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
BUDGET=${BUDGET:-10k}
WORKLOAD=${WORKLOAD:-wdbench}
[[ $WORKLOAD == watdiv ]] && DS=watdiv || DS=wdbench
RUN=$PROJECT_DIR/ours_$DS/repo/dockerfiles/gpulab/run_seeds_wdbench.sh
SEEDS=${SEEDS:-1 2 3 4}
n_seeds=$(wc -w <<< "$SEEDS")

gpus=0; restartable=true; storage=""
env_common="\"WORKLOAD\": \"$WORKLOAD\", \"WORK\": \"$PROJECT_DIR/ours_$DS\", \"EPOCHS\": \"${EPOCHS:-}\", \"VARIANT\": \"${VARIANT:-}\", \"WORKERS\": \"${WORKERS:-}\""
environment="{$env_common}"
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
                environment="{\"STORE_DIR\": \"/project_scratch/ours_store\", $env_common}"
                command_json="[\"bash\", \"-c\", \"df -h /project_scratch && mkdir -p /project_scratch/ours_store && exec bash $RUN $BUDGET '$SEEDS'\"]" ;;
            *) echo "STORE must be tmpfs or scratch" >&2; exit 1 ;;
        esac ;;
    *) echo "stage must be copy or train" >&2; exit 1 ;;
esac

job_json=$(cat <<EOF
{
  "name": "ours-${DS}-${STAGE}${BUDGET:+-$BUDGET}$([[ $WORKLOAD == bgpgen ]] && echo -bgpgen)${VARIANT:+-$VARIANT}",
  "description": "Learned cardinality estimator on ${DS}: ${STAGE}, budget ${BUDGET}, workload ${WORKLOAD}, seeds ${SEEDS}.",
  "request": {
    "docker": {
      "image": "${IMAGE}",
      "command": ${command_json},
      "environment": ${environment},
      "portMappings": [],
      "storage": [{"hostPath": "$PROJECT_DIR", "containerPath": "$PROJECT_DIR"}${storage}]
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
