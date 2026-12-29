#!/usr/bin/env bash
# FICE on WDBench on GPULab: the full graph, FICE's own sampling. One job at a time, in this order:
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_fice_wdbench.sh copy       1. a small job that only waits, to copy the data into (below)
#   dockerfiles/gpulab/submit_fice_wdbench.sh prepare    2. FICE's graph, once; no GPU, took 2.6 h (CLUSTER_ID=any: any free node)
#   dockerfiles/gpulab/submit_fice_wdbench.sh train      3. H200: fice_drop, then fice_censored
#   dockerfiles/gpulab/submit_fice_wdbench.sh rebuild    the graph and query sets again with whole literals (their parser
#                              cuts a literal at its first space, 12-28), for evaluating the trained models; no GPU, any
#                              free node, in a root of its own: repo/data/pipeline/wdbench_literals. Can run next to train.
#   dockerfiles/gpulab/submit_fice_wdbench.sh eval       both trained models on the validation set, on the graph they were
#                              trained on and on the rebuilt one: V100 (cluster 6), results in eval/<graph>/, log logs/fice_eval.log.
#                              Other clusters need /project_scratch too (9, 12, 13)
#   DRY_RUN=1 ... prints the job, submits nothing.
# Other resources: CLUSTER_ID, CPUS, CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION. The cluster needs /project_ghent.
#   CLUSTER_ID=13 ... train    RTX PRO 6000 (96 GB), 503 GB RAM: STORE=scratch by default there
#   STORE=tmpfs|scratch        where train copies the factor graph: memory, or the node's local disk (/project_scratch,
#                              kept after the job: remove /project_scratch/fice_store when training is finished)
# Only ever one train job, queued ones included: they write to the same run folders.
#
# WORKLOAD=bgpgen (E5): FICE on the BGPgen workload (root data/pipeline/wdbench_bgpgen), on the graph of the rebuild step.
#   WORKLOAD=bgpgen dockerfiles/gpulab/submit_fice_wdbench.sh prepare                 fice_setup + fice_export only
#   WORKLOAD=bgpgen VARIANT=fice_drop dockerfiles/gpulab/submit_fice_wdbench.sh train   one job per variant,
#   WORKLOAD=bgpgen VARIANT=fice_censored dockerfiles/gpulab/submit_fice_wdbench.sh train  both at the same time
# First copy the BGPgen root from VW .224 into the repo (into a running copy job, as below):
#   $VW reschauz@10.2.32.224 "tar -C bgpgen_prepare/data/pipeline -cf - --exclude=methods wdbench_bgpgen" \
#     | ssh $JOB "tar -C $D/repo/data/pipeline --no-same-owner -xf -"
# Logs: logs/fice_<stage>_bgpgen[_<variant>].log. Results: repo/data/pipeline/wdbench_bgpgen/methods/fice/.
#
# WORKLOAD=watdiv: FICE on WatDiv (218M triples), everything in its own folder /project_ghent/fice_watdiv. Same steps:
#   WORKLOAD=watdiv submit_fice_wdbench.sh copy | prepare (its own factor graph + export, CLUSTER_ID=any) | train
#   (VARIANT=fice_drop / fice_censored: one job per variant, both at the same time; without VARIANT one job trains both)
# Copying, after committing: the WDBench FICE repo without its data (external/fice as the git checkout fice_setup needs),
# the committed code over it, the WatDiv root prepared on VW .227 (~/watdiv_prepare) and the dump:
#   D=/project_ghent/fice_watdiv; ssh $JOB "mkdir -p $D/repo/data/pipeline $D/repo/data/watdiv && \
#     tar -C /project_ghent/fice_wdbench/repo -cf - --exclude=./data . | tar -C $D/repo -xf -"
#   git archive HEAD src experiments dockerfiles external/patches external/locks | ssh $JOB "tar -C $D/repo --no-same-owner -xf -"
#   $VW reschauz@10.2.32.227 "tar -C watdiv_prepare/data/pipeline -cf - --exclude=methods watdiv" \
#     | ssh $JOB "tar -C $D/repo/data/pipeline --no-same-owner -xf -"
#   cat /mnt/data-ssd/watdiv_gpulab/dataset.nt.zst | ssh $JOB "cat > $D/repo/data/watdiv/dataset.nt.zst"
# Memory for WatDiv is scaled from WDBench by the triple count (estimate): prepare 96 GB, train 160 GB with a 50 GB tmpfs.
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
# prepare peaked at 154 GB (rebuild: 37% more entities, not measured). train, estimated: ~200-230 GB for FICE (entity maps, held during training, and the graph),
# plus 133 GB of factor graph in the tmpfs, plus growth during training (3.5 GB/day on YAGO).
set -euo pipefail

STAGE=${1:?copy, prepare, train, rebuild or eval}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # git, curl, a recent glibc; the run script installs the rest
# 11 = H200. "any": GPULab picks a free node (copy does this by default; prepare can too, neither needs a GPU).
[[ $STAGE == copy || $STAGE == rebuild ]] && CLUSTER_ID="${CLUSTER_ID:-any}"
[[ $STAGE == eval ]] && CLUSTER_ID="${CLUSTER_ID:-6}" || CLUSTER_ID="${CLUSTER_ID:-11}"
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"

gpus=0; restartable=true; storage=""
WORKLOAD=${WORKLOAD:-wdbench}
env_pairs=()
case $WORKLOAD in
    wdbench) [[ -z "${VARIANT:-}" ]] || env_pairs+=("\"VARIANT\": \"$VARIANT\"" "\"TAG\": \"_$VARIANT\"") ;;
    bgpgen)
        env_pairs+=('"CONFIG": "experiments/experiment_configs/pipeline/wdbench_bgpgen.yaml"'
                    '"MARKERS_REPO": "/users/reschauz/bgpgen_prepare"' '"GRAPH_ROOT": "data/pipeline/wdbench_literals"')
        if [[ $STAGE == train ]]; then
            [[ -n "${VARIANT:-}" ]] || { echo "WORKLOAD=bgpgen train needs VARIANT=fice_drop or fice_censored" >&2; exit 1; }
            env_pairs+=("\"VARIANT\": \"$VARIANT\"" "\"TAG\": \"_bgpgen_$VARIANT\"")
        else
            env_pairs+=('"TAG": "_bgpgen"')
        fi ;;
    watdiv)
        env_pairs+=('"WORK": "/project_ghent/fice_watdiv"' '"CONFIG": "experiments/experiment_configs/pipeline/watdiv.yaml"'
                    '"MARKERS_REPO": "/users/reschauz/watdiv_prepare"')
        env_pairs+=("\"TAG\": \"_watdiv${VARIANT:+_$VARIANT}\"")
        [[ -z "${VARIANT:-}" ]] || env_pairs+=("\"VARIANT\": \"$VARIANT\"") ;;
    *) echo "WORKLOAD must be wdbench, bgpgen or watdiv" >&2; exit 1 ;;
esac
[[ $WORKLOAD == watdiv ]] && DS=watdiv || DS=wdbench
RUN=/project_ghent/fice_$DS/repo/dockerfiles/gpulab/run_fice_wdbench.sh
command_json="[\"bash\", \"$RUN\", \"$STAGE\"]"
case $STAGE in
    copy)
        cpus=2; memory=4; duration="12 hours"; restartable=false
        command_json='["sleep", "infinity"]' ;;
    prepare)
        cpus=8; memory=260; duration="1 day"
        [[ $DS == watdiv ]] && memory=96 ;;
    rebuild)
        [[ $WORKLOAD == wdbench ]] || { echo "rebuild is for WORKLOAD=wdbench" >&2; exit 1; }
        cpus=8; memory=320; duration="1 day"      # 365M entities instead of 265M (cut literals merged)
        command_json='["bash", "/project_ghent/fice_wdbench/repo/dockerfiles/gpulab/run_fice_literals_wdbench.sh"]' ;;
    eval)
        [[ $WORKLOAD == wdbench ]] || { echo "eval is for WORKLOAD=wdbench" >&2; exit 1; }
        # train peaked at 276 GB, 125 GB of it the factor graph in the tmpfs. The rebuilt graph's entity maps are larger,
        # so the graph goes to the node's local disk (the run script removes it at the end).
        gpus=1; cpus=2; memory=300; duration="1 day"
        storage=', {"hostPath": "/project_scratch", "containerPath": "/project_scratch"}'
        env_pairs+=('"STORE_DIR": "/project_scratch/fice_store_eval"')
        command_json='["bash", "/project_ghent/fice_wdbench/repo/dockerfiles/gpulab/run_fice_eval_wdbench.sh"]' ;;
    train)
        gpus=1; cpus=8; memory=450; duration="2 weeks"; tmpfs_gb=150
        [[ $DS == watdiv ]] && { memory=160; tmpfs_gb=50; }
        [[ $CLUSTER_ID == 13 ]] && STORE="${STORE:-scratch}" || STORE="${STORE:-tmpfs}"
        case $STORE in
            tmpfs) storage=', {"hostPath": "tmpfs", "containerPath": "/store", "sizeGb": '$tmpfs_gb'}' ;;
            scratch)
                [[ $DS == watdiv ]] && memory=110 || memory=320
                storage=', {"hostPath": "/project_scratch", "containerPath": "/project_scratch"}'
                env_pairs+=('"STORE_DIR": "/project_scratch/fice_store'"${VARIANT:+_${WORKLOAD}_$VARIANT}"'"')
                # exec: the run script has to receive GPULab's halt signal itself
                command_json="[\"bash\", \"-c\", \"df -h /project_scratch && mkdir -p /project_scratch/fice_store && exec bash $RUN train\"]" ;;
            *) echo "STORE must be tmpfs or scratch" >&2; exit 1 ;;
        esac ;;
    *) echo "stage must be copy, prepare, train, rebuild or eval" >&2; exit 1 ;;
esac

environment="{$(IFS=,; echo "${env_pairs[*]}")}"
job_json=$(cat <<EOF
{
  "name": "fice-${DS}-${STAGE}$([[ $WORKLOAD == bgpgen ]] && echo -bgpgen)${VARIANT:+-$VARIANT}",
  "description": "FICE (cardinality estimation baseline) on ${DS}: ${STAGE}, workload ${WORKLOAD}${VARIANT:+, $VARIANT}.",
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
