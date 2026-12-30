#!/usr/bin/env bash
# G-CARE's estimators (cset, WanderJoin, JSUB, SumRDF; paper/GCARE_SPEC.md) on our WDBench validation queries and their
# counted sub-queries (16,224 queries, ~99.7k files) on GPULab, no GPU. Same settings as the YAGO run: 10 s timeout per
# repetition, samplers 30 repetitions at ratio 0.03. Replaces experiments/hpc/gcare.pbs.
#
#   export PROJECT=<GPULab project>
#   dockerfiles/gpulab/submit_gcare_wdbench.sh build       1. graph in G-CARE's format, query files, summaries
#   dockerfiles/gpulab/submit_gcare_wdbench.sh estimate    2. cset, wj, jsub on every file, and the report
#   dockerfiles/gpulab/submit_gcare_wdbench.sh sumrdf      3. optional: SumRDF, build and estimates
#   DRY_RUN=1 ... prints the job, submits nothing. `copy`: a small job that only waits, to copy files into.
#   WORKLOAD=bgpgen ... estimate   the same estimators on BGPgen's validation queries (E5), with the summaries of step 1;
#                                  results in out_bgpgen/. Needs data/pipeline/wdbench_bgpgen in the repo folder below
# One stage at a time: they share out/report.json. A stage that fails or is halted continues where it stopped.
# Other resources: CLUSTER_ID (default any that mounts /project_ghent), CPUS (also the number of workers),
# CPU_MEMORY_GB, MIN_DURATION, MAX_DURATION (default GPULab's: never halted in the first week, cancelled after two).
#
# Everything lives in /project_ghent/gcare_wdbench: repo/ (src, paper/scripts, external/gcare with its .git,
# external/patches, dockerfiles, and data/pipeline/wdbench with the validation split and its labels), gcare_graph/ (the
# generator's arrays, 27 GB, from .224 ~/hpc_stage/gcare_graph), logs/, out/ (~80 GB: graph.txt can go after build).
# Results: out/report.json and out/estimates/<estimator>.jsonl.
#
# Memory. build, 256: G-CARE holds the edges, its index and the output buffer at once, ~165 GB scaled from YAGO's
# 7.4 GB. estimate, 128: one copy of the binary graph (~36 GB) and cset's summary, shared by the workers.
# sumrdf, 256: a guess; its build took 4.9 h on one core for YAGO and may never finish here.
# The measured peaks are in report.json (build) and out/est_<estimator>.log.
set -euo pipefail

STAGE=${1:?copy, build, estimate or sumrdf}
: "${PROJECT:?Set PROJECT to your GPULab project name}"
GPULAB_CERT="${GPULAB_CERT:-${HOME}/pemfiles/login_ilabt_imec_be_reschauz@ugent.be.pem}"
IMAGE="${IMAGE:-buildpack-deps:bookworm}"          # compiler, git and curl; the run script installs the rest
CLUSTER_ID="${CLUSTER_ID:-any}"
cluster_json=""; [[ $CLUSTER_ID == any ]] || cluster_json="\"clusterId\": ${CLUSTER_ID},"
SSH_PUB_KEY="${SSH_PUB_KEY:-ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINrM6/FhK42PO98OzVO8kgVCx9ea9yfvmYhpcWmR1ja3}"
WORK=/project_ghent/gcare_wdbench
WORKLOAD=${WORKLOAD:-ours}
[[ $WORKLOAD == ours || ( $WORKLOAD == bgpgen && $STAGE != build ) ]] || { echo "WORKLOAD must be ours or bgpgen (bgpgen has no build stage)" >&2; exit 1; }

restartable=true; durations=""
case $STAGE in
    copy)     cpus=2;  memory=4; restartable=false
              MIN_DURATION=${MIN_DURATION:-12 hours}; MAX_DURATION=${MAX_DURATION:-12 hours} ;;
    build)    cpus=4;  memory=256 ;;
    estimate) cpus=16; memory=128 ;;
    sumrdf)   cpus=8;  memory=256 ;;
    *) echo "stage must be copy, build, estimate or sumrdf" >&2; exit 1 ;;
esac
cpus=${CPUS:-$cpus}
# exec: the run script has to receive GPULab's halt signal itself
command_json="[\"bash\", \"-c\", \"exec bash ${WORK}/repo/dockerfiles/gpulab/run_gcare_wdbench.sh ${STAGE}\"]"
[[ $STAGE != copy ]] || command_json='["sleep", "infinity"]'
[[ -z ${MIN_DURATION:-} ]] || durations+=", \"minDuration\": \"${MIN_DURATION}\""
[[ -z ${MAX_DURATION:-} ]] || durations+=", \"maxDuration\": \"${MAX_DURATION}\""

job_json=$(cat <<EOF
{
  "name": "gcare-wdbench-${STAGE}$([[ $WORKLOAD == ours ]] || echo "-$WORKLOAD")",
  "description": "G-CARE cardinality estimators on WDBench, CPU only: ${STAGE}, workload ${WORKLOAD}.",
  "request": {
    "docker": {
      "image": "${IMAGE}",
      "command": ${command_json},
      "environment": {"WORK": "${WORK}", "WORKERS": "${cpus}", "WORKLOAD": "${WORKLOAD}"},
      "portMappings": [],
      "storage": [{"hostPath": "/project_ghent", "containerPath": "/project_ghent"}]
    },
    "resources": {
      ${cluster_json}
      "gpus": 0,
      "cpus": ${cpus},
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
