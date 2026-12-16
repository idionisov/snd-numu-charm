#!/bin/bash
# ==============================================================================
# Write newP8v2.dag: per partition the chain
#     SIM -> MCEB -> TRUTH -> DIGI -> MINPE -> TRACK
# Each node is one Condor job (stage.sub). Partitions are independent.
#
# Usage: make_dag.sh [-p 1-1000 | -p 1,5,7 | -a args_file] [-n NEVENTS] [-o out.dag]
#                    [--force] [--skip-displays]
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARGS_FILE="${SCRIPT_DIR}/args_nu14_volTarget_1000.txt"
PARTS=""
NEVENTS=1000
DAG="${SCRIPT_DIR}/newP8v2.dag"
FORCE=0
SKIP_DISPLAYS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--partitions) PARTS="$2"; shift 2 ;;
        -a|--args-file)  ARGS_FILE="$2"; shift 2 ;;
        -n|--nevents)    NEVENTS="$2"; shift 2 ;;
        -o|--output)     DAG="$2"; shift 2 ;;
        --force)         FORCE=1; shift ;;
        --skip-displays) SKIP_DISPLAYS=1; shift ;;
        *) echo "Unknown option $1" >&2; exit 1 ;;
    esac
done

if [ -n "${PARTS}" ]; then
    if [[ "${PARTS}" =~ ^[0-9]+-[0-9]+$ ]]; then
        LIST=$(seq "${PARTS%-*}" "${PARTS#*-}")
    else
        LIST=$(echo "${PARTS}" | tr ',' '\n')
    fi
else
    LIST=$(grep -v '^\s*$' "${ARGS_FILE}")
fi

# stage   flavour       memory  disk
STAGES=(
  "sim    workday       4GB     4GB"
  "mceb   espresso      3GB     3GB"
  "truth  microcentury  3GB     3GB"
  "digi   microcentury  3GB     3GB"
  "minpe  espresso      2GB     2GB"
  "track  longlunch     3GB     3GB"
)

ENV_VARS="FORCE=${FORCE} NEVENTS=${NEVENTS} SKIP_DISPLAYS=${SKIP_DISPLAYS}"

{
    echo "# newP8v2 chain, written $(date) by make_dag.sh"
    echo "# partitions: $(echo ${LIST} | wc -w), events/partition (max): ${NEVENTS}, FORCE=${FORCE}"
    echo "CONFIG ${SCRIPT_DIR}/dagman.config"
    echo
    for p in ${LIST}; do
        prev=""
        for row in "${STAGES[@]}"; do
            read -r stage flavour memory disk <<< "${row}"
            node="${stage^^}_${p}"
            echo "JOB ${node} ${SCRIPT_DIR}/stage.sub"
            echo "VARS ${node} stage=\"${stage}\" partition=\"${p}\" flavour=\"${flavour}\" memory=\"${memory}\" disk=\"${disk}\" env_vars=\"${ENV_VARS}\""
            echo "RETRY ${node} 2"
            echo "CATEGORY ${node} ${stage}"
            [ -n "${prev}" ] && echo "PARENT ${prev} CHILD ${node}"
            prev="${node}"
        done
        echo
    done
    # throttle the stages that read/write EOS heavily
    echo "MAXJOBS mceb 300"
    echo "MAXJOBS truth 300"
    echo "MAXJOBS digi 300"
    echo "MAXJOBS minpe 300"
    echo "MAXJOBS track 400"
} > "${DAG}"

echo "Wrote ${DAG}: $(grep -c '^JOB ' "${DAG}") nodes for $(echo ${LIST} | wc -w) partitions"
