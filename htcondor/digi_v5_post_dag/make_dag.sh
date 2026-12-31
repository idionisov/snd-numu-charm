#!/bin/bash
# ==============================================================================
# Write digi_v5_post_<sample>.dag: per partition the 2-stage chain
#     TRACK (dimuon_DS + mctruth) -> PREFILTER (essentials)
#
# Samples (--sample):
#   nu14        /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu14/%s (parts 1-1000)
#   nu12        /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu12/%s (parts 1-1000)
#   signals     /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_signals/%s    (parts 1-256)
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SAMPLE="nu14"
TAG="default"
PAR_FILE="${REPO_DIR}/config/TrackingParams.xml"
TRACK_ONLY=0
PARTS=""
ARGS_FILE=""
DAG=""
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--sample)     SAMPLE="$2"; shift 2 ;;
        -p|--partitions) PARTS="$2"; shift 2 ;;
        -a|--args-file)  ARGS_FILE="$2"; shift 2 ;;
        --tag)           TAG="$2"; shift 2 ;;
        --par)           PAR_FILE="$2"; shift 2 ;;
        --track-only)    TRACK_ONLY=1; shift ;;
        -o|--output)     DAG="$2"; shift 2 ;;
        --force)         FORCE=1; shift ;;
        *) echo "Unknown option $1" >&2; exit 1 ;;
    esac
done

EOS="/eos/user/i/idioniso/snd-numu-charm"
case "${SAMPLE}" in
    nu14)
        DEFAULT_ARGS="${REPO_DIR}/htcondor/digi_v5_dag/args_nu14_volTarget_1000.txt"
        IN_PATTERN="${EOS}/data/digi_v5_2022_nu14/%s"
        ;;
    nu12)
        DEFAULT_ARGS="${REPO_DIR}/htcondor/digi_v5_dag/args_nu14_volTarget_1000.txt"
        IN_PATTERN="${EOS}/data/digi_v5_2022_nu12/%s"
        ;;
    signals|forced_sig)
        SAMPLE="signals"
        DEFAULT_ARGS="${SCRIPT_DIR}/args_signals_256.txt"
        [ -f "${DEFAULT_ARGS}" ] || seq 1 256 > "${DEFAULT_ARGS}"
        IN_PATTERN="${EOS}/data/digi_v5_signals/%s"
        ;;
    *)
        echo "Unknown sample '${SAMPLE}' (nu14 | nu12 | signals)" >&2
        exit 1
        ;;
esac

if [ "${TAG}" = "default" ]; then
    TRK_OUT_PATTERN="${IN_PATTERN}"
    PRE_OUT_PATTERN="${EOS}/prefiltered/digi_v5/${SAMPLE}/essentials/%s"
else
    TRK_OUT_PATTERN="${EOS}/data/digi_v5_trk_${TAG}/${SAMPLE}/%s"
    PRE_OUT_PATTERN="${EOS}/prefiltered/digi_v5_${TAG}/${SAMPLE}/essentials/%s"
fi

if [ -n "${PARTS}" ]; then
    if [[ "${PARTS}" =~ ^[0-9]+-[0-9]+$ ]]; then
        LIST=$(seq "${PARTS%-*}" "${PARTS#*-}")
    else
        LIST=$(echo "${PARTS}" | tr ',' '\n')
    fi
else
    ARGS_FILE="${ARGS_FILE:-${DEFAULT_ARGS}}"
    LIST=$(grep -v '^\s*$' "${ARGS_FILE}")
fi
[ -z "${DAG}" ] && DAG="${SCRIPT_DIR}/digi_v5_post_${SAMPLE}.dag"

if [ "${TRACK_ONLY}" = "1" ]; then
    STAGES=(
      "track     microcentury  3GB  3GB"
    )
else
    STAGES=(
      "track     microcentury  3GB  3GB"
      "prefilter espresso      3GB  3GB"
    )
fi

ENV_VARS="FORCE=${FORCE} IN_PATTERN=${IN_PATTERN} TRK_OUT_PATTERN=${TRK_OUT_PATTERN} PRE_OUT_PATTERN=${PRE_OUT_PATTERN} PAR_FILE=${PAR_FILE} CUTSET=essentials"

{
    echo "# digi_v5_post_${SAMPLE} (TRACK -> PREFILTER essentials), tag=${TAG}, written $(date)"
    echo "CONFIG dagman.config"
    echo
    for p in ${LIST}; do
        prev=""
        for row in "${STAGES[@]}"; do
            read -r stage flavour memory disk <<< "${row}"
            node="${stage^^}_${p}"
            echo "JOB ${node} stage.sub"
            echo "VARS ${node} sample=\"digi_v5_post_${SAMPLE}_${TAG}\" stage=\"${stage}\" partition=\"${p}\" flavour=\"${flavour}\" memory=\"${memory}\" disk=\"${disk}\" repo_dir=\"${REPO_DIR}\" dag_dir=\"${SCRIPT_DIR}\" env_vars=\"${ENV_VARS}\""
            echo "RETRY ${node} 2"
            echo "CATEGORY ${node} ${stage}"
            [ -n "${prev}" ] && echo "PARENT ${prev} CHILD ${node}"
            prev="${node}"
        done
        echo
    done
    echo "MAXJOBS track 400"
    if [ "${TRACK_ONLY}" != "1" ]; then
        echo "MAXJOBS prefilter 400"
    fi
} > "${DAG}"

echo "Wrote ${DAG}: $(grep -c '^JOB ' "${DAG}") nodes for $(echo ${LIST} | wc -w) partitions (tag=${TAG})"
