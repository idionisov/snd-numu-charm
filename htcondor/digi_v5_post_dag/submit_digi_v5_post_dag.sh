#!/bin/bash
# ==============================================================================
# Submit TRACK -> PREFILTER (essentials) DAGMan workflows on lxplus for digi_v5.
#
# Examples:
#   ./submit_digi_v5_post_dag.sh --dry-run
#   ./submit_digi_v5_post_dag.sh                         # submits nu14 + nu12 + signals
#   ./submit_digi_v5_post_dag.sh -s pmu2022              # submits passing muons (parts 1-122)
#   ./submit_digi_v5_post_dag.sh -s signals -p 1-5       # smoke subset
#   ./submit_digi_v5_post_dag.sh --tag joint --par /path/to/TrackingParams_joint.xml
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DRY=0
SAMPLE="all"
OUT_DAG=""
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        -s|--sample) SAMPLE="$2"; shift 2 ;;
        -o|--output) OUT_DAG="$2"; shift 2 ;;
        *) PASS+=("$1"); shift ;;
    esac
done

case "${SAMPLE}" in
    all) SAMPLES=(nu14 nu12 signals) ;;
    nu14|nu12|signals|forced_sig|pmu2022|pmu)
        [ "${SAMPLE}" = "pmu" ] && SAMPLE="pmu2022"
        SAMPLES=("${SAMPLE}")
        ;;
    *) echo "ERROR: unknown --sample '${SAMPLE}' (all | nu14 | nu12 | signals | pmu2022)" >&2; exit 1 ;;
esac

if [ "${DRY}" != "1" ] && ! command -v condor_submit_dag >/dev/null 2>&1; then
    echo "ERROR: condor_submit_dag not found; run on lxplus (or pass --dry-run)." >&2
    exit 1
fi

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ "${DRY}" != "1" ] && [ ! -f "${REPO_ROOT}/build/lib/libneutrino_analysis.so" ]; then
    echo "[INFO] Building missing ${REPO_ROOT}/build/lib/libneutrino_analysis.so before DAG submission..."
    (
        set +u
        source "${REPO_ROOT}/htcondor/dimuon_tracking/sndswEnv.sh"
        export FAIRROOT_ROOT="${FAIRROOT_ROOT:-${CVMFS_SW}/FairRoot/v19.0.0-local1}"
        export VMC_ROOT="${VMC_ROOT:-${CVMFS_SW}/VMC/v2-0-local1}"
        export FMT_ROOT="${FMT_ROOT:-${CVMFS_SW}/fmt/7.1.0-local1}"
        export FAIRLOGGER_ROOT="${FAIRLOGGER_ROOT:-${CVMFS_SW}/FairLogger/v1.9.0-local1}"
        cmake -S "${REPO_ROOT}" -B "${REPO_ROOT}/build"
        cmake --build "${REPO_ROOT}/build" --target neutrino_analysis -j4
    )
    if [ ! -f "${REPO_ROOT}/build/lib/libneutrino_analysis.so" ]; then
        echo "ERROR: Failed to build ${REPO_ROOT}/build/lib/libneutrino_analysis.so" >&2
        exit 1
    fi
fi

mkdir -p out err log

for s in "${SAMPLES[@]}"; do
    DAG="${OUT_DAG:-${SCRIPT_DIR}/digi_v5_post_${s}.dag}"
    ./make_dag.sh --sample "${s}" "${PASS[@]}" -o "${DAG}"
    if [ "${DRY}" = "1" ]; then
        echo "Dry run: not submitting ${DAG}"
        continue
    fi
    rm -f "${DAG}".condor.sub "${DAG}".dagman.log "${DAG}".lib.out "${DAG}".lib.err "${DAG}".rescue*
    condor_submit_dag -batch-name "digi_v5_post_${s}" "${DAG}"
    echo "Submitted ${DAG}"
done
