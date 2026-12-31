#!/bin/bash
# ==============================================================================
# Build and submit DAGMan workflows for v5 re-simulated & re-digitized 2022-2023 MC.
# Runs on lxplus. Stops cleanly after DIGI (-cpp, ti18 v5) -> TRUTH (MCTrack + mctruth).
#
# Examples:
#   ./submit_digi_v5_dag.sh --dry-run                       # write DAGs for both nu14 & nu12 (1000 parts each)
#   ./submit_digi_v5_dag.sh                                 # submit BOTH nu14 and nu12 (all 1000 partitions each)
#   ./submit_digi_v5_dag.sh -s nu14 -p 1 -n 5 --dry-run     # smoke-test DAG for nu14 partition 1, 5 events
#   ./submit_digi_v5_dag.sh -s nu12                         # submit only electron neutrino (nu12)
#   ./submit_digi_v5_dag.sh -s nu14                         # submit only muon neutrino (nu14)
#   ./submit_digi_v5_dag.sh -s pmu2022                      # submit passing muons (122x10k chunks)
#
# All extra options go to make_dag.sh (-p, -a, -n, --force).
# Rescue after failures: run the same command again; finished stages are skipped.
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DRY=0
SAMPLE="both"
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
    both|all)
        SAMPLES=(nu14 nu12)
        if [ -n "${OUT_DAG}" ]; then
            echo "ERROR: -o/--output can only be used with a single --sample (not '${SAMPLE}')" >&2
            exit 1
        fi
        ;;
    nu14|nu12|nu14_official|nu12_official|pmu2022|pmu)
        [ "${SAMPLE}" = "pmu" ] && SAMPLE="pmu2022"
        SAMPLES=("${SAMPLE}")
        ;;
    *)
        echo "ERROR: unknown --sample '${SAMPLE}' (expected both | nu14 | nu12 | nu14_official | nu12_official | pmu2022)" >&2
        exit 1
        ;;
esac

if [ "${DRY}" != "1" ] && ! command -v condor_submit_dag >/dev/null 2>&1; then
    echo "ERROR: condor_submit_dag not found; run this on lxplus (or pass --dry-run)." >&2
    exit 1
fi

mkdir -p out err log

for s in "${SAMPLES[@]}"; do
    DAG="${OUT_DAG:-${SCRIPT_DIR}/digi_v5_${s}.dag}"
    ./make_dag.sh --sample "${s}" "${PASS[@]}" -o "${DAG}"
    if [ "${DRY}" = "1" ]; then
        echo "Dry run: not submitting ${DAG}"
        continue
    fi
    # Resubmissions must not reuse stale DAGMan wrapper/rescue files of the same DAG.
    rm -f "${DAG}".condor.sub "${DAG}".dagman.log "${DAG}".lib.out "${DAG}".lib.err "${DAG}".rescue*
    condor_submit_dag -batch-name "digi_v5_${s}" "${DAG}"
    echo "Submitted digi_v5_${s}: ${DAG}"
done

echo "Monitor: condor_q -dag -batch ; ./status_digi_v5.sh ${SAMPLE}"
