#!/bin/bash
# ==============================================================================
# Build and submit the DAG of one sample (run on lxplus).
#   ./submit_newP8v2_dag.sh -p 1 -n 5                       # newP8v2 smoke test: partition 1, 5 events
#   ./submit_newP8v2_dag.sh                                 # newP8v2, all 1000 partitions
#   ./submit_newP8v2_dag.sh --sample nu14_official -p 1     # official sim, rebuilt chain, partition 1
#   ./submit_newP8v2_dag.sh --sample nu14_official          # official sim, all 1000 partitions
#   ./submit_newP8v2_dag.sh --sample nu12_official          # official nu_e sim, all 1000 partitions
#   ./submit_newP8v2_dag.sh --sample nu14_official_2024     # 2024_up productions (MinPE with Veto plane 2)
#   ./submit_newP8v2_dag.sh --sample nu12_official_2024
#   ./submit_newP8v2_dag.sh --sample nu14_official_2025_160urad   # 2025 productions: _120urad / _160urad
#   ./submit_newP8v2_dag.sh --sample pmu2024 -p 1             # passing muons: one 10000-event chunk
#   ./submit_newP8v2_dag.sh --sample pmu2024                  # all chunks (pmu2022 | pmu2024 | pmu2025)
#   ./submit_newP8v2_dag.sh --dry-run ...                   # write <sample>.dag, do not submit
# All other options go to make_dag.sh (--sample, -p, -a, -n, --force, --skip-displays).
# Rescue after failures: run the same command again; finished stages are skipped by
# run_stage.sh because their outputs exist.
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DRY=0
SAMPLE="newP8v2"
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        -s|--sample) SAMPLE="$2"; PASS+=("$1" "$2"); shift 2 ;;
        *) PASS+=("$1"); shift ;;
    esac
done
DAG="${SAMPLE}.dag"

mkdir -p out err log
./make_dag.sh "${PASS[@]}" -o "${SCRIPT_DIR}/${DAG}"

if [ "${DRY}" = "1" ]; then
    echo "Dry run: not submitting. Inspect ${DAG}"
    exit 0
fi
if ! command -v condor_submit_dag >/dev/null 2>&1; then
    echo "ERROR: condor_submit_dag not found; run this on lxplus." >&2
    exit 1
fi
# a resubmission must not reuse the old DAGMan files of the same DAG
rm -f "${DAG}".condor.sub "${DAG}".dagman.log "${DAG}".lib.out "${DAG}".lib.err "${DAG}".rescue*
condor_submit_dag -batch-name "${SAMPLE}" "${DAG}"
echo "Monitor: condor_q -dag -batch ; ./status_newP8v2.sh ${SAMPLE} ; tail -f ${DAG}.dagman.out"
