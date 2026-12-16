#!/bin/bash
# ==============================================================================
# Build and submit the newP8v2 DAG (run on lxplus).
#   ./submit_newP8v2_dag.sh -p 1 -n 5        # smoke test: partition 1, 5 events
#   ./submit_newP8v2_dag.sh -p 1-10          # 10 partitions
#   ./submit_newP8v2_dag.sh                  # all 1000 partitions
#   ./submit_newP8v2_dag.sh --dry-run ...    # write the DAG, do not submit
# All other options go to make_dag.sh (-p, -a, -n, --force, --skip-displays).
# Rescue after failures: condor_submit_dag newP8v2.dag again (DAGMan picks up the rescue file);
# finished stages are also skipped by run_stage.sh because their outputs exist.
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DRY=0
PASS=()
for a in "$@"; do
    if [ "$a" = "--dry-run" ]; then DRY=1; else PASS+=("$a"); fi
done

mkdir -p out err log
./make_dag.sh "${PASS[@]}"

if [ "${DRY}" = "1" ]; then
    echo "Dry run: not submitting. Inspect newP8v2.dag"
    exit 0
fi
if ! command -v condor_submit_dag >/dev/null 2>&1; then
    echo "ERROR: condor_submit_dag not found; run this on lxplus." >&2
    exit 1
fi
condor_submit_dag -batch-name newP8v2 newP8v2.dag
echo "Monitor: condor_q -dag -batch ; ./status_newP8v2.sh ; tail -f newP8v2.dag.dagman.out"
