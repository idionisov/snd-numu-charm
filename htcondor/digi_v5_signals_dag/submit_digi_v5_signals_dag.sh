#!/bin/bash
set -euo pipefail

# Build and optionally submit digi_v5_signals.dag on lxplus.
# Usage: ./submit_digi_v5_signals_dag.sh [--dry-run] [--args args_signals_250.txt] [--year 2022] [--nevents 100] [--keep-work] [--out-base ...]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DRY_RUN=0
ARGS_FILE="args_signals_250.txt"
DAG_FILE="digi_v5_signals.dag"
YEAR="2022"
NEVENTS="100"
CLEAN_WORK="1"
OUT_BASE="/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_signals"
GST_SOURCE="none"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run)    DRY_RUN=1; shift ;;
        --args)       ARGS_FILE="$2"; shift 2 ;;
        --dag)        DAG_FILE="$2"; shift 2 ;;
        --year)       YEAR="$2"; shift 2 ;;
        --nevents)    NEVENTS="$2"; shift 2 ;;
        --keep-work)  CLEAN_WORK="0"; shift ;;
        --out-base)   OUT_BASE="$2"; shift 2 ;;
        --gst-source) GST_SOURCE="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--dry-run] [--args FILE] [--dag FILE] [--year 2022|2023] [--nevents 100] [--keep-work] [--out-base PATH] [--gst-source PATH]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

chmod +x run_stage.sh make_dag.sh submit_digi_v5_signals_dag.sh status_digi_v5_signals.sh

./make_dag.sh "${ARGS_FILE}" "${DAG_FILE}" "${YEAR}" "${NEVENTS}" "${CLEAN_WORK}" "${OUT_BASE}" "${GST_SOURCE}"

if [ "${DRY_RUN}" -eq 1 ]; then
    echo "[DRY-RUN] Skipping condor_submit_dag. Review ${DAG_FILE}."
    exit 0
fi

if ! command -v condor_submit_dag >/dev/null 2>&1; then
    echo "ERROR: condor_submit_dag not found (run this on lxplus)." >&2
    exit 1
fi

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ ! -f "${REPO_ROOT}/build/lib/libneutrino_analysis.so" ]; then
    echo "[INFO] Building missing ${REPO_ROOT}/build/lib/libneutrino_analysis.so before DAG submission..."
    (
        set +u
        source "${SCRIPT_DIR}/sndswEnv.sh"
        cmake -S "${REPO_ROOT}" -B "${REPO_ROOT}/build"
        cmake --build "${REPO_ROOT}/build" --target neutrino_analysis -j4
    )
    if [ ! -f "${REPO_ROOT}/build/lib/libneutrino_analysis.so" ]; then
        echo "ERROR: Failed to build ${REPO_ROOT}/build/lib/libneutrino_analysis.so" >&2
        exit 1
    fi
fi

condor_submit_dag -config dagman.config "${DAG_FILE}"
