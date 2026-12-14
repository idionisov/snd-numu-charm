#!/bin/bash
set -e

# ==============================================================================
# HTCondor submission for Stage 5 (MinPE): dimuon tracking & skimming on newP8_minpe
#
# Usage:
#   ./submit_dimuon_tracking_minpe.sh                 # all 1000 partitions
#   ./submit_dimuon_tracking_minpe.sh -p 1-10         # range
#   ./submit_dimuon_tracking_minpe.sh -p 1,5,17       # list
# Options:
#   -f|--flavour <name>   HTCondor job flavour (default: workday)
#   --no-force            keep existing outputs (default: overwrite)
#   --two-tracks-only     store only events with two reconstructed tracks
#   --skip-displays       do not produce 2D event displays
#   --dry-run             print the condor_submit command only
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p out err log

ARGS_FILE="${SCRIPT_DIR}/args_nu14_volTarget_1000.txt"
TMP_ARGS=""
FLAVOUR="workday"
FORCE="1"
DRY_RUN="0"
STORE_EVENTS="all"
SKIP_DISPLAYS="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -a|--args-file) ARGS_FILE="$(realpath "$2")"; shift 2 ;;
    -f|--flavour)   FLAVOUR="$2"; shift 2 ;;
    --force)        FORCE="1"; shift ;;
    --no-force)     FORCE="0"; shift ;;
    --dry-run)      DRY_RUN="1"; shift ;;
    --two-tracks-only) STORE_EVENTS="two_tracks"; shift ;;
    --skip-displays)   SKIP_DISPLAYS="1"; shift ;;
    -p|--partitions)
      TMP_ARGS="${SCRIPT_DIR}/.args_tmp_$$.txt"
      if [[ "$2" =~ ^[0-9]+-[0-9]+$ ]]; then
        seq "${2%-*}" "${2#*-}" > "${TMP_ARGS}"
      else
        echo "$2" | tr ',' '\n' > "${TMP_ARGS}"
      fi
      ARGS_FILE="${TMP_ARGS}"
      shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

# The partition list is read by condor_submit at submit time, so the temporary file
# can be removed once the submission returns.
trap '[ -n "${TMP_ARGS}" ] && rm -f "${TMP_ARGS}"' EXIT

TOTAL_PARTITIONS=$(grep -c . "${ARGS_FILE}")
echo "=========================================================="
echo " Stage 5 (MinPE): dimuon tracking on newP8_minpe"
echo " Partitions     : ${TOTAL_PARTITIONS} (${ARGS_FILE})"
echo " Flavour        : ${FLAVOUR}"
echo " Force          : ${FORCE}"
echo " Store events   : ${STORE_EVENTS}"
echo " Skip displays  : ${SKIP_DISPLAYS}"
echo " Tracking params: ${SCRIPT_DIR%/htcondor/*}/config/TrackingParams.xml (dimuon_DS)"
echo "=========================================================="

CMD=(condor_submit
     -append "args_file = ${ARGS_FILE}"
     -append "flavour = ${FLAVOUR}"
     -append "force = ${FORCE}"
     -append "store_events = ${STORE_EVENTS}"
     -append "skip_displays = ${SKIP_DISPLAYS}"
     dimuon_tracking_minpe.sub)

if [ "${DRY_RUN}" = "1" ]; then
    printf '[dry-run]'; printf ' %q' "${CMD[@]}"; echo
    exit 0
fi

if ! command -v condor_submit >/dev/null 2>&1; then
    echo "ERROR: condor_submit not found. Run this from lxplus." >&2
    exit 1
fi

"${CMD[@]}"

echo ""
echo "Monitor with: ${SCRIPT_DIR}/status_dimuon_tracking_minpe.sh"
