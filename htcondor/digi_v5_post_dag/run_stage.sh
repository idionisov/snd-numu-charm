#!/bin/bash
# ==============================================================================
# digi_v5_post_dag: per-partition post-digitization worker (run by DAGMan)
#
#   TRACK     : *_MCEB_digCPP.root -> *_MCEB_digCPP_2MuTrks_truth.root
#   PREFILTER : *_2MuTrks_truth.root -> prefiltered/<tag>/<sample>/essentials/<p>/...
#
# Usage: run_stage.sh <track|prefilter> <partition>
# ==============================================================================
set -eo pipefail

STAGE="$1"
PARTITION="$2"
if [ -z "${STAGE}" ] || [ -z "${PARTITION}" ]; then
    echo "Usage: $0 <track|prefilter> <partition>" >&2
    exit 1
fi

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "${LOCAL_DIR}/../dimuon_tracking" ] && [ -f "${LOCAL_DIR}/../dimuon_tracking/sndswEnv.sh" ]; then
    SCRIPT_DIR="${LOCAL_DIR}"
else
    SCRIPT_DIR="${DAG_DIR:-/afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/digi_v5_post_dag}"
fi
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

IN_PATTERN="${IN_PATTERN:-/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu14/%s}"
TRK_OUT_PATTERN="${TRK_OUT_PATTERN:-${IN_PATTERN}}"
PRE_OUT_PATTERN="${PRE_OUT_PATTERN:-/eos/user/i/idioniso/snd-numu-charm/prefiltered/digi_v5/nu14/essentials/%s}"
PAR_FILE="${PAR_FILE:-${REPO_DIR}/config/TrackingParams.xml}"
CUTSET="${CUTSET:-essentials}"
CUT_CFG="${CUT_CFG:-${REPO_DIR}/config/prefilter_cutflow_config.yaml}"

IN_DIR=$(printf "${IN_PATTERN}" "${PARTITION}")
TRK_OUT_DIR=$(printf "${TRK_OUT_PATTERN}" "${PARTITION}")
PRE_OUT_DIR=$(printf "${PRE_OUT_PATTERN}" "${PARTITION}")

FILE_STEM="${FILE_STEM:-Genie-TGeant4}"
DIG="sndLHC.${FILE_STEM}_MCEB_digCPP.root"
TRK="sndLHC.${FILE_STEM}_MCEB_digCPP_2MuTrks_truth.root"
GEO="geofile_full.${FILE_STEM}.root"
CUTFLOW_OUT_DIR="${CUTFLOW_OUT_DIR:-$(dirname "${PRE_OUT_DIR}")/cutflows}"

# Tracking + PreFilter require the sw-numucharm release (dimuon_DS + sndRecoTrack::getPointAtZ)
source "${REPO_DIR}/htcondor/dimuon_tracking/sndswEnv.sh"
export PYTHONPATH="${REPO_DIR}:${SNDSW_ROOT}/python:${SNDSW_ROOT}/shipLHC/scripts:${ddfUtils}:${PYTHONPATH}"
export LD_LIBRARY_PATH="${REPO_DIR}/build/lib:${SNDSW_ROOT}/lib:${LD_LIBRARY_PATH}"
export SND_CHANNELS_READONLY="${SND_CHANNELS_READONLY:-1}"
export OMP_NUM_THREADS=1
XRDCP="$(command -v xrdcp || true)"
[ -z "${XRDCP}" ] && XRDCP="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdcp"
XRDFS="$(command -v xrdfs || true)"
[ -z "${XRDFS}" ] && XRDFS="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdfs"

if [ -n "${_CONDOR_SCRATCH_DIR:-}" ] && [ -d "${_CONDOR_SCRATCH_DIR}" ]; then
    WORK="${_CONDOR_SCRATCH_DIR}/digi_v5_post_${STAGE}_${PARTITION}"
else
    WORK="$(mktemp -d /tmp/digi_v5_post_${STAGE}_${PARTITION}_XXXXXX)"
fi
mkdir -p "${WORK}"
trap 'ec=$?; if [ $ec -ne 0 ]; then echo " ~ [FAILURE] exit ${ec}; scratch kept at ${WORK}" >&2; else rm -rf "${WORK}"; fi' EXIT
cd "${WORK}"

eos_url() {
    case "$1" in
        /eos/user/*) echo "root://eosuser.cern.ch/$1" ;;
        /eos/experiment/*) echo "root://eospublic.cern.ch/$1" ;;
        *) echo "$1" ;;
    esac
}

eos_size() {
    local url host path
    case "$1" in /eos/*) ;; *) stat -c%s "$1" 2>/dev/null; return ;; esac
    url="$(eos_url "$1")"; host="${url%%//eos/*}"; path="/eos/${url#*//eos/}"
    "${XRDFS}" "${host}" stat "${path}" 2>/dev/null | awk '/Size:/ {print $2}'
}

done_already() {
    if [ "${FORCE:-0}" != "1" ] && { [ "$(eos_size "$1")" -gt 0 ] 2>/dev/null || [ -s "$1" ]; }; then
        echo " ~ [SKIP] $1 exists (FORCE=1 to rerun)"
        exit 0
    fi
}

fetch() {
    local src="$1"
    local dst="${2:-${WORK}/$(basename "$1")}"
    if [ -L "${src}" ]; then
        src="$(readlink -f "${src}" 2>/dev/null || echo "${src}")"
    fi
    case "${src}" in
        /eos/*)
            [ "$(eos_size "${src}")" -gt 0 ] 2>/dev/null || [ -s "${src}" ] || { echo "ERROR: missing input $1" >&2; exit 2; }
            "${XRDCP}" -f -s "$(eos_url "${src}")" "${dst}" || {
                [ -s "${src}" ] && cp -f "${src}" "${dst}" || { echo "ERROR: failed fetching $1" >&2; exit 2; }
            }
            ;;
        *)
            [ -s "${src}" ] || { echo "ERROR: missing input $1" >&2; exit 2; }
            cp -f "${src}" "${dst}"
            ;;
    esac
}

put() {
    local src="$1"
    local out_dir="$2"
    local dst="${out_dir}/$(basename "$1")"
    case "${dst}" in
        /eos/*)
            "${XRDCP}" -f -s --path --cksum adler32 "${src}" "$(eos_url "${dst}")"
            local a b
            a=$(stat -c%s "${src}"); b=$(eos_size "${dst}")
            if [ "${a}" != "${b}" ]; then
                echo "ERROR: size mismatch after copy ${src} (${a}) -> ${dst} (${b:-not found})" >&2
                exit 9
            fi
            echo " ~ stored ${dst} (${a} B)"
            ;;
        *)
            mkdir -p "${out_dir}"
            cp -f "${src}" "${dst}"
            echo " ~ stored ${dst} ($(stat -c%s "${dst}") B)"
            ;;
    esac
}

case "${STAGE}" in
track)
    done_already "${TRK_OUT_DIR}/${TRK}"
    fetch "${IN_DIR}/${DIG}"
    fetch "${PMU_GEO:-${IN_DIR}/${GEO}}" "${WORK}/${GEO}"
    set +e
    python3 -X faulthandler "${REPO_DIR}/scripts/run_dimuon_reco.py" \
        -i "${WORK}/${DIG}" \
        -o "${WORK}/${TRK}" \
        -g "${WORK}/${GEO}" \
        -p "${PARTITION}" \
        -j 1 \
        -t "dimuon_DS" \
        -par "${PAR_FILE}" \
        --timeout 3000 \
        --all-events
    RC=$?
    set -e
    if [ $RC -ne 0 ] && [ $RC -ne 143 ]; then
        echo "ERROR: run_dimuon_reco.py failed with exit code ${RC}" >&2
        exit $RC
    fi
    [ -s "${WORK}/${TRK}" ] || { echo "ERROR: missing ${TRK}" >&2; exit 3; }
    python3 - "${WORK}/${TRK}" <<'EOF'
import sys, ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
f = ROOT.TFile.Open(sys.argv[1])
if not f or f.IsZombie(): sys.exit(1)
c = f.Get("cbmsim"); m = f.Get("mctruth")
if not c or not m or not c.GetBranch("Reco_MuonTracks") or c.GetEntries() != m.GetEntries():
    sys.exit(2)
print(f" ~ verified {sys.argv[1]}: entries={c.GetEntries()}")
EOF
    put "${WORK}/${TRK}" "${TRK_OUT_DIR}"
    ;;

prefilter)
    done_already "${PRE_OUT_DIR}/${TRK}"
    fetch "${TRK_OUT_DIR}/${TRK}"
    fetch "${PMU_GEO:-${IN_DIR}/${GEO}}" "${WORK}/${GEO}"
    PREFILTER_ARGS=(
        -i "${WORK}/${TRK}"
        -o "${WORK}/pre_${TRK}"
        --cutset "${CUTSET}"
        --config "${CUT_CFG}"
        --sample-type "${SAMPLE_TYPE:-neutrino}"
        --nu-scaling "${NU_SCALING:-0.004573333333333333}"
        --pmu-scaling "${PMU_SCALING:-68.6}"
        --no-symlinks
        -j 1
    )
    if [ "${SAVE_CUTFLOW:-0}" = "1" ]; then
        PREFILTER_ARGS+=(--cutflow "${WORK}/cutflow_part${PARTITION}.root")
    fi
    python3 -X faulthandler "${REPO_DIR}/scripts/prefilter.py" "${PREFILTER_ARGS[@]}"
    [ -s "${WORK}/pre_${TRK}" ] || { echo "ERROR: prefilter output missing" >&2; exit 4; }
    mv -f "${WORK}/pre_${TRK}" "${WORK}/${TRK}"
    if [ "${SAVE_CUTFLOW:-0}" = "1" ]; then
        [ -s "${WORK}/cutflow_part${PARTITION}.root" ] || { echo "ERROR: cutflow output missing" >&2; exit 4; }
        put "${WORK}/cutflow_part${PARTITION}.root" "${CUTFLOW_OUT_DIR}"
    fi
    put "${WORK}/${TRK}" "${PRE_OUT_DIR}"
    ;;

*)
    echo "ERROR: unknown stage '${STAGE}' (expected track|prefilter)" >&2
    exit 1
    ;;
esac

echo " ~ [SUCCESS] stage '${STAGE}', partition ${PARTITION} at $(date)"
