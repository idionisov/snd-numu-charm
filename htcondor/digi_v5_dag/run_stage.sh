#!/bin/bash
# ==============================================================================
# digi_v5_dag: one stage of the per-partition chain (run by DAGMan)
#
#   SIM -> MCEB -> DIGI (-cpp, v5 ti18) -> TRUTH (MCTrack + mctruth)
#
# Stops cleanly after digitization + truth attachment inside:
#   <OUT_DIR>/sndLHC.Genie-TGeant4_MCEB_digCPP.root
# so dimuon tracking can be re-tuned on the new v5 digitization without running
# MinPE or tracking here.
#
#   sim   : GENIE gst -> Geant4 (-y 2022) with fixed Pythia8 decayer -> sim, geo, params
#           (With SIM_SOURCE_PATTERN set, links existing simulation instead.)
#   mceb  : MCEventBuilder --saveFirst25nsOnly (common 25 ns window) -> *_MCEB.root
#   digi  : SNDSW_MUFI_DIGI_PROFILE=ti18 run_digiSND.py -cpp -> *_MCEB_digCPP.root
#   truth : map_mctruth_to_mceb.py --transplant MCTrack on *_MCEB_digCPP.root in place
#           (writes full MCTrack into cbmsim;2 and adds flat mctruth TTree alongside v5 digis)
#
# Usage: run_stage.sh <sim|mceb|digi|truth> <partition>
# Environment (all optional):
#   FORCE=1              rerun even if the stage output exists
#   NEVENTS=1000         max events to simulate per partition
#   MC_YEAR=2022         geometry year passed to run_simSND.py (-y)
#   DIGI_PROFILE=ti18    v5 preset profile (exported as SNDSW_MUFI_DIGI_PROFILE)
#   GENIE_PATTERN        printf pattern with one %s for GENIE gst/ghep input dir
#   OUT_PATTERN          printf pattern with one %s for partition output dir
#   SIM_SOURCE_PATTERN   optional existing sim dir to link instead of running G4
#   PMU_RAW / PMU_GEO    single raw FLUKA/G4 file + geofile for chunked pmu2022
#   CHUNK_EVENTS         events per chunk for pmu2022 (links SIM, streams [i, i+n))
#   FILE_STEM            filename stem (default Genie-TGeant4; Ntuple-TGeant4 for pmu)
#   TRUTH_CONFIG         relative path in REPO_DIR for map_mctruth_to_mceb.py
# ==============================================================================
set -eo pipefail

STAGE="$1"
PARTITION="$2"
if [ -z "${STAGE}" ] || [ -z "${PARTITION}" ]; then
    echo "Usage: $0 <sim|mceb|digi|truth> <partition>" >&2
    exit 1
fi

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${LOCAL_DIR}/sndswEnv.sh" ]; then
    SCRIPT_DIR="${LOCAL_DIR}"
else
    # HTCondor stages the executable into /pool/condor/dir_*; resolve the AFS DAG dir.
    SCRIPT_DIR="${DAG_DIR:-/afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/digi_v5_dag}"
fi
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

GENIE_PATTERN="${GENIE_PATTERN:-/eos/experiment/sndlhc/MonteCarlo/Neutrinos/Genie/2mmRangeCut/sndlhc_15000fb-1_2022_down/nu14/volume_volTarget/%s}"
OUT_PATTERN="${OUT_PATTERN:-/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu14/%s}"

GENIE_DIR=$(printf "${GENIE_PATTERN}" "${PARTITION}")
OUT_DIR=$(printf "${OUT_PATTERN}" "${PARTITION}")

FILE_STEM="${FILE_STEM:-Genie-TGeant4}"
SIM="sndLHC.${FILE_STEM}.root"
GEO="geofile_full.${FILE_STEM}.root"
PARAMS="ship.params.${FILE_STEM}.root"
MCEB="sndLHC.${FILE_STEM}_MCEB.root"
DIG="sndLHC.${FILE_STEM}_MCEB_digCPP.root"
TRUTH_CONFIG="${TRUTH_CONFIG:-config/mctruth_neutrinos_config.yaml}"
MC_YEAR="${MC_YEAR:-2022}"
export SNDSW_MUFI_DIGI_PROFILE="${DIGI_PROFILE:-${SNDSW_MUFI_DIGI_PROFILE:-ti18}}"

# ------------------------------------------------------------------ environment
source "${SCRIPT_DIR}/sndswEnv.sh"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH}"
XRDCP="$(command -v xrdcp || true)"
[ -z "${XRDCP}" ] && XRDCP="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdcp"
XRDFS="$(command -v xrdfs || true)"
[ -z "${XRDFS}" ] && XRDFS="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdfs"

echo " ~ digi_v5 stage '${STAGE}', partition ${PARTITION} on $(hostname) at $(date)"
echo "   sndsw build  : ${SNDSW_ROOT}"
echo "   digi profile : ${SNDSW_MUFI_DIGI_PROFILE} (-cpp)"
echo "   genie dir    : ${GENIE_DIR}"
echo "   output dir   : ${OUT_DIR}"

if [ -n "${_CONDOR_SCRATCH_DIR:-}" ] && [ -d "${_CONDOR_SCRATCH_DIR}" ]; then
    WORK="${_CONDOR_SCRATCH_DIR}/digi_v5_${STAGE}_${PARTITION}"
else
    WORK="$(mktemp -d /tmp/digi_v5_${STAGE}_${PARTITION}_XXXXXX)"
fi
mkdir -p "${WORK}"
trap 'ec=$?; if [ $ec -ne 0 ]; then echo " ~ [FAILURE] exit ${ec}; scratch kept at ${WORK}" >&2; else rm -rf "${WORK}"; fi' EXIT
cd "${WORK}"

# ------------------------------------------------------------------ helpers
eos_url() {  # /eos/user/... -> root://eosuser.cern.ch//eos/user/...
    case "$1" in
        /eos/user/*) echo "root://eosuser.cern.ch/$1" ;;
        /eos/experiment/*) echo "root://eospublic.cern.ch/$1" ;;
        *) echo "$1" ;;
    esac
}

eos_size() {  # file size queried from EOS server (or local stat outside /eos)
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

fetch() {  # copy input to scratch; use xrdcp on /eos/* to bypass stale FUSE cache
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

put() {  # upload local file to EOS (with adler32 + size check) or local test directory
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

check_cbmsim() {
    python3 - "$1" <<'EOF'
import sys, ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
f = ROOT.TFile.Open(sys.argv[1])
t = f.Get("cbmsim") if f and not f.IsZombie() else None
if not t or t.GetEntries() <= 0:
    sys.exit(1)
print(f" ~ verified {sys.argv[1]}: cbmsim entries={t.GetEntries()}")
EOF
}

check_truth_ready() {
    python3 - "$1" <<'EOF'
import sys, ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
f = ROOT.TFile.Open(sys.argv[1])
if not f or f.IsZombie():
    sys.exit(1)
if not f.GetKey("mctruth"):
    sys.exit(1)
cbm_keys = [k for k in f.GetListOfKeys() if k.GetName() == "cbmsim"]
max_cbm_entries = 0
for k in cbm_keys:
    t_k = k.ReadObj()
    if t_k:
        t_k.SetDirectory(0)
        max_cbm_entries = max(max_cbm_entries, int(t_k.GetEntries()))
cbm = f.Get("cbmsim")
mt = f.Get("mctruth")
ok = bool(
    cbm and mt
    and cbm.GetEntries() > 0
    and cbm.GetEntries() == mt.GetEntries()
    and cbm.GetEntries() >= max_cbm_entries
    and cbm.GetBranch("MCTrack")
)
sys.exit(0 if ok else 1)
EOF
}

# ------------------------------------------------------------------ stages
case "${STAGE}" in
split)
    [ -n "${PMU_RAW:-}" ] && [ -n "${PMU_CHUNKS_DIR:-}" ] || { echo "ERROR: PMU_RAW and PMU_CHUNKS_DIR required for split" >&2; exit 2; }
    CHECK_PART="${SPLIT_MAX_PARTS:-122}"
    if [ "${FORCE:-0}" != "1" ] \
        && { [ "$(eos_size "${PMU_CHUNKS_DIR}/chunk_1.root")" -gt 0 ] 2>/dev/null || [ -s "${PMU_CHUNKS_DIR}/chunk_1.root" ]; } \
        && { [ "$(eos_size "${PMU_CHUNKS_DIR}/chunk_${CHECK_PART}.root")" -gt 0 ] 2>/dev/null || [ -s "${PMU_CHUNKS_DIR}/chunk_${CHECK_PART}.root" ]; }; then
        echo " ~ [SKIP] ${PMU_CHUNKS_DIR}/chunk_1..${CHECK_PART}.root exist (FORCE=1 to rerun)"
        exit 0
    fi
    fetch "${PMU_RAW}" "${WORK}/raw_pmu.root"
    SPLIT_ARGS=(
        -i "${WORK}/raw_pmu.root"
        -o "${WORK}/chunks"
        --chunk-size "${CHUNK_EVENTS:-10000}"
        --upload-eos-dir "${PMU_CHUNKS_DIR}"
        --xrdcp "${XRDCP}"
        --xrdfs "${XRDFS}"
    )
    [ -n "${SPLIT_MAX_PARTS:-}" ] && SPLIT_ARGS+=(--max-parts "${SPLIT_MAX_PARTS}")
    [ "${FORCE:-0}" = "1" ] && SPLIT_ARGS+=(--force)
    python3 -X faulthandler "${REPO_DIR}/scripts/split_pmu_chunks.py" "${SPLIT_ARGS[@]}"
    [ "$(eos_size "${PMU_CHUNKS_DIR}/chunk_${CHECK_PART}.root")" -gt 0 ] 2>/dev/null || [ -s "${PMU_CHUNKS_DIR}/chunk_${CHECK_PART}.root" ] || {
        echo "ERROR: chunk_${CHECK_PART}.root missing after split" >&2
        exit 7
    }
    ;;

sim)
    done_already "${OUT_DIR}/${SIM}"
    if [ -n "${PMU_RAW:-}" ]; then
        [ -n "${PMU_GEO:-}" ] || { echo "ERROR: PMU_GEO must be set with PMU_RAW" >&2; exit 2; }
        [ "$(eos_size "${PMU_RAW}")" -gt 0 ] 2>/dev/null || [ -s "${PMU_RAW}" ] || { echo "ERROR: missing PMU_RAW ${PMU_RAW}" >&2; exit 2; }
        [ "$(eos_size "${PMU_GEO}")" -gt 0 ] 2>/dev/null || [ -s "${PMU_GEO}" ] || { echo "ERROR: missing PMU_GEO ${PMU_GEO}" >&2; exit 2; }
        mkdir -p "${OUT_DIR}"
        ln -sfn "${PMU_RAW}" "${OUT_DIR}/${SIM}"
        ln -sfn "${PMU_GEO}" "${OUT_DIR}/${GEO}"
        echo " ~ linked ${OUT_DIR}/${SIM} -> ${PMU_RAW}"
        echo " ~ linked ${OUT_DIR}/${GEO} -> ${PMU_GEO}"
        echo " ~ [SUCCESS] stage 'sim' (linked pmu2022 raw input), partition ${PARTITION} at $(date)"
        exit 0
    fi
    if [ -n "${SIM_SOURCE_PATTERN:-}" ]; then
        SRC_DIR=$(printf "${SIM_SOURCE_PATTERN}" "${PARTITION}")
        [ -s "${SRC_DIR}/${SIM}" ] && [ -s "${SRC_DIR}/${GEO}" ] || { echo "ERROR: no simulation in ${SRC_DIR}" >&2; exit 2; }
        mkdir -p "${OUT_DIR}"
        for f in "${GEO}" "${PARAMS}" "${SRC_DIR}"/*gst.root "${SRC_DIR}"/*ghep.root "${SIM}"; do
            f="$(basename "${f}")"
            [ -s "${SRC_DIR}/${f}" ] || continue
            ln -sfn "${SRC_DIR}/${f}" "${OUT_DIR}/${f}"
            echo " ~ linked ${OUT_DIR}/${f} -> ${SRC_DIR}/${f}"
        done
        echo " ~ [SUCCESS] stage 'sim' (linked existing simulation), partition ${PARTITION} at $(date)"
        exit 0
    fi

    GST=$(ls "${GENIE_DIR}"/*gst.root 2>/dev/null | head -n 1 || true)
    GHEP=$(ls "${GENIE_DIR}"/*ghep.root 2>/dev/null | head -n 1 || true)
    [ -n "${GST}" ] || { echo "ERROR: no gst file in ${GENIE_DIR}" >&2; exit 2; }
    fetch "${GST}"
    echo " ~ decayer: ${CONFIG_DIR}/DecayConfigPy8.C"
    python3 -X faulthandler "${SNDSW_ROOT}/shipLHC/run_simSND.py" \
        --Genie 4 -f "${WORK}/$(basename "${GST}")" -y "${MC_YEAR}" -n "${NEVENTS:-1000}" -o "${WORK}" || true
    for f in "${SIM}" "${GEO}" "${PARAMS}"; do
        [ -s "${WORK}/${f}" ] || { echo "ERROR: simulation output ${f} missing" >&2; exit 3; }
    done
    check_cbmsim "${WORK}/${SIM}" || { echo "ERROR: ${SIM} has empty/corrupt cbmsim" >&2; exit 3; }
    put "${WORK}/$(basename "${GST}")" "${OUT_DIR}"
    [ -n "${GHEP}" ] && { fetch "${GHEP}"; put "${WORK}/$(basename "${GHEP}")" "${OUT_DIR}"; }
    put "${WORK}/${GEO}" "${OUT_DIR}"
    put "${WORK}/${PARAMS}" "${OUT_DIR}"
    put "${WORK}/${SIM}" "${OUT_DIR}"   # last: marks stage 'sim' done
    ;;

mceb)
    done_already "${OUT_DIR}/${MCEB}"
    fetch "${PMU_GEO:-${OUT_DIR}/${GEO}}" "${WORK}/${GEO}"
    if [ -n "${PMU_CHUNK_PATTERN:-}" ]; then
        CHUNK_SRC="$(printf "${PMU_CHUNK_PATTERN}" "${PARTITION}")"
        fetch "${CHUNK_SRC}" "${WORK}/chunk.root"
        MCEB_IN="${WORK}/chunk.root"
        MCEB_RANGE=()
        echo " ~ chunk ${PARTITION}: local ${CHUNK_SRC}"
    elif [ -n "${CHUNK_EVENTS:-}" ]; then
        SIM_SRC="${PMU_RAW:-${OUT_DIR}/${SIM}}"
        [ -L "${SIM_SRC}" ] && SIM_SRC="$(readlink -f "${SIM_SRC}" 2>/dev/null || echo "${SIM_SRC}")"
        START_EVT=$(( (PARTITION - 1) * CHUNK_EVENTS ))
        if [ -s "${SIM_SRC}" ]; then
            MCEB_IN="${SIM_SRC}"
        else
            fetch "${SIM_SRC}"
            MCEB_IN="${WORK}/$(basename "${SIM_SRC}")"
        fi
        MCEB_RANGE=(-i "${START_EVT}" -n "${CHUNK_EVENTS}")
        echo " ~ chunk ${PARTITION}: entries ${START_EVT} .. $(( START_EVT + CHUNK_EVENTS - 1 )) of ${MCEB_IN}"
    else
        fetch "${OUT_DIR}/${SIM}"
        MCEB_IN="${WORK}/${SIM}"
        MCEB_RANGE=()
    fi
    python3 -X faulthandler "${SNDSW_ROOT}/shipLHC/run_MCEventBuilder.py" \
        -f "${MCEB_IN}" -g "${WORK}/${GEO}" -o "${WORK}/${MCEB}" "${MCEB_RANGE[@]}" --saveFirst25nsOnly || true
    [ -s "${WORK}/${MCEB}" ] || { echo "ERROR: MCEventBuilder failed" >&2; exit 4; }
    check_cbmsim "${WORK}/${MCEB}" || { echo "ERROR: ${MCEB} has empty/corrupt cbmsim" >&2; exit 4; }
    python3 "${SCRIPT_DIR}/check_time_window.py" "${WORK}/${MCEB}" points --max-span 40
    put "${WORK}/${MCEB}" "${OUT_DIR}"
    ;;

digi)
    done_already "${OUT_DIR}/${DIG}"
    fetch "${OUT_DIR}/${MCEB}"
    fetch "${PMU_GEO:-${OUT_DIR}/${GEO}}" "${WORK}/${GEO}"
    python3 -X faulthandler "${SNDSW_ROOT}/shipLHC/run_digiSND.py" \
        -f "${WORK}/${MCEB}" -g "${WORK}/${GEO}" -cpp || true
    [ -s "${WORK}/${DIG}" ] || { echo "ERROR: cpp digitization output ${DIG} missing" >&2; exit 5; }
    check_cbmsim "${WORK}/${DIG}" || { echo "ERROR: ${DIG} has empty/corrupt cbmsim" >&2; exit 5; }
    python3 "${SCRIPT_DIR}/check_time_window.py" "${WORK}/${DIG}" digis --max-span 40
    put "${WORK}/${DIG}" "${OUT_DIR}"
    ;;

truth)
    if [ "${FORCE:-0}" != "1" ] && { [ "$(eos_size "${OUT_DIR}/${DIG}")" -gt 0 ] 2>/dev/null || [ -s "${OUT_DIR}/${DIG}" ]; }; then
        DIG_CHECK_URL="$(eos_url "${OUT_DIR}/${DIG}")"
        if check_truth_ready "${DIG_CHECK_URL}" 2>/dev/null; then
            echo " ~ [SKIP] ${OUT_DIR}/${DIG} already has valid mctruth and full cbmsim (FORCE=1 to rerun)"
            exit 0
        fi
    fi
    fetch "${OUT_DIR}/${DIG}"
    if [ -n "${PMU_CHUNK_PATTERN:-}" ]; then
        CHUNK_SRC="$(printf "${PMU_CHUNK_PATTERN}" "${PARTITION}")"
        fetch "${CHUNK_SRC}" "${WORK}/chunk.root"
        TRUTH_IN="${WORK}/chunk.root"
        TRUTH_RANGE=()
    elif [ -n "${CHUNK_EVENTS:-}" ]; then
        SIM_SRC="${PMU_RAW:-${OUT_DIR}/${SIM}}"
        [ -L "${SIM_SRC}" ] && SIM_SRC="$(readlink -f "${SIM_SRC}" 2>/dev/null || echo "${SIM_SRC}")"
        START_EVT=$(( (PARTITION - 1) * CHUNK_EVENTS ))
        if [ -s "${SIM_SRC}" ]; then
            TRUTH_IN="${SIM_SRC}"
        else
            [ "$(eos_size "${SIM_SRC}")" -gt 0 ] 2>/dev/null || { echo "ERROR: missing input ${SIM_SRC}" >&2; exit 2; }
            TRUTH_IN="$(eos_url "${SIM_SRC}")"
        fi
        TRUTH_RANGE=(--truth-entry-range "${START_EVT}" "${CHUNK_EVENTS}")
    else
        fetch "${OUT_DIR}/${SIM}"
        TRUTH_IN="${WORK}/${SIM}"
        TRUTH_RANGE=()
    fi
    python3 -X faulthandler "${REPO_DIR}/scripts/map_mctruth_to_mceb.py" \
        -t "${TRUTH_IN}" -i "${WORK}/${DIG}" -o "${WORK}/${DIG}" \
        -c "${REPO_DIR}/${TRUTH_CONFIG}" \
        --transplant MCTrack "${TRUTH_RANGE[@]}" -f
    check_truth_ready "${WORK}/${DIG}" || { echo "ERROR: mctruth/cbmsim entry check failed in ${DIG}" >&2; exit 6; }
    python3 "${SCRIPT_DIR}/check_time_window.py" "${WORK}/${DIG}" digis --max-span 40
    put "${WORK}/${DIG}" "${OUT_DIR}"
    ;;

*)
    echo "ERROR: unknown stage '${STAGE}' (expected sim|mceb|digi|truth)" >&2
    exit 1
    ;;
esac

echo " ~ [SUCCESS] stage '${STAGE}', partition ${PARTITION} at $(date)"
