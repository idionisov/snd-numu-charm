#!/bin/bash
# ==============================================================================
# newP8v2: one stage of the per-partition chain (run by DAGMan, one node per stage)
#
#   sim   : GENIE gst -> Geant4 with the Pythia8 decayer of the sw-numucharm build
#           -> sndLHC.Genie-TGeant4.root, geofile_full, ship.params
#           With SIM_SOURCE_PATTERN set, the existing simulation in that directory is linked
#           instead (sim, geofile, gst, ghep): used to rebuild the official nu14 sample.
#   mceb  : MCEventBuilder --saveFirst25nsOnly -> sndLHC.Genie-TGeant4_MCEB.root
#   truth : mctruth from the raw (pre-MCEB) simulation, matched by MCEventHeader event ID,
#           written into the MCEB file. Only MCTrack is transplanted (full ancestry, same track
#           indices); the MCEB ScifiPoint/MuFilterPoint stay, so the 25 ns window is kept.
#   digi  : run_digiSND.py on the MCEB file -> sndLHC.Genie-TGeant4_MCEB_dig.root
#   minpe : MinPE MuFilter redigitization -> <minpe>/sndLHC.Genie-TGeant4_MCEB_digMinPE.root
#   track : dimuon tracking (config/TrackingParams.xml, 5 ns DS window), skims, displays
#
# Usage: run_stage.sh <stage> <partition>
# Environment (all optional):
#   FORCE=1          rerun even if the stage output exists (default: skip finished stages)
#   NEVENTS=1000     max. events to simulate per partition
#   GENIE_PATTERN, OUT_PATTERN, MINPE_PATTERN, DISP_PATTERN   printf patterns with one %s
#   SIM_SOURCE_PATTERN  directory pattern of an existing simulation to link instead of simulating
#   SKIP_DISPLAYS=1  passed on to the tracking worker
#   MC_YEAR=2022     detector configuration for the MinPE step (2024: Veto plane 2 present)
#   FILE_STEM=Genie-TGeant4   file names sndLHC.<stem>.root, sndLHC.<stem>_MCEB.root, ... (PMU: Ntuple-TGeant4)
#   TRUTH_CONFIG=config/mctruth_neutrinos_config.yaml   mctruth processor and event weights
#   PMU samples (one large simulation file, processed in chunks; "partition" p = chunk p, 1-based):
#   PMU_RAW, PMU_GEO  the official simulation and geofile; sim links them into every chunk directory
#   CHUNK_EVENTS      raw events per chunk: mceb runs on entries [(p-1)*CHUNK_EVENTS, p*CHUNK_EVENTS)
# ==============================================================================
set -eo pipefail

STAGE="$1"
PARTITION="$2"
if [ -z "${STAGE}" ] || [ -z "${PARTITION}" ]; then
    echo "Usage: $0 <sim|mceb|truth|digi|minpe|track> <partition>" >&2
    exit 1
fi

REPO_DIR="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
SCRIPT_DIR="${REPO_DIR}/htcondor/newP8v2_dag"

GENIE_PATTERN="${GENIE_PATTERN:-/eos/experiment/sndlhc/MonteCarlo/Neutrinos/Genie/2mmRangeCut/sndlhc_15000fb-1_2022_down/nu14/volume_volTarget/%s}"
OUT_PATTERN="${OUT_PATTERN:-/eos/user/i/idioniso/snd-numu-charm/data/newP8v2/%s}"
MINPE_PATTERN="${MINPE_PATTERN:-/eos/user/i/idioniso/snd-numu-charm/data/newP8v2_minpe/%s}"
DISP_PATTERN="${DISP_PATTERN:-/eos/user/i/idioniso/snd-numu-charm/event_displays/newP8v2_MCEB_minpe/partitions/displays_part%s.root}"

GENIE_DIR=$(printf "${GENIE_PATTERN}" "${PARTITION}")
OUT_DIR=$(printf "${OUT_PATTERN}" "${PARTITION}")
MINPE_DIR=$(printf "${MINPE_PATTERN}" "${PARTITION}")

FILE_STEM="${FILE_STEM:-Genie-TGeant4}"
SIM="sndLHC.${FILE_STEM}.root"
GEO="geofile_full.${FILE_STEM}.root"
PARAMS="ship.params.${FILE_STEM}.root"
MCEB="sndLHC.${FILE_STEM}_MCEB.root"
DIG="sndLHC.${FILE_STEM}_MCEB_dig.root"
MINPE="sndLHC.${FILE_STEM}_MCEB_digMinPE.root"
TRACKED="sndLHC.${FILE_STEM}_MCEB_digMinPE_2MuTrks_truth.root"
TRUTH_CONFIG="${TRUTH_CONFIG:-config/mctruth_neutrinos_config.yaml}"

# ------------------------------------------------------------------ environment
source "${SCRIPT_DIR}/sndswEnv.sh"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH}"
XRDCP="$(command -v xrdcp || true)"
[ -z "${XRDCP}" ] && XRDCP="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdcp"
XRDFS="$(command -v xrdfs || true)"
[ -z "${XRDFS}" ] && XRDFS="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdfs"

echo " ~ newP8v2 stage '${STAGE}', partition ${PARTITION} on $(hostname) at $(date)"
echo "   sndsw build : ${SNDSW_ROOT}"
echo "   output dir  : ${OUT_DIR}"

if [ -n "${_CONDOR_SCRATCH_DIR:-}" ] && [ -d "${_CONDOR_SCRATCH_DIR}" ]; then
    WORK="${_CONDOR_SCRATCH_DIR}/newP8v2_${STAGE}_${PARTITION}"
else
    WORK="$(mktemp -d /tmp/newP8v2_${STAGE}_${PARTITION}_XXXXXX)"
fi
mkdir -p "${WORK}"
trap 'ec=$?; if [ $ec -ne 0 ]; then echo " ~ [FAILURE] exit ${ec}; scratch kept at ${WORK}" >&2; else rm -rf "${WORK}"; fi' EXIT
cd "${WORK}"

# ------------------------------------------------------------------ helpers
done_already() {  # done_already <eos file>: skip a finished stage unless FORCE=1
    if [ "${FORCE:-0}" != "1" ] && { [ -s "$1" ] || [ "$(eos_size "$1")" -gt 0 ] 2>/dev/null; }; then
        echo " ~ [SKIP] $1 exists (FORCE=1 to rerun)"
        exit 0
    fi
}

fetch() {  # fetch <eos file>: copy to the scratch directory
    [ -s "$1" ] || { echo "ERROR: missing input $1" >&2; exit 2; }
    cp -f "$1" "${WORK}/"
}

eos_url() {  # /eos/user/... -> root://eosuser.cern.ch//eos/user/...
    case "$1" in
        /eos/user/*) echo "root://eosuser.cern.ch/$1" ;;
        /eos/experiment/*) echo "root://eospublic.cern.ch/$1" ;;
        *) echo "$1" ;;
    esac
}

eos_size() {  # eos_size <eos path>: file size asked from the EOS server (the worker's /eos fuse view can be stale)
    local url host path
    case "$1" in /eos/*) ;; *) stat -c%s "$1" 2>/dev/null; return ;; esac   # local path (tests)
    url="$(eos_url "$1")"; host="${url%%//eos/*}"; path="/eos/${url#*//eos/}"
    "${XRDFS}" "${host}" stat "${path}" 2>/dev/null | awk '/Size:/ {print $2}'
}

put() {  # put <local file> <eos dir>: xrdcp with checksum (verified by xrdcp), then size check on the server
    local src="$1" dst="$2/$(basename "$1")"
    "${XRDCP}" -f -s --path --cksum adler32 "${src}" "$(eos_url "${dst}")"
    local a b
    a=$(stat -c%s "${src}"); b=$(eos_size "${dst}")
    if [ "${a}" != "${b}" ]; then
        echo "ERROR: size mismatch after copy ${src} (${a}) -> ${dst} (${b:-not found})" >&2
        exit 9
    fi
    echo " ~ stored ${dst} (${a} B)"
}

# ------------------------------------------------------------------ stages
case "${STAGE}" in
sim)
    done_already "${OUT_DIR}/${SIM}"
    if [ -n "${PMU_RAW:-}" ]; then
        # PMU chunk: link the full official simulation; mceb reads only this chunk's entries
        [ -s "${PMU_RAW}" ] && [ -s "${PMU_GEO}" ] || { echo "ERROR: missing ${PMU_RAW} or ${PMU_GEO}" >&2; exit 2; }
        mkdir -p "${OUT_DIR}"
        ln -sfn "${PMU_GEO}" "${OUT_DIR}/${GEO}"
        ln -sfn "${PMU_RAW}" "${OUT_DIR}/${SIM}"     # last: marks the stage as done
        echo " ~ linked ${OUT_DIR}/{${GEO},${SIM}} -> ${PMU_RAW%/*}"
        echo " ~ [SUCCESS] stage 'sim' (PMU chunk ${PARTITION}) at $(date)"
        exit 0
    fi
    if [ -n "${SIM_SOURCE_PATTERN:-}" ]; then
        SRC_DIR=$(printf "${SIM_SOURCE_PATTERN}" "${PARTITION}")
        [ -s "${SRC_DIR}/${SIM}" ] && [ -s "${SRC_DIR}/${GEO}" ] || { echo "ERROR: no simulation in ${SRC_DIR}" >&2; exit 2; }
        mkdir -p "${OUT_DIR}"
        for f in "${GEO}" "${PARAMS}" "${SRC_DIR}"/*gst.root "${SRC_DIR}"/*ghep.root "${SIM}"; do
            f="$(basename "${f}")"
            [ -s "${SRC_DIR}/${f}" ] || continue
            ln -sfn "${SRC_DIR}/${f}" "${OUT_DIR}/${f}"   # sim last: marks the stage as done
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
        --Genie 4 -f "${WORK}/$(basename "${GST}")" -y 2022 -n "${NEVENTS:-1000}" -o "${WORK}" || true
    for f in "${SIM}" "${GEO}" "${PARAMS}"; do
        [ -s "${WORK}/${f}" ] || { echo "ERROR: simulation output ${f} missing" >&2; exit 3; }
    done
    put "${WORK}/$(basename "${GST}")" "${OUT_DIR}"
    [ -n "${GHEP}" ] && { fetch "${GHEP}"; put "${WORK}/$(basename "${GHEP}")" "${OUT_DIR}"; }
    put "${WORK}/${GEO}" "${OUT_DIR}"
    put "${WORK}/${PARAMS}" "${OUT_DIR}"
    put "${WORK}/${SIM}" "${OUT_DIR}"   # last: its presence marks the stage as done
    ;;

mceb)
    done_already "${OUT_DIR}/${MCEB}"
    fetch "${OUT_DIR}/${GEO}"
    if [ -n "${CHUNK_EVENTS:-}" ]; then
        # PMU chunk: read the GB-size simulation in place, only entries of this chunk
        SIM_IN="$(readlink -f "${OUT_DIR}/${SIM}")"
        RANGE=(-i $(( (PARTITION - 1) * CHUNK_EVENTS )) -n "${CHUNK_EVENTS}")
        echo " ~ chunk ${PARTITION}: entries ${RANGE[1]} .. $(( PARTITION * CHUNK_EVENTS - 1 )) of ${SIM_IN}"
    else
        fetch "${OUT_DIR}/${SIM}"
        SIM_IN="${WORK}/${SIM}"
        RANGE=()
    fi
    python3 -X faulthandler "${SNDSW_ROOT}/shipLHC/run_MCEventBuilder.py" \
        -f "${SIM_IN}" -g "${WORK}/${GEO}" -o "${WORK}/${MCEB}" "${RANGE[@]}" --saveFirst25nsOnly || true
    [ -s "${WORK}/${MCEB}" ] || { echo "ERROR: MCEventBuilder failed" >&2; exit 4; }
    python3 "${SCRIPT_DIR}/check_time_window.py" "${WORK}/${MCEB}" points --max-span 40
    put "${WORK}/${MCEB}" "${OUT_DIR}"
    ;;

truth)
    # Marker: the truth stage writes the mctruth tree into the MCEB file in place.
    if [ "${FORCE:-0}" != "1" ] && [ -s "${OUT_DIR}/${MCEB}" ] && python3 - "${OUT_DIR}/${MCEB}" <<'EOF'
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1])
sys.exit(0 if (f and f.GetKey("mctruth") and f.GetKey("cbmsim", 2)) else 1)
EOF
    then
        echo " ~ [SKIP] ${OUT_DIR}/${MCEB} already has mctruth and cbmsim;2 (FORCE=1 to rerun)"
        exit 0
    fi
    fetch "${OUT_DIR}/${MCEB}"
    if [ -n "${CHUNK_EVENTS:-}" ]; then
        # PMU: read in place; event IDs repeat in these files, so match only within this chunk's
        # entries (the MCEB range) and resolve repeated IDs by the primary track
        TRUTH_IN="$(readlink -f "${OUT_DIR}/${SIM}")"
        TRUTH_RANGE=(--truth-entry-range $(( (PARTITION - 1) * CHUNK_EVENTS )) "${CHUNK_EVENTS}")
    else
        fetch "${OUT_DIR}/${SIM}"
        TRUTH_IN="${WORK}/${SIM}"
        TRUTH_RANGE=()
    fi
    python3 -X faulthandler "${REPO_DIR}/scripts/map_mctruth_to_mceb.py" \
        -t "${TRUTH_IN}" -i "${WORK}/${MCEB}" -o "${WORK}/${MCEB}" \
        -c "${REPO_DIR}/${TRUTH_CONFIG}" \
        --transplant MCTrack -f "${TRUTH_RANGE[@]}"
    # the latest cbmsim cycle (read by digitization) must still be time-windowed
    python3 "${SCRIPT_DIR}/check_time_window.py" "${WORK}/${MCEB}" points --max-span 40
    put "${WORK}/${MCEB}" "${OUT_DIR}"
    ;;

digi)
    done_already "${OUT_DIR}/${DIG}"
    fetch "${OUT_DIR}/${MCEB}"; fetch "${OUT_DIR}/${GEO}"
    python3 -X faulthandler "${SNDSW_ROOT}/shipLHC/run_digiSND.py" \
        -f "${WORK}/${MCEB}" -g "${WORK}/${GEO}" || true
    [ -s "${WORK}/${DIG}" ] || { echo "ERROR: digitization failed" >&2; exit 5; }
    python3 "${SCRIPT_DIR}/check_time_window.py" "${WORK}/${DIG}" digis --max-span 40
    put "${WORK}/${DIG}" "${OUT_DIR}"
    ;;

minpe)
    done_already "${MINPE_DIR}/${MINPE}"
    # All file transfer by xrdcp: the worker's /eos fuse view can lag behind the DIGI output written
    # minutes earlier, and large writes through fuse can be truncated. MinPE runs on local copies.
    SRC_LOCAL="${WORK}/src"; DST_LOCAL="${WORK}/dst"
    mkdir -p "${SRC_LOCAL}/${PARTITION}" "${DST_LOCAL}/${PARTITION}" "${WORK}/tmp"
    [ "$(eos_size "${OUT_DIR}/${DIG}")" -gt 0 ] 2>/dev/null || { echo "ERROR: missing input ${OUT_DIR}/${DIG}" >&2; exit 2; }
    "${XRDCP}" -f -s "$(eos_url "${OUT_DIR}/${DIG}")" "${SRC_LOCAL}/${PARTITION}/${DIG}"
    # bar positions for MinPE from the simulation's geometry (a link made by SIM long ago: fuse sees it)
    GEO_REAL="$(readlink -f "${OUT_DIR}/${GEO}" 2>/dev/null || true)"
    [ -n "${GEO_REAL}" ] && [ -s "${GEO_REAL}" ] || { echo "ERROR: missing geofile ${OUT_DIR}/${GEO}" >&2; exit 2; }
    cd "${REPO_DIR}"
    python3 -X faulthandler "${REPO_DIR}/scripts/qdc_calib/redigitize_newp8_minpe.py" \
        --partitions "${PARTITION}" \
        --src-root "${SRC_LOCAL}" \
        --dst-root "${DST_LOCAL}" \
        --src-file "${DIG}" \
        --dst-file "${MINPE}" \
        --scratch-dir "${WORK}/tmp" \
        --year "${MC_YEAR:-2022}" \
        --geofile "${GEO_REAL}"
    [ -s "${DST_LOCAL}/${PARTITION}/${MINPE}" ] || { echo "ERROR: MinPE output missing" >&2; exit 6; }
    # links to the inputs next to the MinPE file (only what exists: the official samples have no
    # ship.params), then the MinPE file itself, whose presence marks the stage as done
    mkdir -p "${MINPE_DIR}"
    for f in "${MCEB}" "${SIM}" "${PARAMS}" "${GEO}" \
             "sndlhc_+volTarget_SND_LHC_SNDG18_02a_01_000.0.ghep.root" \
             "sndlhc_+volTarget_SND_LHC_SNDG18_02a_01_000.0.gst.root"; do
        if [ -e "${OUT_DIR}/${f}" ] || [ -L "${OUT_DIR}/${f}" ] || [ "$(eos_size "${OUT_DIR}/${f}")" -gt 0 ] 2>/dev/null; then
            ln -sfn "${OUT_DIR}/${f}" "${MINPE_DIR}/${f}"
        fi
    done
    put "${DST_LOCAL}/${PARTITION}/${MINPE}" "${MINPE_DIR}"
    ;;

track)
    done_already "${MINPE_DIR}/${TRACKED}"
    # the tracking worker reads its input through /eos fuse: wait until the node sees the MinPE file
    [ "$(eos_size "${MINPE_DIR}/${MINPE}")" -gt 0 ] 2>/dev/null || { echo "ERROR: missing input ${MINPE_DIR}/${MINPE}" >&2; exit 2; }
    for i in $(seq 1 60); do
        [ -s "${MINPE_DIR}/${MINPE}" ] && break
        echo " ~ waiting for ${MINPE_DIR}/${MINPE} to appear on the /eos mount (${i})"
        sleep 10
    done
    # shared worker of htcondor/dimuon_tracking: tracking, charm skims, event displays
    FORCE=1 SKIP_DISPLAYS="${SKIP_DISPLAYS:-0}" \
    bash "${REPO_DIR}/htcondor/dimuon_tracking/run_dimuon_tracking_partition.sh" "${PARTITION}" \
        "${MINPE_PATTERN}/${MINPE}" "${MINPE_PATTERN}/${TRACKED}" "${DISP_PATTERN}" all
    [ -s "${MINPE_DIR}/${TRACKED}" ] || { echo "ERROR: tracking output missing" >&2; exit 7; }
    ;;

*)
    echo "ERROR: unknown stage '${STAGE}'" >&2
    exit 1
    ;;
esac

echo " ~ [SUCCESS] stage '${STAGE}', partition ${PARTITION} at $(date)"
