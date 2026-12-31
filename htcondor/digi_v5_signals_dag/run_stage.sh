#!/bin/bash
set -euo pipefail

# ==============================================================================
# Stage runner for forced CC charm-dimuon DS-acceptance signal production (v5 TI18)
# Stages:
#   sim   : Generate (or slice) GENIE Charm events + run Geant4 with DecayConfigPy8
#   mceb  : Run MCEventBuilder (--saveFirst25nsOnly)
#   digi  : Run run_digiSND.py -cpp with SNDSW_MUFI_DIGI_PROFILE=ti18
#   truth : Map mctruth + transplant MCTrack + filter ONLY both-muons-in-DS signals
# ==============================================================================

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <sim|mceb|digi|truth> <part> [year=2022] [nevents=100] [gst_source=none] [gst_offset=-1] [clean_work=1] [out_base=...]" >&2
    exit 1
fi

STAGE="$1"
PART="$2"
YEAR="${3:-2022}"
NEVENTS="${4:-100}"
GST_SOURCE="${5:-none}"
GST_OFFSET="${6:--1}"
CLEAN_WORK="${7:-1}"
OUT_BASE="${8:-/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_signals}"

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${LOCAL_DIR}/sndswEnv.sh" ]; then
    SCRIPT_DIR="${LOCAL_DIR}"
else
    SCRIPT_DIR="${DAG_DIR:-/afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/digi_v5_signals_dag}"
fi
if [ -z "${REPO_DIR:-}" ]; then
    if [ -d "${SCRIPT_DIR}/../../scripts" ]; then
        REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    else
        REPO_DIR="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
    fi
fi

source "${SCRIPT_DIR}/sndswEnv.sh"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
XRDCP="$(command -v xrdcp || true)"
[ -z "${XRDCP}" ] && XRDCP="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdcp"
XRDFS="$(command -v xrdfs || true)"
[ -z "${XRDFS}" ] && XRDFS="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdfs"

ASSETS_DIR="${ASSETS_DIR:-${OUT_BASE}/_genie_assets}"
FLUX_FILE="${FLUX_FILE:-/eos/experiment/sndlhc/MonteCarlo/FLUKA/neutrino_down_13TeV/SND_neutrinos_13TeV_down_19p95M_z481p22m_gsimple.root}"
TRUTH_CONFIG="${TRUTH_CONFIG:-${REPO_DIR}/config/mctruth_neutrinos_config.yaml}"

WORK_EOS="${OUT_BASE}/_work/${PART}"
FINAL_EOS="${OUT_BASE}/${PART}"

eos_xrd_host() {
    case "$1" in
        /eos/experiment/*) echo "root://eospublic.cern.ch/" ;;
        *)                 echo "root://eosuser.cern.ch/" ;;
    esac
}

eos_xrd_url() {
    echo "$(eos_xrd_host "$1")/${1#/}"
}

stage_in() {
    local src="$1"
    local dst="$2"
    if [[ "${src}" == /eos/* ]]; then
        "${XRDCP}" -f -s "$(eos_xrd_url "${src}")" "${dst}" || cp -f "${src}" "${dst}"
    else
        cp -f "${src}" "${dst}"
    fi
}

stage_mkdir() {
    local dir_path="$1"
    if [[ "${dir_path}" == /eos/* ]]; then
        local host
        host="$(eos_xrd_host "${dir_path}")"
        "${XRDFS}" "${host}" mkdir -p "${dir_path}" 2>/dev/null || mkdir -p "${dir_path}"
    else
        mkdir -p "${dir_path}"
    fi
}

stage_out() {
    local src="$1"
    local dst="$2"
    stage_mkdir "$(dirname "${dst}")"
    if [[ "${dst}" == /eos/* ]]; then
        "${XRDCP}" -f -s "${src}" "$(eos_xrd_url "${dst}")"
    else
        cp -f "${src}" "${dst}"
    fi
}

stage_rm_work_dir() {
    local dir_path="$1"
    if [[ "${dir_path}" == /eos/* ]]; then
        local host
        host="$(eos_xrd_host "${dir_path}")"
        for f in charm.gst.root sndLHC.Genie-TGeant4.root sndLHC.Genie-TGeant4_MCEB.root sndLHC.Genie-TGeant4_MCEB_digCPP.root geofile_full.Genie-TGeant4.root ship.params.Genie-TGeant4.root; do
            "${XRDFS}" "${host}" rm "${dir_path}/${f}" >/dev/null 2>&1 || true
        done
        "${XRDFS}" "${host}" rmdir "${dir_path}" >/dev/null 2>&1 || true
    else
        rm -rf "${dir_path}"
    fi
}

SCRATCH_BASE="${_CONDOR_SCRATCH_DIR:-/tmp}"
WORK_DIR="$(mktemp -d "${SCRATCH_BASE%/}/digi_v5_sig_${STAGE}_p${PART}.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT
cd "${WORK_DIR}"

echo "[INFO] stage=${STAGE} part=${PART} year=${YEAR} nevents=${NEVENTS} work=${WORK_DIR} host=$(hostname)"

case "${STAGE}" in
    sim)
        if [ "${GST_SOURCE}" != "none" ] && [ -n "${GST_SOURCE}" ]; then
            echo "[INFO] Using pre-generated gst source: ${GST_SOURCE}"
            stage_in "${GST_SOURCE}" "${WORK_DIR}/src.gst.root"
            OFFSET="${GST_OFFSET}"
            if [ "${OFFSET}" -lt 0 ]; then
                OFFSET=$(( (PART - 1) * NEVENTS ))
            fi
            python3 "${SCRIPT_DIR}/add_gst_aux.py" \
                -i "${WORK_DIR}/src.gst.root" \
                -o "${WORK_DIR}/charm.gst.root" \
                --run-id "${PART}" \
                --start "${OFFSET}" \
                --count "${NEVENTS}"
        else
            echo "[INFO] Staging GENIE Charm assets & FLUKA flux into scratch..."
            stage_in "${ASSETS_DIR}/geo.root" "${WORK_DIR}/geo.root"
            stage_in "${ASSETS_DIR}/maxpl.xml" "${WORK_DIR}/maxpl.xml"
            stage_in "${ASSETS_DIR}/splines_charm_numu.xml" "${WORK_DIR}/splines_charm_numu.xml"
            stage_in "${FLUX_FILE}" "${WORK_DIR}/flux_gsimple.root"

            SEED_GENIE=$(( 100000 + PART ))
            echo "[INFO] Running gevgen_fnal (seed=${SEED_GENIE}, run=${PART}, n=${NEVENTS})..."
            gevgen_fnal \
                -r "${PART}" \
                --seed "${SEED_GENIE}" \
                -f "${WORK_DIR}/flux_gsimple.root,SND_LHC,14,-14" \
                -g "${WORK_DIR}/geo.root" \
                -t "+volTarget" \
                -L "cm" -D "g_cm3" \
                -m "${WORK_DIR}/maxpl.xml" \
                -n "${NEVENTS}" \
                -o "${WORK_DIR}/charm_genie" \
                --event-record-print-level 0 \
                --tune "SNDG18_02a_01_000" \
                --event-generator-list "Charm" \
                --cross-sections "${WORK_DIR}/splines_charm_numu.xml"

            gntpc -i "${WORK_DIR}/charm_genie.${PART}.ghep.root" -f gst -o "${WORK_DIR}/charm_raw.gst.root"
            python3 "${SCRIPT_DIR}/add_gst_aux.py" \
                -i "${WORK_DIR}/charm_raw.gst.root" \
                -o "${WORK_DIR}/charm.gst.root" \
                --run-id "${PART}"
        fi

        # Isolated gconfig directory forcing Pythia8 muonic charm decays
        mkdir -p "${WORK_DIR}/gconfig"
        for gf in "${VMCWORKDIR}/gconfig/"*; do
            base="$(basename "${gf}")"
            [ "${base}" = "DecayConfigPy8.C" ] && continue
            ln -sf "${gf}" "${WORK_DIR}/gconfig/${base}"
        done
        if [ -f "${SCRIPT_DIR}/gconfig/DecayConfigPy8.C" ]; then
            cp -f "${SCRIPT_DIR}/gconfig/DecayConfigPy8.C" "${WORK_DIR}/gconfig/DecayConfigPy8.C"
        else
            cp -f "${SCRIPT_DIR}/DecayConfigPy8.C" "${WORK_DIR}/gconfig/DecayConfigPy8.C"
        fi
        export CONFIG_DIR="${WORK_DIR}/gconfig"

        SEED_SIM=$(( 200000 + PART ))
        mkdir -p "${WORK_DIR}/sim_out"
        echo "[INFO] Running run_simSND.py --Genie 4 -y ${YEAR} -n ${NEVENTS} -s ${SEED_SIM}..."
        python3 -X faulthandler "${VMCWORKDIR}/shipLHC/run_simSND.py" \
            --Genie 4 \
            -f "${WORK_DIR}/charm.gst.root" \
            -y "${YEAR}" \
            -n "${NEVENTS}" \
            -s "${SEED_SIM}" \
            -o "${WORK_DIR}/sim_out" || true

        for reqf in sndLHC.Genie-TGeant4.root geofile_full.Genie-TGeant4.root ship.params.Genie-TGeant4.root; do
            [ -s "${WORK_DIR}/sim_out/${reqf}" ] || { echo "ERROR: simulation output ${reqf} missing" >&2; exit 3; }
        done
        stage_out "${WORK_DIR}/charm.gst.root" "${WORK_EOS}/charm.gst.root"
        stage_out "${WORK_DIR}/sim_out/sndLHC.Genie-TGeant4.root" "${WORK_EOS}/sndLHC.Genie-TGeant4.root"
        stage_out "${WORK_DIR}/sim_out/geofile_full.Genie-TGeant4.root" "${WORK_EOS}/geofile_full.Genie-TGeant4.root"
        stage_out "${WORK_DIR}/sim_out/ship.params.Genie-TGeant4.root" "${WORK_EOS}/ship.params.Genie-TGeant4.root"
        ;;

    mceb)
        stage_in "${WORK_EOS}/sndLHC.Genie-TGeant4.root" "${WORK_DIR}/sndLHC.Genie-TGeant4.root"
        stage_in "${WORK_EOS}/geofile_full.Genie-TGeant4.root" "${WORK_DIR}/geofile_full.Genie-TGeant4.root"

        python3 -X faulthandler "${VMCWORKDIR}/shipLHC/run_MCEventBuilder.py" \
            -f "${WORK_DIR}/sndLHC.Genie-TGeant4.root" \
            -g "${WORK_DIR}/geofile_full.Genie-TGeant4.root" \
            -o "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB.root" \
            -i 0 -n 0 \
            --saveFirst25nsOnly || true

        [ -s "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB.root" ] || { echo "ERROR: MCEventBuilder output missing" >&2; exit 4; }
        stage_out "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB.root" "${WORK_EOS}/sndLHC.Genie-TGeant4_MCEB.root"
        ;;

    digi)
        stage_in "${WORK_EOS}/sndLHC.Genie-TGeant4_MCEB.root" "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB.root"
        stage_in "${WORK_EOS}/geofile_full.Genie-TGeant4.root" "${WORK_DIR}/geofile_full.Genie-TGeant4.root"

        export SNDSW_MUFI_DIGI_PROFILE="${SNDSW_MUFI_DIGI_PROFILE:-ti18}"
        python3 -X faulthandler "${VMCWORKDIR}/shipLHC/run_digiSND.py" \
            -f "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB.root" \
            -g "${WORK_DIR}/geofile_full.Genie-TGeant4.root" \
            -cpp || true

        [ -s "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB_digCPP.root" ] || { echo "ERROR: digi output missing" >&2; exit 5; }
        stage_out "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB_digCPP.root" "${WORK_EOS}/sndLHC.Genie-TGeant4_MCEB_digCPP.root"
        ;;

    truth)
        if [ ! -f "${REPO_DIR}/build/lib/libneutrino_analysis.so" ]; then
            echo "ERROR: ${REPO_DIR}/build/lib/libneutrino_analysis.so missing. Build it on lxplus with: source ${SCRIPT_DIR}/sndswEnv.sh && cmake -S ${REPO_DIR} -B ${REPO_DIR}/build && cmake --build ${REPO_DIR}/build --target neutrino_analysis -j4" >&2
            exit 6
        fi
        stage_in "${WORK_EOS}/sndLHC.Genie-TGeant4.root" "${WORK_DIR}/sndLHC.Genie-TGeant4.root"
        stage_in "${WORK_EOS}/sndLHC.Genie-TGeant4_MCEB_digCPP.root" "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB_digCPP.root"
        stage_in "${WORK_EOS}/geofile_full.Genie-TGeant4.root" "${WORK_DIR}/geofile_full.Genie-TGeant4.root"
        stage_in "${WORK_EOS}/ship.params.Genie-TGeant4.root" "${WORK_DIR}/ship.params.Genie-TGeant4.root"

        python3 "${REPO_DIR}/scripts/map_mctruth_to_mceb.py" \
            -t "${WORK_DIR}/sndLHC.Genie-TGeant4.root" \
            -i "${WORK_DIR}/sndLHC.Genie-TGeant4_MCEB_digCPP.root" \
            -o "${WORK_DIR}/mapped.root" \
            -c "${TRUTH_CONFIG}" \
            --transplant MCTrack \
            -f

        python3 "${REPO_DIR}/scripts/filter_ds_dimuon_signals.py" \
            -i "${WORK_DIR}/mapped.root" \
            -o "${WORK_DIR}/filtered.root" \
            --min-h-planes 3 \
            --min-v-planes 3 \
            --no-empty

        if [ -s "${WORK_DIR}/filtered.root" ]; then
            stage_out "${WORK_DIR}/filtered.root" "${FINAL_EOS}/sndLHC.Genie-TGeant4_MCEB_digCPP.root"
            stage_out "${WORK_DIR}/geofile_full.Genie-TGeant4.root" "${FINAL_EOS}/geofile_full.Genie-TGeant4.root"
            stage_out "${WORK_DIR}/ship.params.Genie-TGeant4.root" "${FINAL_EOS}/ship.params.Genie-TGeant4.root"
        else
            echo "[INFO] Partition ${PART}: 0 DS dimuon signal events passed filter; no final partition written."
        fi

        if [ "${CLEAN_WORK}" = "1" ]; then
            stage_rm_work_dir "${WORK_EOS}"
        fi
        ;;

    *)
        echo "ERROR: Unknown stage '${STAGE}'. Expected sim|mceb|digi|truth." >&2
        exit 2
        ;;
esac

echo "[DONE] stage=${STAGE} part=${PART}"
