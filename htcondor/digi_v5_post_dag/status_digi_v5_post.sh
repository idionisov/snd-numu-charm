#!/bin/bash
# Count completed track and prefilter outputs for digi_v5_post_dag on EOS.
# Usage: ./status_digi_v5_post.sh [all|nu14|nu12|signals|pmu2022] [tag=default]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SAMPLE="${1:-all}"
TAG="${2:-default}"
EOS="/eos/user/i/idioniso/snd-numu-charm"

case "${SAMPLE}" in
    all) SAMPLES=(nu14 nu12 signals pmu2022) ;;
    nu14|nu12|signals|pmu2022|pmu)
        [ "${SAMPLE}" = "pmu" ] && SAMPLE="pmu2022"
        SAMPLES=("${SAMPLE}")
        ;;
    *) echo "Unknown sample ${SAMPLE} (all|nu14|nu12|signals|pmu2022)" >&2; exit 1 ;;
esac

for s in "${SAMPLES[@]}"; do
    TRK_NAME="sndLHC.Genie-TGeant4_MCEB_digCPP_2MuTrks_truth.root"
    case "${s}" in
        nu14)
            ARGS="${REPO_DIR}/htcondor/digi_v5_dag/args_nu14_volTarget_1000.txt"
            DEF_TRK="${EOS}/data/digi_v5_2022_nu14"
            ;;
        nu12)
            ARGS="${REPO_DIR}/htcondor/digi_v5_dag/args_nu14_volTarget_1000.txt"
            DEF_TRK="${EOS}/data/digi_v5_2022_nu12"
            ;;
        signals)
            ARGS="${SCRIPT_DIR}/args_signals_256.txt"
            [ -f "${ARGS}" ] || seq 1 256 > "${ARGS}"
            DEF_TRK="${EOS}/data/digi_v5_signals"
            ;;
        pmu2022)
            ARGS="${SCRIPT_DIR}/args_pmu2022_122.txt"
            [ -f "${ARGS}" ] || seq 1 122 > "${ARGS}"
            DEF_TRK="${EOS}/data/digi_v5_2022_pmu"
            TRK_NAME="sndLHC.Ntuple-TGeant4_MCEB_digCPP_2MuTrks_truth.root"
            ;;
    esac
    if [ "${TAG}" = "default" ]; then
        TRK_DIR="${DEF_TRK}"
        PRE_DIR="${EOS}/prefiltered/digi_v5/${s}/essentials"
    else
        TRK_DIR="${EOS}/data/digi_v5_trk_${TAG}/${s}"
        PRE_DIR="${EOS}/prefiltered/digi_v5_${TAG}/${s}/essentials"
    fi
    n_tot=$(grep -c '[^[:space:]]' "${ARGS}")
    if command -v eos >/dev/null 2>&1; then
        n_trk=$(EOS_MGM_URL=root://eosuser.cern.ch eos find --maxdepth 2 -f --name "${TRK_NAME}" "${TRK_DIR}" 2>/dev/null | wc -l)
        n_pre=$(EOS_MGM_URL=root://eosuser.cern.ch eos find --maxdepth 2 -f --name "${TRK_NAME}" "${PRE_DIR}" 2>/dev/null | wc -l)
    else
        n_trk=$(find "${TRK_DIR}" -maxdepth 2 -name "${TRK_NAME}" 2>/dev/null | wc -l)
        n_pre=$(find "${PRE_DIR}" -maxdepth 2 -name "${TRK_NAME}" 2>/dev/null | wc -l)
    fi
    printf "%-8s (tag=%s): track %4d/%4d | prefilter %4d/%4d\n" "${s}" "${TAG}" "${n_trk}" "${n_tot}" "${n_pre}" "${n_tot}"
done
