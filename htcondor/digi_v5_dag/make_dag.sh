#!/bin/bash
# ==============================================================================
# Write digi_v5_<sample>.dag: per partition the 4-stage chain
#     SIM -> MCEB -> DIGI (-cpp, v5 ti18) -> TRUTH (MCTrack + mctruth)
# Stops cleanly after digitization + truth attachment inside
#   <OUT_DIR>/sndLHC.Genie-TGeant4_MCEB_digCPP.root
# so dimuon tracking can be re-tuned on the new digitization.
#
# Samples (--sample):
#   nu14 (default)  Re-simulate & re-digitize 2022_down nu_mu GENIE gst (-y 2022)
#                   -> /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu14
#   nu12            Re-simulate & re-digitize 2022_down nu_e  GENIE gst (-y 2022)
#                   -> /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu12
#   nu14_official   Link existing 2022_down official nu14 sim, rebuild MCEB + v5 DIGI + TRUTH
#                   -> /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu14_official
#   nu12_official   Link existing 2022_down official nu12 sim, rebuild MCEB + v5 DIGI + TRUTH
#                   -> /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu12_official
#   pmu2022         Chunk 2022_down passing-muon raw sim (122x10k events), rebuild MCEB + v5 DIGI + TRUTH
#                   -> /eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_pmu
#
# Usage: make_dag.sh [--sample NAME] [-p 1-1000 | -p 1,5,7 | -a args_file] [-n NEVENTS]
#                    [-o out.dag] [--force]
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARGS_FILE="${SCRIPT_DIR}/args_nu14_volTarget_1000.txt"
ARGS_EXPLICIT=0
PARTS=""
NEVENTS=1000
NEVENTS_EXPLICIT=0
SAMPLE="nu14"
DAG=""
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--sample)     SAMPLE="$2"; shift 2 ;;
        -p|--partitions) PARTS="$2"; shift 2 ;;
        -a|--args-file)  ARGS_FILE="$2"; ARGS_EXPLICIT=1; shift 2 ;;
        -n|--nevents)    NEVENTS="$2"; NEVENTS_EXPLICIT=1; shift 2 ;;
        -o|--output)     DAG="$2"; shift 2 ;;
        --force)         FORCE=1; shift ;;
        *) echo "Unknown option $1" >&2; exit 1 ;;
    esac
done

# stage   flavour       memory  disk
STAGES=(
  "sim    workday       4GB     4GB"
  "mceb   espresso      3GB     3GB"
  "digi   microcentury  3GB     3GB"
  "truth  microcentury  3GB     3GB"
)

EOS_GENIE="/eos/experiment/sndlhc/MonteCarlo/Neutrinos/Genie/2mmRangeCut/sndlhc_15000fb-1_2022_down"
EOS_PMU_2022="/eos/experiment/sndlhc/MonteCarlo/MuonBackground/muons_down/2mmRangecut/2022_pp"
EOS_DATA="/eos/user/i/idioniso/snd-numu-charm/data"

case "${SAMPLE}" in
    nu14|nu14_v5)
        SAMPLE="nu14"
        SAMPLE_ENV="MC_YEAR=2022 DIGI_PROFILE=ti18 GENIE_PATTERN=${EOS_GENIE}/nu14/volume_volTarget/%s OUT_PATTERN=${EOS_DATA}/digi_v5_2022_nu14/%s"
        ;;
    nu12|nu12_v5)
        SAMPLE="nu12"
        SAMPLE_ENV="MC_YEAR=2022 DIGI_PROFILE=ti18 GENIE_PATTERN=${EOS_GENIE}/nu12/volume_volTarget/%s OUT_PATTERN=${EOS_DATA}/digi_v5_2022_nu12/%s"
        ;;
    nu14_official)
        SAMPLE_ENV="MC_YEAR=2022 DIGI_PROFILE=ti18 GENIE_PATTERN=${EOS_GENIE}/nu14/volume_volTarget/%s SIM_SOURCE_PATTERN=${EOS_GENIE}/nu14/volume_volTarget/%s OUT_PATTERN=${EOS_DATA}/digi_v5_2022_nu14_official/%s"
        ;;
    nu12_official)
        SAMPLE_ENV="MC_YEAR=2022 DIGI_PROFILE=ti18 GENIE_PATTERN=${EOS_GENIE}/nu12/volume_volTarget/%s SIM_SOURCE_PATTERN=${EOS_GENIE}/nu12/volume_volTarget/%s OUT_PATTERN=${EOS_DATA}/digi_v5_2022_nu12_official/%s"
        ;;
    pmu2022|pmu)
        SAMPLE="pmu2022"
        [ "${NEVENTS_EXPLICIT}" = "1" ] || NEVENTS=10000
        SAMPLE_ENV="MC_YEAR=2022 DIGI_PROFILE=ti18 FILE_STEM=Ntuple-TGeant4 TRUTH_CONFIG=config/mctruth_pmu2022_config.yaml PMU_RAW=${EOS_PMU_2022}/sndLHC.Ntuple-TGeant4-160urad_100e6pp_FlukaEcut10.root PMU_GEO=${EOS_PMU_2022}/geofile_full.Ntuple-TGeant4.root CHUNK_EVENTS=${NEVENTS} PMU_CHUNKS_DIR=${EOS_DATA}/digi_v5_2022_pmu/_chunks PMU_CHUNK_PATTERN=${EOS_DATA}/digi_v5_2022_pmu/_chunks/chunk_%s.root OUT_PATTERN=${EOS_DATA}/digi_v5_2022_pmu/%s"
        ;;
    *)
        echo "Unknown sample '${SAMPLE}': nu14 | nu12 | nu14_official | nu12_official | pmu2022" >&2
        exit 1
        ;;
esac

if [ -n "${PARTS}" ]; then
    if [[ "${PARTS}" =~ ^[0-9]+-[0-9]+$ ]]; then
        LIST=$(seq "${PARTS%-*}" "${PARTS#*-}")
    else
        LIST=$(echo "${PARTS}" | tr ',' '\n')
    fi
elif [ "${SAMPLE}" = "pmu2022" ] && [ "${ARGS_EXPLICIT}" != "1" ]; then
    LIST=$(seq 1 122)
else
    LIST=$(grep -v '^\s*$' "${ARGS_FILE}")
fi
[ -z "${DAG}" ] && DAG="${SCRIPT_DIR}/digi_v5_${SAMPLE}.dag"

ENV_VARS="FORCE=${FORCE} NEVENTS=${NEVENTS} ${SAMPLE_ENV}"

{
    echo "# digi_v5_${SAMPLE} chain (SIM -> MCEB -> DIGI -cpp [ti18 v5] -> TRUTH), written $(date) by make_dag.sh"
    echo "# partitions: $(echo ${LIST} | wc -w), events/partition (max): ${NEVENTS}, FORCE=${FORCE}"
    echo "CONFIG ${SCRIPT_DIR}/dagman.config"
    echo
    if [ "${SAMPLE}" = "pmu2022" ]; then
        SPLIT_MAX_PARTS=$(echo "${LIST}" | awk 'NF && $1 ~ /^[0-9]+$/ {if ($1 > m) m = $1} END {print m+0}')
        echo "JOB SPLIT_ALL ${SCRIPT_DIR}/stage.sub"
        echo "VARS SPLIT_ALL sample=\"digi_v5_${SAMPLE}\" stage=\"split\" partition=\"all\" flavour=\"workday\" memory=\"4GB\" disk=\"8GB\" env_vars=\"SPLIT_MAX_PARTS=${SPLIT_MAX_PARTS} ${ENV_VARS}\""
        echo "RETRY SPLIT_ALL 1"
        echo
    fi
    for p in ${LIST}; do
        prev=""
        for row in "${STAGES[@]}"; do
            read -r stage flavour memory disk <<< "${row}"
            [[ "${SAMPLE}" == *_official ]] && [ "${stage}" = "sim" ] && flavour="espresso"
            if [ "${SAMPLE}" = "pmu2022" ]; then
                case "${stage}" in
                    sim)   flavour="espresso" ;;
                    mceb)  flavour="espresso"; memory="3GB"; disk="3GB" ;;
                    truth) flavour="espresso"; memory="3GB"; disk="3GB" ;;
                esac
            fi
            node="${stage^^}_${p}"
            echo "JOB ${node} ${SCRIPT_DIR}/stage.sub"
            echo "VARS ${node} sample=\"digi_v5_${SAMPLE}\" stage=\"${stage}\" partition=\"${p}\" flavour=\"${flavour}\" memory=\"${memory}\" disk=\"${disk}\" env_vars=\"${ENV_VARS}\""
            echo "RETRY ${node} 2"
            echo "CATEGORY ${node} ${stage}"
            [ -n "${prev}" ] && echo "PARENT ${prev} CHILD ${node}"
            [ "${SAMPLE}" = "pmu2022" ] && [ "${stage}" = "mceb" ] && echo "PARENT SPLIT_ALL CHILD ${node}"
            prev="${node}"
        done
        echo
    done
    # throttle stages with heavy EOS I/O
    if [ "${SAMPLE}" = "pmu2022" ]; then
        echo "MAXJOBS mceb 60"
        echo "MAXJOBS digi 122"
        echo "MAXJOBS truth 60"
    else
        echo "MAXJOBS mceb 300"
        echo "MAXJOBS digi 300"
        echo "MAXJOBS truth 300"
    fi
} > "${DAG}"

echo "Wrote ${DAG}: $(grep -c '^JOB ' "${DAG}") nodes for $(echo ${LIST} | wc -w) partitions"
