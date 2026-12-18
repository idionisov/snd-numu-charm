#!/bin/bash
# ==============================================================================
# Write <sample>.dag: per partition the chain
#     SIM -> MCEB -> TRUTH -> DIGI -> MINPE -> TRACK
# Each node is one Condor job (stage.sub). Partitions are independent.
#
# Samples (--sample):
#   newP8v2       (default) re-simulate the nu14 GENIE gst with the sw-numucharm Pythia8 decayer
#                 -> data/newP8v2, data/newP8v2_minpe
#   nu14_official link the official central simulation (/eos/experiment/.../2022_down/nu14/volume_volTarget)
#                 and rebuild MCEB, mctruth, digi, MinPE and tracking from it
#                 -> data/sndlhc_15000fb-1_2022_down_nu14_volume_volTarget{,_minpe}
#   nu12_official the same for the official nu_e simulation (.../2022_down/nu12/volume_volTarget)
#                 -> data/sndlhc_15000fb-1_2022_down_nu12_volume_volTarget{,_minpe}
#   nu14_official_2024, nu12_official_2024
#                 the same for the 2024_up productions (.../2024_up/nu1X/volume_volTarget), MinPE with
#                 year 2024 (Veto plane 2) -> data/sndlhc_15000fb-1_2024_up_nu1X_volume_volTarget{,_minpe}
#
# Usage: make_dag.sh [--sample NAME] [-p 1-1000 | -p 1,5,7 | -a args_file] [-n NEVENTS]
#                    [-o out.dag] [--force] [--skip-displays]
# ==============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARGS_FILE="${SCRIPT_DIR}/args_nu14_volTarget_1000.txt"
PARTS=""
NEVENTS=1000
SAMPLE="newP8v2"
DAG=""
FORCE=0
SKIP_DISPLAYS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--sample)     SAMPLE="$2"; shift 2 ;;
        -p|--partitions) PARTS="$2"; shift 2 ;;
        -a|--args-file)  ARGS_FILE="$2"; shift 2 ;;
        -n|--nevents)    NEVENTS="$2"; shift 2 ;;
        -o|--output)     DAG="$2"; shift 2 ;;
        --force)         FORCE=1; shift ;;
        --skip-displays) SKIP_DISPLAYS=1; shift ;;
        *) echo "Unknown option $1" >&2; exit 1 ;;
    esac
done

if [ -n "${PARTS}" ]; then
    if [[ "${PARTS}" =~ ^[0-9]+-[0-9]+$ ]]; then
        LIST=$(seq "${PARTS%-*}" "${PARTS#*-}")
    else
        LIST=$(echo "${PARTS}" | tr ',' '\n')
    fi
else
    LIST=$(grep -v '^\s*$' "${ARGS_FILE}")
fi

# stage   flavour       memory  disk
STAGES=(
  "sim    workday       4GB     4GB"
  "mceb   espresso      3GB     3GB"
  "truth  microcentury  3GB     3GB"
  "digi   microcentury  3GB     3GB"
  "minpe  espresso      2GB     2GB"
  "track  longlunch     3GB     3GB"
)

EOS_DATA="/eos/user/i/idioniso/snd-numu-charm/data"
EOS_DISP="/eos/user/i/idioniso/snd-numu-charm/event_displays"
case "${SAMPLE}" in
    newP8v2)
        SAMPLE_ENV="OUT_PATTERN=${EOS_DATA}/newP8v2/%s MINPE_PATTERN=${EOS_DATA}/newP8v2_minpe/%s DISP_PATTERN=${EOS_DISP}/newP8v2_MCEB_minpe/partitions/displays_part%s.root"
        ;;
    nu12_official|nu14_official|nu12_official_2024|nu14_official_2024)
        FLAVOUR="${SAMPLE%%_*}"
        case "${SAMPLE}" in
            *_2024) PRODUCTION="sndlhc_15000fb-1_2024_up";   MC_YEAR=2024 ;;
            *)      PRODUCTION="sndlhc_15000fb-1_2022_down"; MC_YEAR=2022 ;;
        esac
        NAME="${PRODUCTION}_${FLAVOUR}_volume_volTarget"
        SAMPLE_ENV="MC_YEAR=${MC_YEAR} SIM_SOURCE_PATTERN=/eos/experiment/sndlhc/MonteCarlo/Neutrinos/Genie/2mmRangeCut/${PRODUCTION}/${FLAVOUR}/volume_volTarget/%s OUT_PATTERN=${EOS_DATA}/${NAME}/%s MINPE_PATTERN=${EOS_DATA}/${NAME}_minpe/%s DISP_PATTERN=${EOS_DISP}/${NAME}_MCEB_minpe/partitions/displays_part%s.root"
        ;;
    *) echo "Unknown sample '${SAMPLE}' (newP8v2 | nu14_official | nu12_official | nu14_official_2024 | nu12_official_2024)" >&2; exit 1 ;;
esac
[ -z "${DAG}" ] && DAG="${SCRIPT_DIR}/${SAMPLE}.dag"

ENV_VARS="FORCE=${FORCE} NEVENTS=${NEVENTS} SKIP_DISPLAYS=${SKIP_DISPLAYS} ${SAMPLE_ENV}"

{
    echo "# ${SAMPLE} chain, written $(date) by make_dag.sh"
    echo "# partitions: $(echo ${LIST} | wc -w), events/partition (max): ${NEVENTS}, FORCE=${FORCE}"
    echo "CONFIG ${SCRIPT_DIR}/dagman.config"
    echo
    for p in ${LIST}; do
        prev=""
        for row in "${STAGES[@]}"; do
            read -r stage flavour memory disk <<< "${row}"
            [[ "${SAMPLE}" == *_official* ]] && [ "${stage}" = "sim" ] && flavour="espresso"  # only links
            node="${stage^^}_${p}"
            echo "JOB ${node} ${SCRIPT_DIR}/stage.sub"
            echo "VARS ${node} sample=\"${SAMPLE}\" stage=\"${stage}\" partition=\"${p}\" flavour=\"${flavour}\" memory=\"${memory}\" disk=\"${disk}\" env_vars=\"${ENV_VARS}\""
            echo "RETRY ${node} 2"
            echo "CATEGORY ${node} ${stage}"
            [ -n "${prev}" ] && echo "PARENT ${prev} CHILD ${node}"
            prev="${node}"
        done
        echo
    done
    # throttle the stages that read/write EOS heavily
    echo "MAXJOBS mceb 300"
    echo "MAXJOBS truth 300"
    echo "MAXJOBS digi 300"
    echo "MAXJOBS minpe 300"
    echo "MAXJOBS track 400"
} > "${DAG}"

echo "Wrote ${DAG}: $(grep -c '^JOB ' "${DAG}") nodes for $(echo ${LIST} | wc -w) partitions"
