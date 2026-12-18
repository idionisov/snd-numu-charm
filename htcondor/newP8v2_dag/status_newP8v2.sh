#!/bin/bash
# Count per-stage outputs of a sample on EOS.
#   status_newP8v2.sh <sample> [args_file]
#   sample: newP8v2 | nu1{2,4}_official | nu1{2,4}_official_2024 | nu1{2,4}_official_2025_{120,160}urad
#           | pmu2022 | pmu2024 | pmu2025
# Partitions: those of <sample>.dag when it exists (PMU: its chunks), else args_file (default 1-1000).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAMPLE="${1:-newP8v2}"
D=/eos/user/i/idioniso/snd-numu-charm/data
STEM=Genie-TGeant4
case "${SAMPLE}" in
    newP8v2)       OUT=$D/newP8v2; MIN=$D/newP8v2_minpe ;;
    nu14_official) OUT=$D/sndlhc_15000fb-1_2022_down_nu14_volume_volTarget; MIN=${OUT}_minpe ;;
    nu12_official) OUT=$D/sndlhc_15000fb-1_2022_down_nu12_volume_volTarget; MIN=${OUT}_minpe ;;
    nu14_official_2024) OUT=$D/sndlhc_15000fb-1_2024_up_nu14_volume_volTarget; MIN=${OUT}_minpe ;;
    nu12_official_2024) OUT=$D/sndlhc_15000fb-1_2024_up_nu12_volume_volTarget; MIN=${OUT}_minpe ;;
    nu1[24]_official_2025_1[26]0urad)
        OUT=$D/sndlhc_15000fb-1_2025_${SAMPLE##*_}_${SAMPLE%%_*}_volume_volTarget; MIN=${OUT}_minpe ;;
    pmu2022) OUT=$D/pmu_2022_down;       MIN=${OUT}_minpe; STEM=Ntuple-TGeant4 ;;
    pmu2024) OUT=$D/pmu_2024_up;         MIN=${OUT}_minpe; STEM=Ntuple-TGeant4 ;;
    pmu2025) OUT=$D/pmu_2025_horizontal; MIN=${OUT}_minpe; STEM=Ntuple-TGeant4 ;;
    *) echo "unknown sample ${SAMPLE}"; exit 1 ;;
esac
if [ -n "$2" ]; then
    PARTS=$(grep -v '^\s*$' "$2")
elif [ -f "${SCRIPT_DIR}/${SAMPLE}.dag" ]; then
    PARTS=$(sed -n 's/^JOB SIM_\([0-9]*\) .*/\1/p' "${SCRIPT_DIR}/${SAMPLE}.dag")
else
    PARTS=$(grep -v '^\s*$' "${SCRIPT_DIR}/args_nu14_volTarget_1000.txt")
fi
declare -A n
total=0
for p in ${PARTS}; do
    total=$((total+1))
    [ -s "$OUT/$p/sndLHC.${STEM}.root" ]          && n[sim]=$((n[sim]+1))
    [ -s "$OUT/$p/sndLHC.${STEM}_MCEB.root" ]     && n[mceb]=$((n[mceb]+1))
    [ -s "$OUT/$p/sndLHC.${STEM}_MCEB_dig.root" ] && n[digi]=$((n[digi]+1))
    [ -s "$MIN/$p/sndLHC.${STEM}_MCEB_digMinPE.root" ] && n[minpe]=$((n[minpe]+1))
    [ -s "$MIN/$p/sndLHC.${STEM}_MCEB_digMinPE_2MuTrks_truth.root" ] && n[track]=$((n[track]+1))
done
echo "${SAMPLE}: ${OUT}"
for s in sim mceb digi minpe track; do printf "%-6s %5s / %s\n" "$s" "${n[$s]:-0}" "$total"; done
echo "(truth is written into the MCEB file; it is done when DIGI has started)"
command -v condor_q >/dev/null && condor_q -batch -dag 2>/dev/null | tail -5
