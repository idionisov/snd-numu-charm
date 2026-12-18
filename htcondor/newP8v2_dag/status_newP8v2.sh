#!/bin/bash
# Count per-stage outputs of a sample on EOS.
#   status_newP8v2.sh [newP8v2|nu14_official|nu12_official|nu14_official_2024|nu12_official_2024] [args_file]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAMPLE="${1:-newP8v2}"
ARGS_FILE="${2:-${SCRIPT_DIR}/args_nu14_volTarget_1000.txt}"
D=/eos/user/i/idioniso/snd-numu-charm/data
case "${SAMPLE}" in
    newP8v2)       OUT=$D/newP8v2; MIN=$D/newP8v2_minpe ;;
    nu14_official) OUT=$D/sndlhc_15000fb-1_2022_down_nu14_volume_volTarget; MIN=${OUT}_minpe ;;
    nu12_official) OUT=$D/sndlhc_15000fb-1_2022_down_nu12_volume_volTarget; MIN=${OUT}_minpe ;;
    nu14_official_2024) OUT=$D/sndlhc_15000fb-1_2024_up_nu14_volume_volTarget; MIN=${OUT}_minpe ;;
    nu12_official_2024) OUT=$D/sndlhc_15000fb-1_2024_up_nu12_volume_volTarget; MIN=${OUT}_minpe ;;
    *) echo "unknown sample ${SAMPLE}"; exit 1 ;;
esac
declare -A n
total=0
while read -r p; do
    [ -z "$p" ] && continue
    total=$((total+1))
    [ -s "$OUT/$p/sndLHC.Genie-TGeant4.root" ]          && n[sim]=$((n[sim]+1))
    [ -s "$OUT/$p/sndLHC.Genie-TGeant4_MCEB.root" ]     && n[mceb]=$((n[mceb]+1))
    [ -s "$OUT/$p/sndLHC.Genie-TGeant4_MCEB_dig.root" ] && n[digi]=$((n[digi]+1))
    [ -s "$MIN/$p/sndLHC.Genie-TGeant4_MCEB_digMinPE.root" ] && n[minpe]=$((n[minpe]+1))
    [ -s "$MIN/$p/sndLHC.Genie-TGeant4_MCEB_digMinPE_2MuTrks_truth.root" ] && n[track]=$((n[track]+1))
done < "${ARGS_FILE}"
echo "${SAMPLE}: ${OUT}"
for s in sim mceb digi minpe track; do printf "%-6s %5s / %s\n" "$s" "${n[$s]:-0}" "$total"; done
echo "(truth is written into the MCEB file; it is done when DIGI has started)"
command -v condor_q >/dev/null && condor_q -batch -dag 2>/dev/null | tail -5
