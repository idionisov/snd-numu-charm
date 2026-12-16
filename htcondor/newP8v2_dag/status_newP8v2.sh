#!/bin/bash
# Count per-stage outputs of the newP8v2 chain on EOS.  Usage: status_newP8v2.sh [args_file]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS_FILE="${1:-${SCRIPT_DIR}/args_nu14_volTarget_1000.txt}"
OUT=/eos/user/i/idioniso/snd-numu-charm/data/newP8v2
MIN=/eos/user/i/idioniso/snd-numu-charm/data/newP8v2_minpe
declare -A n
total=0
while read -r p; do
    [ -z "$p" ] && continue
    total=$((total+1))
    [ -s "$OUT/$p/sndLHC.Genie-TGeant4.root" ]       && n[sim]=$((n[sim]+1))
    [ -s "$OUT/$p/sndLHC.Genie-TGeant4_MCEB.root" ]  && n[mceb]=$((n[mceb]+1))
    [ -s "$OUT/$p/sndLHC.Genie-TGeant4_MCEB_dig.root" ] && n[digi]=$((n[digi]+1))
    [ -s "$MIN/$p/sndLHC.Genie-TGeant4_MCEB_digMinPE.root" ] && n[minpe]=$((n[minpe]+1))
    [ -s "$MIN/$p/sndLHC.Genie-TGeant4_MCEB_digMinPE_2MuTrks_truth.root" ] && n[track]=$((n[track]+1))
done < "${ARGS_FILE}"
printf "%-6s %5s / %s\n" sim "${n[sim]:-0}" "$total" mceb "${n[mceb]:-0}" "$total" digi "${n[digi]:-0}" "$total" \
       minpe "${n[minpe]:-0}" "$total" track "${n[track]:-0}" "$total"
echo "(truth is written into the MCEB file; it is done when DIGI has started)"
command -v condor_q >/dev/null && condor_q -batch -dag 2>/dev/null | tail -5
