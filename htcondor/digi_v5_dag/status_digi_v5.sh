#!/bin/bash
# Count per-stage outputs of digi_v5 samples on EOS.
#   status_digi_v5.sh [both|nu14|nu12|nu14_official|nu12_official|pmu2022] [args_file]
# Use DIGI_V5_CHECK_TRUTH=1 to inspect *_MCEB_digCPP.root headers for mctruth + matching cbmsim.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAMPLE="${1:-both}"
ARGS_OVERRIDE="${2:-}"
D="/eos/user/i/idioniso/snd-numu-charm/data"

case "${SAMPLE}" in
    both|all) SAMPLES=(nu14 nu12) ;;
    nu14|nu12|nu14_official|nu12_official|pmu2022|pmu)
        [ "${SAMPLE}" = "pmu" ] && SAMPLE="pmu2022"
        SAMPLES=("${SAMPLE}") ;;
    *) echo "unknown sample ${SAMPLE} (expected both | nu14 | nu12 | nu14_official | nu12_official | pmu2022)" >&2; exit 1 ;;
esac

for s in "${SAMPLES[@]}"; do
    STEM="Genie-TGeant4"
    case "${s}" in
        nu14)          OUT="$D/digi_v5_2022_nu14" ;;
        nu12)          OUT="$D/digi_v5_2022_nu12" ;;
        nu14_official) OUT="$D/digi_v5_2022_nu14_official" ;;
        nu12_official) OUT="$D/digi_v5_2022_nu12_official" ;;
        pmu2022)       OUT="$D/digi_v5_2022_pmu"; STEM="Ntuple-TGeant4" ;;
    esac
    DAG="${SCRIPT_DIR}/digi_v5_${s}.dag"
    if [ -n "${ARGS_OVERRIDE}" ]; then
        PARTS=$(grep -v '^\s*$' "${ARGS_OVERRIDE}")
    elif [ -f "${DAG}" ]; then
        PARTS=$(sed -n 's/^JOB SIM_\([0-9]*\) .*/\1/p' "${DAG}")
    elif [ "${s}" = "pmu2022" ]; then
        PARTS=$(seq 1 122)
    else
        PARTS=$(grep -v '^\s*$' "${SCRIPT_DIR}/args_nu14_volTarget_1000.txt")
    fi

    declare -A n=()
    total=0
    for p in ${PARTS}; do
        total=$((total + 1))
        [ -s "$OUT/$p/sndLHC.${STEM}.root" ]              && n[sim]=$((n[sim] + 1))
        [ -s "$OUT/$p/sndLHC.${STEM}_MCEB.root" ]         && n[mceb]=$((n[mceb] + 1))
        DIG_FILE="$OUT/$p/sndLHC.${STEM}_MCEB_digCPP.root"
        if [ -s "${DIG_FILE}" ]; then
            n[digi]=$((n[digi] + 1))
            if [ "${DIGI_V5_CHECK_TRUTH:-0}" = "1" ] && command -v python3 >/dev/null 2>&1; then
                if python3 - "${DIG_FILE}" <<'EOF' 2>/dev/null
import sys, ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
f = ROOT.TFile.Open(sys.argv[1])
if not f or f.IsZombie() or not f.GetKey("mctruth"):
    sys.exit(1)
c = f.Get("cbmsim"); m = f.Get("mctruth")
ok = bool(c and m and c.GetEntries() > 0 and c.GetEntries() == m.GetEntries() and c.GetBranch("MCTrack"))
sys.exit(0 if ok else 1)
EOF
                then
                    n[truth]=$((n[truth] + 1))
                fi
            fi
        fi
    done
    echo "${s}: ${OUT}"
    if [ "${s}" = "pmu2022" ]; then
        if command -v eos >/dev/null 2>&1; then
            n_chunks=$(EOS_MGM_URL=root://eosuser.cern.ch eos find -f --name "chunk_.*" "$OUT/_chunks" 2>/dev/null | wc -l)
        else
            n_chunks=$(find "$OUT/_chunks" -maxdepth 1 -name "chunk_*.root" 2>/dev/null | wc -l)
        fi
        printf "  %-6s %5s / %s\n" "chunks" "${n_chunks:-0}" "${total}"
    fi
    for st in sim mceb digi; do
        printf "  %-6s %5s / %s\n" "${st}" "${n[$st]:-0}" "${total}"
    done
    if [ "${DIGI_V5_CHECK_TRUTH:-0}" = "1" ]; then
        printf "  %-6s %5s / %s\n" "truth" "${n[truth]:-0}" "${total}"
    else
        echo "  truth  (set DIGI_V5_CHECK_TRUTH=1 to inspect *_MCEB_digCPP.root keys)"
    fi
    unset n
done

command -v condor_q >/dev/null 2>&1 && condor_q -batch -dag 2>/dev/null | tail -10 || true
