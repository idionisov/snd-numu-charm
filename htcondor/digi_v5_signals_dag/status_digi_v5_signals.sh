#!/bin/bash
set -euo pipefail

OUT_BASE="${1:-/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_signals}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Condor Queue ==="
if command -v condor_q >/dev/null 2>&1; then
    condor_q -dag -batch || true
else
    echo "condor_q not available on this host."
fi

echo ""
echo "=== DAGMan Summary ==="
for dlog in "${SCRIPT_DIR}"/*.dag.dagman.out; do
    [ -e "${dlog}" ] || continue
    echo "--- ${dlog} ---"
    tail -n 20 "${dlog}" | grep -E "Done|Failed|DAG status|Running|Queued" || tail -n 8 "${dlog}"
done

echo ""
echo "=== EOS Signal Output (${OUT_BASE}) ==="
if command -v xrdfs >/dev/null 2>&1; then
    n_parts=$(xrdfs root://eosuser.cern.ch ls "${OUT_BASE}" 2>/dev/null | xargs -r -n1 basename | grep -cE '^[0-9]+$' || true)
    n_work=$(xrdfs root://eosuser.cern.ch ls "${OUT_BASE}/_work" 2>/dev/null | xargs -r -n1 basename | grep -cE '^[0-9]+$' || true)
    echo "Completed numeric signal partitions : ${n_parts}"
    echo "Active/incomplete _work partitions  : ${n_work}"
else
    echo "xrdfs not available."
fi
