#!/bin/bash
# ==============================================================================
# Submit the MinPE leave-one-out ablation to HTCondor (lxplus).
#
# Usage: ./submit_ablation.sh [n_chunks] [variant,variant,...]
#   n_chunks  slices of the 47,906 weighted PMU events per variant (default 16: ~3000 events, ~20 min per job)
#   variants  default: every variant of ablation_minpe.py --list
# Jobs whose output already exists exit at once, so rerunning this resubmits only the missing slices.
# ==============================================================================
set -eo pipefail
cd "$(dirname "$0")"
REPO_DIR="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
NCHUNKS="${1:-16}"
VARIANTS="${2:-}"
if [ -z "${VARIANTS}" ]; then
    VARIANTS=$(python3 - "${REPO_DIR}/scripts/qdc_calib/ablation_minpe.py" <<'PY'
import ast, sys
tree = ast.parse(open(sys.argv[1]).read())
for node in tree.body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "VARIANTS" for t in node.targets):
        print(",".join(k.value for k in node.value.keys))
PY
)
fi
mkdir -p out err log
: > args.txt
for v in ${VARIANTS//,/ }; do
    for ((i = 0; i < NCHUNKS; i++)); do
        echo "${v} ${i} ${NCHUNKS}" >> args.txt
    done
done
echo "Submitting $(wc -l < args.txt) jobs (${NCHUNKS} slices x variants: ${VARIANTS})"
condor_submit ablation.sub
