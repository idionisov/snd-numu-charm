#!/bin/bash
# ==============================================================================
# MinPE leave-one-out ablation: one variant, one slice of the 2022 PMU events.
# Fills the TI18 validation histograms (scripts/qdc_calib/ablation_minpe.py) and copies
# them to ${OUT_DIR}/<variant>_chunk<I>of<N>.npz. Merge with merge_ablation.sh.
#
# Usage: run_ablation.sh <variant> <chunk> <n_chunks>
# Environment: OUT_DIR (default /eos/user/i/idioniso/snd-numu-charm/minpe_ablation/npz), FORCE=1
# ==============================================================================
set -eo pipefail

VARIANT="$1"
CHUNK="$2"
NCHUNKS="$3"
if [ -z "${VARIANT}" ] || [ -z "${CHUNK}" ] || [ -z "${NCHUNKS}" ]; then
    echo "Usage: $0 <variant> <chunk> <n_chunks>" >&2
    exit 1
fi

REPO_DIR="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
OUT_DIR="${OUT_DIR:-/eos/user/i/idioniso/snd-numu-charm/minpe_ablation/npz}"
NAME="${VARIANT}_chunk${CHUNK}of${NCHUNKS}.npz"

source "${REPO_DIR}/htcondor/newP8v2_dag/sndswEnv.sh"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH}"
XRDCP="$(command -v xrdcp || true)"
[ -z "${XRDCP}" ] && XRDCP="${CVMFS_SW}/XRootD/v5.7.3-local1/bin/xrdcp"

echo " ~ MinPE ablation: variant ${VARIANT}, slice ${CHUNK}/${NCHUNKS} on $(hostname) at $(date)"
if [ -z "${FORCE}" ] && [ -s "${OUT_DIR}/${NAME}" ]; then
    echo " ~ ${OUT_DIR}/${NAME} exists, skipping (FORCE=1 to rerun)"
    exit 0
fi

WORK="${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}"
cd "${WORK}"
python3 "${REPO_DIR}/scripts/qdc_calib/ablation_minpe.py" -j 1 --variants "${VARIANT}" \
    --chunk "${CHUNK}" --n-chunks "${NCHUNKS}" --save-npz "${WORK}/${NAME}"

# write locally, copy with checksum (large writes through the /eos fuse mount can be truncated)
mkdir -p "${OUT_DIR}" 2>/dev/null || true
"${XRDCP}" -f --path --cksum adler32 "${WORK}/${NAME}" "root://eosuser.cern.ch/${OUT_DIR}/${NAME}"
rm -f "${WORK}/${NAME}"
echo " ~ done at $(date): ${OUT_DIR}/${NAME}"
