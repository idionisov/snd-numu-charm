#!/bin/bash
# ==============================================================================
# Sum the slices of every variant and write the comparison with TI18 data (run 5408).
# Needs slides/mufi_digi_motivation.npz (data histograms; not in git) and the sndsw environment.
#
# Usage: ./merge_ablation.sh [npz_dir] [output.root]
# ==============================================================================
set -eo pipefail
REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
NPZ_DIR="${1:-/eos/user/i/idioniso/snd-numu-charm/minpe_ablation/npz}"
OUT="${2:-${REPO_DIR}/plots/minpe_ablation.root}"
[ -f "${REPO_DIR}/slides/mufi_digi_motivation.npz" ] || {
    echo "missing ${REPO_DIR}/slides/mufi_digi_motivation.npz (data histograms)" >&2; exit 1; }
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH}"
python3 "${REPO_DIR}/scripts/qdc_calib/ablation_minpe.py" -j 1 --from-npz "${NPZ_DIR}/*.npz" -o "${OUT}"
