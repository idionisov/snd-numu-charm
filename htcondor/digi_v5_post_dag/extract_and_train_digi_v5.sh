#!/bin/bash
# Extract ML Parquet + train XGBoost across SciFi proximity radii & feature transforms on digi_v5.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_DIR}"

TAG="${1:-default}"
MODEL="${2:-lightgbm}"
EOS="/eos/user/i/idioniso/snd-numu-charm"

if [ "${TAG}" = "default" ]; then
    PRE_BASE="${EOS}/prefiltered/digi_v5"
    OUT_PQ="${EOS}/data/eda_features_digi_v5.parquet"
    OUT_MODEL="${EOS}/models/bdt_digi_v5_${MODEL}"
else
    PRE_BASE="${EOS}/prefiltered/digi_v5_${TAG}"
    OUT_PQ="${EOS}/data/eda_features_digi_v5_${TAG}.parquet"
    OUT_MODEL="${EOS}/models/bdt_digi_v5_${TAG}_${MODEL}"
fi

GEO="${EOS}/data/digi_v5_2022_nu14/1/geofile_full.Genie-TGeant4.root"
STEM="sndLHC.Genie-TGeant4_MCEB_digCPP_2MuTrks_truth.root"

set +u
source "${REPO_DIR}/htcondor/dimuon_tracking/sndswEnv.sh" >/dev/null
set -u
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

if [ "${FORCE:-0}" != "1" ] && [ -s "${OUT_PQ}" ]; then
    echo " ~ [SKIP] Parquet already exists: ${OUT_PQ} (set FORCE=1 to re-extract)"
else
    python3 -X faulthandler scripts/eda/extract_parquet.py \
        -i "${PRE_BASE}/nu14/essentials/*/${STEM}" \
        --input-nu12 "${PRE_BASE}/nu12/essentials/*/${STEM}" \
        --input-forced-sig "${PRE_BASE}/signals/essentials/*/${STEM}" \
        -g "${GEO}" \
        -o "${OUT_PQ}" \
        -j 8
fi

python3 -X faulthandler scripts/eda/train_bdt_joint.py \
    -i "${OUT_PQ}" \
    -o "${OUT_MODEL}" \
    --model "${MODEL}" \
    --lumi 68.6 \
    --nu14-lumi 15000.0 \
    --nu12-lumi 15000.0 \
    --n-trials 40 \
    -j 8
