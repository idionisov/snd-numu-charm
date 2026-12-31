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
PMU_STEM="sndLHC.Ntuple-TGeant4_MCEB_digCPP_2MuTrks_truth.root"

set +u
source "${REPO_DIR}/htcondor/dimuon_tracking/sndswEnv.sh" >/dev/null
set -u
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

PMU_ARGS=()
if compgen -G "${PRE_BASE}/pmu2022/essentials/*/${PMU_STEM}" >/dev/null; then
    PMU_ARGS=(--input-pmu "${PRE_BASE}/pmu2022/essentials/*/${PMU_STEM}")
    if compgen -G "${PRE_BASE}/pmu2022/essentials/cutflows/cutflow_part*.root" >/dev/null; then
        hadd -f "${PRE_BASE}/pmu2022/essentials/cutflow_pmu2022.root" \
            "${PRE_BASE}/pmu2022/essentials/cutflows/cutflow_part"*.root >/dev/null
        echo " ~ merged PMU cutflow: ${PRE_BASE}/pmu2022/essentials/cutflow_pmu2022.root"
    fi
else
    echo " ~ [WARN] No prefiltered pmu2022 files found under ${PRE_BASE}/pmu2022/essentials (proceeding without b_pmu)"
fi

if [ "${FORCE:-0}" != "1" ] && [ -s "${OUT_PQ}" ]; then
    echo " ~ [SKIP] Parquet already exists: ${OUT_PQ} (set FORCE=1 to re-extract)"
    if [ "${#PMU_ARGS[@]}" -gt 0 ]; then
        python3 - "${OUT_PQ}" <<'EOF'
import sys, pyarrow.parquet as pq
cats = set(pq.read_table(sys.argv[1], columns=["category"])["category"].to_pylist())
if "pmu2022" not in cats:
    print(" ~ [WARN] Existing parquet has 0 pmu2022 rows even though prefiltered pmu2022 files exist -> rerun with FORCE=1!")
EOF
    fi
else
    python3 -X faulthandler scripts/eda/extract_parquet.py \
        -i "${PRE_BASE}/nu14/essentials/*/${STEM}" \
        --input-nu12 "${PRE_BASE}/nu12/essentials/*/${STEM}" \
        --input-forced-sig "${PRE_BASE}/signals/essentials/*/${STEM}" \
        "${PMU_ARGS[@]+"${PMU_ARGS[@]}"}" \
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
