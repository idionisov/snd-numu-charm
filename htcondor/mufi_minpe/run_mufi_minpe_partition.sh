#!/bin/bash
set -eo pipefail

# ==============================================================================
# SND@LHC: HTCondor Worker Script for MinPE MuFilter Redigitization
#
# Per partition (newP8 -> newP8_minpe):
#   Symlinks : sndLHC.Genie-TGeant4_MCEB.root, sndLHC.Genie-TGeant4.root,
#              *.ghep.root, *.gst.root, ship.params.Genie-TGeant4.root,
#              geofile_full.Genie-TGeant4.root
#   Input    : sndLHC.Genie-TGeant4_MCEB_dig.root
#   Output   : sndLHC.Genie-TGeant4_MCEB_digMinPE.root
# ==============================================================================

PARTITION="$1"
if [ -z "$PARTITION" ]; then
    echo "ERROR: Missing required partition ID argument." >&2
    echo "Usage: $0 <partition_id> [src_root] [dst_root]" >&2
    exit 1
fi

SRC_ROOT="${2:-/eos/user/i/idioniso/snd-numu-charm/data/newP8}"
DST_ROOT="${3:-/eos/user/i/idioniso/snd-numu-charm/data/newP8_minpe}"

# Clean up any unexpanded HTCondor macro strings
if [[ "${SRC_ROOT}" == \$* ]] || [ -z "${SRC_ROOT}" ]; then
    SRC_ROOT="/eos/user/i/idioniso/snd-numu-charm/data/newP8"
fi
if [[ "${DST_ROOT}" == \$* ]] || [ -z "${DST_ROOT}" ]; then
    DST_ROOT="/eos/user/i/idioniso/snd-numu-charm/data/newP8_minpe"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
if [ ! -d "$REPO_DIR" ]; then
    REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

# 1. Source environment (matches htcondor/digi/)
if [ -f "${SCRIPT_DIR}/sndswEnv.sh" ]; then
    echo " ~ [1/3] Sourcing local environment: ${SCRIPT_DIR}/sndswEnv.sh"
    source "${SCRIPT_DIR}/sndswEnv.sh"
elif [ -f "${REPO_DIR}/htcondor/digi/sndswEnv.sh" ]; then
    echo " ~ [1/3] Sourcing repository environment: ${REPO_DIR}/htcondor/digi/sndswEnv.sh"
    source "${REPO_DIR}/htcondor/digi/sndswEnv.sh"
else
    echo "ERROR: Cannot locate sndswEnv.sh" >&2
    exit 2
fi

echo " ~ [2/3] Environment configured (VMCWORKDIR=${VMCWORKDIR})"
echo "         Date      : $(date)"
echo "         Host      : $(hostname)"
echo "         Partition : ${PARTITION}"
echo "         Src root  : ${SRC_ROOT}"
echo "         Dst root  : ${DST_ROOT}"
echo "         Force     : ${FORCE:-0}"

DEST_FILE="${DST_ROOT}/${PARTITION}/sndLHC.Genie-TGeant4_MCEB_digMinPE.root"
if [ "${FORCE:-0}" != "1" ] && [ -f "${DEST_FILE}" ] && [ -s "${DEST_FILE}" ]; then
    FILE_SIZE=$(stat -c%s "${DEST_FILE}" 2>/dev/null || echo 0)
    if [ "${FILE_SIZE}" -gt 100000 ]; then
        echo " ~ [INFO] Target ${DEST_FILE} already exists (${FILE_SIZE} B). Skipping (set FORCE=1 to rerun)."
        exit 0
    fi
fi

# 2. Local scratch workspace (avoid ROOT I/O directly over EOS FUSE)
if [ -n "${_CONDOR_SCRATCH_DIR:-}" ] && [ -d "${_CONDOR_SCRATCH_DIR}" ]; then
    SCRATCH_DIR="${_CONDOR_SCRATCH_DIR}/mufi_minpe_${PARTITION}"
else
    SCRATCH_DIR="/tmp/mufi_minpe_${PARTITION}_$$"
fi
mkdir -p "${SCRATCH_DIR}"
trap 'rm -rf "${SCRATCH_DIR}"' EXIT

# 3. Run MinPE redigitization + symlinks
echo " ~ [3/3] Running redigitize_newp8_minpe.py (scratch=${SCRATCH_DIR})"
cd "${REPO_DIR}"
python3 -X faulthandler "${REPO_DIR}/scripts/qdc_calib/redigitize_newp8_minpe.py" \
    --partitions "${PARTITION}" \
    --src-root "${SRC_ROOT}" \
    --dst-root "${DST_ROOT}" \
    --src-file "sndLHC.Genie-TGeant4_MCEB_dig.root" \
    --dst-file "sndLHC.Genie-TGeant4_MCEB_digMinPE.root" \
    --scratch-dir "${SCRATCH_DIR}" \
    --symlink-files \
        "sndLHC.Genie-TGeant4_MCEB.root" \
        "sndLHC.Genie-TGeant4.root" \
        "sndlhc_+volTarget_SND_LHC_SNDG18_02a_01_000.0.ghep.root" \
        "sndlhc_+volTarget_SND_LHC_SNDG18_02a_01_000.0.gst.root" \
        "ship.params.Genie-TGeant4.root" \
        "geofile_full.Genie-TGeant4.root"
