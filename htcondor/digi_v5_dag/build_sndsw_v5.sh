#!/bin/bash
# ==============================================================================
# Build sndsw branch 'mufi-digi-tb23-ti18-v5' on lxplus via aliBuild into
#   /afs/cern.ch/user/i/idioniso/snd_master/sw-mufi-digi-v5
# leaving any existing ${SND_HOME}/sndsw checkout untouched.
#
# Run on lxplus (AlmaLinux 9 / CERN AFS) before submitting digi_v5_dag:
#   bash /afs/cern.ch/user/i/idioniso/snd_master/sndsw-mufi-digi-v5-build.sh
# ==============================================================================
set -eo pipefail

SND_HOME="${SND_HOME:-/afs/cern.ch/user/i/idioniso/snd_master}"
BRANCH="${SNDSW_V5_BRANCH:-mufi-digi-tb23-ti18-v5}"
REMOTE_URL="${SNDSW_V5_REMOTE:-git@github.com:idionisov/sndsw.git}"
BUILD_STAGE="${SND_HOME}/build-mufi-digi-v5"
SRC_DIR="${BUILD_STAGE}/sndsw"
WORK_DIR="${SND_HOME}/sw-mufi-digi-v5"

source /cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/setUp.sh

mkdir -p "${BUILD_STAGE}"
if [ ! -d "${SRC_DIR}/.git" ]; then
    echo "Cloning ${REMOTE_URL} (${BRANCH}) into ${SRC_DIR} ..."
    git clone -b "${BRANCH}" "${REMOTE_URL}" "${SRC_DIR}"
else
    echo "Updating ${SRC_DIR} to ${BRANCH} ..."
    git -C "${SRC_DIR}" fetch --all --prune
    git -C "${SRC_DIR}" checkout "${BRANCH}"
    if git -C "${SRC_DIR}" remote | grep -qx sndsw-fork; then
        git -C "${SRC_DIR}" pull --ff-only sndsw-fork "${BRANCH}"
    else
        git -C "${SRC_DIR}" pull --ff-only origin "${BRANCH}"
    fi
fi

# aliBuild expects the source directory in $PWD to be named 'sndsw'.
cd "${BUILD_STAGE}"

aliBuild build sndsw \
    --always-prefer-system \
    -c /cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/snddist/ \
    --default release \
    -w "${WORK_DIR}" \
    "$@"

# Match sw-numucharm / sw-vetoUS architecture symlink convention if needed.
if [ -d "${WORK_DIR}/slc9_x86-64" ] && [ ! -e "${WORK_DIR}/rhel9_x86-64" ]; then
    ln -sfn slc9_x86-64 "${WORK_DIR}/rhel9_x86-64"
fi

BUILD_PREFIX="$(readlink -f "${WORK_DIR}/slc9_x86-64/sndsw/latest" 2>/dev/null || readlink -f "${WORK_DIR}/rhel9_x86-64/sndsw/latest" 2>/dev/null || true)"
echo "Built sndsw (${BRANCH}) at: ${BUILD_PREFIX}"
for req in geometry/mufi_digi_params_ti18_v5.json geometry/scifi_digi_params_ti18_v5.json; do
    if [ ! -s "${BUILD_PREFIX}/${req}" ]; then
        echo "ERROR: expected v5 asset missing after install: ${BUILD_PREFIX}/${req}" >&2
        exit 1
    fi
done
echo "Verified v5 geometry/digi assets in ${BUILD_PREFIX}."
