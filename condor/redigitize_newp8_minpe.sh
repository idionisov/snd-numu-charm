#!/bin/bash
set -euo pipefail
PART="$1"
REPO="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
SRC_ROOT="/eos/user/i/idioniso/snd-numu-charm/data/newP8"
DST_ROOT="/eos/user/i/idioniso/snd-numu-charm/data/newP8_minpe"

cd "$REPO"
set +u
source /cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/setUp.sh
alienv setenv sndsw/latest -c python3 -X faulthandler "$REPO/scripts/qdc_calib/redigitize_newp8_minpe.py" \
  --partitions "$PART" \
  --src-root "$SRC_ROOT" \
  --dst-root "$DST_ROOT" \
  --src-file "sndLHC.Genie-TGeant4_MCEB_dig.root" \
  --dst-file "sndLHC.Genie-TGeant4_MCEB_digMinPE.root" \
  --symlink-files \
    "sndLHC.Genie-TGeant4_MCEB.root" \
    "sndLHC.Genie-TGeant4.root" \
    "sndlhc_+volTarget_SND_LHC_SNDG18_02a_01_000.0.ghep.root" \
    "sndlhc_+volTarget_SND_LHC_SNDG18_02a_01_000.0.gst.root" \
    "ship.params.Genie-TGeant4.root" \
    "geofile_full.Genie-TGeant4.root"
