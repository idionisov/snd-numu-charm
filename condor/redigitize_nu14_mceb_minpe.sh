#!/bin/bash
set -euo pipefail
PART="$1"
REPO="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
SRC_ROOT="/eos/experiment/sndlhc/MonteCarlo/Neutrinos/Genie/2mmRangeCut/sndlhc_15000fb-1_2022_down/nu14/volume_volTarget"
DST_ROOT="/eos/user/i/idioniso/snd-numu-charm/data/sndlhc_15000fb-1_2022_down_nu14_volume_volTarget_minpe"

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
    "geofile_full.Genie-TGeant4.root" \
    "sndLHC.Genie-TGeant4_MCEB.root" \
    "sndLHC.Genie-TGeant4_MCEB_dig.root"
