#!/bin/bash
set -euo pipefail
PART="$1"
REPO="/afs/cern.ch/work/i/idioniso/snd-numu-charm"
cd "$REPO"
set +u
source /cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/setUp.sh
alienv setenv sndsw/latest -c python3 -X faulthandler "$REPO/scripts/qdc_calib/redigitize_newp8_minpe.py" --partitions "$PART"
