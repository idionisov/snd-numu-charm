#!/bin/bash
# ==============================================================================
# SND@LHC HTCondor & Worker Node Environment Setup for mufi-digi-tb23-ti18-v5
# Sets up the v5 sndsw build, CVMFS externals, Python/ROOT paths, and
# SNDSW_MUFI_DIGI_PROFILE=ti18.
# ==============================================================================

CVMFS_SW="/cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/sw/rhel9_x86-64"
if [ ! -d "${CVMFS_SW}" ]; then
    CVMFS_SW="/cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/sw/slc9_x86-64"
fi

SNDSW_V5_SW_DIR="${SNDSW_V5_SW_DIR:-/afs/cern.ch/user/i/idioniso/snd_master/sw-mufi-digi-v5}"
ALIENV_BIN="/cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/alibuild/alienv"

if [ -n "${USER_SNDSW_BUILD:-}" ] && [ -d "${USER_SNDSW_BUILD}" ]; then
    : # respect explicit override (e.g. local CMake install for smoke tests)
else
    if [ -x "${ALIENV_BIN}" ] && [ -d "${SNDSW_V5_SW_DIR}" ]; then
        eval "$(${ALIENV_BIN} --work-dir "${SNDSW_V5_SW_DIR}" printenv sndsw/latest-mufi-digi-tb23-ti18-v5-release 2>/dev/null \
             || ${ALIENV_BIN} --work-dir "${SNDSW_V5_SW_DIR}" printenv sndsw/latest 2>/dev/null)" || true
    fi
    USER_SNDSW_BUILD=""
    for cand in \
        "${SNDSW_V5_SW_DIR}/rhel9_x86-64/sndsw/latest-mufi-digi-tb23-ti18-v5-release" \
        "${SNDSW_V5_SW_DIR}/slc9_x86-64/sndsw/latest-mufi-digi-tb23-ti18-v5-release" \
        "${SNDSW_V5_SW_DIR}/rhel9_x86-64/sndsw/latest" \
        "${SNDSW_V5_SW_DIR}/slc9_x86-64/sndsw/latest"
    do
        if [ -d "${cand}" ]; then
            USER_SNDSW_BUILD="$(readlink -f "${cand}")"
            break
        fi
    done
fi

if [ -z "${USER_SNDSW_BUILD}" ] || [ ! -d "${USER_SNDSW_BUILD}" ]; then
    echo "ERROR: v5 sndsw build not found under ${SNDSW_V5_SW_DIR} (set USER_SNDSW_BUILD or run /afs/cern.ch/user/i/idioniso/snd_master/sndsw-mufi-digi-v5-build.sh on lxplus)." >&2
    return 1 2>/dev/null || exit 1
fi

for req in \
    "geometry/mufi_digi_params_ti18_v5.json" \
    "geometry/scifi_digi_params_ti18_v5.json" \
    "geometry/mufi_digi_v5_presets.py"
do
    if [ ! -s "${USER_SNDSW_BUILD}/${req}" ]; then
        echo "ERROR: ${USER_SNDSW_BUILD} is missing ${req} (not a mufi-digi-tb23-ti18-v5 build)." >&2
        return 1 2>/dev/null || exit 1
    fi
done

if [ -z "${USER_SNDSW_SRC:-}" ] || [ ! -d "${USER_SNDSW_SRC}" ]; then
    if [ -d "/afs/cern.ch/user/i/idioniso/snd_master/sndsw-mufi-digi-model" ]; then
        USER_SNDSW_SRC="/afs/cern.ch/user/i/idioniso/snd_master/sndsw-mufi-digi-model"
    else
        USER_SNDSW_SRC="${USER_SNDSW_BUILD}"
    fi
fi

# 1. Base SNDSW, v5 digi profile, & FairRoot Core Paths
export SNDSW_MUFI_DIGI_PROFILE="${SNDSW_MUFI_DIGI_PROFILE:-ti18}"
export EOSSHIP="root://eospublic.cern.ch/"
export USER_SNDSW_BUILD="${USER_SNDSW_BUILD}"
export USER_SNDSW_SRC="${USER_SNDSW_SRC}"
export SNDSW_SRC="${USER_SNDSW_SRC}"
export SNDSW_ROOT="${USER_SNDSW_BUILD}"
export FAIRSHIP="${USER_SNDSW_BUILD}"
export FAIRSHIP_ROOT="${USER_SNDSW_BUILD}"
export FAIRLIBDIR="${USER_SNDSW_BUILD}/lib"
export VMCWORKDIR="${USER_SNDSW_BUILD}"
export GEOMPATH="${USER_SNDSW_BUILD}/geometry"
export CONFIG_DIR="${USER_SNDSW_BUILD}/gconfig"
export GALGCONF="${USER_SNDSW_BUILD}/shipgen/genie_config"

export FAIRROOTPATH="${CVMFS_SW}/FairRoot/latest"
export VMC_ROOT="${VMC_ROOT:-${CVMFS_SW}/VMC/v2-0-local1}"
export FMT_ROOT="${FMT_ROOT:-${CVMFS_SW}/fmt/7.1.0-local1}"
export FAIRLOGGER_ROOT="${FAIRLOGGER_ROOT:-${CVMFS_SW}/FairLogger/v1.9.0-local1}"
export ROOTSYS="${CVMFS_SW}/ROOT/v6-36-04-alice1-local1"
export ROOT_ROOT="${CVMFS_SW}/ROOT/v6-36-04-alice1-local1"
export GEANT4_ROOT="${GEANT4_ROOT:-${CVMFS_SW}/GEANT4/v11.1.0-snd-local1}"
export G4INSTALL="${G4INSTALL:-${GEANT4_ROOT}}"
export G4ABLADATA="${G4ABLADATA:-${GEANT4_ROOT}/share/Geant4/data/G4ABLA3.1}"
export G4ENSDFSTATEDATA="${G4ENSDFSTATEDATA:-${GEANT4_ROOT}/share/Geant4/data/G4ENSDFSTATE2.3}"
export G4INCLDATA="${G4INCLDATA:-${GEANT4_ROOT}/share/Geant4/data/G4INCL1.0}"
export G4LEDATA="${G4LEDATA:-${GEANT4_ROOT}/share/Geant4/data/G4EMLOW8.2}"
export G4LEVELGAMMADATA="${G4LEVELGAMMADATA:-${GEANT4_ROOT}/share/Geant4/data/PhotonEvaporation5.7}"
export G4NEUTRONHPDATA="${G4NEUTRONHPDATA:-${GEANT4_ROOT}/share/Geant4/data/G4NDL4.7}"
export G4PARTICLEXSDATA="${G4PARTICLEXSDATA:-${GEANT4_ROOT}/share/Geant4/data/G4PARTICLEXS4.0}"
export G4PIIDATA="${G4PIIDATA:-${GEANT4_ROOT}/share/Geant4/data/G4PII1.3}"
export G4RADIOACTIVEDATA="${G4RADIOACTIVEDATA:-${GEANT4_ROOT}/share/Geant4/data/RadioactiveDecay5.6}"
export G4REALSURFACEDATA="${G4REALSURFACEDATA:-${GEANT4_ROOT}/share/Geant4/data/RealSurface2.2}"
export G4SAIDXSDATA="${G4SAIDXSDATA:-${GEANT4_ROOT}/share/Geant4/data/G4SAIDDATA2.0}"
export GEANT4_VMC_ROOT="${CVMFS_SW}/GEANT4_VMC/v6-1-p2-snd-local1"
export GENIE_ROOT="${CVMFS_SW}/GENIE/v3.2.0-local1"
export GENIE="${GENIE:-${GENIE_ROOT}/genie}"
export EVTGENDATA="${EVTGENDATA:-${CVMFS_SW}/EvtGen/R01-06-00-ship-local1/share}"
export LHAPDF_ROOT="${CVMFS_SW}/lhapdf/lhapdf-6.5.3-snd-local1"
export LHAPATH="${LHAPDF_ROOT}/share/LHAPDF"
export LHAPDF_DATA_DIR="${LHAPATH}"
export LHAPDF_DATA_PATH="${LHAPATH}"
export PYTHIA8="${CVMFS_SW}/pythia/sndsw-pythia8309-local1"
export PYTHIA8DATA="${CVMFS_SW}/pythia/sndsw-pythia8309-local1/share/Pythia8/xmldoc"
export PYTHIA_ROOT="${CVMFS_SW}/pythia/sndsw-pythia8309-local1"

# 2. ddfUtils setup
if [ -d "$(dirname "${BASH_SOURCE[0]}")/ddfUtils" ]; then
    export ddfUtils="$(cd "$(dirname "${BASH_SOURCE[0]}")/ddfUtils" && pwd)"
elif [ -n "${DDFUTILS:-}" ] && [ -d "${DDFUTILS}" ]; then
    export ddfUtils="${DDFUTILS}"
else
    export ddfUtils="/afs/cern.ch/user/i/idioniso/ddfUtils"
fi

# 3. Complete LD_LIBRARY_PATH (Prioritize USER_SNDSW_BUILD/lib, NOT an older CVMFS sndsw!)
export LD_LIBRARY_PATH="${USER_SNDSW_BUILD}/lib:\
${CVMFS_SW}/POWHEG/r4110-forward-snd-local1/lib:\
${CVMFS_SW}/looptools/v2.16-alice1-local1/lib:\
${CVMFS_SW}/fastjet/v3.2.1_1.024-alice1-local1/lib:\
${CVMFS_SW}/cgal/4.6.3-local1/lib:\
${CVMFS_SW}/MPFR/v3.1.3-local1/lib:\
${CVMFS_SW}/GMP/v6.0.0-local1/lib:\
${CVMFS_SW}/FEDRA/rev1530-local1/lib:\
${CVMFS_SW}/GENIE/v3.2.0-local1/lib:\
${CVMFS_SW}/GENIE/v3.2.0-local1/genie/lib:\
${CVMFS_SW}/log4cpp/1b9f8f7c031d6947c7468d54bc1da4b2f414558d-local1/lib:\
${CVMFS_SW}/apfel/3.0.6-local1/lib:\
${CVMFS_SW}/FairRoot/v19.0.0-local1/lib:\
${CVMFS_SW}/FairMQ/v1.9.1-local1/lib:\
${CVMFS_SW}/flatbuffers/v1.11.0-local1/lib:\
${CVMFS_SW}/asiofi/v0.5.1-local1/lib:\
${CVMFS_SW}/asio/v1.19.1-local1/lib:\
${CVMFS_SW}/ofi/v1.14.0-local1/lib:\
${CVMFS_SW}/ZeroMQ/v4.3.5-local1/lib:\
${CVMFS_SW}/FairCMakeModules/v1.0.0-local1/lib:\
${CVMFS_SW}/FairLogger/v1.9.0-local1/lib:\
${CVMFS_SW}/fmt/7.1.0-local1/lib:\
${CVMFS_SW}/simulation/v1.0-local1/lib:\
${CVMFS_SW}/GEANT3/v4-1-local1/lib:\
${CVMFS_SW}/GEANT3/v4-1-local1/lib64:\
${CVMFS_SW}/GEANT4_VMC/v6-1-p2-snd-local1/lib:\
${CVMFS_SW}/vgm/v5-0-snd-local1/lib:\
${CVMFS_SW}/GEANT4/v11.1.0-snd-local1/lib:\
${CVMFS_SW}/XercesC/v3.2.2-local1/lib:\
${CVMFS_SW}/VMC/v2-0-local1/lib:\
${CVMFS_SW}/generators/v1.0-local1/lib:\
${CVMFS_SW}/EvtGen/R01-06-00-ship-local1/lib:\
${CVMFS_SW}/PHOTOSPP/v3.61-local1/lib:\
${CVMFS_SW}/Tauolapp/v1.1.8-local1/lib:\
${CVMFS_SW}/HepMC3/3.3.0-local1/lib:\
${CVMFS_SW}/ROOT/v6-36-04-alice1-local1/lib:\
${CVMFS_SW}/XRootD/v5.7.3-local1/lib:\
${CVMFS_SW}/UUID/v2.27.1-local1/lib:\
${CVMFS_SW}/FFTW3/v3.3.9-local1/lib:\
${CVMFS_SW}/alibuild-recipe-tools/0.2.2-local1/lib:\
${CVMFS_SW}/protobuf/v3.12.3-local1/lib:\
${CVMFS_SW}/GSL/v2.8-local1/lib:\
${CVMFS_SW}/pythia6/v6.4.28-snd-local1/lib:\
${CVMFS_SW}/pythia/sndsw-pythia8309-local1/lib:\
${CVMFS_SW}/HepMC/v2.06.09-local1/lib:\
${CVMFS_SW}/CMake/v3.23.1-local1/lib:\
${CVMFS_SW}/lhapdf/lhapdf-6.5.3-snd-local1/lib:\
${CVMFS_SW}/Python-modules/1.0-local1/lib:\
${CVMFS_SW}/defaults-release/v1-local1/lib\
${LD_LIBRARY_PATH+:$LD_LIBRARY_PATH}"

# 4. ROOT Include Path for C++ Cling JIT compilation
export ROOT_INCLUDE_PATH="${USER_SNDSW_BUILD}/include:\
${USER_SNDSW_SRC}:\
${CVMFS_SW}/FairRoot/v19.0.0-local1/include:\
${CVMFS_SW}/FairMQ/v1.9.1-local1/include/fairmq:\
${CVMFS_SW}/asio/v1.19.1-local1/include:\
${CVMFS_SW}/FairLogger/v1.9.0-local1/include:\
${CVMFS_SW}/fmt/7.1.0-local1/include:\
${CVMFS_SW}/GEANT3/v4-1-local1/include/TGeant3:\
${CVMFS_SW}/GEANT4_VMC/v6-1-p2-snd-local1/include/g4root:\
${CVMFS_SW}/GEANT4_VMC/v6-1-p2-snd-local1/include/geant4vmc:\
${CVMFS_SW}/VMC/v2-0-local1/include/vmc:\
${CVMFS_SW}/GENIE/v3.2.0-local1/genie/inc:\
${CVMFS_SW}/GENIE/v3.2.0-local1/genie/src:\
${CVMFS_SW}/GEANT4/v11.1.0-snd-local1/include:\
${CVMFS_SW}/GEANT4/v11.1.0-snd-local1/include/Geant4:\
${CVMFS_SW}/pythia/sndsw-pythia8309-local1/include:\
${CVMFS_SW}/pythia/sndsw-pythia8309-local1/include/Pythia8:\
${CVMFS_SW}/GEANT4_VMC/v6-1-p2-snd-local1/include\
${ROOT_INCLUDE_PATH+:$ROOT_INCLUDE_PATH}"

# 5. Full Executable PATH
export PATH="${USER_SNDSW_BUILD}/bin:\
${CVMFS_SW}/CMake/v3.23.1-local1/bin:\
${CVMFS_SW}/ROOT/v6-36-04-alice1-local1/bin:\
${CVMFS_SW}/GENIE/v3.2.0-local1/bin:\
${CVMFS_SW}/FairRoot/v19.0.0-local1/bin:\
${CVMFS_SW}/Python-modules/1.0-local1/bin:\
${PATH}"

# 6. PYTHONPATH
export PYTHONPATH="${USER_SNDSW_BUILD}/python:\
${USER_SNDSW_BUILD}/shipLHC/scripts:\
${USER_SNDSW_BUILD}/geometry:\
${USER_SNDSW_SRC}/python:\
${USER_SNDSW_SRC}/shipLHC/scripts:\
${USER_SNDSW_SRC}/geometry:\
${ddfUtils}:\
${CVMFS_SW}/ROOT/v6-36-04-alice1-local1/lib:\
${CVMFS_SW}/XRootD/v5.7.3-local1/lib/python/site-packages:\
${HOME}/.local/lib/python3.9/site-packages:\
${CVMFS_SW}/Python-modules/latest/lib/python3.9/site-packages\
${PYTHONPATH+:$PYTHONPATH}"
