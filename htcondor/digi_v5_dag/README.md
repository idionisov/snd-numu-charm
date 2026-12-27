# `digi_v5_dag`: 2022–2023 $\nu_\mu$ and $\nu_e$ Re-Simulation + v5 TI18 Digitization DAG

HTCondor DAGMan workflow copied and adapted from `../newP8v2_dag/` to produce newly re-simulated and re-digitized `2022_down` (2022–2023 setup, `-y 2022`) muon-neutrino (`nu14`) and electron-neutrino (`nu12`) MC using the `mufi-digi-tb23-ti18-v5` digitization model (`DigiTaskSND -cpp` with `SNDSW_MUFI_DIGI_PROFILE=ti18`).

The workflow **stops cleanly after digitization + MC truth attachment** (`SIM -> MCEB -> DIGI -> TRUTH`) so dimuon tracking can be re-tuned directly on the new digitized files without running `MinPE` or tracking yet.

## Pipeline Order (4 Stages per Partition)

1. `sim` (`run_simSND.py --Genie 4 -y 2022`): re-simulates GENIE `gst` inputs with the fixed `DecayConfigPy8.C` Pythia8 decayer -> `sndLHC.Genie-TGeant4.root`, `geofile_full.Genie-TGeant4.root`, `ship.params.Genie-TGeant4.root`.
2. `mceb` (`run_MCEventBuilder.py --saveFirst25nsOnly`): builds 25 ns common time-windowed event frames across SciFi and MuFilter while keeping `VisibleEnergyLoss` -> `sndLHC.Genie-TGeant4_MCEB.root` (verified with `check_time_window.py points --max-span 40`).
3. `digi` (`run_digiSND.py -cpp` with `SNDSW_MUFI_DIGI_PROFILE=ti18`): runs C++ `DigiTaskSND` with the tuned TI18 MuFilter + SciFi v5 digitization presets -> `sndLHC.Genie-TGeant4_MCEB_digCPP.root` (verified with `check_time_window.py digis --max-span 40`).
4. `truth` (`scripts/map_mctruth_to_mceb.py --transplant MCTrack -f`): attaches full `MCTrack` ancestry into `cbmsim;2` and writes the flat `mctruth` tree directly inside `sndLHC.Genie-TGeant4_MCEB_digCPP.root` (preserving `Digi_MuFilterHits`, `Digi_ScifiHits`, `Cluster_Scifi`, and `*2MCPoints`, since `run_digiSND.py -cpp` creates a fresh sink file and therefore must run *before* `truth`).

## Output Directories on EOS

- `nu14`: `/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu14/<partition>/`
- `nu12`: `/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu12/<partition>/`

Final output per partition (`1..1000`): `sndLHC.Genie-TGeant4_MCEB_digCPP.root`.

## Prerequisite on `lxplus` (Build `sw-mufi-digi-v5`)

HTCondor workers mount CERN AFS (`MY.JobRequiresAFS = True`) and run `sndswEnv.sh` expecting branch `mufi-digi-tb23-ti18-v5` installed under `/afs/cern.ch/user/i/idioniso/snd_master/sw-mufi-digi-v5`. Before submitting on `lxplus`, run once:

```bash
bash /afs/cern.ch/user/i/idioniso/snd_master/sndsw-mufi-digi-v5-build.sh
```

`sndswEnv.sh` strictly verifies that `geometry/mufi_digi_params_ti18_v5.json`, `geometry/scifi_digi_params_ti18_v5.json`, and `geometry/mufi_digi_v5_presets.py` are present in the selected build and fails fast otherwise.

## Usage on `lxplus`

```bash
cd /afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/digi_v5_dag

# 1. Dry-run DAG generation check (both nu14 and nu12, 1000 partitions each)
./submit_digi_v5_dag.sh --dry-run

# 2. Optional 1-partition / 5-event test submission per flavour
./submit_digi_v5_dag.sh -s nu14 -p 1 -n 5
./submit_digi_v5_dag.sh -s nu12 -p 1 -n 5

# 3. Full submission (both nu14 and nu12, all 1000 partitions each = 4000 DAG nodes each)
./submit_digi_v5_dag.sh

# Monitor
condor_q -dag -batch
./status_digi_v5.sh both
```
