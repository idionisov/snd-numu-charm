# newP8v2: full νμ MC chain as one DAG (sim → MCEB → truth → digi → MinPE → tracking)

Regenerates the 1000 `nu14/volume_volTarget` partitions of the 2mmRangeCut GENIE sample with a real
first-25 ns MC event builder step. Each partition is a chain of six Condor jobs (DAG nodes); the
partitions run in parallel.

| Node | What it does | Output |
|---|---|---|
| `SIM_p` | Geant4 from the GENIE gst, Pythia8 decayer of the `sw-numucharm` build (`gconfig/DecayConfigPy8.C`, sndsw 34bad6a6e: all heavy hadrons and τ passed to Pythia8, no skip list) | `newP8v2/p/sndLHC.Genie-TGeant4.root`, geofile, params, gst, ghep |
| `MCEB_p` | `run_MCEventBuilder.py --saveFirst25nsOnly` | `newP8v2/p/sndLHC.Genie-TGeant4_MCEB.root` |
| `TRUTH_p` | `scripts/map_mctruth_to_mceb.py --transplant MCTrack`: `mctruth` built from the **raw** sim (before MCEB pruning), matched by `MCEventHeader.fEventId`; full MCTrack copied into `cbmsim;2`, MCEB points kept | same MCEB file, now with `mctruth` and `cbmsim;2` |
| `DIGI_p` | `run_digiSND.py` on the MCEB file | `newP8v2/p/sndLHC.Genie-TGeant4_MCEB_dig.root` |
| `MINPE_p` | `scripts/qdc_calib/redigitize_newp8_minpe.py` | `newP8v2_minpe/p/sndLHC.Genie-TGeant4_MCEB_digMinPE.root` (+ symlinks) |
| `TRACK_p` | `../dimuon_tracking/run_dimuon_tracking_partition.sh` (`config/TrackingParams.xml`, 5 ns DS window), charm skims, displays | `newP8v2_minpe/p/..._digMinPE_2MuTrks_truth*.root`, `event_displays/newP8v2_MCEB_minpe/` |

All data paths are under `/eos/user/i/idioniso/snd-numu-charm/`.

## Why the order and the MCTrack-only transplant
The Oct 2026 newP8 files were not time-windowed. The truth transplant wrote the raw `ScifiPoint` and
`MuFilterPoint` into `cbmsim;2` of the MCEB file, and digitization reads the latest cycle, so the
`_MCEB_dig` hits came from the full, un-windowed simulation (hit times up to 1e10+ ns).
Here only `MCTrack` is transplanted: it carries no hit times and keeps the original track indices that
the MCEB points refer to. `check_time_window.py` stops the MCEB, TRUTH and DIGI nodes if any event
spreads over more than 50 ns.

## Usage (lxplus)
```bash
cd /afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/newP8v2_dag
./submit_newP8v2_dag.sh -p 1 -n 5           # smoke test: 1 partition, 5 events
./submit_newP8v2_dag.sh -p 1-1000           # production
./submit_newP8v2_dag.sh -p 1-10 --dry-run   # only write newP8v2.dag
condor_q -dag -batch
./status_newP8v2.sh
```
Options (passed to `make_dag.sh`): `-p` range or list, `-a` args file, `-n` max events per partition,
`--force` (rerun stages whose outputs exist), `--skip-displays`.
Finished stages are skipped by `run_stage.sh` (their output exists), so resubmitting after failures,
or using the DAGMan rescue file, only reruns what is missing.

Single stage by hand: `./run_stage.sh <sim|mceb|truth|digi|minpe|track> <partition>`; set
`OUT_PATTERN`, `MINPE_PATTERN`, `DISP_PATTERN` (printf patterns with `%s`) to write elsewhere.

## Files
`run_stage.sh` (worker), `stage.sub` (generic submit file), `make_dag.sh`, `dagman.config`,
`submit_newP8v2_dag.sh`, `status_newP8v2.sh`, `check_time_window.py`, `sndswEnv.sh` (same as
`../dimuon_tracking`, `sw-numucharm` build), `args_nu14_volTarget_1000.txt`.
