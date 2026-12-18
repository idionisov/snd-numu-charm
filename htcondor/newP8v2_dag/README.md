# Full νμ MC chain as one DAG (sim → MCEB → truth → digi → MinPE → tracking)

Rebuilds the 1000 `nu14/volume_volTarget` partitions of the 2mmRangeCut GENIE sample with a real
first-25 ns MC event builder step. Each partition is a chain of six Condor jobs (DAG nodes); the
partitions run in parallel. Samples (`--sample`):

| Sample | SIM node | Outputs (under `/eos/user/i/idioniso/snd-numu-charm/`) |
|---|---|---|
| `newP8v2` (default) | re-simulates the GENIE gst with the `sw-numucharm` Pythia8 decayer | `data/newP8v2`, `data/newP8v2_minpe`, `event_displays/newP8v2_MCEB_minpe` |
| `nu14_official` | links the official central simulation in `/eos/experiment/sndlhc/MonteCarlo/Neutrinos/Genie/2mmRangeCut/sndlhc_15000fb-1_2022_down/nu14/volume_volTarget/<p>` | `data/sndlhc_15000fb-1_2022_down_nu14_volume_volTarget{,_minpe}`, `event_displays/sndlhc_15000fb-1_2022_down_nu14_volume_volTarget_MCEB_minpe` |
| `nu12_official` | the same for the official ν_e simulation (`.../2022_down/nu12/volume_volTarget/<p>`, partitions 1-1000): a background sample | `data/sndlhc_15000fb-1_2022_down_nu12_volume_volTarget{,_minpe}`, `event_displays/sndlhc_15000fb-1_2022_down_nu12_volume_volTarget_MCEB_minpe` |
| `nu14_official_2024`, `nu12_official_2024` | the 2024_up productions (`.../sndlhc_15000fb-1_2024_up/nu1X/volume_volTarget/<p>`, partitions 1-1000); MinPE with `--year 2024` | `data/sndlhc_15000fb-1_2024_up_nu1X_volume_volTarget{,_minpe}`, `event_displays/sndlhc_15000fb-1_2024_up_nu1X_volume_volTarget_MCEB_minpe` |
| `pmu2022`, `pmu2024`, `pmu2025` | the official passing-muon (FLUKA) productions `MuonBackground/muons_down/2mmRangecut/2022_pp`, `muons_up/2024_pp/2mmRangeCut`, `muons_horizontal/2025_pp/2mmRangeCut`: one large simulation each, processed in chunks (see below) | `data/pmu_2022_down{,_minpe}`, `data/pmu_2024_up{,_minpe}`, `data/pmu_2025_horizontal{,_minpe}` |
| `nu1X_official_2025_120urad`, `nu1X_official_2025_160urad` | the 2025 productions (`.../2025/sndlhc_15000fb-1_2025_{120,160}urad/nu1X/volume_volTarget/<p>`, partitions 1-1000); MinPE with `--year 2025` | `data/sndlhc_15000fb-1_2025_{120,160}urad_nu1X_volume_volTarget{,_minpe}`, `event_displays/..._MCEB_minpe` |

All later nodes are identical for both samples. The table below uses the newP8v2 paths.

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
spreads over more than 40 ns (25 ns window on SiPM arrival time, plus light propagation and digi
smearing; the old newP8 files reached 1e10 ns). This needs the sndsw `MCEventBuilder` fix on the
`snd-numu-charm` branch (Dec 2026): before it, SciFi and MuFilter 25 ns windows were paired by order,
so ~0.5% of events mixed hits from different windows (spreads of 35-62 ns, also in the official files).

## Usage (lxplus)
```bash
cd /afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/newP8v2_dag
./submit_newP8v2_dag.sh -p 1 -n 5           # smoke test: 1 partition, 5 events
./submit_newP8v2_dag.sh -p 1-1000           # production
./submit_newP8v2_dag.sh -p 1-10 --dry-run   # only write newP8v2.dag
./submit_newP8v2_dag.sh --sample nu14_official -p 1   # official sim, one partition
./submit_newP8v2_dag.sh --sample nu14_official        # official sim, all partitions
./submit_newP8v2_dag.sh --sample nu12_official        # official nu_e sim, all partitions (separate DAG)
./submit_newP8v2_dag.sh --sample nu14_official_2024   # 2024_up productions, one DAG each
./submit_newP8v2_dag.sh --sample nu12_official_2024
./submit_newP8v2_dag.sh --sample nu14_official_2025_120urad   # and nu12_..., and _160urad
condor_q -dag -batch
./status_newP8v2.sh <sample>
```
Options (passed to `make_dag.sh`): `--sample`, `-p` range or list, `-a` args file, `-n` max events per
partition (newP8v2 only), `--force` (rerun stages whose outputs exist), `--skip-displays`.
The DAG of each sample is `<sample>.dag` (DAGMan batch name = sample); they can run at the same time.
The official 2022_down production covers the 2022-2023 running (README: year 2022); there is no separate 2023 sample.

Passing muons (`pmu*`): each production is a single simulation file (2-4.6 GB), so it is split into
chunks of `--chunk-events` raw events (default 10000); partition `p` of the DAG is chunk `p`, and the
chunk count follows from the number of raw events (hard-coded in `make_dag.sh`). SIM links the full
simulation and geofile into every chunk directory (`sndLHC.Ntuple-TGeant4.root`), MCEB reads only entries
`[(p-1)*N, p*N)` of it in place (`run_MCEventBuilder.py -i -n`), and TRUTH matches the chunk's events
in the full file by event ID; everything after works on the chunk alone. The mctruth tree carries
`mc_weight = MCTrack[0].GetWeight() * pot_scale / sim_pp`, the expected events per 1 fb^-1:
x 8e5 for 2022 (`config/mctruth_pmu2022_config.yaml`, 100e6 pp) and x 1.6e6 for 2024 and 2025
(`config/mctruth_pmu_50e6pp_config.yaml`, 50e6 pp). Scale by the luminosity in fb^-1.

MinPE and the year: the 2024 and 2025 samples are redigitized with `--year 2024` / `--year 2025`, which keeps the third Veto plane
(det_id 12000-12006; MinPE drops it for year < 2024). The response stays the TI18 2022 one for all samples
(front end `conf_221026_`, run 4958-5408 k-factors); Veto plane 2 has no 2022 calibration, so its channels
get the median k of Veto planes 0-1 and the nominal front end.
Finished stages are skipped by `run_stage.sh` (their output exists), so running the same submit
command again after failures only reruns what is missing (old DAGMan files of that DAG are removed first).

Single stage by hand: `./run_stage.sh <sim|mceb|truth|digi|minpe|track> <partition>`; set
`OUT_PATTERN`, `MINPE_PATTERN`, `DISP_PATTERN` (printf patterns with `%s`) to write elsewhere.

## Files
`run_stage.sh` (worker), `stage.sub` (generic submit file), `make_dag.sh`, `dagman.config`,
`submit_newP8v2_dag.sh`, `status_newP8v2.sh`, `check_time_window.py`, `sndswEnv.sh` (same as
`../dimuon_tracking`, `sw-numucharm` build), `args_nu14_volTarget_1000.txt`.
