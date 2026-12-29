# Forced $\nu_\mu / \bar\nu_\mu$ CC Charm-Dimuon DS-Acceptance Signal DAG (v5 TI18)

Generates pure signal events in `/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_signals/<part>/` matching the official `digi_v5_2022_nu14` setup (`-y 2022`, `2mmRangeCut`, `FTFP_BERT_HP_EMZ`, `MCEventBuilder --saveFirst25nsOnly`, `run_digiSND.py -cpp`, `SNDSW_MUFI_DIGI_PROFILE=ti18`).

## Physics Generation & Filtering
1. **GENIE (`sim`):** `gevgen_fnal --event-generator-list Charm --tune SNDG18_02a_01_000` samples $\nu_\mu/\bar\nu_\mu$ (`14,-14`) from the FLUKA downward 13 TeV flux (`SND_neutrinos_13TeV_down_19p95M_z481p22m_gsimple.root`) over `+volTarget` using cached shared assets in `/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_signals/_genie_assets/`.
2. **Geant4 + Forced Muonic Charm (`sim`):** Runs `run_simSND.py --Genie 4 -y 2022` with isolated `CONFIG_DIR` containing `gconfig/DecayConfigPy8.C`, which configures `TPythia8Decayer::fPythia8` prior to `decayer->Init()` to force `<pid>:onMode = off` and `<pid>:onIfAny = 13 -13` on all 7 primary charm states (`411, 421, 431, 4122, 4132, 4232, 4332` and antiparticles). Unbiased `sndsw-fork` is left untouched.
   - **ML Weighting Note:** Forcing `onIfAny = 13 -13` equalizes `BR(charm -> mu X) = 1.0` across species (`D+` ~16.6%, `D0` ~6.6%, `D_s+` ~7.5%, `Lambda_c+` ~4.5% naturally). Per-species kinematics, energies, and vertices match unbiased `digi_v5_2022_nu14`; if combining with absolute charm cross-sections, reweight by `BR_natural(charm_pdg)`.
3. **MCEB + v5 Digi (`mceb`, `digi`):** Standard 25 ns event builder window + `run_digiSND.py -cpp` (`ti18` v5 preset).
4. **Truth & Strict Signal Filter (`truth`):** `map_mctruth_to_mceb.py --transplant MCTrack` followed by `scripts/filter_ds_dimuon_signals.py`, keeping **only** events passing:
   - `is_cc == 1`, `has_charm == 1`, `charm_has_direct_muon == 1`, `is_direct_charm_decay == 1`
   - `dimuon_in_ds_acceptance == 1` and `is_opposite_sign == 1`
   - Both `primary_lepton_track_id` ($\mu_1$) and `mu2_track_id` ($\mu_2$) cross $\ge 3$ unique horizontal DS planes (`bar < 60`) AND $\ge 3$ unique vertical DS planes (`bar >= 60`) in `MuFilterPoint`.
   - `mctruth.entry` is re-indexed `0..N_kept-1`; `EventHeader` (`RunId = <part>`, `EventNumber = <event_idx>`) is preserved alongside `MCTrack`, `BranchList`, `TimeBasedBranchList`, `FileHeader`, and `cbmout`.
   - Clean final outputs sit in `<OUT_BASE>/<part>/` (`sndLHC.Genie-TGeant4_MCEB_digCPP.root`, `geofile_full.Genie-TGeant4.root`, `ship.params.Genie-TGeant4.root`), while intermediate `_work/<part>/` files are removed after successful upload (`CLEAN_WORK=1`).

## Scaling on `lxplus`
Pull the standalone `digi-v5-signals` branch into a clean AFS clone or worktree (so HTCondor workers can read `REPO_DIR` without touching your working `mufi-digi-test` tree):
```bash
git clone -b digi-v5-signals git@github.com:idionisov/snd-numu-charm.git /afs/cern.ch/work/i/idioniso/snd-numu-charm-signals
cd /afs/cern.ch/work/i/idioniso/snd-numu-charm-signals/htcondor/digi_v5_signals_dag
./submit_digi_v5_signals_dag.sh --dry-run
./submit_digi_v5_signals_dag.sh
./status_digi_v5_signals.sh
```
Default `args_signals_250.txt` schedules partitions `7`–`256` (250 partitions x 100 events -> `~16k` pure DS-dimuon charm signals at the measured ~64.4% acceptance; ~1.6h CPU/partition in `SIM` under `+JobFlavour = "workday"`), preserving starter partitions `1`–`6`. Pass `--args custom.txt` when launching additional waves.
