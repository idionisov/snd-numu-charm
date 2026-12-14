# Stage 5 (MinPE): Dimuon Track Reconstruction & Skimming on newP8_minpe

This is the same pipeline as [`../dimuon_tracking`](../dimuon_tracking/README.md), run on the MinPE MuFilter redigitization (`newP8_minpe`). Tracking uses the `dimuon_DS` case of `config/TrackingParams.xml`. A 200-trial Optuna study on MinPE hits in Dec 2026 (`dimuon_hough_minpe_v3`) found no better settings than these.

The worker script is shared: jobs run `../dimuon_tracking/run_dimuon_tracking_partition.sh`, which takes all input and output paths as arguments. Changes to that script affect both pipelines.

## Per partition
- **Input:** `newP8_minpe/<p>/sndLHC.Genie-TGeant4_MCEB_digMinPE.root`, which holds `cbmsim` and `mctruth`. The geofile is the partition-local symlink.
- **Outputs, in `newP8_minpe/<p>/`:**
  - `sndLHC.Genie-TGeant4_MCEB_digMinPE_2MuTrks_truth.root`, with `Reco_MuonTracks` and `mctruth`
  - `sndLHC.Genie-TGeant4_MCEB_digMinPE_2MuTrks_truth_charmDimuonDirect.root`
  - `sndLHC.Genie-TGeant4_MCEB_digMinPE_2MuTrks_truth_charmDimuonIndirect.root`
- **Event displays:** `event_displays/newP8_MCEB_minpe/partitions/{direct,indirect}/displays_part<p>.root`

## Files
- `dimuon_tracking_minpe.sub`: the submit file. It uses plain defaults, which the wrapper overrides with `condor_submit -append`.
- `submit_dimuon_tracking_minpe.sh`: the submission wrapper. Options are `-p`, `-f`, `--no-force`, `--two-tracks-only`, `--skip-displays` and `--dry-run`. It overwrites outputs by default.
- `status_dimuon_tracking_minpe.sh`: counts the outputs on EOS and shows `condor_q`.
- `verify_dimuon_tracking_minpe_outputs.py`: checks `Reco_MuonTracks`, `mctruth` and the skims for each partition.
- `sndswEnv.sh`, `args_nu14_volTarget_1000.txt`: the same as in `../dimuon_tracking`.

## Usage (from lxplus)
```bash
cd /afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/dimuon_tracking_minpe
./submit_dimuon_tracking_minpe.sh -p 1-10 --dry-run   # check the command
./submit_dimuon_tracking_minpe.sh                     # all 1000 partitions
./status_dimuon_tracking_minpe.sh
python3 verify_dimuon_tracking_minpe_outputs.py -p 1-1000 -j 8
```

Test a single partition locally, writing to a scratch directory:
```bash
../dimuon_tracking/run_dimuon_tracking_partition.sh 1 \
  /eos/user/i/idioniso/snd-numu-charm/data/newP8_minpe/%s/sndLHC.Genie-TGeant4_MCEB_digMinPE.root \
  /tmp/test/%s/sndLHC.Genie-TGeant4_MCEB_digMinPE_2MuTrks_truth.root \
  /tmp/test/disp/displays_part%s.root all
```
