# `digi_v5_post_dag`: Tracking -> Prefilter -> Parquet & XGBoost Pipeline for `digi_v5`

Processes all three v5-digitized 2022 samples (`nu14` parts 1–1000, `nu12` parts 1–1000, `digi_v5_signals` parts 1–256) using the `sw-numucharm` `dimuon_DS` tracker and `essentials` prefilter, followed by `extract_parquet.py` and `train_bdt_joint.py`.

## Usage on `lxplus`

```bash
cd /afs/cern.ch/work/i/idioniso/snd-numu-charm/htcondor/digi_v5_post_dag

# 1. Dry-run DAG check
./submit_digi_v5_post_dag.sh --dry-run

# 2. Submit all three samples (nu14, nu12, signals) with config/TrackingParams.xml
#    (Runs TRACK [microcentury, 50 min timeout] -> PREFILTER essentials [espresso])
./submit_digi_v5_post_dag.sh

# Or run dimuon tracking ONLY without prefilter:
./submit_digi_v5_post_dag.sh --track-only

# Or test a separate Pareto TrackingParams XML under an isolated tag:
./submit_digi_v5_post_dag.sh --tag trial162 --par ../../config/TrackingParams_mid_balanced_trial162.xml

# 3. After DAG completion, extract Parquet and run LightGBM (or xgboost / both) + SciFi-radius tuning:
./extract_and_train_digi_v5.sh default lightgbm
```
