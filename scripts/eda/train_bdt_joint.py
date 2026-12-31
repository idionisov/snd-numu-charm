#!/usr/bin/env python3
"""
scripts/eda/train_bdt_joint.py
------------------------------
Nested Group-Stratified Cross-Validation & SciFi Proximity-Radius Tuning for
Charm Dimuon Classification (XGBoost / LightGBM) on SND@LHC features.

Key design choices:
  1. Uses Partition-grouped StratifiedGroupKFold (`group = f"{category}_{partition}"`)
     so events from the same ROOT partition never leak between train and test.
  2. Supports `nu14` direct-charm signal (`is_signal=1`) vs `nu14` backgrounds
     (`indirect_fake`, `genie_bkg`) + `nu12_bkg` (ALL electron-neutrino events
     treated strictly as background) + train-only `forced_sig` augmentation
     with natural Pythia8 charm->mu branching-ratio weights + optional `pmu2022`.
  3. Sweeps SciFi track-proximity radius R in {1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0} cm
     (plus optional `multiscale` radial shells) so the distance around extrapolated
     2D XZ/YZ DS tracks is tuned directly for OOF AP & combined Asimov Z.
  4. Compares `clean_raw` (pure 2D XZ/YZ, permutation-invariant, no fake 3D) against
     `transformed` (log1p heavy-tail binning + scale-invariant density/US ratios +
     target-relative crossing Z), and benchmarks against `legacy` columns if present.
  5. Outputs OOF/PMU parquet predictions compatible with `plot_bdt_scores.py` and
     `plot_bdt_threshold_scan.py`, plus `ddfUtils.mpl_styling` validation plots.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_DDFUTILS = os.environ.get("ddfUtils", "/afs/cern.ch/user/i/idioniso/ddfUtils")
if os.path.isdir(_DDFUTILS) and _DDFUTILS not in sys.path:
    sys.path.insert(0, _DDFUTILS)

try:
    import ddfUtils.mpl_styling as dms
    HAS_DMS = True
except Exception:
    HAS_DMS = False

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

RADIUS_VALUES_CM = {
    "1cm": 1.0,
    "1p5cm": 1.5,
    "2cm": 2.0,
    "2p5cm": 2.5,
    "3cm": 3.0,
    "4cm": 4.0,
    "5cm": 5.0,
}

LEGACY_BAD_PREFIXES = ("trk0_", "trk1_")
LEGACY_BAD_EXACT = {
    "tracks_opening_angle",
    "tracks_sep_first",
    "tracks_sep_last",
    "tracks_max_sep",
}
NON_FEATURE_COLS = {
    "category",
    "is_signal",
    "mc_weight",
    "n_reco_tracks",
    "partition",
    "mc_entry",
}
ALL_RADIUS_TAGS = tuple(RADIUS_VALUES_CM.keys())


def asimov_z(s: float, b: float) -> float:
    """Compute exact Asimov discovery significance sqrt(2*((s+b)*ln(1+s/b)-s))."""
    if s <= 0.0 or b <= 0.0:
        return 0.0
    val = 2.0 * ((s + b) * math.log1p(s / b) - s)
    return math.sqrt(max(0.0, val))


def is_multi_radius_col(col: str) -> Optional[str]:
    """Return radius tag if column belongs to a specific R tag in the grid."""
    for tag in ALL_RADIUS_TAGS:
        if col.endswith(f"_{tag}") or col.endswith(f"pm{tag}") or col.endswith(f"far{tag}") or col.endswith(f"iso{tag}"):
            return tag
    return None


def _safe_log1p(arr: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(arr.astype(np.float64), 0.0, None))


def build_feature_matrix(
    df: pd.DataFrame,
    radius_tag: str = "3cm",
    mode: str = "transformed",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Construct ML feature matrix from extracted parquet columns.

    Modes:
      - 'clean_raw': all non-legacy, non-metadata features matching `radius_tag`
                     (or global SciFi + pm2cm fallback on legacy parquets).
      - 'transformed': `clean_raw` + log1p heavy-tail stabilizing transforms +
                       target-relative z_cross + scale-invariant density fraction +
                       dropping collinear plane QDC redundancies when fractions exist.
      - 'multiscale': replaces single-radius columns with non-overlapping radial shells
                      around the extrapolated 2D tracks (`0-1`, `1-2`, `2-3`, `3-5`, `>5 cm`).
      - 'legacy': keeps all numerical non-metadata features as-is (for baseline check).
    """
    cols = list(df.columns)
    has_grid = f"scifi_dens_pm{radius_tag}" in cols or any(c.startswith("scifi_dens_pm") for c in cols)

    if mode == "legacy":
        feat_cols = [
            c for c in cols
            if c not in NON_FEATURE_COLS
            and not c.endswith("_sndsw")
            and pd.api.types.is_numeric_dtype(df[c])
            and (is_multi_radius_col(c) in (None, radius_tag))
        ]
        return df[feat_cols].copy(), feat_cols

    # Filter out legacy trk0/trk1, fake-3D columns, and metadata
    base_cols: List[str] = []
    for c in cols:
        if c in NON_FEATURE_COLS or c.endswith("_sndsw"):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if c in LEGACY_BAD_EXACT or c.startswith(LEGACY_BAD_PREFIXES):
            continue
        r_tag = is_multi_radius_col(c)
        if mode == "multiscale":
            if r_tag is not None:
                continue
        elif has_grid:
            # When using the radius grid, exclude legacy duplicated pm2cm hit-count columns
            # (already represented via n_scifi_*_hits_pm2cm / n_scifi_*_hits_pm{radius_tag})
            if r_tag is not None and r_tag != radius_tag:
                continue
            if radius_tag != "2cm" and (
                c in ("n_scifi_v_hits_pm2cm", "n_scifi_h_hits_pm2cm", "n_scifi_all_hits_pm2cm")
            ):
                continue
        base_cols.append(c)

    X = df[base_cols].copy()

    if mode == "multiscale":
        required_shells = ("1cm", "2cm", "3cm", "5cm")
        if all(f"scifi_dens_pm{t}" in cols for t in required_shells):
            X["scifi_dens_shell_0_1cm"] = df["scifi_dens_pm1cm"]
            X["scifi_dens_shell_1_2cm"] = np.clip(df["scifi_dens_pm2cm"] - df["scifi_dens_pm1cm"], 0.0, None)
            X["scifi_dens_shell_2_3cm"] = np.clip(df["scifi_dens_pm3cm"] - df["scifi_dens_pm2cm"], 0.0, None)
            X["scifi_dens_shell_3_5cm"] = np.clip(df["scifi_dens_pm5cm"] - df["scifi_dens_pm3cm"], 0.0, None)
            X["scifi_dens_shell_gt5cm"] = df["scifi_dens_far5cm"]
            X["scifi_dens_iso_1cm"] = df["scifi_dens_iso1cm"]
            X["scifi_dens_iso_3cm"] = df["scifi_dens_iso3cm"]
            X["scifi_dens_iso_5cm"] = df["scifi_dens_iso5cm"]
            X["scifi_hits_shell_0_1cm"] = df["n_scifi_all_hits_pm1cm"]
            X["scifi_hits_shell_1_3cm"] = np.clip(df["n_scifi_all_hits_pm3cm"] - df["n_scifi_all_hits_pm1cm"], 0, None)
            X["scifi_hits_shell_3_5cm"] = np.clip(df["n_scifi_all_hits_pm5cm"] - df["n_scifi_all_hits_pm3cm"], 0, None)
        mode_apply_transform = True
    else:
        mode_apply_transform = (mode == "transformed")

    if mode_apply_transform:
        # Heavy-tail compression helps histogrammed tree quantile splits across orders of magnitude
        for c in (
            "us_total_qdc",
            "n_scifi_hits",
            "n_ds_hits",
            "us_n_hits",
            "scifi_dens_weight_sum",
            "scifi_dens_mean",
        ):
            if c in X.columns:
                X[f"log1p_{c}"] = _safe_log1p(X[c].to_numpy())

        if f"scifi_dens_pm{radius_tag}" in X.columns:
            pm = X[f"scifi_dens_pm{radius_tag}"].to_numpy()
            far = X[f"scifi_dens_far{radius_tag}"].to_numpy()
            it = X[f"scifi_dens_intime_pm{radius_tag}"].to_numpy()
            X[f"log1p_scifi_dens_pm{radius_tag}"] = _safe_log1p(pm)
            X[f"log1p_scifi_dens_far{radius_tag}"] = _safe_log1p(far)
            X[f"scifi_dens_intime_share_{radius_tag}"] = np.where(pm > 0.0, it / np.where(pm > 0.0, pm, 1.0), 0.0)
            X[f"scifi_dens_far_over_near_{radius_tag}"] = far / np.maximum(pm, 1.0)

        # Target-center shifted crossing Z and log1p(|z_cross_xz - z_cross_yz|)
        for col, name in (
            ("trk_xz_z_cross", "trk_xz_z_cross_rel_tgt"),
            ("trk_yz_z_cross", "trk_yz_z_cross_rel_tgt"),
            ("trk_z_cross_mean", "trk_z_cross_rel_tgt"),
        ):
            if col in X.columns:
                X[name] = X[col] - 325.0
        if "trk_delta_z_cross" in X.columns:
            X["log1p_trk_delta_z_cross"] = _safe_log1p(np.nan_to_num(X["trk_delta_z_cross"].to_numpy(), nan=5000.0))

    return X, list(X.columns)


def make_cv_splitter(groups: Optional[np.ndarray], n_splits: int, y: np.ndarray):
    """Use StratifiedGroupKFold if enough unique groups per class exist, else StratifiedKFold."""
    if groups is not None and len(np.unique(groups)) >= n_splits * 2:
        pos_groups = len(np.unique(groups[y == 1]))
        neg_groups = len(np.unique(groups[y == 0]))
        if pos_groups >= n_splits and neg_groups >= n_splits:
            return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42), True
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42), False


def build_estimator(model_name: str, params: Dict[str, Any], seed: int = 42, n_jobs: int = 4):
    """Instantiate XGBoost or LightGBM binary classifier with clean defaults."""
    if model_name == "xgboost":
        import xgboost as xgb
        cfg = {
            "n_estimators": 400,
            "learning_rate": 0.04,
            "max_depth": 4,
            "min_child_weight": 5.0,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbosity": 0,
        }
        cfg.update(params)
        return xgb.XGBClassifier(**cfg)
    elif model_name == "lightgbm":
        import lightgbm as lgb
        cfg = {
            "n_estimators": 500,
            "learning_rate": 0.025,
            "max_depth": 3,
            "num_leaves": 8,
            "min_child_samples": 35,
            "min_child_weight": 15.0,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.70,
            "reg_alpha": 1.0,
            "reg_lambda": 15.0,
            "importance_type": "gain",
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        cfg.update(params)
        if int(cfg.get("max_depth", -1)) > 0:
            cfg["num_leaves"] = min(int(cfg.get("num_leaves", 8)), 2 ** int(cfg["max_depth"]))
        return lgb.LGBMClassifier(**cfg)
    raise ValueError(f"Unsupported model: {model_name}")


def sample_hyperparams(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 750),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.5, 40.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-3, 5.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 250, 750),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "num_leaves": trial.suggest_int("num_leaves", 4, 24),
        "min_child_samples": trial.suggest_int("min_child_samples", 15, 60),
        "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 35.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 30.0, log=True),
    }


def compute_physics_weights(
    df: pd.DataFrame,
    lumi_fb: float,
    nu14_lumi_fb: float,
    nu12_lumi_fb: float,
) -> np.ndarray:
    """Compute per-event expected counts at `lumi_fb` for natural neutrino categories."""
    cat = df["category"].astype(str).to_numpy()
    w = df["mc_weight"].to_numpy(dtype=np.float64).copy()
    scale = np.zeros_like(w)
    is_nu12 = (cat == "nu12_bkg")
    is_nu14 = np.isin(cat, ["signal", "indirect_fake", "genie_bkg", "genie_inclusive"])
    scale[is_nu14] = lumi_fb / max(nu14_lumi_fb, 1e-12)
    scale[is_nu12] = lumi_fb / max(nu12_lumi_fb, 1e-12)
    return w * scale


def scan_thresholds(
    y: np.ndarray,
    oof: np.ndarray,
    phys_w: np.ndarray,
    pmu_scores: Optional[np.ndarray] = None,
    pmu_phys_w: Optional[np.ndarray] = None,
    min_bkg_mc: int = 1,
) -> pd.DataFrame:
    """Scan BDT score thresholds and compute expected yields and Asimov Z."""
    rows = []
    thresholds = np.unique(np.concatenate([
        np.linspace(0.05, 0.90, 86),
        np.linspace(0.905, 0.999, 95),
    ]))
    sig_mask = (y == 1) & (phys_w > 0)
    bkg_mask = (y == 0) & (phys_w > 0)
    avg_bkg_w = float(phys_w[bkg_mask].mean()) if bkg_mask.any() else 0.0
    pmu_tot_mc = len(pmu_scores) if pmu_scores is not None else 0

    for thr in thresholds:
        keep_sig = sig_mask & (oof >= thr)
        keep_bkg = bkg_mask & (oof >= thr)
        k_sig = int(keep_sig.sum())
        k_bkg = int(keep_bkg.sum())
        s = float(phys_w[keep_sig].sum())
        s_err = float(np.sqrt(np.sum(phys_w[keep_sig] ** 2)))
        b_nu = float(phys_w[keep_bkg].sum())
        b_nu_err = float(np.sqrt(np.sum(phys_w[keep_bkg] ** 2)))
        # Guard against zero-MC background collapse by flooring expected nu bkg to min_bkg_mc * avg_w
        b_nu_safe = max(b_nu, min_bkg_mc * avg_bkg_w) if avg_bkg_w > 0 else b_nu

        b_pmu = 0.0
        b_pmu_err = 0.0
        k_pmu = 0
        if pmu_scores is not None and pmu_phys_w is not None and pmu_tot_mc > 0:
            kp = pmu_scores >= thr
            k_pmu = int(kp.sum())
            b_pmu = float(pmu_phys_w[kp].sum())
            b_pmu_err = float(np.sqrt(np.sum(pmu_phys_w[kp] ** 2)))

        z_nu = asimov_z(s, b_nu_safe)
        z_tot = asimov_z(s, b_nu_safe + b_pmu)
        rows.append({
            "threshold": float(thr),
            "k_sig": k_sig,
            "k_bkg": k_bkg,
            "k_pmu": k_pmu,
            "s_exp": s,
            "s_err": s_err,
            "b_nu": b_nu,
            "b_nu_safe": b_nu_safe,
            "b_nu_err": b_nu_err,
            "b_pmu": b_pmu,
            "b_pmu_err": b_pmu_err,
            "z_nu": z_nu,
            "z_tot": z_tot,
        })
    return pd.DataFrame(rows)


def evaluate_config(
    df_all: pd.DataFrame,
    df_pmu: Optional[pd.DataFrame],
    radius_tag: str,
    mode: str,
    model_name: str,
    n_folds: int,
    n_inner_folds: int,
    n_trials: int,
    lumi_fb: float,
    nu14_lumi_fb: float,
    nu12_lumi_fb: float,
    forced_sig_train_scale: float,
    n_jobs: int,
    min_bkg_mc: int = 1,
) -> Dict[str, Any]:
    """Run (nested) Group-Stratified CV for one (model, radius_tag, mode) point."""
    cat = df_all["category"].astype(str).to_numpy()
    is_forced = (cat == "forced_sig")
    nat_mask = ~is_forced

    df_nat = df_all[nat_mask].reset_index(drop=True)
    df_fs = df_all[is_forced].reset_index(drop=True)

    X_nat, feat_cols = build_feature_matrix(df_nat, radius_tag=radius_tag, mode=mode)
    y_nat = df_nat["is_signal"].to_numpy(dtype=int)
    w_phys_nat = compute_physics_weights(df_nat, lumi_fb=lumi_fb, nu14_lumi_fb=nu14_lumi_fb, nu12_lumi_fb=nu12_lumi_fb)

    # Balanced training weights for natural events (scale neutrino bkg vs signal gently, keep BR weights inside forced_sig)
    groups_nat = (df_nat["category"].astype(str) + "_p" + df_nat["partition"].astype(str)).to_numpy()
    splitter, used_group_cv = make_cv_splitter(groups_nat, n_folds, y_nat)

    if len(df_fs) > 0:
        X_fs, _ = build_feature_matrix(df_fs, radius_tag=radius_tag, mode=mode)
        X_fs = X_fs[feat_cols]
        y_fs = np.ones(len(df_fs), dtype=int)
        w_fs_raw = df_fs["mc_weight"].to_numpy(dtype=np.float64)
        # Rebalance forced signal relative to real signal/background without distorting internal BR proportions
        fs_mean_w = float(np.mean(w_fs_raw)) if len(w_fs_raw) > 0 else 1.0
        w_fs_train = (w_fs_raw / max(fs_mean_w, 1e-12)) * forced_sig_train_scale
    else:
        X_fs, y_fs, w_fs_train = None, None, None

    X_pmu, pmu_phys_w = None, None
    if df_pmu is not None and len(df_pmu) > 0:
        X_pmu, _ = build_feature_matrix(df_pmu, radius_tag=radius_tag, mode=mode)
        X_pmu = X_pmu[feat_cols]
        pmu_phys_w = df_pmu["mc_weight"].to_numpy(dtype=np.float64) * lumi_fb

    oof_preds = np.zeros(len(df_nat), dtype=np.float64)
    pmu_fold_preds = np.zeros((n_folds, len(df_pmu)), dtype=np.float64) if X_pmu is not None else None
    gain_accum = np.zeros(len(feat_cols), dtype=np.float64)
    best_params_list = []
    fold_models = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splitter.split(X_nat, y_nat, groups_nat)):
        X_tr, y_tr = X_nat.iloc[tr_idx].copy(), y_nat[tr_idx].copy()
        X_te, y_te = X_nat.iloc[te_idx], y_nat[te_idx]
        w_tr = np.ones(len(tr_idx), dtype=np.float64)
        grp_tr = groups_nat[tr_idx]

        # Normalize sample weights to unit mean so tree Hessian regularization (min_child_weight)
        # operates at physical event-count scale regardless of lumi_fb.
        w_tr = w_phys_nat[tr_idx].copy()
        if w_tr.sum() > 0:
            w_tr /= np.mean(w_tr)
            sig_sum = float(w_tr[y_tr == 1].sum())
            bkg_sum = float(w_tr[y_tr == 0].sum())
            if sig_sum > 0 and bkg_sum > 0:
                w_tr[y_tr == 1] *= (bkg_sum / sig_sum) * 0.25
        else:
            w_tr = np.ones(len(tr_idx), dtype=np.float64)

        if X_fs is not None:
            X_tr_aug = pd.concat([X_tr, X_fs], axis=0, ignore_index=True)
            y_tr_aug = np.concatenate([y_tr, y_fs])
            sig_mean_w = float(np.mean(w_tr[y_tr == 1])) if (y_tr == 1).any() else 1.0
            w_tr_aug = np.concatenate([w_tr, w_fs_train * sig_mean_w])
            w_tr_aug /= max(float(np.mean(w_tr_aug)), 1e-12)
        else:
            X_tr_aug, y_tr_aug, w_tr_aug = X_tr, y_tr, w_tr

        if n_trials > 0:
            inner_splitter, _ = make_cv_splitter(grp_tr, n_inner_folds, y_tr)

            def inner_obj(trial: optuna.Trial) -> float:
                hp = sample_hyperparams(trial, model_name)
                inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
                for itr, iva in inner_splitter.split(X_tr, y_tr, grp_tr):
                    Xi_tr, yi_tr = X_tr.iloc[itr], y_tr[itr]
                    wi_tr = w_tr[itr].copy()
                    if X_fs is not None:
                        sig_m_i = float(np.mean(wi_tr[yi_tr == 1])) if (yi_tr == 1).any() else 1.0
                        Xi_tr = pd.concat([Xi_tr, X_fs], axis=0, ignore_index=True)
                        yi_tr = np.concatenate([yi_tr, y_fs])
                        wi_tr = np.concatenate([wi_tr, w_fs_train * sig_m_i])
                    wi_tr /= max(float(np.mean(wi_tr)), 1e-12)
                    clf = build_estimator(model_name, hp, seed=42 + fold_idx, n_jobs=n_jobs)
                    clf.fit(Xi_tr, yi_tr, sample_weight=wi_tr)
                    inner_oof[iva] = clf.predict_proba(X_tr.iloc[iva])[:, 1]
                return float(average_precision_score(y_tr, inner_oof, sample_weight=w_phys_nat[tr_idx]))

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42 + fold_idx))
            study.optimize(inner_obj, n_trials=n_trials)
            best_hp = study.best_params
        else:
            best_hp = {}

        best_params_list.append(best_hp)
        clf = build_estimator(model_name, best_hp, seed=100 + fold_idx, n_jobs=n_jobs)
        clf.fit(X_tr_aug, y_tr_aug, sample_weight=w_tr_aug)
        fold_models.append(clf)
        oof_preds[te_idx] = clf.predict_proba(X_te)[:, 1]
        if hasattr(clf, "feature_importances_"):
            gain_accum += np.asarray(clf.feature_importances_, dtype=np.float64)
        if pmu_fold_preds is not None:
            pmu_fold_preds[fold_idx] = clf.predict_proba(X_pmu)[:, 1]

    oof_ap = float(average_precision_score(y_nat, oof_preds, sample_weight=w_phys_nat))
    oof_auc = float(roc_auc_score(y_nat, oof_preds, sample_weight=w_phys_nat))
    pmu_scores = pmu_fold_preds.mean(axis=0) if pmu_fold_preds is not None else None
    scan_df = scan_thresholds(
        y_nat, oof_preds, w_phys_nat,
        pmu_scores=pmu_scores, pmu_phys_w=pmu_phys_w,
        min_bkg_mc=min_bkg_mc,
    )

    # Pick robust peak Z_tot (with tie-breaking on highest Z_nu)
    best_row = scan_df.sort_values(["z_tot", "z_nu", "s_exp"], ascending=[False, False, False]).iloc[0]

    imp = pd.DataFrame({"feature": feat_cols, "importance": gain_accum / max(1, n_folds)})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)

    return {
        "radius_tag": radius_tag,
        "radius_cm": RADIUS_VALUES_CM.get(radius_tag, -1.0),
        "mode": mode,
        "model": model_name,
        "used_group_cv": used_group_cv,
        "n_features": len(feat_cols),
        "n_nat_events": len(df_nat),
        "n_nat_sig": int((y_nat == 1).sum()),
        "n_nat_bkg": int((y_nat == 0).sum()),
        "n_forced_sig": len(df_fs),
        "oof_ap": oof_ap,
        "oof_auc": oof_auc,
        "best_threshold": float(best_row["threshold"]),
        "z_nu": float(best_row["z_nu"]),
        "z_tot": float(best_row["z_tot"]),
        "s_exp": float(best_row["s_exp"]),
        "s_err": float(best_row["s_err"]),
        "b_nu": float(best_row["b_nu"]),
        "b_pmu": float(best_row["b_pmu"]),
        "k_sig": int(best_row["k_sig"]),
        "k_bkg": int(best_row["k_bkg"]),
        "k_pmu": int(best_row["k_pmu"]),
        "scan_df": scan_df,
        "oof_preds": oof_preds,
        "pmu_scores": pmu_scores,
        "df_nat": df_nat,
        "df_pmu": df_pmu,
        "feature_importance": imp,
        "feature_names": feat_cols,
        "fold_models": fold_models,
        "best_params_per_fold": best_params_list,
    }


def _add_snd_label(ax, lumi_fb: float):
    """Add SND@LHC label via ddfUtils.mpl_styling with safe mplhep fallback."""
    if HAS_DMS:
        try:
            dms.add_label(loc="top-left", mainText="SND@LHC", extraText="Simulation", lumi=lumi_fb, ax=ax)
            return
        except Exception:
            pass
    ax.set_title(rf"$\mathbf{{SND@LHC}}$ Simulation   ({lumi_fb:.1f} $\mathrm{{fb}}^{{-1}}$)", loc="left", fontsize=11)


def make_plots(results: List[Dict[str, Any]], best_res: Dict[str, Any], out_dir: Path, lumi_fb: float):
    """Generate clean radius-scan, threshold-scan, and feature-importance summary plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. SciFi Proximity Radius Scan
    rad_rows = [r for r in results if r["radius_cm"] > 0 and r["mode"] == best_res["mode"] and r["model"] == best_res["model"]]
    if len(rad_rows) >= 2:
        rad_rows.sort(key=lambda r: r["radius_cm"])
        xs = [r["radius_cm"] for r in rad_rows]
        fig, ax1 = plt.subplots(figsize=(8.0, 5.2), dpi=150)
        ax1.plot(xs, [r["z_tot"] for r in rad_rows], "o-", lw=2, color="tab:red", label=r"$Z_{\mathrm{Asimov}}$ ($\nu$ + pmu)")
        ax1.plot(xs, [r["z_nu"] for r in rad_rows], "s--", lw=1.8, color="tab:blue", label=r"$Z_{\mathrm{Asimov}}$ ($\nu$ only)")
        ax1.set_xlabel("Extrapolated DS-Track SciFi Proximity Radius $R$ [cm]")
        ax1.set_ylabel(rf"Peak Asimov Significance $Z$ ({lumi_fb:.1f} $\mathrm{{fb}}^{{-1}}$)")
        ax2 = ax1.twinx()
        ax2.plot(xs, [r["oof_ap"] for r in rad_rows], "^:", lw=1.5, color="tab:green", label="OOF Average Precision")
        ax2.set_ylabel("OOF Weighted Average Precision", color="tab:green")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="best", frameon=False)
        ax1.grid(True, alpha=0.25)
        _add_snd_label(ax1, lumi_fb)
        fig.tight_layout()
        fig.savefig(out_dir / "scifi_radius_scan.png", bbox_inches="tight")
        plt.close(fig)

    # 2. BDT Threshold Scan for Best Model
    sdf = best_res["scan_df"]
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    ax.plot(sdf["threshold"], sdf["z_tot"], "-", lw=2.2, color="tab:red", label=rf"$Z_{{\mathrm{{tot}}}}$ (peak={best_res['z_tot']:.3f} @ T={best_res['best_threshold']:.2f})")
    ax.plot(sdf["threshold"], sdf["z_nu"], "--", lw=1.8, color="tab:blue", label=rf"$Z_{{\nu}}$ (peak={sdf['z_nu'].max():.3f})")
    ax.axvline(best_res["best_threshold"], color="gray", ls=":", lw=1.4)
    ax.set_xlabel("BDT Score Threshold $T$")
    ax.set_ylabel(rf"Asimov Significance $Z$ ({lumi_fb:.1f} $\mathrm{{fb}}^{{-1}}$)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=False)
    _add_snd_label(ax, lumi_fb)
    fig.tight_layout()
    fig.savefig(out_dir / "bdt_threshold_scan.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Top-20 Feature Importance
    imp = best_res["feature_importance"].head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=150)
    ax.barh(imp["feature"], imp["importance"], color="steelblue")
    ax.set_xlabel(f"{best_res['model'].upper()} Mean Feature Importance ({best_res['radius_tag']}, {best_res['mode']})")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "top_features.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, help="Input feature Parquet path")
    ap.add_argument("--pmu", default=None, help="Optional separate PMU feature Parquet path")
    ap.add_argument("-o", "--out-dir", required=True, help="Output directory")
    ap.add_argument("--model", choices=["xgboost", "lightgbm", "both"], default="xgboost")
    ap.add_argument("--lumi", type=float, default=68.6, help="Target integrated luminosity [fb^-1]")
    ap.add_argument("--nu14-lumi", type=float, default=15000.0)
    ap.add_argument("--nu12-lumi", type=float, default=15000.0)
    ap.add_argument("--radii", default="1cm,1p5cm,2cm,2p5cm,3cm,4cm,5cm,multiscale")
    ap.add_argument("--feature-modes", default="clean_raw,transformed")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-inner-folds", type=int, default=4)
    ap.add_argument("--n-trials", type=int, default=25, help="Inner Optuna trials on top configuration (0 = default params only)")
    ap.add_argument("--forced-sig-train-scale", type=float, default=0.25)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    df_pmu = pd.read_parquet(args.pmu) if args.pmu else None
    if df_pmu is None and "category" in df.columns and (df["category"] == "pmu2022").any():
        df_pmu = df[df["category"] == "pmu2022"].reset_index(drop=True)
        df = df[df["category"] != "pmu2022"].reset_index(drop=True)

    models = ["xgboost", "lightgbm"] if args.model == "both" else [args.model]
    modes = [m.strip() for m in args.feature_modes.split(",") if m.strip()]
    radii = [r.strip() for r in args.radii.split(",") if r.strip()]

    # Stage 1: Fast scan (n_trials=0 -> regularized baseline hyperparameters) over all (model, radius, mode)
    available_radii = []
    for r in radii:
        if r == "multiscale":
            if all(f"scifi_dens_pm{t}" in df.columns for t in ("1cm", "2cm", "3cm", "5cm")):
                available_radii.append(r)
        elif f"scifi_dens_pm{r}" in df.columns or "n_scifi_all_hits_pm2cm" in df.columns:
            available_radii.append(r)
    if not available_radii:
        available_radii = ["2cm"]
    # Deduplicate if input lacks grid
    if not any(c.startswith("scifi_dens_pm") for c in df.columns):
        available_radii = ["2cm"]

    sweep_results: List[Dict[str, Any]] = []
    for mname in models:
        for mode in modes:
            r_list = ["multiscale"] if mode == "multiscale" else [r for r in available_radii if r != "multiscale"]
            if "multiscale" in available_radii and mode == modes[0]:
                # Evaluate multiscale once under transformed radial shells
                pass
            for r in r_list:
                res = evaluate_config(
                    df, df_pmu, radius_tag=r, mode=mode, model_name=mname,
                    n_folds=args.n_folds, n_inner_folds=args.n_inner_folds, n_trials=0,
                    lumi_fb=args.lumi, nu14_lumi_fb=args.nu14_lumi, nu12_lumi_fb=args.nu12_lumi,
                    forced_sig_train_scale=args.forced_sig_train_scale, n_jobs=args.jobs,
                )
                sweep_results.append(res)
                print(
                    f"[scan] {mname:8s} mode={mode:11s} R={r:10s} | "
                    f"AP={res['oof_ap']:.4f} Z_nu={res['z_nu']:.4f} Z_tot={res['z_tot']:.4f} "
                    f"(s={res['s_exp']:.3f}, b_nu={res['b_nu']:.3f}, b_pmu={res['b_pmu']:.3f}) @ T={res['best_threshold']:.2f}"
                )

    if "multiscale" in available_radii:
        for mname in models:
            res = evaluate_config(
                df, df_pmu, radius_tag="3cm", mode="multiscale", model_name=mname,
                n_folds=args.n_folds, n_inner_folds=args.n_inner_folds, n_trials=0,
                lumi_fb=args.lumi, nu14_lumi_fb=args.nu14_lumi, nu12_lumi_fb=args.nu12_lumi,
                forced_sig_train_scale=args.forced_sig_train_scale, n_jobs=args.jobs,
            )
            sweep_results.append(res)
            print(
                f"[scan] {mname:8s} mode=multiscale  R=shells     | "
                f"AP={res['oof_ap']:.4f} Z_nu={res['z_nu']:.4f} Z_tot={res['z_tot']:.4f}"
            )

    best_scan = max(sweep_results, key=lambda r: (r["z_tot"], r["oof_ap"]))

    # Stage 2: Full nested Optuna tuning on winning (model, radius, mode)
    final_res = best_scan
    if args.n_trials > 0:
        print(f"\n[*] Running nested Optuna ({args.n_trials} trials/fold) on winner: "
              f"{best_scan['model']} mode={best_scan['mode']} R={best_scan['radius_tag']} ...")
        optuna_res = evaluate_config(
            df, df_pmu, radius_tag=best_scan["radius_tag"], mode=best_scan["mode"], model_name=best_scan["model"],
            n_folds=args.n_folds, n_inner_folds=args.n_inner_folds, n_trials=args.n_trials,
            lumi_fb=args.lumi, nu14_lumi_fb=args.nu14_lumi, nu12_lumi_fb=args.nu12_lumi,
            forced_sig_train_scale=args.forced_sig_train_scale, n_jobs=args.jobs,
        )
        print(f"[optuna] AP={optuna_res['oof_ap']:.4f} Z_nu={optuna_res['z_nu']:.4f} Z_tot={optuna_res['z_tot']:.4f} "
              f"(s={optuna_res['s_exp']:.3f}, b_nu={optuna_res['b_nu']:.3f}, b_pmu={optuna_res['b_pmu']:.3f}) @ T={optuna_res['best_threshold']:.2f}")
        opt_score = optuna_res["z_tot"] + 0.1 * optuna_res["oof_ap"]
        base_score = best_scan["z_tot"] + 0.1 * best_scan["oof_ap"]
        if opt_score >= base_score:
            final_res = optuna_res
        else:
            print(f"[final] Nested Optuna ({optuna_res['z_tot']:.4f}, AP={optuna_res['oof_ap']:.4f}) did not improve "
                  f"over Stage-1 baseline ({best_scan['z_tot']:.4f}, AP={best_scan['oof_ap']:.4f}); keeping Stage-1 baseline.")
            final_res = best_scan
        print(f"[final] AP={final_res['oof_ap']:.4f} Z_nu={final_res['z_nu']:.4f} Z_tot={final_res['z_tot']:.4f} "
              f"(s={final_res['s_exp']:.3f}, b_nu={final_res['b_nu']:.3f}, b_pmu={final_res['b_pmu']:.3f}) @ T={final_res['best_threshold']:.2f}")

    # Save artifacts
    scan_table = pd.DataFrame([
        {
            "model": r["model"], "mode": r["mode"], "radius_tag": r["radius_tag"], "radius_cm": r["radius_cm"],
            "n_features": r["n_features"], "oof_ap": r["oof_ap"], "oof_auc": r["oof_auc"],
            "z_nu": r["z_nu"], "z_tot": r["z_tot"], "best_threshold": r["best_threshold"],
            "s_exp": r["s_exp"], "b_nu": r["b_nu"], "b_pmu": r["b_pmu"],
            "k_sig": r["k_sig"], "k_bkg": r["k_bkg"], "k_pmu": r["k_pmu"],
        }
        for r in sweep_results
    ]).sort_values(["z_tot", "oof_ap"], ascending=False)
    scan_table.to_csv(out_dir / "radius_and_mode_scan.csv", index=False)

    oof_df = final_res["df_nat"].copy()
    oof_df["oof"] = final_res["oof_preds"]
    oof_df.to_parquet(out_dir / "oof_predictions.parquet", index=False)

    if final_res["pmu_scores"] is not None and final_res["df_pmu"] is not None:
        pmu_out = pd.DataFrame({
            "bdt": final_res["pmu_scores"],
            "w_per_fb": final_res["df_pmu"]["mc_weight"].to_numpy(dtype=np.float64),
        })
        pmu_out.to_parquet(out_dir / "pmu_predictions.parquet", index=False)

    final_res["scan_df"].to_csv(out_dir / "threshold_scan.csv", index=False)
    final_res["feature_importance"].to_csv(out_dir / "feature_importance.csv", index=False)

    import pickle
    with open(out_dir / "fold_models.pkl", "wb") as pf:
        pickle.dump({
            "model": final_res["model"],
            "mode": final_res["mode"],
            "radius_tag": final_res["radius_tag"],
            "feature_names": final_res["feature_names"],
            "best_threshold": final_res["best_threshold"],
            "oof_ap": final_res["oof_ap"],
            "oof_auc": final_res["oof_auc"],
            "z_nu": final_res["z_nu"],
            "z_tot": final_res["z_tot"],
            "fold_models": final_res["fold_models"],
        }, pf)

    summary = {
        "best": {
            k: final_res[k]
            for k in (
                "model", "mode", "radius_tag", "radius_cm", "used_group_cv",
                "n_features", "n_nat_events", "n_nat_sig", "n_nat_bkg", "n_forced_sig",
                "oof_ap", "oof_auc", "best_threshold", "z_nu", "z_tot",
                "s_exp", "s_err", "b_nu", "b_pmu", "k_sig", "k_bkg", "k_pmu",
                "best_params_per_fold",
            )
        },
        "lumi_fb": args.lumi,
        "nu14_lumi_fb": args.nu14_lumi,
        "nu12_lumi_fb": args.nu12_lumi,
        "top_10_features": final_res["feature_importance"].head(10).to_dict(orient="records"),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_plots(sweep_results, final_res, out_dir, args.lumi)
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
