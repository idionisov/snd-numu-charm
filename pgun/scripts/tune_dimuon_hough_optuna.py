#!/usr/bin/env python3
"""
Bayesian (Optuna TPE) tuning of the SND@LHC downstream dimuon Hough tracking (dimuon_DS case).

Sample inputs are train/test caches from either:
  - build_digi_v5_hough_samples.py (`schema == "digi_v5"`): forced_sig (digi_v5_signals, BR-weighted)
    + real nu14_sig vs real nu14_bkg + nu14_ind + nu12_bkg (all nu_e interactions/decays = bkg).
  - build_minpe_hough_samples.py (legacy `minpe` schema): genie_sig vs genie_bkg + pmu_bkg.

Objective (default `z_phys`): Asimov significance of GENIE direct-charm dimuon signal against GENIE
inclusive background, normalized to --lumi fb^-1:
    s = N_sig_pass_cuts * eff_sig * lumi / L_split
    b = N_bkg_pass_cuts * eff_bkg * lumi / L_split     (eff_bkg from the stored background subsample)
where eff_* is the fraction of events with a 2-track dimuon candidate. A tracker-passing background
count of 0 is floored at 1 MC event so configurations are not rewarded for running out of MC.
Every trial scans all tolerances in one pass and reports its best tolerance.

Trial 0 is the current TrackingParams.xml dimuon_DS configuration; trial 1 (if --time-window-seed) is the
same with a DS hit time window. Optuna also tunes the window: use_time_window, ds_time_window (ns after the
ds_time_ref_rank-th earliest DS hit). Hits later than that are dropped before the Hough search. Every trial is appended to the
output CSV as it finishes. After the study, the baseline and the top --top-k trials are re-evaluated
on the held-out test split, which is what the final choice should be based on.

Example:
  python3 pgun/scripts/tune_dimuon_hough_optuna.py \\
      --sample-dir /eos/user/i/idioniso/snd-numu-charm/plots/hough_tuning/minpe_v2 \\
      --n-trials 200 -w 14 --storage sqlite:///pgun/optuna/dimuon_minpe_v2.db
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pgun" / "scripts"))

import tune_dimuon_hough as tdh

TOLERANCES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.5, 2.0]
BASE_NY, BASE_NX = 122, 220  # linearSlopeIntercept bins per unit binning_factor
LEGACY_SAMPLE_NAMES = ("genie_sig", "genie_bkg", "pgun_sig", "pmu_bkg")
V5_SAMPLE_NAMES = ("forced_sig", "nu14_sig", "nu14_ind", "nu14_bkg", "nu12_bkg", "pmu_bkg")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_xml_baseline(xml_path: str, case: str = "dimuon_DS") -> Dict[str, Any]:
    """Read the dimuon tracking case and its linearSlopeIntercept Hough space from TrackingParams.xml."""
    root = ET.parse(xml_path).getroot()
    tc = next((t for t in root.iter("tracking_case") if t.attrib.get("name") == case), None)
    if tc is None:
        raise RuntimeError(f"tracking_case '{case}' not found in {xml_path}")

    def num(tag):
        return float(tc.findtext(tag).strip())

    hs = next(h for h in tc.findall("Hough_space_format") if h.attrib.get("name") == "linearSlopeIntercept")

    def hnum(tag):
        return float(hs.findtext(tag).strip())

    n_y, n_x = int(hnum("N_yH_bins")), int(hnum("N_xH_bins"))
    dt_txt = tc.findtext("ds_time_window")
    dr_txt = tc.findtext("ds_time_ref_rank")
    dt_win = float(dt_txt.strip()) if dt_txt and dt_txt.strip() else 0.0
    dt_rank = int(float(dr_txt.strip())) if dr_txt and dr_txt.strip() else 1
    return {
        "h_format": "linearSlopeIntercept",
        "binning_factor": round(n_y / BASE_NY, 4),
        "max_angle": num("max_angle"),
        "max_opening_angle": num("max_opening_angle"),
        "use_pairwise": True,
        "z_target": num("z_plane"),
        "target_window_xz": (num("x_area_min"), num("x_area_max")),
        "target_window_yz": (num("y_area_min"), num("y_area_max")),
        "delta_zCross_max": num("delta_zCross_max"),
        "zCross_min": num("zCross_min"),
        "zCross_max": num("zCross_max"),
        "delta_zDS3_max": num("delta_zDS3_max"),
        "z_ds3": num("z_ds3"),
        "n_yH": n_y,
        "n_xH": n_x,
        "yH_range_xz": (hnum("yH_min_xz"), hnum("yH_max_xz")),
        "yH_range_yz": (hnum("yH_min_yz"), hnum("yH_max_yz")),
        "xH_range_xz": (hnum("xH_min_xz"), hnum("xH_max_xz")),
        "xH_range_yz": (hnum("xH_min_yz"), hnum("xH_max_yz")),
        "smooth_full": bool(int(num("smooth_full"))),
        "sigma": num("sigma"),
        "truncate": num("truncate"),
        "n_random": 0,
        "xml_tolerance": num("tolerance"),
        "use_time_window": dt_win > 0.0,
        "ds_time_window": dt_win,
        "ds_time_ref_rank": dt_rank,
    }


def params_from_trial(trial: optuna.Trial, base: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(base)
    p["max_angle"] = trial.suggest_float("max_angle", 0.12, 0.30)
    p["max_opening_angle"] = trial.suggest_float("max_opening_angle", 0.12, 0.40)
    p["delta_zCross_max"] = trial.suggest_float("delta_zCross_max", 60.0, 260.0)
    p["zCross_max"] = trial.suggest_float("zCross_max", 390.0, 540.0)
    p["smooth_full"] = trial.suggest_categorical("smooth_full", [True, False])
    if p["smooth_full"]:
        p["sigma"] = trial.suggest_float("sigma", 0.3, 3.5)
        p["truncate"] = trial.suggest_float("truncate", 1.0, 4.5)
    else:
        p["sigma"], p["truncate"] = 0.0, 1.0
    f = trial.suggest_float("binning_factor", 0.75, 10.0)
    p["binning_factor"] = round(f, 4)
    p["n_yH"], p["n_xH"] = int(round(BASE_NY * f)), int(round(BASE_NX * f))
    p["use_time_window"] = trial.suggest_categorical("use_time_window", [False, True])
    if p["use_time_window"]:
        p["ds_time_window"] = trial.suggest_float("ds_time_window", 2.0, 200.0, log=True)
        p["ds_time_ref_rank"] = trial.suggest_int("ds_time_ref_rank", 1, 5)
    else:
        p["ds_time_window"], p["ds_time_ref_rank"] = 0.0, 1
    return p


def baseline_trial_values(base: Dict[str, Any]) -> Dict[str, Any]:
    v = {k: base[k] for k in ("max_angle", "max_opening_angle", "delta_zCross_max", "zCross_max",
                              "smooth_full", "binning_factor")}
    if base["smooth_full"]:
        v.update(sigma=base["sigma"], truncate=base["truncate"])
    v["use_time_window"] = bool(base["use_time_window"])
    if v["use_time_window"]:
        v["ds_time_window"] = float(base["ds_time_window"])
        v["ds_time_ref_rank"] = int(base["ds_time_ref_rank"])
    return v


# ---------------------------------------------------------------------------
# Samples and parallel evaluation
# ---------------------------------------------------------------------------

_SAMPLES: Dict[str, List[Dict[str, Any]]] = {}
_NW = 1


def _sample_weight_stats(events: List[Dict[str, Any]]) -> Tuple[float, float, float]:
    if not events:
        return 0.0, 0.0, 1.0
    w = np.asarray([float(ev.get("weight", 1.0)) for ev in events], dtype=np.float64)
    w_tot = float(w.sum())
    w2_tot = float((w * w).sum())
    n_eff = (w_tot * w_tot / w2_tot) if w2_tot > 0.0 else float(len(events))
    return w_tot, n_eff, w_tot / len(events)


def _evenly_cap(events: List[Dict[str, Any]], max_n: Optional[int]) -> List[Dict[str, Any]]:
    if not max_n or len(events) <= max_n:
        return events
    idx = np.linspace(0, len(events) - 1, int(max_n), dtype=int)
    return [events[i] for i in idx]


def load_split(
    sample_dir: str,
    split: str,
    pgun_max: Optional[int],
    sig_max: Optional[int] = None,
) -> Tuple[Dict[str, list], Dict[str, Any]]:
    meta = json.load(open(os.path.join(sample_dir, "meta.json")))
    is_v5 = (meta.get("schema") == "digi_v5") or os.path.exists(os.path.join(sample_dir, f"nu14_sig_{split}.pkl"))

    if not is_v5:
        samples = {}
        for name in LEGACY_SAMPLE_NAMES:
            path = os.path.join(sample_dir, f"{name}_{split}.pkl")
            samples[name] = pickle.load(open(path, "rb")) if os.path.exists(path) else []
        if pgun_max and len(samples["pgun_sig"]) > pgun_max:
            samples["pgun_sig"] = samples["pgun_sig"][:pgun_max]
        norm = {
            "schema": "legacy",
            "lumi_split_fb": meta[f"genie_{split}"]["lumi_fb"],
            "n_sig_pass": meta[f"genie_{split}"]["n_pass"]["sig"],
            "n_bkg_pass": meta[f"genie_{split}"]["n_pass"]["bkg"],
            "pmu_w_total": meta.get(f"pmu_{split}", {}).get("w_total", 0.0),
            "pmu_n_total": meta.get(f"pmu_{split}", {}).get("n_events", 0),
            "pmu_w_total_all": sum(meta.get(f"pmu_{s}", {}).get("w_total", 0.0) for s in ("train", "test")),
        }
        return samples, norm

    raw = {}
    for name in V5_SAMPLE_NAMES:
        path = os.path.join(sample_dir, f"{name}_{split}.pkl")
        raw[name] = pickle.load(open(path, "rb")) if os.path.exists(path) else []

    forced = _evenly_cap(raw["forced_sig"], sig_max)
    nu14_acc = [ev for ev in raw["nu14_sig"] if ev.get("ds_acc", True)]
    nu14_noacc = [ev for ev in raw["nu14_sig"] if not ev.get("ds_acc", True)]

    samples = {
        "forced_sig": forced,
        "nu14_sig_acc": nu14_acc,
        "nu14_sig_noacc": nu14_noacc,
        "nu14_ind": raw["nu14_ind"],
        "nu14_bkg": raw["nu14_bkg"],
        "nu12_bkg": raw["nu12_bkg"],
        "pmu_bkg": raw["pmu_bkg"],
    }

    m14 = meta.get(f"nu14_{split}", {})
    m12 = meta.get(f"nu12_{split}", {})
    w14_sig_pass = float(m14.get("w_pass", {}).get("sig", len(raw["nu14_sig"])))
    w14_sig_dsacc = float(m14.get("w_sig_dsacc", len(nu14_acc)))
    f_ds_acc = (w14_sig_dsacc / w14_sig_pass) if w14_sig_pass > 0.0 else 1.0

    w_stats = {k: _sample_weight_stats(v) for k, v in samples.items()}
    norm = {
        "schema": "digi_v5",
        "nu14_lumi_fb": float(m14.get("lumi_fb", 7500.0)),
        "nu12_lumi_fb": float(m12.get("lumi_fb", 7500.0)),
        "nu14_w_sig_pass": w14_sig_pass,
        "f_ds_acc": f_ds_acc,
        "w_pass_cat": {
            "nu14_ind": float(m14.get("w_pass", {}).get("ind", len(samples["nu14_ind"]))),
            "nu14_bkg": float(m14.get("w_pass", {}).get("bkg", len(samples["nu14_bkg"]))),
            "nu12_bkg": float(m12.get("w_pass", {}).get("bkg", len(samples["nu12_bkg"]))),
        },
        "w_stats": w_stats,
        "pmu_w_total": meta.get(f"pmu_{split}", {}).get("w_total", 0.0),
        "pmu_n_total": meta.get(f"pmu_{split}", {}).get("n_events", 0),
        "pmu_w_total_all": sum(meta.get(f"pmu_{s}", {}).get("w_total", 0.0) for s in ("train", "test")),
    }
    return samples, norm


def _shard_eval(args) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    params, wid = args
    h_zy, h_zx = tdh.build_hough_pair(params)
    tols = params["tolerances"]
    out = {}
    for name, events in _SAMPLES.items():
        cnt = np.zeros(len(tols))
        wsum = np.zeros(len(tols))
        for ev in events[wid::_NW]:
            c = tdh.evaluate_multi_tol_sample([ev], params, tols, h_zy, h_zx)
            hit = np.array([c[t] for t in tols], dtype=float)
            cnt += hit
            wsum += hit * ev.get("weight", 1.0)
        out[name] = (cnt, wsum)
    return out


class Evaluator:
    def __init__(self, samples: Dict[str, list], workers: int):
        global _SAMPLES, _NW
        _SAMPLES, _NW = samples, workers
        self.sizes = {k: len(v) for k, v in samples.items()}
        self.pool = mp.get_context("fork").Pool(workers)
        self.workers = workers

    def __call__(self, params: Dict[str, Any]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        parts = self.pool.map(_shard_eval, [(params, w) for w in range(self.workers)])
        tot = {}
        for name in self.sizes:
            tot[name] = (sum(p[name][0] for p in parts), sum(p[name][1] for p in parts))
        return tot

    def close(self):
        self.pool.close()
        self.pool.join()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def asimov_z(s: float, b: float) -> float:
    if s <= 0 or b <= 0:
        return 0.0
    return math.sqrt(max(0.0, 2.0 * ((s + b) * math.log1p(s / b) - s)))


def _z_err_from_deriv(s: float, b: float, ds: float, db: float) -> float:
    eps = 1e-6
    dz_ds = (asimov_z(s + eps, b) - asimov_z(max(s - eps, 0.0), b)) / (2 * eps) if s > eps else 0.0
    dz_db = (asimov_z(s, b + eps) - asimov_z(s, max(b - eps, eps))) / (2 * eps)
    return math.hypot(dz_ds * ds, dz_db * db)


def _rows_from_counts_legacy(counts, sizes, norm, params, lumi, pmu_norm) -> List[Dict[str, Any]]:
    tols = params["tolerances"]
    scale = lumi / norm["lumi_split_fb"]
    n_s, n_b = max(sizes["genie_sig"], 1), max(sizes["genie_bkg"], 1)
    rows = []
    for i, tol in enumerate(tols):
        k_s, k_b = counts["genie_sig"][0][i], counts["genie_bkg"][0][i]
        eff_s, eff_b = k_s / n_s, k_b / n_b
        s = norm["n_sig_pass"] * eff_s * scale
        b_per_mc = norm["n_bkg_pass"] / n_b * scale
        b = max(k_b, 1.0) * b_per_mc
        z = asimov_z(s, b)
        ds = math.sqrt(max(k_s * (1 - eff_s), 0.25)) / n_s * norm["n_sig_pass"] * scale
        db = math.sqrt(max(k_b * (1 - eff_b), 1.0)) * b_per_mc
        z_err = _z_err_from_deriv(s, b, ds, db)

        k_p, w_p = counts["pmu_bkg"][0][i], counts["pmu_bkg"][1][i]
        fpr_pmu = k_p / norm["pmu_n_total"] if norm["pmu_n_total"] else 0.0
        wfpr_pmu = w_p / norm["pmu_w_total"] if norm["pmu_w_total"] else 0.0
        row = {
            "tolerance": tol,
            "z_phys": z, "z_phys_err": z_err, "s_exp": s, "b_exp": b,
            "k_sig": int(k_s), "n_sig": sizes["genie_sig"], "eff_sig": eff_s,
            "k_bkg": int(k_b), "n_bkg": sizes["genie_bkg"], "eff_bkg": eff_b,
            "eff_pgun": counts["pgun_sig"][0][i] / max(sizes["pgun_sig"], 1),
            "k_pmu": int(k_p), "fpr_pmu": fpr_pmu, "wfpr_pmu": wfpr_pmu,
            "z_raw": asimov_z(k_s, k_b),
        }
        if pmu_norm:
            b_pmu = pmu_norm * w_p * (norm["pmu_w_total_all"] / max(norm["pmu_w_total"], 1e-30))
            row["b_pmu_exp"] = b_pmu
            row["z_comb"] = asimov_z(s, b + b_pmu)
        rows.append(row)
    return rows


def _rows_from_counts_v5(
    counts,
    sizes,
    norm,
    params,
    lumi,
    pmu_norm,
    exclude_indirect: bool = False,
) -> List[Dict[str, Any]]:
    tols = params["tolerances"]
    s_pref = norm["nu14_w_sig_pass"] * (lumi / max(norm["nu14_lumi_fb"], 1e-12))
    f_acc = norm["f_ds_acc"]
    w_tot_f, n_f, _ = norm["w_stats"]["forced_sig"]
    w_tot_a, n_a, _ = norm["w_stats"]["nu14_sig_acc"]
    w_tot_na, n_na, _ = norm["w_stats"]["nu14_sig_noacc"]
    bkg_keys = ["nu14_bkg", "nu12_bkg"] + ([] if exclude_indirect else ["nu14_ind"])

    rows = []
    for i, tol in enumerate(tols):
        w_hit_f = float(counts["forced_sig"][1][i])
        w_hit_a = float(counts["nu14_sig_acc"][1][i])
        w_hit_na = float(counts["nu14_sig_noacc"][1][i])

        eff_forced = (w_hit_f / w_tot_f) if w_tot_f > 0.0 else 0.0
        eff_nu14_acc = (w_hit_a / w_tot_a) if w_tot_a > 0.0 else 0.0
        eff_nu14_noacc = (w_hit_na / w_tot_na) if w_tot_na > 0.0 else 0.0
        eff_nu14 = ((w_hit_a + w_hit_na) / (w_tot_a + w_tot_na)) if (w_tot_a + w_tot_na) > 0.0 else 0.0

        denom_fa = n_f + n_a
        if denom_fa > 0.0:
            alpha = n_f / denom_fa
            eff_acc = alpha * eff_forced + (1.0 - alpha) * eff_nu14_acc
            var_acc = max(eff_acc * (1.0 - eff_acc), 0.25 / denom_fa) / denom_fa
        else:
            eff_acc, var_acc = 0.0, 0.0
        var_noacc = (max(eff_nu14_noacc * (1.0 - eff_nu14_noacc), 0.25 / n_na) / n_na) if n_na > 0.0 else 0.0

        # If no real nu14_sig sample was built, eff_sig falls back cleanly to eff_forced
        if (w_tot_a + w_tot_na) == 0.0 and w_tot_f > 0.0:
            eff_sig = eff_forced
            ds = s_pref * math.sqrt(var_acc) if s_pref > 0.0 else 0.0
        else:
            eff_sig = f_acc * eff_acc + (1.0 - f_acc) * eff_nu14_noacc
            ds = s_pref * math.sqrt((f_acc ** 2) * var_acc + ((1.0 - f_acc) ** 2) * var_noacc)
        s = s_pref * eff_sig

        b_cat, db_cat, eff_cat = {}, {}, {}
        k_bkg_tot = 0
        b_pref_tot = 0.0
        for c in bkg_keys:
            lumi_c = norm["nu12_lumi_fb"] if c == "nu12_bkg" else norm["nu14_lumi_fb"]
            w_kept_c, n_eff_c, mean_w_c = norm["w_stats"][c]
            w_pass_c = norm["w_pass_cat"][c]
            if w_kept_c <= 0.0 or lumi_c <= 0.0 or w_pass_c <= 0.0:
                b_cat[c], db_cat[c], eff_cat[c] = 0.0, 0.0, 0.0
                continue
            w_hit_c = float(counts[c][1][i])
            k_bkg_tot += int(counts[c][0][i])
            eff_c = w_hit_c / w_kept_c
            eff_cat[c] = eff_c
            lumi_scale = lumi / lumi_c
            b_cat[c] = max(w_hit_c, 0.5 * mean_w_c) * (w_pass_c / w_kept_c) * lumi_scale
            db_cat[c] = (math.sqrt(max(eff_c * (1.0 - eff_c), 1.0 / max(n_eff_c, 1.0)) / max(n_eff_c, 1.0))
                         * w_pass_c * lumi_scale)
            b_pref_tot += w_pass_c * lumi_scale

        b = sum(b_cat.values())
        db = math.hypot(*db_cat.values()) if db_cat else 0.0
        z = asimov_z(s, b)
        z_err = _z_err_from_deriv(s, b, ds, db)

        k_p, w_p = counts["pmu_bkg"][0][i], counts["pmu_bkg"][1][i]
        fpr_pmu = k_p / norm["pmu_n_total"] if norm["pmu_n_total"] else 0.0
        wfpr_pmu = w_p / norm["pmu_w_total"] if norm["pmu_w_total"] else 0.0

        k_f = int(counts["forced_sig"][0][i])
        k_14 = int(counts["nu14_sig_acc"][0][i] + counts["nu14_sig_noacc"][0][i])
        row = {
            "tolerance": tol,
            "z_phys": z, "z_phys_err": z_err, "s_exp": s, "b_exp": b,
            "z_nu14_only": asimov_z(s_pref * eff_nu14, b),
            "z_forced_only": asimov_z(s_pref * (f_acc * eff_forced + (1.0 - f_acc) * eff_nu14_noacc), b),
            "eff_sig": eff_sig, "eff_forced": eff_forced, "eff_nu14": eff_nu14,
            "eff_bkg": (b / b_pref_tot) if b_pref_tot > 0.0 else 0.0,
            "eff_bkg_nu14": eff_cat.get("nu14_bkg", 0.0),
            "eff_ind_nu14": eff_cat.get("nu14_ind", 0.0),
            "eff_bkg_nu12": eff_cat.get("nu12_bkg", 0.0),
            "b_nu14": b_cat.get("nu14_bkg", 0.0),
            "b_ind": b_cat.get("nu14_ind", 0.0),
            "b_nu12": b_cat.get("nu12_bkg", 0.0),
            "k_forced": k_f, "n_forced": sizes["forced_sig"],
            "k_nu14_sig": k_14, "n_nu14_sig": sizes["nu14_sig_acc"] + sizes["nu14_sig_noacc"],
            "k_nu14_bkg": int(counts["nu14_bkg"][0][i]), "n_nu14_bkg": sizes["nu14_bkg"],
            "k_nu14_ind": int(counts["nu14_ind"][0][i]), "n_nu14_ind": sizes["nu14_ind"],
            "k_nu12_bkg": int(counts["nu12_bkg"][0][i]), "n_nu12_bkg": sizes["nu12_bkg"],
            "k_sig": k_f + k_14, "n_sig": sizes["forced_sig"] + sizes["nu14_sig_acc"] + sizes["nu14_sig_noacc"],
            "k_bkg": k_bkg_tot, "n_bkg": sum(sizes[c] for c in bkg_keys),
            "k_pmu": int(k_p), "fpr_pmu": fpr_pmu, "wfpr_pmu": wfpr_pmu,
            "z_raw": asimov_z(k_f + k_14, k_bkg_tot),
        }
        if pmu_norm:
            b_pmu = pmu_norm * w_p * (norm["pmu_w_total_all"] / max(norm["pmu_w_total"], 1e-30))
            row["b_pmu_exp"] = b_pmu
            row["z_comb"] = asimov_z(s, b + b_pmu)
        rows.append(row)
    return rows


def rows_from_counts(counts, sizes, norm, params, lumi, pmu_norm, exclude_indirect: bool = False) -> List[Dict[str, Any]]:
    if norm.get("schema") == "digi_v5":
        return _rows_from_counts_v5(counts, sizes, norm, params, lumi, pmu_norm, exclude_indirect=exclude_indirect)
    return _rows_from_counts_legacy(counts, sizes, norm, params, lumi, pmu_norm)


PARAM_COLS = ["max_angle", "max_opening_angle", "delta_zCross_max", "zCross_max", "smooth_full", "sigma",
              "truncate", "binning_factor", "n_yH", "n_xH", "use_time_window", "ds_time_window", "ds_time_ref_rank"]


def append_csv(path: str, rows: List[Dict[str, Any]], params: Dict[str, Any], extra: Dict[str, Any]):
    flat = []
    for r in rows:
        d = dict(extra)
        d.update({k: params[k] for k in PARAM_COLS})
        d.update(r)
        flat.append(d)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        if new:
            w.writeheader()
        w.writerows(flat)


def fmt_row(tag: str, r: Dict[str, Any]) -> str:
    if "eff_forced" in r:
        return (f"{tag:<12} tol={r['tolerance']:<4} Z={r['z_phys']:.3f}±{r['z_phys_err']:.3f} "
                f"(Z_nu14={r['z_nu14_only']:.3f}) s={r['s_exp']:.2f} "
                f"b={r['b_exp']:.2f} [nu14={r['b_nu14']:.2f} ind={r['b_ind']:.2f} nu12={r['b_nu12']:.2f}] | "
                f"eff_f={r['eff_forced']:.3f} ({r['k_forced']}/{r['n_forced']}) "
                f"eff_14={r['eff_nu14']:.3f} ({r['k_nu14_sig']}/{r['n_nu14_sig']}) "
                f"eff_b14={r['eff_bkg_nu14']:.3f} eff_b12={r['eff_bkg_nu12']:.3f}"
                + (f" z_comb={r['z_comb']:.3f}" if "z_comb" in r else ""))
    return (f"{tag:<12} tol={r['tolerance']:<4} Z={r['z_phys']:.3f}±{r['z_phys_err']:.3f} "
            f"s={r['s_exp']:.2f} b={r['b_exp']:.2f} | eff_sig={r['eff_sig']:.3f} ({r['k_sig']}/{r['n_sig']}) "
            f"eff_bkg={r['eff_bkg']:.3f} ({r['k_bkg']}/{r['n_bkg']}) eff_pgun={r['eff_pgun']:.3f} "
            f"pmu={r['k_pmu']} (w-frac {r['wfpr_pmu']:.2e})"
            + (f" z_comb={r['z_comb']:.3f}" if "z_comb" in r else ""))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-dir", required=True)
    ap.add_argument("--xml", default=str(REPO_ROOT / "config/TrackingParams.xml"))
    ap.add_argument("--metric", default="z_phys", choices=["z_phys", "z_nu14_only", "z_forced_only", "z_comb", "z_raw"])
    ap.add_argument("--lumi", type=float, default=68.0, help="Luminosity [fb^-1] for the expected yields")
    ap.add_argument("--pmu-norm", type=float, default=None,
                    help="Expected pmu events at --lumi per unit of pmu2022 mc_weight; enables z_comb")
    ap.add_argument("--exclude-indirect", action="store_true",
                    help="(digi_v5 only) Exclude nu14_ind from b_exp")
    ap.add_argument("--n-trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-w", "--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--pgun-max", type=int, default=500, help="Particle-gun events used during training trials")
    ap.add_argument("--sig-max", type=int, default=2500,
                    help="(digi_v5 only) Max forced_sig events used per training trial (0 = all; test always uses all)")
    ap.add_argument("--top-k", type=int, default=10, help="Trials re-evaluated on the test split")
    ap.add_argument("--storage", default=None, help="Optuna storage URL, e.g. sqlite:///pgun/optuna/study.db")
    ap.add_argument("--study-name", default="dimuon_hough_minpe_v2")
    ap.add_argument("--out-dir", default=None, help="Defaults to <sample-dir>/optuna_<study-name>")
    ap.add_argument("--time-window-seed", type=float, default=7.0,
                    help="Enqueue a comparison baseline toggling DS time window [ns] (0 = skip).")
    args = ap.parse_args()
    if args.metric == "z_comb" and args.pmu_norm is None:
        ap.error("--metric z_comb needs --pmu-norm")

    out_dir = args.out_dir or os.path.join(args.sample_dir, f"optuna_{args.study_name}")
    os.makedirs(out_dir, exist_ok=True)
    trials_csv = os.path.join(out_dir, "trials_train.csv")
    test_csv = os.path.join(out_dir, "test_evaluation.csv")

    base = load_xml_baseline(args.xml)
    base["tolerances"] = sorted(set(TOLERANCES) | {base["xml_tolerance"]})
    print(f"[*] XML baseline (dimuon_DS): { {k: base[k] for k in PARAM_COLS} } tol={base['xml_tolerance']}", flush=True)

    train, norm_train = load_split(args.sample_dir, "train", args.pgun_max,
                                   sig_max=(args.sig_max or None))
    for k, v in train.items():
        print(f"    train {k:<14}: {len(v)} events", flush=True)
    if norm_train.get("schema") == "digi_v5":
        has_sig = bool(train["forced_sig"] or train["nu14_sig_acc"] or train["nu14_sig_noacc"])
        has_bkg = bool(train["nu14_bkg"] or train["nu12_bkg"] or train["nu14_ind"])
        if not (has_sig and has_bkg):
            raise RuntimeError("Empty digi_v5 signal or background training sample")
    elif not train["genie_sig"] or not train["genie_bkg"]:
        raise RuntimeError("Empty GENIE signal or background training sample")

    ev_train = Evaluator(train, args.workers)
    sizes_train = {k: len(v) for k, v in train.items()}

    attr_keys = ("tolerance", "z_phys", "z_phys_err", "eff_sig", "eff_bkg", "k_pmu", "s_exp", "b_exp")
    if norm_train.get("schema") == "digi_v5":
        attr_keys += ("z_nu14_only", "z_forced_only", "eff_forced", "eff_nu14", "eff_bkg_nu14", "eff_bkg_nu12")
    else:
        attr_keys += ("eff_pgun",)

    def objective(trial: optuna.Trial) -> float:
        params = params_from_trial(trial, base)
        t0 = time.time()
        rows = rows_from_counts(ev_train(params), sizes_train, norm_train, params,
                                args.lumi, args.pmu_norm, exclude_indirect=args.exclude_indirect)
        best = max(rows, key=lambda r: r[args.metric])
        for k in attr_keys:
            if k in best:
                trial.set_user_attr(k, best[k])
        trial.set_user_attr("sec", time.time() - t0)
        append_csv(trials_csv, rows, params, {"trial": trial.number, "split": "train"})
        return best[args.metric]

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, n_startup_trials=20)
    study = optuna.create_study(study_name=args.study_name, direction="maximize", sampler=sampler,
                                storage=args.storage, load_if_exists=bool(args.storage))
    if len(study.trials) == 0:
        study.enqueue_trial(baseline_trial_values(base), user_attrs={"is_baseline": True})
        if base["use_time_window"]:
            v_off = baseline_trial_values(base)
            v_off.pop("ds_time_window", None)
            v_off.pop("ds_time_ref_rank", None)
            v_off["use_time_window"] = False
            study.enqueue_trial(v_off, user_attrs={"is_baseline_no_timewindow": True})
        elif args.time_window_seed:
            v_tw = baseline_trial_values(base)
            v_tw.update(use_time_window=True, ds_time_window=args.time_window_seed, ds_time_ref_rank=3)
            study.enqueue_trial(v_tw, user_attrs={"is_baseline_timewindow": True})
    remaining = args.n_trials - len([t for t in study.trials if t.state.is_finished()])

    def log_cb(st, tr):
        if tr.value is None:
            return
        u = tr.user_attrs
        print(f"[trial {tr.number:>3}] {args.metric}={tr.value:.3f} (best {st.best_value:.3f} #{st.best_trial.number}) "
              f"tol={u.get('tolerance')} eff_sig={u.get('eff_sig', 0):.3f} eff_bkg={u.get('eff_bkg', 0):.3f} "
              f"[{u.get('sec', 0):.1f}s]", flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t_start = time.time()
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[log_cb])
    ev_train.close()
    print(f"[*] {len(study.trials)} trials done ({time.time() - t_start:.0f}s this run)", flush=True)

    # ---- held-out evaluation: baseline + top-k distinct trials --------------------------------
    done = [t for t in study.trials if t.value is not None]
    done.sort(key=lambda t: t.value, reverse=True)
    picks = [("xml_baseline", base)]
    for t in done[: args.top_k]:
        fixed = optuna.trial.FixedTrial(t.params)
        picks.append((f"trial_{t.number}", params_from_trial(fixed, base)))

    test, norm_test = load_split(args.sample_dir, "test", None, sig_max=None)
    for k, v in test.items():
        print(f"    test  {k:<14}: {len(v)} events", flush=True)
    ev_test = Evaluator(test, args.workers)
    sizes_test = {k: len(v) for k, v in test.items()}
    train_val = {f"trial_{t.number}": t.value for t in done}

    summary = []
    if os.path.exists(test_csv):
        os.remove(test_csv)
    test_cache: Dict[Tuple[Any, ...], Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for tag, params in picks:
        sig = tuple((k, params[k]) for k in PARAM_COLS)
        if sig not in test_cache:
            test_cache[sig] = ev_test(params)
        rows = rows_from_counts(test_cache[sig], sizes_test, norm_test, params,
                                args.lumi, args.pmu_norm, exclude_indirect=args.exclude_indirect)
        append_csv(test_csv, rows, params, {"config": tag, "split": "test"})
        if tag == "xml_baseline":
            chosen = next(r for r in rows if r["tolerance"] == base["xml_tolerance"])
            summary.append((tag, chosen, params))
            best_tol = max(rows, key=lambda r: r[args.metric])
            summary.append(("xml_bestTol", best_tol, params))
        else:
            t_num = int(tag.split("_")[1])
            tol = study.trials[t_num].user_attrs["tolerance"]
            summary.append((tag, next(r for r in rows if r["tolerance"] == tol), params))
    ev_test.close()

    print("\n=== Held-out test split (even partitions), tolerance fixed from training ===", flush=True)
    for tag, r, _ in summary:
        tv = train_val.get(tag)
        print(fmt_row(tag, r) + (f" | train {args.metric}={tv:.3f}" if tv is not None else ""), flush=True)

    best_tag, best_row, best_params = max(summary[2:], key=lambda x: x[1][args.metric]) if len(summary) > 2 else summary[0]
    rec = {k: best_params[k] for k in PARAM_COLS}
    rec["tolerance"] = best_row["tolerance"]
    rec["trial"] = best_tag
    keep_summary_keys = [k for k in ("z_phys", "z_phys_err", "z_nu14_only", "z_forced_only",
                                     "eff_sig", "eff_forced", "eff_nu14", "eff_bkg",
                                     "eff_bkg_nu14", "eff_ind_nu14", "eff_bkg_nu12",
                                     "eff_pgun", "k_pmu", "s_exp", "b_exp") if k in best_row]
    rec["test"] = {k: best_row[k] for k in keep_summary_keys}
    rec["baseline_test"] = {k: summary[0][1][k] for k in keep_summary_keys}
    with open(os.path.join(out_dir, "recommended.json"), "w") as fh:
        json.dump(rec, fh, indent=2, default=float)
    print(f"\n[*] Best on test: {best_tag}\n{json.dumps(rec, indent=2, default=float)}", flush=True)
    print(f"[*] Outputs: {trials_csv}, {test_csv}, {out_dir}/recommended.json", flush=True)


if __name__ == "__main__":
    main()
