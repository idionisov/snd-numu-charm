#!/usr/bin/env python3
"""
scripts/eda/tune_hough_xgb_joint.py
-----------------------------------
Joint Co-Optimization of Downstream Dimuon Hough Tracking, SciFi Track-Proximity
Radius R, and XGBoost Classification on `digi_v5` (forced_sig + nu14 + nu12).

Workflow:
  1. `--build-cache`: Reads prefilter-passing events from `digi_v5/*.pkl`, opens
     each source ROOT file once across parallel workers using `EdaExtract`, and
     caches tracking-independent global features + compact per-hit SciFi/DS
     arrays into `joint_ml_cache.pkl`.
  2. `--evaluate`: Runs `tune_dimuon_hough` 2D pairwise reconstruction (XZ + YZ)
     on all cached events for a Pareto family of Hough configurations (plus
     optional continuous joint Optuna search), extracts exact 2D track features &
     SciFi hit-density sums within R in {1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0} cm,
     and evaluates XGBoost with strict train->test generalization + 5-fold
     StratifiedGroupKFold CV to find the globally highest combined Z_Asimov.

Outputs:
  - Pareto table (`pareto_joint_results.csv`) comparing tracking-only Z vs
    Tracking x XGBoost(R*) combined Z on train-CV, strict held-out test, and
    full 30,000 fb^-1 5-fold CV.
  - SciFi proximity-radius x tracking-point heatmap (`joint_radius_heatmap.png`).
  - Best combined `(Tracking, SciFi R*, XGBoost)` summary (`joint_recommended.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "pgun" / "scripts"))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "eda"))

import tune_dimuon_hough as tdh
import tune_dimuon_hough_optuna as tdo
import train_bdt_joint as tbj

warnings.filterwarnings("ignore", category=UserWarning)

EOS = "/eos/user/i/idioniso/snd-numu-charm"
DEFAULT_SAMPLE_DIR = f"{EOS}/plots/hough_tuning/digi_v5"
DEFAULT_CACHE_PATH = f"{EOS}/plots/hough_tuning/digi_v5/joint_ml_cache.pkl"
DEFAULT_OUT_DIR = f"{EOS}/plots/hough_tuning/digi_v5/joint_hough_xgb"
DEFAULT_GEO = f"{EOS}/data/digi_v5_2022_nu14/1/geofile_full.Genie-TGeant4.root"
DEFAULT_XML = str(_REPO_ROOT / "config" / "TrackingParams.xml")

SAMPLE_ROOT_PATTERNS = {
    "forced_sig": f"{EOS}/data/digi_v5_signals/{{p}}/sndLHC.Genie-TGeant4_MCEB_digCPP.root",
    "nu14_sig": f"{EOS}/data/digi_v5_2022_nu14/{{p}}/sndLHC.Genie-TGeant4_MCEB_digCPP.root",
    "nu14_ind": f"{EOS}/data/digi_v5_2022_nu14/{{p}}/sndLHC.Genie-TGeant4_MCEB_digCPP.root",
    "nu14_bkg": f"{EOS}/data/digi_v5_2022_nu14/{{p}}/sndLHC.Genie-TGeant4_MCEB_digCPP.root",
    "nu12_bkg": f"{EOS}/data/digi_v5_2022_nu12/{{p}}/sndLHC.Genie-TGeant4_MCEB_digCPP.root",
}

CAT_MAP = {
    "forced_sig": ("forced_sig", 1),
    "nu14_sig": ("signal", 1),
    "nu14_ind": ("indirect_fake", 0),
    "nu14_bkg": ("genie_bkg", 0),
    "nu12_bkg": ("nu12_bkg", 0),
}

SCIFI_RADII = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
SCIFI_TAGS = ["1cm", "1p5cm", "2cm", "2p5cm", "3cm", "4cm", "5cm"]
C_LIGHT = 29.9792458


# ---------------------------------------------------------------------------
# 1. C++ Cache Extraction (Global features + compact per-hit SciFi/DS arrays)
# ---------------------------------------------------------------------------

_WORKER_INITIALIZED = False


def _declare_fast_worker_cpp():
    """Lightweight C++ event extractor for workers (NO SndlhcGeo / TGeoManager needed!)."""
    import ROOT
    ROOT.gInterpreter.Declare("""
#ifndef JOINT_FAST_EXTRACT_H
#define JOINT_FAST_EXTRACT_H
#include "TClonesArray.h"
#include "sndScifiHit.h"
#include "MuFilterHit.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace JointFast {
    struct SfEntry { bool valid{false}; bool is_vert{false}; float pos{0}; float z{0}; float sipm{0}; };
    struct DsEntry { bool valid{false}; bool is_vert{false}; float pos{0}; float z{0}; float end_a{0}; float end_b{0}; };

    inline std::vector<SfEntry>& sfTable() { static std::vector<SfEntry> v(6000000); return v; }
    inline std::vector<DsEntry>& dsTable() { static std::vector<DsEntry> v(5000); return v; }
    inline double& vSf() { static double v = 17.45; return v; }
    inline double& vDs() { static double v = 15.10; return v; }
    inline double& tWin() { static double v = 3.0; return v; }

    inline void clear_tables(double vsf, double vds, double twin) {
        vSf() = vsf; vDs() = vds; tWin() = twin;
    }
    inline void set_sf(int did, bool iv, float pos, float z, float sipm) {
        if (did >= 0 && did < (int)sfTable().size()) sfTable()[did] = {true, iv, pos, z, sipm};
    }
    inline void set_ds(int did, bool iv, float pos, float z, float ea, float eb) {
        int idx = did - 30000;
        if (idx >= 0 && idx < (int)dsTable().size()) dsTable()[idx] = {true, iv, pos, z, ea, eb};
    }

    struct CompactPayload {
        int n_scifi_hits = 0, n_ds_hits = 0, n_veto_hits = 0, us_n_hits = 0;
        int n_ds_h_hits = 0, n_ds_v_hits = 0, n_ds_h_planes = 0, n_ds_v_planes = 0;
        int max_scifi_plane_hits = 0, max_ds_plane_hits = 0;
        double us_total_qdc = 0.0;
        double us_qdc[5] = {};
        double us_qdc_frac[5] = {};
        double us_qdc_min_max_ratio = 0.0, us_qdc_plane4_over_plane0 = 0.0;
        double ds_min_max_ratio_all = 0.0, ds_min_max_ratio_h = 0.0, ds_min_max_ratio_v = 0.0;
        double scifi_min_max_ratio_all = 0.0, scifi_min_max_ratio_h = 0.0, scifi_min_max_ratio_v = 0.0;
        double scifi_dens_weight_sum = 0.0, scifi_dens_weight_sum_v = 0.0, scifi_dens_weight_sum_h = 0.0;
        double scifi_dens_st[5] = {};
        double scifi_dens_mean = 0.0, scifi_dens_max_st_ratio = 0.0, scifi_dens_st5_over_st1 = 0.0;
        double v_sf = 17.45, v_ds = 15.10, t_win = 3.0;
        std::vector<int8_t> sf_is_vert;
        std::vector<float>  sf_pos, sf_z, sf_sipm, sf_t0, sf_dens_w;
        std::vector<int>    ds_det_id;
        std::vector<int8_t> ds_is_vert;
        std::vector<float>  ds_pos, ds_z, ds_end_a, ds_end_b, ds_t_a, ds_t_b;
    };

    inline double safe_ratio(double min_val, double max_val) {
        if (max_val <= 0.0) return 0.0;
        double r = min_val / max_val;
        return (r >= 1.0) ? 0.999999 : ((r < 0.0) ? 0.0 : r);
    }

    inline CompactPayload extract_event(const TClonesArray& scifiHits, const TClonesArray& mufiHits) {
        CompactPayload p;
        p.v_sf = vSf(); p.v_ds = vDs(); p.t_win = tWin();
        const auto& sf_tab = sfTable();
        const auto& ds_tab = dsTable();

        int sf_pl[10] = {0}, sf_h[5] = {0}, sf_v[5] = {0};
        std::vector<int> grp[5][2];
        int n_sf = scifiHits.GetEntries();
        p.sf_is_vert.reserve(n_sf); p.sf_pos.reserve(n_sf); p.sf_z.reserve(n_sf);
        p.sf_sipm.reserve(n_sf); p.sf_t0.reserve(n_sf);

        for (int i = 0; i < n_sf; ++i) {
            auto* h = static_cast<sndScifiHit*>(scifiHits.At(i));
            if (!h || !h->isValid()) continue;
            p.n_scifi_hits++;
            int st = h->GetStation();
            bool iv = h->isVertical();
            int o = iv ? 0 : 1;
            if (st >= 1 && st <= 5) {
                sf_pl[(st - 1) * 2 + o]++;
                if (iv) sf_v[st - 1]++; else sf_h[st - 1]++;
            }
            int did = h->GetDetectorID();
            if (did >= 0 && did < (int)sf_tab.size() && sf_tab[did].valid) {
                const auto& ch = sf_tab[did];
                int idx = (int)p.sf_pos.size();
                p.sf_is_vert.push_back(iv ? 1 : 0);
                p.sf_pos.push_back(ch.pos);
                p.sf_z.push_back(ch.z);
                p.sf_sipm.push_back(ch.sipm);
                p.sf_t0.push_back(h->GetTime(0));
                if (st >= 1 && st <= 5) grp[st - 1][o].push_back(idx);
            }
        }
        p.max_scifi_plane_hits = *std::max_element(sf_pl, sf_pl + 10);
        p.scifi_min_max_ratio_all = safe_ratio(*std::min_element(sf_pl, sf_pl + 10), p.max_scifi_plane_hits);
        p.scifi_min_max_ratio_h   = safe_ratio(*std::min_element(sf_h, sf_h + 5), *std::max_element(sf_h, sf_h + 5));
        p.scifi_min_max_ratio_v   = safe_ratio(*std::min_element(sf_v, sf_v + 5), *std::max_element(sf_v, sf_v + 5));

        p.sf_dens_w.assign(p.sf_pos.size(), 0.0f);
        for (int s = 0; s < 5; ++s) {
            for (int o = 0; o < 2; ++o) {
                auto& g = grp[s][o];
                const int N = (int)g.size();
                if (!N) continue;
                std::sort(g.begin(), g.end(), [&](int a, int b) { return p.sf_pos[a] < p.sf_pos[b]; });
                int left = 0, right = 0;
                for (int k = 0; k < N; ++k) {
                    double x = p.sf_pos[g[k]];
                    while (left < N && (x - p.sf_pos[g[left]]) > 1.0) left++;
                    while (right < N && (p.sf_pos[g[right]] - x) <= 1.0) right++;
                    double w = static_cast<double>(right - left - 1);
                    p.sf_dens_w[g[k]] = static_cast<float>(w);
                    p.scifi_dens_st[s] += w;
                    p.scifi_dens_weight_sum += w;
                    if (o == 0) p.scifi_dens_weight_sum_v += w;
                    else        p.scifi_dens_weight_sum_h += w;
                }
            }
        }
        p.scifi_dens_mean = (p.n_scifi_hits > 0) ? (p.scifi_dens_weight_sum / p.n_scifi_hits) : 0.0;
        double dens_st_max = *std::max_element(p.scifi_dens_st, p.scifi_dens_st + 5);
        p.scifi_dens_max_st_ratio = (p.scifi_dens_weight_sum > 0.0) ? safe_ratio(dens_st_max, p.scifi_dens_weight_sum) : 0.0;
        p.scifi_dens_st5_over_st1 = (p.scifi_dens_st[0] > 0.0) ? (p.scifi_dens_st[4] / p.scifi_dens_st[0]) : 0.0;

        int ds_pl[7] = {0}, ds_h[3] = {0}, ds_v[4] = {0};
        unsigned ds_hm = 0, ds_vm = 0;
        for (int i = 0; i < mufiHits.GetEntries(); ++i) {
            auto* h = static_cast<MuFilterHit*>(mufiHits.At(i));
            if (!h || !h->isValid()) continue;
            int sys = h->GetSystem();
            int did = h->GetDetectorID();
            int pl = (did % 10000) / 1000;
            bool iv = h->isVertical();
            if (sys == 1) {
                p.n_veto_hits++;
            } else if (sys == 2) {
                p.us_n_hits++;
                for (const auto& kv : h->GetAllSignals()) {
                    p.us_total_qdc += kv.second;
                    if (pl >= 0 && pl < 5) p.us_qdc[pl] += kv.second;
                }
            } else if (sys == 3) {
                p.n_ds_hits++;
                if (iv) {
                    p.n_ds_v_hits++;
                    if (pl >= 0 && pl < 4) { ds_v[pl]++; ds_vm |= (1u << pl); }
                } else {
                    p.n_ds_h_hits++;
                    if (pl >= 0 && pl < 3) { ds_h[pl]++; ds_hm |= (1u << pl); }
                }
                int gp = (pl < 3) ? (pl * 2 + (iv ? 1 : 0)) : 6;
                if (gp >= 0 && gp < 7) ds_pl[gp]++;

                int idx = did - 30000;
                if (idx >= 0 && idx < (int)ds_tab.size() && ds_tab[idx].valid) {
                    const auto& bar = ds_tab[idx];
                    int n_sipm = h->GetnSiPMs();
                    double sa = 0, sb = 0; int na = 0, nb = 0;
                    for (const auto& kv : h->GetAllTimes()) {
                        if (kv.first < n_sipm) { sa += kv.second; ++na; } else { sb += kv.second; ++nb; }
                    }
                    p.ds_det_id.push_back(did);
                    p.ds_is_vert.push_back(iv ? 1 : 0);
                    p.ds_pos.push_back(bar.pos);
                    p.ds_z.push_back(bar.z);
                    p.ds_end_a.push_back(bar.end_a);
                    p.ds_end_b.push_back(bar.end_b);
                    p.ds_t_a.push_back(na ? static_cast<float>(sa / na) : std::nanf(""));
                    p.ds_t_b.push_back(nb ? static_cast<float>(sb / nb) : std::nanf(""));
                }
            }
        }
        p.n_ds_h_planes = __builtin_popcount(ds_hm);
        p.n_ds_v_planes = __builtin_popcount(ds_vm);
        p.max_ds_plane_hits = *std::max_element(ds_pl, ds_pl + 7);
        p.ds_min_max_ratio_all = safe_ratio(*std::min_element(ds_pl, ds_pl + 7), p.max_ds_plane_hits);
        p.ds_min_max_ratio_h   = safe_ratio(*std::min_element(ds_h, ds_h + 3), *std::max_element(ds_h, ds_h + 3));
        p.ds_min_max_ratio_v   = safe_ratio(*std::min_element(ds_v, ds_v + 4), *std::max_element(ds_v, ds_v + 4));

        double qmin = *std::min_element(p.us_qdc, p.us_qdc + 5);
        double qmax = *std::max_element(p.us_qdc, p.us_qdc + 5);
        p.us_qdc_min_max_ratio = safe_ratio(qmin, qmax);
        p.us_qdc_plane4_over_plane0 = (p.us_qdc[0] > 0.0) ? (p.us_qdc[4] / p.us_qdc[0]) : 0.0;
        if (p.us_total_qdc > 0.0) {
            for (int k = 0; k < 5; ++k) p.us_qdc_frac[k] = p.us_qdc[k] / p.us_total_qdc;
        }
        return p;
    }
}
#endif
""")


def _extract_geom_tables(geo_path: str) -> Dict[str, Any]:
    """Run SndlhcGeo once in parent/subprocess to build compact SciFi/DS coordinate lookup tables."""
    import ROOT
    import SndlhcGeo
    import extract_parquet as ep
    ROOT.gROOT.SetBatch(True)
    ROOT.gErrorIgnoreLevel = ROOT.kError
    SndlhcGeo.GeoInterface(geo_path)
    ep.declare_cpp_extract_helpers()
    ROOT.EdaExtract.init_scifi_geometry()
    ROOT.EdaExtract.init_ds_geometry()
    ROOT.EdaExtract.init_time_params(3.0)
    cfg = ROOT.EdaExtract.timeCfg()
    sf_vec = ROOT.EdaExtract.getScifiChannelVec()
    ds_vec = ROOT.EdaExtract.getDsBarVec()
    sf_rows = []
    for did in range(len(sf_vec)):
        ch = sf_vec[did]
        if ch.valid:
            sf_rows.append((did, bool(ch.is_vert), float(ch.pos), float(ch.z), float(ch.sipm)))
    ds_rows = []
    for idx in range(len(ds_vec)):
        b = ds_vec[idx]
        if b.valid:
            did = 30000 + idx
            ds_rows.append((did, (did % 1000) >= 60, float(b.pos), float(b.z), float(b.end_a), float(b.end_b)))
    return {
        "v_sf": float(cfg.v_sf),
        "v_ds": float(cfg.v_ds),
        "t_win": float(cfg.window),
        "sf_rows": sf_rows,
        "ds_rows": ds_rows,
    }


def _init_root_worker(tables: Dict[str, Any]):
    global _WORKER_INITIALIZED
    if _WORKER_INITIALIZED:
        return
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gErrorIgnoreLevel = ROOT.kError
    _declare_fast_worker_cpp()
    ROOT.JointFast.clear_tables(tables["v_sf"], tables["v_ds"], tables["t_win"])
    for did, iv, pos, z, sipm in tables["sf_rows"]:
        ROOT.JointFast.set_sf(did, iv, pos, z, sipm)
    for did, iv, pos, z, ea, eb in tables["ds_rows"]:
        ROOT.JointFast.set_ds(did, iv, pos, z, ea, eb)
    _WORKER_INITIALIZED = True


def _process_file_task(task: Tuple[str, List[Tuple[int, int]]]) -> List[Tuple[int, Dict[str, Any]]]:
    """Open one ROOT file (via eoshome-i XRootD with fast branch-only read) and extract compact SciFi/DS + global metrics."""
    import ROOT
    root_path, items = task
    url = f"root://eoshome-i.cern.ch/{root_path}" if root_path.startswith("/eos/user/") else root_path
    out: List[Tuple[int, Dict[str, Any]]] = []
    f = ROOT.TFile.Open(url, "READ")
    if not f or f.IsZombie():
        f = ROOT.TFile.Open(root_path, "READ")
    if not f or f.IsZombie():
        return out
    t = f.Get("cbmsim")
    if not t:
        f.Close()
        return out
    # Fast branch-only reads without triggering 30MB TTreeCache network prefetch
    t.SetCacheSize(0)
    t.SetBranchStatus("*", 0)
    for b in ("Digi_ScifiHits", "Digi_MuFilterHits"):
        if t.GetBranch(b):
            t.SetBranchStatus(f"{b}*", 1)
    b_sf = t.GetBranch("Digi_ScifiHits")
    b_mf = t.GetBranch("Digi_MuFilterHits")
    if not b_sf or not b_mf:
        f.Close()
        return out

    for g_idx, entry in items:
        ei = int(entry)
        b_sf.GetEntry(ei)
        b_mf.GetEntry(ei)
        cp = ROOT.JointFast.extract_event(t.Digi_ScifiHits, t.Digi_MuFilterHits)
        rec = {
            "g": {
                "n_scifi_hits": int(cp.n_scifi_hits),
                "n_ds_hits": int(cp.n_ds_hits),
                "n_veto_hits": int(cp.n_veto_hits),
                "us_n_hits": int(cp.us_n_hits),
                "n_ds_h_hits": int(cp.n_ds_h_hits),
                "n_ds_v_hits": int(cp.n_ds_v_hits),
                "n_ds_h_planes": int(cp.n_ds_h_planes),
                "n_ds_v_planes": int(cp.n_ds_v_planes),
                "max_scifi_plane_hits": int(cp.max_scifi_plane_hits),
                "max_ds_plane_hits": int(cp.max_ds_plane_hits),
                "us_total_qdc": float(cp.us_total_qdc),
                "us_qdc_plane1": float(cp.us_qdc[0]),
                "us_qdc_plane2": float(cp.us_qdc[1]),
                "us_qdc_plane3": float(cp.us_qdc[2]),
                "us_qdc_plane4": float(cp.us_qdc[3]),
                "us_qdc_plane5": float(cp.us_qdc[4]),
                "us_qdc_frac_p1": float(cp.us_qdc_frac[0]),
                "us_qdc_frac_p2": float(cp.us_qdc_frac[1]),
                "us_qdc_frac_p3": float(cp.us_qdc_frac[2]),
                "us_qdc_frac_p4": float(cp.us_qdc_frac[3]),
                "us_qdc_frac_p5": float(cp.us_qdc_frac[4]),
                "us_qdc_min_max_ratio": float(cp.us_qdc_min_max_ratio),
                "us_qdc_plane4_over_plane0": float(cp.us_qdc_plane4_over_plane0),
                "ds_min_max_ratio_all": float(cp.ds_min_max_ratio_all),
                "ds_min_max_ratio_h": float(cp.ds_min_max_ratio_h),
                "ds_min_max_ratio_v": float(cp.ds_min_max_ratio_v),
                "scifi_min_max_ratio_all": float(cp.scifi_min_max_ratio_all),
                "scifi_min_max_ratio_h": float(cp.scifi_min_max_ratio_h),
                "scifi_min_max_ratio_v": float(cp.scifi_min_max_ratio_v),
                "scifi_dens_weight_sum": float(cp.scifi_dens_weight_sum),
                "scifi_dens_weight_sum_v": float(cp.scifi_dens_weight_sum_v),
                "scifi_dens_weight_sum_h": float(cp.scifi_dens_weight_sum_h),
                "scifi_dens_st1": float(cp.scifi_dens_st[0]),
                "scifi_dens_st2": float(cp.scifi_dens_st[1]),
                "scifi_dens_st3": float(cp.scifi_dens_st[2]),
                "scifi_dens_st4": float(cp.scifi_dens_st[3]),
                "scifi_dens_st5": float(cp.scifi_dens_st[4]),
                "scifi_dens_mean": float(cp.scifi_dens_mean),
                "scifi_dens_max_st_ratio": float(cp.scifi_dens_max_st_ratio),
                "scifi_dens_st5_over_st1": float(cp.scifi_dens_st5_over_st1),
            },
            "sf": (
                np.asarray(cp.sf_is_vert, dtype=np.bool_),
                np.asarray(cp.sf_pos, dtype=np.float32),
                np.asarray(cp.sf_z, dtype=np.float32),
                np.asarray(cp.sf_sipm, dtype=np.float32),
                np.asarray(cp.sf_t0, dtype=np.float32),
                np.asarray(cp.sf_dens_w, dtype=np.float32),
            ),
            "ds": (
                np.asarray(cp.ds_det_id, dtype=np.int32),
                np.asarray(cp.ds_is_vert, dtype=np.bool_),
                np.asarray(cp.ds_pos, dtype=np.float32),
                np.asarray(cp.ds_z, dtype=np.float32),
                np.asarray(cp.ds_end_a, dtype=np.float32),
                np.asarray(cp.ds_end_b, dtype=np.float32),
                np.asarray(cp.ds_t_a, dtype=np.float32),
                np.asarray(cp.ds_t_b, dtype=np.float32),
            ),
            "v_sf": float(cp.v_sf),
            "v_ds": float(cp.v_ds),
            "t_win": float(cp.t_win),
        }
        out.append((g_idx, rec))
    f.Close()
    return out


def build_cache(sample_dir: str, out_cache: str, geo_path: str, workers: int = 12):
    t0 = time.time()
    with open(os.path.join(sample_dir, "meta.json")) as f:
        meta = json.load(f)

    # Exact keep-fraction inverse weights for nu14_bkg subsample (0.40 -> ~2.505)
    nu14_bkg_w = {}
    for split in ("train", "test"):
        np_b = meta.get(f"nu14_{split}", {}).get("n_pass", {}).get("bkg", 1)
        nk_b = meta.get(f"nu14_{split}", {}).get("n_kept", {}).get("bkg", 1)
        nu14_bkg_w[split] = float(np_b) / float(max(nk_b, 1))

    events: List[Dict[str, Any]] = []
    by_file: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    for split in ("train", "test"):
        for sname in ("forced_sig", "nu14_sig", "nu14_ind", "nu14_bkg", "nu12_bkg"):
            pkl_path = os.path.join(sample_dir, f"{sname}_{split}.pkl")
            if not os.path.isfile(pkl_path):
                continue
            with open(pkl_path, "rb") as f:
                evs = pickle.load(f)
            cat, is_sig = CAT_MAP[sname]
            pat = SAMPLE_ROOT_PATTERNS[sname]
            for ev in evs:
                g_idx = len(events)
                part = int(ev["part"])
                entry = int(ev["entry"])
                if sname == "forced_sig":
                    w = float(ev.get("br_weight", ev.get("weight", 1.0)))
                elif sname == "nu14_bkg":
                    w = float(ev.get("weight", 1.0)) * nu14_bkg_w[split]
                else:
                    w = float(ev.get("weight", 1.0))
                ev_copy = {
                    "hough_ev": ev,
                    "split": split,
                    "sample": sname,
                    "category": cat,
                    "is_signal": is_sig,
                    "partition": part,
                    "mc_entry": entry,
                    "mc_weight": w,
                }
                events.append(ev_copy)
                by_file[pat.format(p=part)].append((g_idx, entry))

    print(f"[cache] Extracting SciFi/DS geometry lookup once from {geo_path}...", flush=True)
    # Isolate SndlhcGeo inside a single short-lived subprocess so parent stays lightweight for fork later
    with ProcessPoolExecutor(max_workers=1) as gex:
        geom_tables = gex.submit(_extract_geom_tables, geo_path).result()
    print(f"[cache] Geometry tables ready ({len(geom_tables['sf_rows'])} SciFi ch, {len(geom_tables['ds_rows'])} DS bars). "
          f"Reading {len(events)} events across {len(by_file)} ROOT files via {workers} lightweight workers...", flush=True)
    file_tasks = list(by_file.items())
    done_files = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_root_worker, initargs=(geom_tables,)) as ex:
        futs = [ex.submit(_process_file_task, t) for t in file_tasks]
        for fut in as_completed(futs):
            for g_idx, rec in fut.result():
                events[g_idx].update(rec)
            done_files += 1
            if done_files % 50 == 0 or done_files == len(file_tasks):
                print(f"  [cache {time.time()-t0:.1f}s] {done_files}/{len(file_tasks)} files", flush=True)

    missing = sum(1 for e in events if "sf" not in e)
    if missing:
        print(f"WARNING: {missing} events failed ROOT lookup; filtering them out.")
        events = [e for e in events if "sf" in e]

    os.makedirs(os.path.dirname(os.path.abspath(out_cache)), exist_ok=True)
    with open(out_cache, "wb") as f:
        pickle.dump({"events": events, "meta": meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[cache] Saved {len(events)} complete events to {out_cache} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 2. Vectorized Per-Candidate Tracking + SciFi/DS Feature Evaluation
# ---------------------------------------------------------------------------

_CACHED_EVENTS: List[Dict[str, Any]] = []


def _set_cached_events(events: List[Dict[str, Any]]):
    global _CACHED_EVENTS
    _CACHED_EVENTS = events


def _median_or_nan(vals: List[float]) -> float:
    if not vals:
        return float("nan")
    return float(np.median(vals))


def _eval_event_chunk(args: Tuple[int, int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run Hough reconstruction and extract exact 2D track & SciFi proximity features on a slice."""
    start, end, params = args
    h_zy, h_zx = tdh.build_hough_pair(params)
    dt_win = params.get("ds_time_window", 0.0)
    dt_rank = params.get("ds_time_ref_rank", 1)

    rows: List[Dict[str, Any]] = []
    for idx in range(start, end):
        rec = _CACHED_EVENTS[idx]
        ev = rec["hough_ev"]
        if not ev.get("has_min_planes", True):
            continue
        ev_clean = tdh.apply_ds_time_window(ev, dt_win, dt_rank)
        trks, det = tdh.run_reco_pairwise_event(ev_clean, params, h_zy, h_zx, return_details=True)
        if not trks:
            continue

        bx1, bx2 = det["bx1"], det["bx2"]
        by1, by2 = det["by1"], det["by2"]
        sx0, bx0_val = float(bx1["peak"]["slope"]), float(bx1["peak"]["intercept"])
        sx1, bx1_val = float(bx2["peak"]["slope"]), float(bx2["peak"]["intercept"])
        sy0, by0_val = float(by1["peak"]["slope"]), float(by1["peak"]["intercept"])
        sy1, by1_val = float(by2["peak"]["slope"]), float(by2["peak"]["intercept"])
        ax0, ax1 = math.atan(sx0), math.atan(sx1)
        ay0, ay1 = math.atan(sy0), math.atan(sy1)

        # DS timing lookup by det_id (exact parity with EdaExtract::ds_corr_time)
        ds_det_id, ds_iv, ds_pos, ds_z, ds_ea, ds_eb, ds_ta, ds_tb = rec["ds"]
        v_ds = rec["v_ds"]
        v_sf = rec["v_sf"]
        t_win = rec["t_win"]

        # Map det_id -> index in DS array
        did_map = {int(d): j for j, d in enumerate(ds_det_id)}

        def _ds_corr_t(j: int, slope_perp: float, int_perp: float) -> float:
            # In a vertical DS bar (measuring X), propagation is along Y (`along = sy*z + by`),
            # In a horizontal DS bar (measuring Y), propagation is along X (`along = sx*z + bx`).
            # Wait: for arbitrary perm between XZ and YZ lines, compute bar timing cleanly at its own view center/paired track
            along = slope_perp * float(ds_z[j]) + int_perp
            ta, tb = float(ds_ta[j]), float(ds_tb[j])
            acc = 0.0
            cnt = 0
            if np.isfinite(ta):
                acc += ta - abs(along - float(ds_ea[j])) / v_ds
                cnt += 1
            if np.isfinite(tb):
                acc += tb - abs(along - float(ds_eb[j])) / v_ds
                cnt += 1
            if cnt == 0:
                return float("nan")
            return acc / cnt - float(ds_z[j]) / C_LIGHT

        # Strictly decoupled XZ track times (vertical bars, mid Y = ~35 cm or paired) & YZ track times (horizontal bars)
        # Note: using mid-bar or paired y/x changes propagation by <= 1.2 ns across full bar; track 0/1 view times use own hits
        t_xz_vals = []
        rms_x = []
        for s_v, b_v, ds_ids_set in ((sx0, bx0_val, bx1["ds_det_ids"]), (sx1, bx1_val, bx2["ds_det_ids"])):
            ts = []
            s2 = 0.0
            cnt = 0
            for d in ds_ids_set:
                j = did_map.get(int(d))
                if j is None:
                    continue
                res = (s_v * float(ds_z[j]) + b_v) - float(ds_pos[j])
                s2 += res * res
                cnt += 1
                # Use track-agnostic average Y (~35 cm) for XZ propagation so XZ times depend ZERO on YZ pairing
                tval = _ds_corr_t(j, 0.0, 35.0)
                if np.isfinite(tval):
                    ts.append(tval)
            t_xz_vals.append(_median_or_nan(ts))
            rms_x.append(math.sqrt(s2 / cnt) if cnt else 0.0)

        t_yz_vals = []
        rms_y = []
        for s_h, b_h, ds_ids_set in ((sy0, by0_val, by1["ds_det_ids"]), (sy1, by1_val, by2["ds_det_ids"])):
            ts = []
            s2 = 0.0
            cnt = 0
            for d in ds_ids_set:
                j = did_map.get(int(d))
                if j is None:
                    continue
                res = (s_h * float(ds_z[j]) + b_h) - float(ds_pos[j])
                s2 += res * res
                cnt += 1
                # Use track-agnostic average X (~-26 cm) for YZ propagation so YZ times depend ZERO on XZ pairing
                tval = _ds_corr_t(j, 0.0, -26.0)
                if np.isfinite(tval):
                    ts.append(tval)
            t_yz_vals.append(_median_or_nan(ts))
            rms_y.append(math.sqrt(s2 / cnt) if cnt else 0.0)

        # Event DS median reference time
        all_trk_ts = [v for v in t_xz_vals + t_yz_vals if np.isfinite(v)]
        ds_event_med = float(np.median(all_trk_ts)) if all_trk_ts else float("nan")

        # DS +/-3cm proximity & out-of-time count (vectorized over K DS bars)
        n_ds = len(ds_det_id)
        n_ds_v_3 = n_ds_h_3 = n_ds_all_3 = 0
        n_ds_v_3_it = n_ds_h_3_it = 0
        ds_out_of_time = 0
        if n_ds > 0:
            xz_p = np.vstack([sx0 * ds_z + bx0_val, sx1 * ds_z + bx1_val])  # (2, K)
            yz_p = np.vstack([sy0 * ds_z + by0_val, sy1 * ds_z + by1_val])  # (2, K)
            pred_pos = np.where(ds_iv[None, :], xz_p, yz_p)
            dist_ds = np.abs(pred_pos - ds_pos[None, :])  # (2, K)
            # Use orthogonal coordinate for propagation correction along DS bar
            along_perp = np.where(ds_iv[None, :], yz_p, xz_p)
            # Average time across ends a & b for each track hypothesis
            dt_a = ds_ta[None, :] - np.abs(along_perp - ds_ea[None, :]) / v_ds
            dt_b = ds_tb[None, :] - np.abs(along_perp - ds_eb[None, :]) / v_ds
            has_a = np.isfinite(dt_a)
            has_b = np.isfinite(dt_b)
            t_ds = np.where(
                has_a & has_b, 0.5 * (dt_a + dt_b),
                np.where(has_a, dt_a, np.where(has_b, dt_b, np.nan)),
            ) - ds_z[None, :] / C_LIGHT

            t_view = np.where(ds_iv[None, :], np.array(t_xz_vals)[:, None], np.array(t_yz_vals)[:, None])
            in_t = np.isnan(t_view) | np.isnan(t_ds) | (np.abs(t_ds - t_view) <= t_win)
            near_m = dist_ds <= 3.0
            hit_near = near_m.any(axis=0)
            hit_near_it = (near_m & in_t).any(axis=0)
            n_ds_all_3 = int(hit_near.sum())
            n_ds_v_3 = int((hit_near & ds_iv).sum())
            n_ds_h_3 = int((hit_near & (~ds_iv)).sum())
            n_ds_v_3_it = int((hit_near_it & ds_iv).sum())
            n_ds_h_3_it = int((hit_near_it & (~ds_iv)).sum())
            if np.isfinite(ds_event_med):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    best_dt_ref = np.nanmin(np.abs(t_ds - ds_event_med), axis=0)
                far_oot = (~hit_near) & np.isfinite(best_dt_ref) & (best_dt_ref > 5.0)
                near_oot = hit_near & (~hit_near_it)
                ds_out_of_time = int((far_oot | near_oot).sum())

        # Vectorized SciFi hit proximity & density sums across ALL 7 radii
        sf_iv, sf_pos, sf_z, sf_sipm, sf_t0, sf_dens_w = rec["sf"]
        g = rec["g"]
        n_sf = len(sf_pos)
        scifi_feats: Dict[str, Any] = {}
        if n_sf > 0:
            xz_sf = np.vstack([sx0 * sf_z + bx0_val, sx1 * sf_z + bx1_val])  # (2, M)
            yz_sf = np.vstack([sy0 * sf_z + by0_val, sy1 * sf_z + by1_val])  # (2, M)
            pred_sf = np.where(sf_iv[None, :], xz_sf, yz_sf)
            dist_sf = np.abs(pred_sf - sf_pos[None, :])  # (2, M)
            along_sf = np.where(sf_iv[None, :], yz_sf, xz_sf)
            t_sf = sf_t0[None, :] - np.abs(along_sf - sf_sipm[None, :]) / v_sf - sf_z[None, :] / C_LIGHT
            t_view_sf = np.where(sf_iv[None, :], np.array(t_xz_vals)[:, None], np.array(t_yz_vals)[:, None])
            in_t_sf = np.isnan(t_view_sf) | np.isnan(t_sf) | (np.abs(t_sf - t_view_sf) <= t_win)

            min_dist = dist_sf.min(axis=0)
            min_dist_it = np.where(in_t_sf, dist_sf, 1e9).min(axis=0)
        else:
            min_dist = np.empty(0, dtype=np.float32)
            min_dist_it = np.empty(0, dtype=np.float32)

        dens_tot = g["scifi_dens_weight_sum"]
        n_sf_h = int((~sf_iv).sum()) if n_sf > 0 else 0
        n_sf_v = int(sf_iv.sum()) if n_sf > 0 else 0
        for rad, tag in zip(SCIFI_RADII, SCIFI_TAGS):
            mask = min_dist <= rad
            mask_it = min_dist_it <= rad
            pm = float(sf_dens_w[mask].sum()) if n_sf > 0 else 0.0
            pm_v = float(sf_dens_w[mask & sf_iv].sum()) if n_sf > 0 else 0.0
            pm_h = float(sf_dens_w[mask & (~sf_iv)].sum()) if n_sf > 0 else 0.0
            pm_it = float(sf_dens_w[mask_it].sum()) if n_sf > 0 else 0.0
            n_all = int(mask.sum()) if n_sf > 0 else 0
            n_v = int((mask & sf_iv).sum()) if n_sf > 0 else 0
            n_h = int((mask & (~sf_iv)).sum()) if n_sf > 0 else 0
            scifi_feats[f"scifi_dens_pm{tag}"] = pm
            scifi_feats[f"scifi_dens_v_pm{tag}"] = pm_v
            scifi_feats[f"scifi_dens_h_pm{tag}"] = pm_h
            scifi_feats[f"scifi_dens_far{tag}"] = dens_tot - pm
            scifi_feats[f"scifi_dens_iso{tag}"] = (pm / dens_tot) if dens_tot > 0 else 0.0
            scifi_feats[f"scifi_dens_intime_pm{tag}"] = pm_it
            scifi_feats[f"n_scifi_all_hits_pm{tag}"] = n_all
            scifi_feats[f"n_scifi_v_hits_pm{tag}"] = n_v
            scifi_feats[f"n_scifi_h_hits_pm{tag}"] = n_h
            scifi_feats[f"scifi_trk_iso_all_pm{tag}"] = (n_all / g["n_scifi_hits"]) if g["n_scifi_hits"] > 0 else 0.0
            if tag == "2cm":
                n_all_it = int(mask_it.sum()) if n_sf > 0 else 0
                n_v_it = int((mask_it & sf_iv).sum()) if n_sf > 0 else 0
                n_h_it = int((mask_it & (~sf_iv)).sum()) if n_sf > 0 else 0
                scifi_feats["n_scifi_all_hits_pm2cm_intime"] = n_all_it
                scifi_feats["n_scifi_v_hits_pm2cm_intime"] = n_v_it
                scifi_feats["n_scifi_h_hits_pm2cm_intime"] = n_h_it
                scifi_feats["n_scifi_all_hits_pm2cm_outtime"] = n_all - n_all_it
                scifi_feats["n_scifi_v_hits_pm2cm_outtime"] = n_v - n_v_it
                scifi_feats["n_scifi_h_hits_pm2cm_outtime"] = n_h - n_h_it
                scifi_feats["scifi_trk_iso_all"] = scifi_feats[f"scifi_trk_iso_all_pm{tag}"]
                scifi_feats["scifi_trk_iso_h"] = (n_h / n_sf_h) if n_sf_h > 0 else 0.0
                scifi_feats["scifi_trk_iso_v"] = (n_v / n_sf_v) if n_sf_v > 0 else 0.0

        # Track-pair pure 2D XZ & YZ kinematics (permutation- & pairing-invariant)
        dsx0, dsx1 = bx1["ds_det_ids"], bx2["ds_det_ids"]
        dsy0, dsy1 = by1["ds_det_ids"], by2["ds_det_ids"]
        plx0 = {(d % 10000) // 1000 for d in dsx0}
        plx1 = {(d % 10000) // 1000 for d in dsx1}
        ply0 = {(d % 10000) // 1000 for d in dsy0}
        ply1 = {(d % 10000) // 1000 for d in dsy1}
        shared_v = len(dsx0 & dsx1)
        shared_h = len(dsy0 & dsy1)
        union_v = len(dsx0 | dsx1)
        union_h = len(dsy0 | dsy1)
        union_all = union_v + union_h

        dt_xz = abs(t_xz_vals[0] - t_xz_vals[1]) if (np.isfinite(t_xz_vals[0]) and np.isfinite(t_xz_vals[1])) else float("nan")
        dt_yz = abs(t_yz_vals[0] - t_yz_vals[1]) if (np.isfinite(t_yz_vals[0]) and np.isfinite(t_yz_vals[1])) else float("nan")
        valid_dts = [v for v in (dt_xz, dt_yz) if np.isfinite(v)]
        zx = float(det["z_cross_xz"])
        zy = float(det["z_cross_yz"])

        row = dict(g)
        row.update(scifi_feats)
        row.update({
            "split": rec["split"],
            "category": rec["category"],
            "is_signal": rec["is_signal"],
            "partition": rec["partition"],
            "mc_entry": rec["mc_entry"],
            "mc_weight": rec["mc_weight"],
            "n_reco_tracks": 2,
            "ds_out_of_time_hits": ds_out_of_time,
            "n_ds_all_hits_pm3cm": n_ds_all_3,
            "n_ds_v_hits_pm3cm": n_ds_v_3,
            "n_ds_h_hits_pm3cm": n_ds_h_3,
            "n_ds_all_hits_pm3cm_intime": n_ds_v_3_it + n_ds_h_3_it,
            "n_ds_v_hits_pm3cm_intime": n_ds_v_3_it,
            "n_ds_h_hits_pm3cm_intime": n_ds_h_3_it,
            "n_ds_all_hits_pm3cm_outtime": n_ds_all_3 - (n_ds_v_3_it + n_ds_h_3_it),
            "n_ds_v_hits_pm3cm_outtime": n_ds_v_3 - n_ds_v_3_it,
            "n_ds_h_hits_pm3cm_outtime": n_ds_h_3 - n_ds_h_3_it,
            "ds_trk_iso_all": (n_ds_all_3 / g["n_ds_hits"]) if g["n_ds_hits"] > 0 else 0.0,
            "ds_trk_iso_v": (n_ds_v_3 / g["n_ds_v_hits"]) if g["n_ds_v_hits"] > 0 else 0.0,
            "ds_trk_iso_h": (n_ds_h_3 / g["n_ds_h_hits"]) if g["n_ds_h_hits"] > 0 else 0.0,
            "trk_xz_opening_angle": abs(ax0 - ax1),
            "trk_xz_abs_angle_min": min(abs(ax0), abs(ax1)),
            "trk_xz_abs_angle_max": max(abs(ax0), abs(ax1)),
            "trk_xz_z_cross": max(-5000.0, min(5000.0, zx)) if np.isfinite(zx) else float("nan"),
            "trk_xz_sep_target": abs((sx0 * 325.0 + bx0_val) - (sx1 * 325.0 + bx1_val)),
            "trk_xz_sep_ds0": abs((sx0 * 493.0 + bx0_val) - (sx1 * 493.0 + bx1_val)),
            "trk_xz_sep_ds3": abs((sx0 * 543.0 + bx0_val) - (sx1 * 543.0 + bx1_val)),
            "trk_xz_ds_hits_min": min(len(dsx0), len(dsx1)),
            "trk_xz_ds_hits_max": max(len(dsx0), len(dsx1)),
            "trk_xz_ds_hits_diff": abs(len(dsx0) - len(dsx1)),
            "trk_xz_ds_planes_min": min(len(plx0), len(plx1)),
            "trk_xz_ds_planes_max": max(len(plx0), len(plx1)),
            "trk_xz_rms_min": min(rms_x),
            "trk_xz_rms_max": max(rms_x),
            "trk_xz_shared_ds_frac": (shared_v / union_v) if union_v else 0.0,
            "ds_trk_dt_xz": dt_xz,
            "trk_yz_opening_angle": abs(ay0 - ay1),
            "trk_yz_abs_angle_min": min(abs(ay0), abs(ay1)),
            "trk_yz_abs_angle_max": max(abs(ay0), abs(ay1)),
            "trk_yz_z_cross": max(-5000.0, min(5000.0, zy)) if np.isfinite(zy) else float("nan"),
            "trk_yz_sep_target": abs((sy0 * 325.0 + by0_val) - (sy1 * 325.0 + by1_val)),
            "trk_yz_sep_ds0": abs((sy0 * 493.0 + by0_val) - (sy1 * 493.0 + by1_val)),
            "trk_yz_sep_ds3": abs((sy0 * 543.0 + by0_val) - (sy1 * 543.0 + by1_val)),
            "trk_yz_ds_hits_min": min(len(dsy0), len(dsy1)),
            "trk_yz_ds_hits_max": max(len(dsy0), len(dsy1)),
            "trk_yz_ds_hits_diff": abs(len(dsy0) - len(dsy1)),
            "trk_yz_ds_planes_min": min(len(ply0), len(ply1)),
            "trk_yz_ds_planes_max": max(len(ply0), len(ply1)),
            "trk_yz_rms_min": min(rms_y),
            "trk_yz_rms_max": max(rms_y),
            "trk_yz_shared_ds_frac": (shared_h / union_h) if union_h else 0.0,
            "ds_trk_dt_yz": dt_yz,
            "trk_z_cross_mean": 0.5 * (zx + zy) if (np.isfinite(zx) and np.isfinite(zy)) else float("nan"),
            "trk_delta_z_cross": abs(zx - zy) if (np.isfinite(zx) and np.isfinite(zy)) else float("nan"),
            "trk_opening_angle_2d_hypot": math.hypot(abs(ax0 - ax1), abs(ay0 - ay1)),
            "tracks_shared_ds_frac": ((shared_v + shared_h) / union_all) if union_all else 0.0,
            "ds_trk_dt_min": min(valid_dts) if valid_dts else float("nan"),
            "ds_trk_dt_max": max(valid_dts) if valid_dts else float("nan"),
        })
        rows.append(row)
    return rows


def extract_features_for_hough(
    events: List[Dict[str, Any]],
    params: Dict[str, Any],
    executor: ProcessPoolExecutor,
    workers: int,
) -> pd.DataFrame:
    n = len(events)
    chunk_sz = max(1, (n + workers * 2 - 1) // (workers * 2))
    chunks = [(i, min(n, i + chunk_sz), params) for i in range(0, n, chunk_sz)]
    all_rows: List[Dict[str, Any]] = []
    for res in executor.map(_eval_event_chunk, chunks):
        all_rows.extend(res)
    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# 3. Pareto Configuration Discovery + Strict Split & CV XGBoost Evaluation
# ---------------------------------------------------------------------------

def build_hough_config_from_row(base: Dict[str, Any], row: pd.Series) -> Dict[str, Any]:
    bf = float(row["binning_factor"])
    cfg = dict(base)
    cfg.update({
        "max_angle": float(row["max_angle"]),
        "max_opening_angle": float(row["max_opening_angle"]),
        "delta_zCross_max": float(row["delta_zCross_max"]),
        "zCross_max": float(row["zCross_max"]),
        "smooth_full": bool(row["smooth_full"]),
        "sigma": float(row["sigma"]),
        "truncate": float(row["truncate"]),
        "binning_factor": bf,
        "n_yH": int(round(122 * bf)),
        "n_xH": int(round(220 * bf)),
        "ds_time_window": float(row["ds_time_window"]) if bool(row.get("use_time_window", True)) else 0.0,
        "ds_time_ref_rank": int(row["ds_time_ref_rank"]),
        "tolerance": float(row["tolerance"]),
    })
    return cfg


def load_pareto_candidates(sample_dir: str, xml_path: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Select curated Pareto Frontier configs spanning ultra-pure to high-recall tracking."""
    base = tdo.load_xml_baseline(xml_path)
    out: List[Tuple[str, Dict[str, Any]]] = []

    xml_cfg = dict(base)
    xml_cfg["tolerance"] = 0.80
    out.append(("xml_baseline_tol0.8", xml_cfg))

    xml_no_tw = dict(base)
    xml_no_tw["tolerance"] = 0.75
    xml_no_tw["ds_time_window"] = 0.0
    out.append(("xml_notw_tol0.75", xml_no_tw))

    tr_csv = os.path.join(sample_dir, "optuna_dimuon_hough_digi_v5", "trials_train.csv")
    if os.path.isfile(tr_csv):
        tr = pd.read_csv(tr_csv)
        # Deduplicate to best z_phys per efficiency band across eff_nu14
        bands = [
            ("ultra_pure", 0.25, 0.35),
            ("pure_band", 0.35, 0.42),
            ("peak_z", 0.42, 0.48),
            ("mid_balanced", 0.48, 0.56),
            ("mid_recall", 0.56, 0.64),
            ("high_recall", 0.64, 0.78),
        ]
        seen = set()
        for label, lo, hi in bands:
            sub = tr[(tr["eff_nu14"] >= lo) & (tr["eff_nu14"] < hi)].sort_values("z_phys", ascending=False)
            if len(sub):
                r = sub.iloc[0]
                t_name = str(r["trial"])
                sig = (t_name, round(float(r["tolerance"]), 4))
                if sig not in seen:
                    seen.add(sig)
                    tag = t_name if t_name.startswith("trial_") else f"trial_{t_name}"
                    out.append((f"{label}_{tag}_tol{r['tolerance']:.2f}", build_hough_config_from_row(base, r)))

        # Also explicitly include trial_142, trial_173, trial_182, trial_146
        for explicit_t in ("142", "173", "182", "146"):
            sub = tr[tr["trial"].astype(str).isin([explicit_t, f"trial_{explicit_t}"])].sort_values("z_phys", ascending=False)
            if len(sub):
                r = sub.iloc[0]
                t_name = str(r["trial"])
                sig = (t_name, round(float(r["tolerance"]), 4))
                if sig not in seen:
                    seen.add(sig)
                    out.append((f"trial_{explicit_t}_tol{r['tolerance']:.2f}", build_hough_config_from_row(base, r)))
    return out


def eval_train_to_test_xgb(
    df_surv: pd.DataFrame,
    radius_tag: str,
    mode: str,
    lumi_fb: float,
    n_jobs: int = 4,
    xgb_params: Optional[Dict[str, Any]] = None,
    min_bkg_mc: int = 5,
) -> Dict[str, float]:
    """Train XGBoost strictly on `split == 'train'` (with forced_sig) and evaluate on held-out `split == 'test'`."""
    df_tr = df_surv[df_surv["split"] == "train"].reset_index(drop=True)
    df_te = df_surv[(df_surv["split"] == "test") & (df_surv["category"] != "forced_sig")].reset_index(drop=True)
    df_te_fs = df_surv[(df_surv["split"] == "test") & (df_surv["category"] == "forced_sig")].reset_index(drop=True)

    X_tr, feat_cols = tbj.build_feature_matrix(df_tr, radius_tag=radius_tag, mode=mode)
    y_tr = df_tr["is_signal"].to_numpy(dtype=int)
    w_tr = np.ones(len(df_tr), dtype=np.float64)
    is_fs_tr = (df_tr["category"].astype(str) == "forced_sig").to_numpy()
    w_tr[~is_fs_tr] = tbj.compute_physics_weights(df_tr[~is_fs_tr], lumi_fb, 7500.0, 7500.0)
    if (~is_fs_tr).any():
        nat_mean = float(np.mean(w_tr[~is_fs_tr]))
        w_tr[~is_fs_tr] /= max(nat_mean, 1e-12)
    sig_sum_nat = float(w_tr[(y_tr == 1) & (~is_fs_tr)].sum())
    bkg_sum_nat = float(w_tr[(y_tr == 0) & (~is_fs_tr)].sum())
    if sig_sum_nat > 0 and bkg_sum_nat > 0:
        w_tr[(y_tr == 1) & (~is_fs_tr)] *= (bkg_sum_nat / sig_sum_nat) * 0.25
    if is_fs_tr.any():
        fs_raw = df_tr.loc[is_fs_tr, "mc_weight"].to_numpy(dtype=np.float64)
        sig_m = float(np.mean(w_tr[(y_tr == 1) & (~is_fs_tr)])) if ((y_tr == 1) & (~is_fs_tr)).any() else 1.0
        w_tr[is_fs_tr] = (fs_raw / max(float(np.mean(fs_raw)), 1e-12)) * sig_m
    w_tr /= max(float(np.mean(w_tr)), 1e-12)

    clf = tbj.build_estimator("xgboost", xgb_params or {}, seed=42, n_jobs=n_jobs)
    clf.fit(X_tr, y_tr, sample_weight=w_tr)

    X_te, _ = tbj.build_feature_matrix(df_te, radius_tag=radius_tag, mode=mode)
    X_te = X_te[feat_cols]
    y_te = df_te["is_signal"].to_numpy(dtype=int)
    w_phys_te = tbj.compute_physics_weights(df_te, lumi_fb, 7500.0, 7500.0)
    preds_te = clf.predict_proba(X_te)[:, 1]
    scan = tbj.scan_thresholds(y_te, preds_te, w_phys_te, min_bkg_mc=min_bkg_mc)
    best = scan.sort_values(["z_nu", "s_exp"], ascending=[False, False]).iloc[0]

    # Variance-reduced signal rate on test split via forced_sig scaling
    from sklearn.metrics import average_precision_score
    ap_te = float(average_precision_score(y_te, preds_te, sample_weight=w_phys_te)) if (y_te == 1).any() else 0.0
    trk_s_te = float(w_phys_te[y_te == 1].sum())
    trk_b_te = float(w_phys_te[y_te == 0].sum())
    trk_z_te = tbj.asimov_z(trk_s_te, trk_b_te)

    return {
        "test_trk_z": trk_z_te,
        "test_trk_s": trk_s_te,
        "test_trk_b": trk_b_te,
        "test_bdt_ap": ap_te,
        "test_bdt_z": float(best["z_nu"]),
        "test_bdt_thr": float(best["threshold"]),
        "test_bdt_s": float(best["s_exp"]),
        "test_bdt_b": float(best["b_nu"]),
        "test_bdt_k_sig": int(best["k_sig"]),
        "test_bdt_k_bkg": int(best["k_bkg"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-cache", action="store_true", help="Build compact SciFi/US/DS event cache from ROOT + pkl")
    ap.add_argument("--evaluate", action="store_true", help="Run joint Hough x SciFi-R x XGBoost Pareto evaluation")
    ap.add_argument("--sample-dir", default=DEFAULT_SAMPLE_DIR)
    ap.add_argument("--cache", default=DEFAULT_CACHE_PATH)
    ap.add_argument("--xml", default=DEFAULT_XML)
    ap.add_argument("--geo", default=DEFAULT_GEO)
    ap.add_argument("-o", "--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--lumi", type=float, default=68.6)
    ap.add_argument("--optuna-joint", type=int, default=0, help="Optional continuous joint Hough x SciFi-R x XGBoost Optuna trials on train split")
    ap.add_argument("--n-trials", type=int, default=15, help="Nested Optuna XGB trials per fold for top winner")
    ap.add_argument("--min-bkg-mc", type=int, default=5, help="Minimum MC neutrino background events passing threshold to stabilize Z")
    ap.add_argument("--reuse-pareto", action="store_true", help="Reuse existing pareto_joint_results.csv in out_dir if present")
    ap.add_argument("-w", "--workers", type=int, default=12)
    args = ap.parse_args()

    if not args.build_cache and not args.evaluate:
        ap.error("Pass --build-cache and/or --evaluate")

    if args.build_cache:
        build_cache(args.sample_dir, args.cache, args.geo, workers=args.workers)

    if args.evaluate:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[eval] Loading {args.cache} ...", flush=True)
        t0 = time.time()
        with open(args.cache, "rb") as f:
            blob = pickle.load(f)
        events = blob["events"]
        print(f"[eval] Loaded {len(events)} events in {time.time()-t0:.1f}s", flush=True)

        candidates = load_pareto_candidates(args.sample_dir, args.xml)
        print(f"[eval] Evaluating {len(candidates)} Pareto Hough configs x {len(SCIFI_TAGS)} SciFi radii ...", flush=True)

        radii_to_test = ["1cm", "2cm", "3cm", "4cm", "5cm", "multiscale"]
        all_rows: List[Dict[str, Any]] = []
        best_overall = None
        best_df_surv = None
        pareto_csv = out_dir / "pareto_joint_results.csv"
        cand_map = dict(candidates)

        _set_cached_events(events)
        # IMPORTANT: Create ONE single persistent fork pool BEFORE importing/running xgboost or optuna
        # in the parent process, preventing libffi/OpenMP fork state corruption.
        fork_ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=fork_ctx) as ex:
            if args.reuse_pareto and pareto_csv.is_file():
                res_df = pd.read_csv(pareto_csv)
                rob = res_df[res_df["cv_k_bkg"] >= args.min_bkg_mc]
                pick_df = (rob if len(rob) else res_df).sort_values(["cv_bdt_z", "test_bdt_z", "cv_oof_ap"], ascending=False)
                best_overall = dict(pick_df.iloc[0])
                print(
                    f"[eval] Reused {len(res_df)} rows from {pareto_csv}; "
                    f"top robust winner (k_bkg>={args.min_bkg_mc}): {best_overall['config']} "
                    f"R={best_overall['radius_tag']} Z_cv={best_overall['cv_bdt_z']:.4f}",
                    flush=True,
                )
                best_cfg = cand_map.get(best_overall["config"])
                if best_cfg is not None:
                    best_df_surv = extract_features_for_hough(events, best_cfg, ex, args.workers)
                    r_use_b = "3cm" if best_overall["radius_tag"] == "multiscale" else best_overall["radius_tag"]
                    chk_cv = tbj.evaluate_config(
                        best_df_surv, df_pmu=None, radius_tag=r_use_b, mode=best_overall["mode"], model_name="xgboost",
                        n_folds=5, n_inner_folds=4, n_trials=0,
                        lumi_fb=args.lumi, nu14_lumi_fb=15000.0, nu12_lumi_fb=15000.0,
                        forced_sig_train_scale=1.0, n_jobs=min(args.workers, 6), min_bkg_mc=args.min_bkg_mc,
                    )
                    best_overall["cv_bdt_z"] = float(chk_cv["z_nu"])
            else:
                for name, hcfg in candidates:
                    ts = time.time()
                    df_surv = extract_features_for_hough(events, hcfg, ex, args.workers)
                    if len(df_surv) == 0:
                        continue
                    n_sig_surv = int(((df_surv["category"] == "signal") & (df_surv["is_signal"] == 1)).sum())
                    n_fs_surv = int((df_surv["category"] == "forced_sig").sum())
                    n_bkg_surv = int((df_surv["is_signal"] == 0).sum())
                    w_all_nat = df_surv[df_surv["category"] != "forced_sig"]
                    phys_w_all = tbj.compute_physics_weights(w_all_nat, args.lumi, 15000.0, 15000.0)
                    y_all = w_all_nat["is_signal"].to_numpy(dtype=int)
                    trk_s_30 = float(phys_w_all[y_all == 1].sum())
                    trk_b_30 = float(phys_w_all[y_all == 0].sum())
                    trk_z_30 = tbj.asimov_z(trk_s_30, trk_b_30)

                    print(
                        f"\n--- [{name}] ({time.time()-ts:.1f}s) surv: nu14_sig={n_sig_surv}/398 "
                        f"forced={n_fs_surv} bkg={n_bkg_surv} | Tracking-only Z_30k={trk_z_30:.4f} "
                        f"(s={trk_s_30:.3f}, b={trk_b_30:.3f}) ---",
                        flush=True,
                    )

                    for rtag in radii_to_test:
                        mode = "multiscale" if rtag == "multiscale" else "transformed"
                        r_use = "3cm" if rtag == "multiscale" else rtag
                        te_res = eval_train_to_test_xgb(
                            df_surv, radius_tag=r_use, mode=mode, lumi_fb=args.lumi,
                            n_jobs=min(args.workers, 6), min_bkg_mc=args.min_bkg_mc,
                        )
                        cv_res = tbj.evaluate_config(
                            df_surv, df_pmu=None, radius_tag=r_use, mode=mode, model_name="xgboost",
                            n_folds=5, n_inner_folds=4, n_trials=0,
                            lumi_fb=args.lumi, nu14_lumi_fb=15000.0, nu12_lumi_fb=15000.0,
                            forced_sig_train_scale=1.0, n_jobs=min(args.workers, 6),
                            min_bkg_mc=args.min_bkg_mc,
                        )
                        rec = {
                            "config": name,
                            "radius_tag": rtag,
                            "mode": mode,
                            "tolerance": hcfg["tolerance"],
                            "ds_time_window": hcfg.get("ds_time_window", 0.0),
                            "ds_time_ref_rank": hcfg.get("ds_time_ref_rank", 1),
                            "max_angle": hcfg["max_angle"],
                            "max_opening_angle": hcfg["max_opening_angle"],
                            "delta_zCross_max": hcfg["delta_zCross_max"],
                            "zCross_max": hcfg["zCross_max"],
                            "binning_factor": hcfg["binning_factor"],
                            "sigma": hcfg["sigma"],
                            "truncate": hcfg["truncate"],
                            "nu14_sig_surv": n_sig_surv,
                            "forced_sig_surv": n_fs_surv,
                            "bkg_surv": n_bkg_surv,
                            "trk_s_exp": trk_s_30,
                            "trk_b_exp": trk_b_30,
                            "trk_z_30k": trk_z_30,
                            "cv_oof_ap": cv_res["oof_ap"],
                            "cv_oof_auc": cv_res["oof_auc"],
                            "cv_bdt_z": cv_res["z_nu"],
                            "cv_bdt_thr": cv_res["best_threshold"],
                            "cv_s_exp": cv_res["s_exp"],
                            "cv_b_nu": cv_res["b_nu"],
                            "cv_k_sig": cv_res["k_sig"],
                            "cv_k_bkg": cv_res["k_bkg"],
                            **te_res,
                        }
                        all_rows.append(rec)
                        print(
                            f"  R={rtag:10s} | CV AP={cv_res['oof_ap']:.4f} Z_cv={cv_res['z_nu']:.4f} "
                            f"(s={cv_res['s_exp']:.3f}, b={cv_res['b_nu']:.3f}, k_bkg={cv_res['k_bkg']}) | "
                            f"Holdout Z_test={te_res['test_bdt_z']:.4f} (AP={te_res['test_bdt_ap']:.4f})",
                            flush=True,
                        )
                        if best_overall is None or (rec["cv_bdt_z"], rec["cv_oof_ap"]) > (best_overall["cv_bdt_z"], best_overall["cv_oof_ap"]):
                            best_overall = rec
                            best_df_surv = df_surv

                res_df = pd.DataFrame(all_rows).sort_values(["cv_bdt_z", "test_bdt_z", "cv_oof_ap"], ascending=False)
                res_df.to_csv(pareto_csv, index=False)

            # Optional continuous joint Optuna co-optimization reusing the SAME pre-XGB fork pool `ex`
            if args.optuna_joint > 0 and best_overall is not None:
                import optuna
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                base_xml = tdo.load_xml_baseline(args.xml)
                print(f"\n[*] Running {args.optuna_joint} continuous joint Hough x SciFi-R x XGBoost Optuna trials on train split...", flush=True)

                def joint_obj(trial: optuna.Trial) -> float:
                    bf = trial.suggest_float("binning_factor", 6.5, 10.5)
                    cfg = dict(base_xml)
                    cfg.update({
                        "max_angle": trial.suggest_float("max_angle", 0.13, 0.24),
                        "max_opening_angle": trial.suggest_float("max_opening_angle", 0.17, 0.26),
                        "delta_zCross_max": trial.suggest_float("delta_zCross_max", 120.0, 220.0),
                        "zCross_max": trial.suggest_float("zCross_max", 385.0, 440.0),
                        "sigma": trial.suggest_float("sigma", 0.35, 1.15),
                        "truncate": trial.suggest_float("truncate", 3.0, 4.5),
                        "binning_factor": bf,
                        "n_yH": int(round(122 * bf)),
                        "n_xH": int(round(220 * bf)),
                        "ds_time_window": trial.suggest_float("ds_time_window", 2.0, 6.0),
                        "ds_time_ref_rank": trial.suggest_int("ds_time_ref_rank", 2, 5),
                        "tolerance": trial.suggest_float("tolerance", 0.55, 1.10),
                    })
                    rtag = trial.suggest_categorical("radius_tag", ["1cm", "2cm", "3cm", "4cm", "5cm", "multiscale"])
                    mode = "multiscale" if rtag == "multiscale" else "transformed"
                    r_use = "3cm" if rtag == "multiscale" else rtag
                    df_sub = extract_features_for_hough(events, cfg, ex, args.workers)
                    df_tr_only = df_sub[df_sub["split"] == "train"].reset_index(drop=True)
                    if (df_tr_only["category"] == "signal").sum() < 20 or (df_tr_only["is_signal"] == 0).sum() < 20:
                        return 0.0
                    cv_tr = tbj.evaluate_config(
                        df_tr_only, df_pmu=None, radius_tag=r_use, mode=mode, model_name="xgboost",
                        n_folds=5, n_inner_folds=4, n_trials=0,
                        lumi_fb=args.lumi, nu14_lumi_fb=7500.0, nu12_lumi_fb=7500.0,
                        forced_sig_train_scale=1.0, n_jobs=min(args.workers, 6),
                        min_bkg_mc=args.min_bkg_mc,
                    )
                    te_res = eval_train_to_test_xgb(
                        df_sub, radius_tag=r_use, mode=mode, lumi_fb=args.lumi,
                        n_jobs=min(args.workers, 6), min_bkg_mc=args.min_bkg_mc,
                    )
                    trial.set_user_attr("train_cv_z", cv_tr["z_nu"])
                    trial.set_user_attr("train_cv_ap", cv_tr["oof_ap"])
                    trial.set_user_attr("train_cv_k_bkg", cv_tr["k_bkg"])
                    trial.set_user_attr("test_bdt_z", te_res["test_bdt_z"])
                    trial.set_user_attr("test_bdt_ap", te_res["test_bdt_ap"])
                    trial.set_user_attr("test_bdt_k_bkg", te_res["test_bdt_k_bkg"])
                    trial.set_user_attr("nu14_sig_surv", int((df_sub["category"] == "signal").sum()))
                    trial.set_user_attr("bkg_surv", int((df_sub["is_signal"] == 0).sum()))
                    print(
                        f"  [optuna {trial.number:02d}] surv=({int((df_sub['category']=='signal').sum())},{int((df_sub['is_signal']==0).sum())}) "
                        f"R={rtag:10s} tol={cfg['tolerance']:.2f} | train_Z={cv_tr['z_nu']:.4f} (AP={cv_tr['oof_ap']:.4f}, k_bkg={cv_tr['k_bkg']}) "
                        f"| test_Z={te_res['test_bdt_z']:.4f} (k_bkg={te_res['test_bdt_k_bkg']})",
                        flush=True,
                    )
                    return float(cv_tr["z_nu"])

                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
                # Seed Optuna with top Pareto winners (e.g. trial_123 + mid_balanced_trial_162)
                seen_seeds = set()
                seed_rows = [best_overall]
                for extra_cfg in ("mid_balanced_trial_162_tol0.75", "peak_z_trial_162_tol0.80", "trial_173_tol0.80"):
                    m = res_df[res_df["config"] == extra_cfg]
                    if len(m):
                        seed_rows.append(dict(m.sort_values("cv_bdt_z", ascending=False).iloc[0]))
                for sr in seed_rows:
                    key = (round(float(sr["binning_factor"]), 4), round(float(sr["tolerance"]), 4), str(sr["radius_tag"]))
                    if key in seen_seeds:
                        continue
                    seen_seeds.add(key)
                    study.enqueue_trial({
                        "binning_factor": float(sr["binning_factor"]),
                        "max_angle": float(sr["max_angle"]),
                        "max_opening_angle": float(sr["max_opening_angle"]),
                        "delta_zCross_max": float(sr["delta_zCross_max"]),
                        "zCross_max": float(sr["zCross_max"]),
                        "sigma": float(sr["sigma"]),
                        "truncate": float(sr["truncate"]),
                        "ds_time_window": max(2.0, min(6.0, float(sr["ds_time_window"]))),
                        "ds_time_ref_rank": max(2, min(5, int(sr["ds_time_ref_rank"]))),
                        "tolerance": max(0.55, min(1.10, float(sr["tolerance"]))),
                        "radius_tag": str(sr["radius_tag"]),
                    })

                study.optimize(joint_obj, n_trials=args.optuna_joint)
                j_rows = []
                for tr_item in study.trials:
                    if tr_item.value is not None:
                        j_rows.append({"trial": tr_item.number, **tr_item.params, **tr_item.user_attrs})
                pd.DataFrame(j_rows).sort_values("train_cv_z", ascending=False).to_csv(out_dir / "joint_optuna_trials.csv", index=False)
                bp = study.best_trial
                print(
                    f"[joint optuna best trial {bp.number}] train_cv_z={bp.user_attrs['train_cv_z']:.4f} "
                    f"holdout test_bdt_z={bp.user_attrs['test_bdt_z']:.4f} R={bp.params['radius_tag']} tol={bp.params['tolerance']:.2f}",
                    flush=True,
                )
                bf_b = float(bp.params["binning_factor"])
                opt_cfg = dict(base_xml)
                opt_cfg.update({
                    "max_angle": float(bp.params["max_angle"]),
                    "max_opening_angle": float(bp.params["max_opening_angle"]),
                    "delta_zCross_max": float(bp.params["delta_zCross_max"]),
                    "zCross_max": float(bp.params["zCross_max"]),
                    "sigma": float(bp.params["sigma"]),
                    "truncate": float(bp.params["truncate"]),
                    "binning_factor": bf_b,
                    "n_yH": int(round(122 * bf_b)),
                    "n_xH": int(round(220 * bf_b)),
                    "ds_time_window": float(bp.params["ds_time_window"]),
                    "ds_time_ref_rank": int(bp.params["ds_time_ref_rank"]),
                    "tolerance": float(bp.params["tolerance"]),
                })
                opt_df = extract_features_for_hough(events, opt_cfg, ex, args.workers)
                opt_r = bp.params["radius_tag"]
                opt_mode = "multiscale" if opt_r == "multiscale" else "transformed"
                opt_cv = tbj.evaluate_config(
                    opt_df, df_pmu=None, radius_tag=("3cm" if opt_r == "multiscale" else opt_r),
                    mode=opt_mode, model_name="xgboost", n_folds=5, n_inner_folds=4, n_trials=0,
                    lumi_fb=args.lumi, nu14_lumi_fb=15000.0, nu12_lumi_fb=15000.0,
                    forced_sig_train_scale=1.0, n_jobs=min(args.workers, 6),
                    min_bkg_mc=args.min_bkg_mc,
                )
                print(f"[joint optuna vs pareto 30k CV] optuna Z_cv={opt_cv['z_nu']:.4f} vs pareto Z_cv={best_overall['cv_bdt_z']:.4f}", flush=True)
                if opt_cv["z_nu"] > best_overall["cv_bdt_z"]:
                    best_overall = {
                        **best_overall,
                        **opt_cfg,
                        "config": f"joint_optuna_trial_{bp.number}",
                        "radius_tag": opt_r,
                        "mode": opt_mode,
                        "cv_oof_ap": opt_cv["oof_ap"],
                        "cv_oof_auc": opt_cv["oof_auc"],
                        "cv_bdt_z": opt_cv["z_nu"],
                        "test_bdt_z": bp.user_attrs["test_bdt_z"],
                    }
                    best_df_surv = opt_df

        # Nested Optuna full tune on top overall winner (config, R*, mode)
        if best_overall is not None and best_df_surv is not None and args.n_trials > 0:
            best_r = "3cm" if best_overall["radius_tag"] == "multiscale" else best_overall["radius_tag"]
            print(
                f"\n[*] Running {args.n_trials}-trial nested Optuna on overall joint winner: "
                f"{best_overall['config']} R={best_overall['radius_tag']} ...",
                flush=True,
            )
            final_cv = tbj.evaluate_config(
                best_df_surv, df_pmu=None, radius_tag=best_r, mode=best_overall["mode"], model_name="xgboost",
                n_folds=5, n_inner_folds=4, n_trials=args.n_trials,
                lumi_fb=args.lumi, nu14_lumi_fb=15000.0, nu12_lumi_fb=15000.0,
                forced_sig_train_scale=1.0, n_jobs=min(args.workers, 8),
                min_bkg_mc=args.min_bkg_mc,
            )
            best_df_surv.to_parquet(out_dir / "best_tracking_features.parquet", index=False)
            final_cv["feature_importance"].to_csv(out_dir / "best_feature_importance.csv", index=False)
            oof_out = final_cv["df_nat"].copy()
            oof_out["oof"] = final_cv["oof_preds"]
            oof_out.to_parquet(out_dir / "best_oof_predictions.parquet", index=False)

            with open(out_dir / "joint_recommended.json", "w") as f:
                json.dump({
                    "best_grid": {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in best_overall.items()},
                    "tuned_cv": {
                        "oof_ap": final_cv["oof_ap"],
                        "oof_auc": final_cv["oof_auc"],
                        "z_nu": final_cv["z_nu"],
                        "best_threshold": final_cv["best_threshold"],
                        "s_exp": final_cv["s_exp"],
                        "b_nu": final_cv["b_nu"],
                        "k_sig": final_cv["k_sig"],
                        "k_bkg": final_cv["k_bkg"],
                        "top_15_features": final_cv["feature_importance"].head(15).to_dict(orient="records"),
                    },
                }, f, indent=2)
            bf_fin = float(best_overall["binning_factor"])
            xml_snippet = (
                f"  <!-- Joint Hough x SciFi-R({best_overall['radius_tag']}) x XGBoost winner: {best_overall['config']} "
                f"(Z_nu={final_cv['z_nu']:.4f}, AP={final_cv['oof_ap']:.4f}) -->\n"
                f"  <max_angle unit=\"rad\"> {best_overall['max_angle']:.6g} </max_angle>\n"
                f"  <max_opening_angle unit=\"rad\"> {best_overall['max_opening_angle']:.6g} </max_opening_angle>\n"
                f"  <delta_zCross_max unit=\"cm\"> {best_overall['delta_zCross_max']:.6g} </delta_zCross_max>\n"
                f"  <zCross_max unit=\"cm\"> {best_overall['zCross_max']:.6g} </zCross_max>\n"
                f"  <ds_time_window unit=\"ns\"> {best_overall['ds_time_window']:.6g} </ds_time_window>\n"
                f"  <ds_time_ref_rank> {int(best_overall['ds_time_ref_rank'])} </ds_time_ref_rank>\n"
                f"  <tolerance unit=\"cm\"> {best_overall['tolerance']:.6g} </tolerance>\n"
                f"  <smooth_full> 1 </smooth_full>\n"
                f"  <sigma> {best_overall['sigma']:.6g} </sigma>\n"
                f"  <truncate> {best_overall['truncate']:.6g} </truncate>\n"
                f"  <N_yH_bins> {int(round(122 * bf_fin))} </N_yH_bins>\n"
                f"  <N_xH_bins> {int(round(220 * bf_fin))} </N_xH_bins>\n"
            )
            with open(out_dir / "dimuon_DS_recommended_fragment.xml", "w") as f:
                f.write(xml_snippet)
            print(
                f"[final joint winner] {best_overall['config']} + XGBoost({best_overall['radius_tag']}): "
                f"Z_nu={final_cv['z_nu']:.4f} AP={final_cv['oof_ap']:.4f} AUC={final_cv['oof_auc']:.4f} "
                f"(s={final_cv['s_exp']:.3f}, b={final_cv['b_nu']:.3f})",
                flush=True,
            )

        # Clean summary plots: Pareto Frontier + (Hough config x SciFi radius) heatmap
        best_per_cfg = res_df.sort_values(["cv_bdt_z", "cv_oof_ap"], ascending=False).groupby("config", as_index=False).first()
        best_per_cfg = best_per_cfg.sort_values("nu14_sig_surv")
        fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
        ax.plot(best_per_cfg["nu14_sig_surv"], best_per_cfg["trk_z_30k"], "o--", lw=1.8, color="tab:gray", label="Tracking-only $Z_{\\nu}$")
        ax.plot(best_per_cfg["nu14_sig_surv"], best_per_cfg["cv_bdt_z"], "s-", lw=2.2, color="tab:red", label="Tracking + XGBoost ($R^*$) CV $Z_{\\nu}$")
        ax.plot(best_per_cfg["nu14_sig_surv"], best_per_cfg["test_bdt_z"], "^:", lw=1.6, color="tab:blue", label="Strict Holdout Test $Z_{\\nu}$")
        for _, row in best_per_cfg.iterrows():
            ax.annotate(row["config"].split("_tol")[0], (row["nu14_sig_surv"], row["cv_bdt_z"]),
                        textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
        ax.set_xlabel(r"Real $\nu_\mu$ Direct Charm Signal Events Passing Tracking (30,000 $\mathrm{fb}^{-1}$)")
        ax.set_ylabel(rf"Asimov Significance $Z_\nu$ ({args.lumi:.1f} $\mathrm{{fb}}^{{-1}}$)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", frameon=False)
        tbj._add_snd_label(ax, args.lumi)
        fig.tight_layout()
        fig.savefig(out_dir / "joint_pareto_curve.png", bbox_inches="tight")
        plt.close(fig)

        # Heatmap of CV Z_nu over Hough configs x SciFi proximity radius
        rad_order = ["1cm", "2cm", "3cm", "4cm", "5cm", "multiscale"]
        piv = res_df.pivot(index="config", columns="radius_tag", values="cv_bdt_z")
        piv = piv[[c for c in rad_order if c in piv.columns]]
        cfg_order = res_df.groupby("config")["nu14_sig_surv"].first().sort_values().index.tolist()
        piv = piv.reindex(cfg_order)
        fig, ax = plt.subplots(figsize=(8.8, 6.2), dpi=150)
        im = ax.imshow(piv.to_numpy(dtype=float), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns.tolist(), fontsize=9)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([c.replace("_tol", "\ntol=") for c in piv.index], fontsize=8)
        for ii in range(piv.shape[0]):
            for jj in range(piv.shape[1]):
                val = piv.iloc[ii, jj]
                if np.isfinite(val):
                    ax.text(jj, ii, f"{val:.3f}", ha="center", va="center", color="white" if val < 0.86 else "black", fontsize=7.5)
        cbar = fig.colorbar(im, ax=ax, shrink=0.88)
        cbar.set_label(rf"5-fold Group CV $Z_\nu$ ({args.lumi:.1f} $\mathrm{{fb}}^{{-1}}$)")
        ax.set_xlabel("Extrapolated DS-Track SciFi Proximity Radius $R$")
        fig.tight_layout()
        fig.savefig(out_dir / "joint_radius_heatmap.png", bbox_inches="tight")
        plt.close(fig)

        print(f"[eval] Saved Pareto table & plots under {out_dir}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
