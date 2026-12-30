#!/usr/bin/env python3
"""Build MinPE Hough-tuning samples with the `houghTuning` prefilter applied on MinPE hits.

Samples (each split into train = odd partitions/entries, test = even):
  genie_sig : GENIE direct charm dimuon (mctruth.is_direct_charm_decay), all passing events kept
  genie_ind : GENIE indirect charm dimuon (kept for reference, not used as signal or background)
  genie_bkg : GENIE inclusive background (neither direct nor indirect), deterministic random
              subsample of passing events; the full passing count is stored for normalization
  pmu_bkg   : pmu2022 passing muons, MinPE-redigitized per event (only events that pass the
              timing and DS-dimuon cuts on the original digitization can pass after MinPE,
              since MinPE only removes hits); carries the FLUKA mc_weight
  pgun_sig  : TwoMuons particle gun (MinPE file), DS-dimuon cut only

Cuts are the C++ functors of scripts/prefilter.py configured from the `houghTuning` cutset
(SciFi-DS timing, no veto hits, DS dimuon activity), evaluated on MinPE Digi_MuFilterHits.

Signal/background labels come from mctruth in newP8/<p>/..._2MuTrks_truth.root, matched by entry
number to newP8_minpe/<p>/..._digMinPE.root (whose own mctruth copy is broken); the entry counts are
checked per partition.

Usage:
  python3 pgun/scripts/build_minpe_hough_samples.py --out-dir /eos/.../hough_tuning/minpe_v2 -w 12
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pgun" / "scripts"))

EOS = "/eos/user/i/idioniso/snd-numu-charm"
GENIE_TRUTH = EOS + "/data/newP8/{p}/sndLHC.Genie-TGeant4_MCEB_dig_2MuTrks_truth.root"
GENIE_MINPE = EOS + "/data/newP8_minpe/{p}/sndLHC.Genie-TGeant4_MCEB_digMinPE.root"
GEOFILE = EOS + "/data/newP8/1/geofile_full.Genie-TGeant4.root"
PMU_FILE = EOS + "/data/pmu2022/sndLHC.Ntuple-TGeant4-160urad_100e6pp_FlukaEcut10_MCEB_digCPP_2MuTrks_truth.root"
PMU_CUT_CSV = EOS + "/prefiltered/pmu2022/failed_cuts_pmu2022.csv"
PGUN_FILE = EOS + "/data/particle_gun_dimuon/sndLHC.TwoMuons-TGeant4_digMinPE.root"
PGUN_GEOFILE = EOS + "/data/particle_gun_dimuon/geofile_full.TwoMuons-TGeant4.root"
CUT_CONFIG = REPO_ROOT / "config/prefilter_cutflow_config.yaml"

# newP8: 1000 partitions = 15000 fb^-1 (prefilter --nu-scaling 0.0045333 = 68/15000)
GENIE_LUMI_PER_PARTITION_FB = 15.0

# Per-process globals set by _init_worker
ROOT = None
_bar_geo = None
_cuts = None


def _split_of(n: int) -> str:
    return "train" if n % 2 == 1 else "test"


def _keep_bkg(part: int, entry: int, frac: float) -> bool:
    return (zlib.crc32(f"{part}:{entry}".encode()) % 1_000_000) < frac * 1_000_000


def _make_cuts():
    from snd import load_cutflow_config, VetoCut, SciFiDSTimeCut, DSDimuonActivityCut

    cuts = load_cutflow_config(str(CUT_CONFIG), cutset="houghTuning")["cuts"]

    def cfg(fid):
        return next(c for c in cuts if c.get("filter") == fid)

    t, v, d = cfg("pass_scifi_ds_timing_cut"), cfg("pass_veto_cut"), cfg("pass_ds_dimuon_cut")
    return {
        "timing": SciFiDSTimeCut(min_delta_t=t.get("min_delta_t", 0.0), require_valid=t.get("require_valid", True),
                                 reversed=t.get("reversed", False)),
        "veto": VetoCut(min_hits=v.get("min_hits", 0), max_hits=v.get("max_hits", 0),
                        require_valid=v.get("require_valid", False), time_threshold=v.get("time_threshold", 0.3),
                        use_timing=v.get("use_timing", True)),
        "dimuon": DSDimuonActivityCut(min_planes_dimuon=d.get("min_planes_dimuon", 3),
                                      min_hits_dimuon=d.get("min_hits_dimuon", 2),
                                      min_planes_other=d.get("min_planes_other", 3),
                                      min_hits_other=d.get("min_hits_other", 1),
                                      require_valid=d.get("require_valid", False),
                                      reversed=d.get("reversed", False)),
    }


def _init_worker(geofile: str = GEOFILE):
    global ROOT, _bar_geo, _cuts
    import ROOT as _R
    ROOT = _R
    ROOT.gROOT.SetBatch(True)
    ROOT.gErrorIgnoreLevel = ROOT.kWarning
    from snd import load_trident_libraries
    load_trident_libraries(str(REPO_ROOT))
    import SndlhcGeo
    from extract_hough_caches import get_bar_geometry
    _bar_geo = get_bar_geometry(SndlhcGeo.GeoInterface(geofile))
    _cuts = _make_cuts()


def _passes(mufi, scifi) -> bool:
    return bool(_cuts["timing"](scifi, mufi)) and bool(_cuts["veto"](mufi, scifi)) and bool(_cuts["dimuon"](mufi))


def _pack(mufi_hits, **extra) -> Optional[Dict[str, Any]]:
    """Pack valid DS hits into the (3, N) layout used by tune_dimuon_hough.
    `t` is the earliest of the bar's SiPM times (ns in MC), NaN if the hit has none."""
    pos, dims, vert, det, tim = [], [], [], [], []
    for hit in mufi_hits:
        if not hit.isValid():
            continue
        did = hit.GetDetectorID()
        if did // 10000 != 3:
            continue
        g = _bar_geo.get(did)
        if not g:
            continue
        x, y, z, dx, dy, dz, is_vert = g
        pos.append((x, y, z))
        dims.append((dx, dy, dz))
        vert.append(is_vert)
        det.append(did)
        times = [v for _, v in hit.GetAllTimes()]
        tim.append(min(times) if times else np.nan)
    if not det:
        return None
    det = np.asarray(det, dtype=np.int64)
    vert = np.asarray(vert, dtype=bool)
    system = np.full(len(det), 3, dtype=np.int64)
    n_pl_h = len(set((det[~vert] % 10000) // 1000))
    n_pl_v = len(set((det[vert] % 10000) // 1000))
    ev = {
        "pos": np.asarray(pos, dtype=np.float64).T,
        "d": np.asarray(dims, dtype=np.float64).T,
        "vert": vert,
        "system": system,
        "det_id": det,
        "t": np.asarray(tim, dtype=np.float64),
        "has_min_planes": n_pl_h >= 3 and n_pl_v >= 3,
    }
    ev.update(extra)
    return ev


# ---------------------------------------------------------------------------
# GENIE
# ---------------------------------------------------------------------------

def _genie_partition(args) -> Dict[str, Any]:
    part, bkg_frac = args
    out = {"part": part, "status": "ok", "n_events": 0,
           "n_total": {"sig": 0, "ind": 0, "bkg": 0}, "n_pass": {"sig": 0, "ind": 0, "bkg": 0},
           "events": {"sig": [], "ind": [], "bkg": []}}
    f_tr_path, f_min_path = GENIE_TRUTH.format(p=part), GENIE_MINPE.format(p=part)
    if not (os.path.exists(f_tr_path) and os.path.exists(f_min_path)):
        out["status"] = "missing"
        return out

    f_tr = ROOT.TFile.Open(f_tr_path, "READ")
    m = f_tr.Get("mctruth") if f_tr and not f_tr.IsZombie() else None
    if not m:
        out["status"] = "bad_truth"
        return out
    m.SetBranchStatus("*", 0)
    for b in ("is_direct_charm_decay", "is_indirect_charm_decay", "mc_weight"):
        m.SetBranchStatus(b, 1)
    labels = []
    for i in range(int(m.GetEntries())):
        m.GetEntry(i)
        cat = "sig" if m.is_direct_charm_decay else ("ind" if m.is_indirect_charm_decay else "bkg")
        labels.append((cat, float(m.mc_weight)))
    f_tr.Close()

    f_min = ROOT.TFile.Open(f_min_path, "READ")
    t = f_min.Get("cbmsim") if f_min and not f_min.IsZombie() else None
    if not t:
        out["status"] = "bad_minpe"
        return out
    if int(t.GetEntries()) != len(labels):
        out["status"] = f"entry_mismatch({t.GetEntries()}!={len(labels)})"
        f_min.Close()
        return out
    t.SetBranchStatus("*", 0)
    t.SetBranchStatus("Digi_MuFilterHits*", 1)
    t.SetBranchStatus("Digi_ScifiHits*", 1)

    out["n_events"] = len(labels)
    for i, (cat, w) in enumerate(labels):
        out["n_total"][cat] += 1
        t.GetEntry(i)
        if not _passes(t.Digi_MuFilterHits, t.Digi_ScifiHits):
            continue
        out["n_pass"][cat] += 1
        if cat == "bkg" and not _keep_bkg(part, i, bkg_frac):
            continue
        ev = _pack(t.Digi_MuFilterHits, part=part, entry=i, weight=w, category=cat)
        if ev is not None:
            out["events"][cat].append(ev)
    f_min.Close()
    return out


def build_genie(parts: List[int], bkg_frac: float, workers: int) -> Dict[str, Any]:
    res = {s: {"genie_sig": [], "genie_ind": [], "genie_bkg": [],
               "meta": {"partitions": 0, "n_events": 0, "n_total": {"sig": 0, "ind": 0, "bkg": 0},
                        "n_pass": {"sig": 0, "ind": 0, "bkg": 0}}} for s in ("train", "test")}
    bad = []
    t0 = time.time()
    with Pool(workers, initializer=_init_worker) as pool:
        for k, r in enumerate(pool.imap_unordered(_genie_partition, [(p, bkg_frac) for p in parts]), 1):
            if r["status"] != "ok":
                bad.append((r["part"], r["status"]))
            else:
                s = res[_split_of(r["part"])]
                s["meta"]["partitions"] += 1
                s["meta"]["n_events"] += r["n_events"]
                for c in ("sig", "ind", "bkg"):
                    s["meta"]["n_total"][c] += r["n_total"][c]
                    s["meta"]["n_pass"][c] += r["n_pass"][c]
                s["genie_sig"] += r["events"]["sig"]
                s["genie_ind"] += r["events"]["ind"]
                s["genie_bkg"] += r["events"]["bkg"]
            if k % 100 == 0:
                tr = res["train"]["meta"]["n_pass"]
                print(f"[GENIE {time.time() - t0:6.0f}s] {k}/{len(parts)} partitions | train pass "
                      f"sig={tr['sig']} bkg={tr['bkg']} | bad={len(bad)}", flush=True)
    for s in res.values():
        s["meta"].update({"bkg_keep_frac": bkg_frac,
                          "lumi_fb": s["meta"]["partitions"] * GENIE_LUMI_PER_PARTITION_FB})
    if bad:
        print(f"[!] {len(bad)} partitions skipped: {bad[:20]}{' ...' if len(bad) > 20 else ''}", flush=True)
    res["bad_partitions"] = bad
    return res


# ---------------------------------------------------------------------------
# pmu2022 passing muons (per-event MinPE)
# ---------------------------------------------------------------------------

def build_pmu() -> Dict[str, Any]:
    from scripts.qdc_calib.redigitize_newp8_minpe import bar_fires, copy_hit
    import scripts.qdc_calib.min_pe as mpe

    calc = mpe.MinPE(year=2022, is_testbeam=False, include_dispersion=True,
                     k_factors_csv=str(REPO_ROOT / "config/sipm_photoelectron_reduction_factors_v2.csv"))
    cand = []
    with open(PMU_CUT_CSV) as fh:
        for row in csv.DictReader(fh):
            if row["SciFi_DS_Timing"] == "1" and row["DS_Dimuon_Activity"] == "1":
                cand.append(int(row["entry"]))
    print(f"[pmu] {len(cand)} candidates pass timing+DS-dimuon on the original digitization", flush=True)

    f = ROOT.TFile.Open(PMU_FILE, "READ")
    t, m = f.Get("cbmsim"), f.Get("mctruth")
    n_entries = int(t.GetEntries())
    assert m and int(m.GetEntries()) == n_entries
    t.SetBranchStatus("*", 0)
    for b in ("Digi_MuFilterHits*", "Digi_ScifiHits*", "MuFilterPoint*"):
        t.SetBranchStatus(b, 1)
    m.SetBranchStatus("*", 0)
    m.SetBranchStatus("mc_weight", 1)

    kept = ROOT.TClonesArray("MuFilterHit")
    res = {s: {"pmu_bkg": [], "meta": {"n_events": 0, "n_candidates": 0, "n_pass_orig": 0, "n_pass": 0,
                                         "w_total": 0.0, "w_pass": 0.0}} for s in ("train", "test")}
    # Generated events and weight per split (for fake rates), from the CSV rather than a 1.1M-entry read
    with open(PMU_CUT_CSV) as fh:
        for row in csv.DictReader(fh):
            s = res[_split_of(int(row["entry"]))]["meta"]
            s["n_events"] += 1
            s["w_total"] += float(row["mc_weight"])

    t0 = time.time()
    for k, e in enumerate(cand, 1):
        t.GetEntry(e)
        m.GetEntry(e)
        split = res[_split_of(e)]
        split["meta"]["n_candidates"] += 1
        if _passes(t.Digi_MuFilterHits, t.Digi_ScifiHits):
            split["meta"]["n_pass_orig"] += 1
        rng = np.random.default_rng(zlib.crc32(f"pmu2022:{e}".encode()))
        by_bar = calc.group_mcpoints_by_bar(t.MuFilterPoint)
        kept.Delete()
        n = 0
        for h in t.Digi_MuFilterHits:
            if bar_fires(calc, h.GetDetectorID(), by_bar, rng):
                copy_hit(kept, n, h)
                n += 1
        if not _passes(kept, t.Digi_ScifiHits):
            continue
        w = float(m.mc_weight)
        split["meta"]["n_pass"] += 1
        split["meta"]["w_pass"] += w
        ev = _pack(kept, part=0, entry=e, weight=w, category="pmu")
        if ev is not None:
            split["pmu_bkg"].append(ev)
        if k % 500 == 0:
            print(f"[pmu {time.time() - t0:5.0f}s] {k}/{len(cand)}", flush=True)
    f.Close()
    for s in ("train", "test"):
        mt = res[s]["meta"]
        print(f"[pmu] {s}: candidates={mt['n_candidates']} pass(orig digi)={mt['n_pass_orig']} "
              f"pass(MinPE)={mt['n_pass']} (w={mt['w_pass']:.3g} of {mt['w_total']:.3g})", flush=True)
    return res


# ---------------------------------------------------------------------------
# Particle gun
# ---------------------------------------------------------------------------

def build_pgun() -> Dict[str, Any]:
    f = ROOT.TFile.Open(PGUN_FILE, "READ")
    t = f.Get("cbmsim")
    t.SetBranchStatus("*", 0)
    t.SetBranchStatus("Digi_MuFilterHits*", 1)
    res = {s: {"pgun_sig": [], "meta": {"n_events": 0, "n_pass": 0}} for s in ("train", "test")}
    for i in range(int(t.GetEntries())):
        t.GetEntry(i)
        s = res[_split_of(i)]
        s["meta"]["n_events"] += 1
        if not _cuts["dimuon"](t.Digi_MuFilterHits):
            continue
        s["meta"]["n_pass"] += 1
        ev = _pack(t.Digi_MuFilterHits, part=0, entry=i, weight=1.0, category="pgun")
        if ev is not None:
            s["pgun_sig"].append(ev)
    f.Close()
    for s in ("train", "test"):
        print(f"[pgun] {s}: {res[s]['meta']['n_pass']}/{res[s]['meta']['n_events']} pass DS-dimuon", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=EOS + "/plots/hough_tuning/minpe_v2")
    ap.add_argument("--partitions", default="1-1000")
    ap.add_argument("--bkg-keep-frac", type=float, default=0.06,
                    help="Fraction of passing GENIE background events kept (deterministic hash)")
    ap.add_argument("-w", "--workers", type=int, default=12)
    ap.add_argument("--skip", nargs="*", default=[], choices=["genie", "pmu", "pgun"])
    args = ap.parse_args()

    a, b = (int(x) for x in args.partitions.split("-"))
    parts = list(range(a, b + 1))
    os.makedirs(args.out_dir, exist_ok=True)

    def dump(name, obj):
        path = os.path.join(args.out_dir, name)
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(obj, fh)
        os.replace(path + ".tmp", path)
        print(f"[*] wrote {path}", flush=True)

    meta_all = {}
    if "genie" not in args.skip:
        g = build_genie(parts, args.bkg_keep_frac, args.workers)
        for s in ("train", "test"):
            for k in ("genie_sig", "genie_ind", "genie_bkg"):
                dump(f"{k}_{s}.pkl", g[s][k])
            meta_all[f"genie_{s}"] = g[s]["meta"]
        meta_all["genie_bad_partitions"] = g["bad_partitions"]
    _init_worker()
    if "pmu" not in args.skip:
        p = build_pmu()
        for s in ("train", "test"):
            dump(f"pmu_bkg_{s}.pkl", p[s]["pmu_bkg"])
            meta_all[f"pmu_{s}"] = p[s]["meta"]
    if "pgun" not in args.skip:
        _init_worker(PGUN_GEOFILE)
        q = build_pgun()
        for s in ("train", "test"):
            dump(f"pgun_sig_{s}.pkl", q[s]["pgun_sig"])
            meta_all[f"pgun_{s}"] = q[s]["meta"]

    meta_path = os.path.join(args.out_dir, "meta.json")
    old = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    old.update(meta_all)
    old["genie_lumi_per_partition_fb"] = GENIE_LUMI_PER_PARTITION_FB
    with open(meta_path, "w") as fh:
        json.dump(old, fh, indent=2)
    print(json.dumps(meta_all, indent=2), flush=True)


if __name__ == "__main__":
    main()
