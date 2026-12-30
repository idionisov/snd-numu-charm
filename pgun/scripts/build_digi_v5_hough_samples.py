#!/usr/bin/env python3
"""
pgun/scripts/build_digi_v5_hough_samples.py
-------------------------------------------
Build Hough-tuning train/test caches from TI18 v5 digitized datasets:
  - forced_sig : Forced nu_mu/anti-nu_mu CC charm-dimuon DS-acceptance sample
                 (digi_v5_signals), reweighted by natural Pythia8 charm->mu BRs.
  - nu14_sig   : Real nu_mu/anti-nu_mu CC direct charm dimuons from digi_v5_2022_nu14
                 (abs(nu_pdg)==14 && is_cc==1 && is_direct_charm_decay==1).
  - nu14_ind   : Indirect charm decays in digi_v5_2022_nu14 (background).
  - nu14_bkg   : Non-charm backgrounds in digi_v5_2022_nu14.
  - nu12_bkg   : ALL events from digi_v5_2022_nu12 (electron-neutrino interactions
                 and charm decays are ALWAYS background, never signal).

Each partition is evaluated with the `houghTuning` cutset (SciFi-DS timing, no
Veto hits, DS dimuon activity) from config/prefilter_cutflow_config.yaml and
split deterministically by parity (odd partition -> train, even partition -> test).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pgun" / "scripts"))

import build_minpe_hough_samples as _bm  # noqa: E402
from build_minpe_hough_samples import _keep_bkg, _pack, _passes, _split_of  # noqa: E402

EOS = "/eos/user/i/idioniso/snd-numu-charm"
SIGNALS_PATTERN = EOS + "/data/digi_v5_signals/{p}/sndLHC.Genie-TGeant4_MCEB_digCPP.root"
NU14_PATTERN = EOS + "/data/digi_v5_2022_nu14/{p}/sndLHC.Genie-TGeant4_MCEB_digCPP.root"
NU12_PATTERN = EOS + "/data/digi_v5_2022_nu12/{p}/sndLHC.Genie-TGeant4_MCEB_digCPP.root"
DEFAULT_GEOFILE = EOS + "/data/digi_v5_2022_nu14/1/geofile_full.Genie-TGeant4.root"

# 1000 partitions = 15000 fb^-1 for both nu14 and nu12 (15 fb^-1 per partition)
GENIE_LUMI_PER_PARTITION_FB = 15.0

# Exact Pythia8.309 direct +-13 branching fractions (ParticleData.xml)
CHARM_MU_BR: Dict[int, float] = {
    411: 0.165600,   # D+
    421: 0.065600,   # D0
    431: 0.075360,   # D_s+
    4122: 0.045000,  # Lambda_c+
    4132: 0.025000,  # Xi_c0
    4232: 0.035000,  # Xi_c+
    4332: 0.018000,  # Omega_c0
}

ROOT = None


def _init_worker(geofile: str):
    global ROOT
    import ROOT as _R
    ROOT = _R
    ROOT.gEnv.SetValue("TFile.Recover", 0)
    ROOT.gEnv.SetValue("XNet.ConnectTimeout", 20)
    ROOT.gEnv.SetValue("XNet.RequestTimeout", 60)
    ROOT.gEnv.SetValue("XNet.MaxRedirects", 5)
    # Silence C++ Cling -Winconsistent-missing-override spam from Scifi.h / MuFilter.h across workers
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr = os.dup(2)
    try:
        os.dup2(devnull_fd, 2)
        _bm._init_worker(_resolve_root_url(geofile))
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)
        os.close(devnull_fd)


def _resolve_root_url(path: str) -> str:
    if path.startswith("/eos/user/") and not os.path.exists(path):
        return f"root://eosuser.cern.ch/{path}"
    return path


def _open_root(path: str):
    if os.path.exists(path):
        f = ROOT.TFile.Open(path, "READ")
        if f and not f.IsZombie():
            return f
    if path.startswith("/eos/user/"):
        f = ROOT.TFile.Open(f"root://eosuser.cern.ch/{path}", "READ")
        if f and not f.IsZombie():
            return f
    return None


def _parse_partitions(spec: str) -> List[int]:
    parts = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            for p in range(int(a), int(b) + 1):
                parts.add(p)
        else:
            parts.add(int(tok))
    return sorted(parts)


def _discover_numeric_partitions(pattern: str) -> List[int]:
    base = pattern.split("{p}")[0].rstrip("/")
    found: set[int] = set()
    if os.path.isdir(base):
        for entry in os.listdir(base):
            if entry.isdigit() and os.path.isfile(pattern.format(p=int(entry))):
                found.add(int(entry))
    if not found and base.startswith("/eos/user/"):
        try:
            out = subprocess.check_output(["xrdfs", "root://eosuser.cern.ch", "ls", base], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                name = line.rsplit("/", 1)[-1]
                if name.isdigit():
                    found.add(int(name))
        except Exception:
            pass
    return sorted(found)


# ---------------------------------------------------------------------------
# Per-partition workers
# ---------------------------------------------------------------------------

def _process_signals_partition(args) -> Dict[str, Any]:
    part, pattern = args
    out = {"part": part, "status": "ok", "n_events": 0, "n_pass": 0, "w_pass": 0.0, "events": []}
    fpath = pattern.format(p=part)
    f = _open_root(fpath)
    if not f:
        out["status"] = "missing"
        return out
    t, m = f.Get("cbmsim"), f.Get("mctruth")
    if not t or not m or int(t.GetEntries()) != int(m.GetEntries()):
        f.Close()
        out["status"] = "bad_trees"
        return out

    t.SetBranchStatus("*", 0)
    t.SetBranchStatus("Digi_MuFilterHits*", 1)
    t.SetBranchStatus("Digi_ScifiHits*", 1)
    m.SetBranchStatus("*", 0)
    for b in ("nu_pdg", "is_cc", "has_charm", "charm_has_direct_muon",
              "is_direct_charm_decay", "dimuon_in_ds_acceptance", "is_opposite_sign",
              "charm_pdg", "mc_weight"):
        if m.GetBranch(b):
            m.SetBranchStatus(b, 1)

    n = int(t.GetEntries())
    out["n_events"] = n
    for i in range(n):
        m.GetEntry(i)
        is_sig = (
            abs(int(m.nu_pdg)) == 14
            and int(m.is_cc) == 1
            and int(m.has_charm) == 1
            and int(m.charm_has_direct_muon) == 1
            and int(m.is_direct_charm_decay) == 1
            and int(m.dimuon_in_ds_acceptance) == 1
            and int(m.is_opposite_sign) == 1
        )
        if not is_sig:
            continue
        t.GetEntry(i)
        if not _passes(t.Digi_MuFilterHits, t.Digi_ScifiHits):
            continue
        cpd = int(m.charm_pdg)
        br_w = CHARM_MU_BR.get(abs(cpd), 0.08)
        mc_w = float(m.mc_weight)
        w = mc_w * br_w
        ev = _pack(
            t.Digi_MuFilterHits,
            part=part,
            entry=i,
            charm_pdg=cpd,
            mc_weight=mc_w,
            br_weight=br_w,
            weight=w,
            category="forced_sig",
        )
        if ev is not None:
            out["n_pass"] += 1
            out["w_pass"] += w
            out["events"].append(ev)
    f.Close()
    return out


def _process_nu_partition(args) -> Dict[str, Any]:
    part, pattern, flavor_mode, keep_fracs = args
    cats = ("sig", "ind", "bkg") if flavor_mode == "nu14" else ("bkg",)
    out = {
        "part": part,
        "status": "ok",
        "n_events": 0,
        "n_total": {c: 0 for c in cats},
        "n_pass": {c: 0 for c in cats},
        "w_pass": {c: 0.0 for c in cats},
        "n_sig_dsacc": 0,
        "w_sig_dsacc": 0.0,
        "n_nu12_charm_dirmu": 0,
        "events": {c: [] for c in cats},
    }
    f = _open_root(pattern.format(p=part))
    if not f:
        out["status"] = "missing"
        return out
    t, m = f.Get("cbmsim"), f.Get("mctruth")
    if not t or not m or int(t.GetEntries()) != int(m.GetEntries()):
        f.Close()
        out["status"] = "bad_trees"
        return out

    t.SetBranchStatus("*", 0)
    t.SetBranchStatus("Digi_MuFilterHits*", 1)
    t.SetBranchStatus("Digi_ScifiHits*", 1)
    m.SetBranchStatus("*", 0)
    for b in ("nu_pdg", "is_cc", "has_charm", "charm_has_direct_muon",
              "is_direct_charm_decay", "is_indirect_charm_decay",
              "dimuon_in_ds_acceptance", "mc_weight"):
        if m.GetBranch(b):
            m.SetBranchStatus(b, 1)

    n = int(t.GetEntries())
    out["n_events"] = n
    for i in range(n):
        m.GetEntry(i)
        nu_pdg = int(m.nu_pdg)
        w = float(m.mc_weight)
        ds_acc = bool(int(m.dimuon_in_ds_acceptance))

        if flavor_mode == "nu12" or abs(nu_pdg) == 12:
            cat = "bkg"
            if int(m.has_charm) == 1 and int(m.charm_has_direct_muon) == 1:
                out["n_nu12_charm_dirmu"] += 1
        else:
            # Strictly require muonic CC interaction AND direct muonic charm decay for signal
            if abs(nu_pdg) == 14 and int(m.is_cc) == 1 and int(m.is_direct_charm_decay) == 1:
                cat = "sig"
            elif abs(nu_pdg) == 14 and int(m.is_indirect_charm_decay) == 1:
                cat = "ind"
            else:
                cat = "bkg"

        out["n_total"][cat] += 1
        t.GetEntry(i)
        if not _passes(t.Digi_MuFilterHits, t.Digi_ScifiHits):
            continue

        out["n_pass"][cat] += 1
        out["w_pass"][cat] += w
        if cat == "sig" and ds_acc:
            out["n_sig_dsacc"] += 1
            out["w_sig_dsacc"] += w

        kf = keep_fracs[cat]
        if kf < 1.0 and not _keep_bkg(part, i, kf):
            continue

        ev = _pack(
            t.Digi_MuFilterHits,
            part=part,
            entry=i,
            weight=w,
            nu_pdg=nu_pdg,
            ds_acc=ds_acc,
            category=f"{flavor_mode}_{cat}",
        )
        if ev is not None:
            out["events"][cat].append(ev)
    f.Close()
    return out


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_forced_signals(parts: List[int], pattern: str, geofile: str, workers: int) -> Dict[str, Any]:
    res = {s: {"forced_sig": [], "meta": {"partitions": 0, "n_events": 0, "n_pass": 0, "w_pass": 0.0}}
           for s in ("train", "test")}
    bad = []
    t0 = time.time()
    with Pool(workers, initializer=_init_worker, initargs=(geofile,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_process_signals_partition, [(p, pattern) for p in parts]), 1):
            if r["status"] != "ok":
                bad.append((r["part"], r["status"]))
                continue
            s = res[_split_of(r["part"])]
            s["meta"]["partitions"] += 1
            s["meta"]["n_events"] += r["n_events"]
            s["meta"]["n_pass"] += r["n_pass"]
            s["meta"]["w_pass"] += r["w_pass"]
            s["forced_sig"].extend(r["events"])
            if k % 50 == 0 or k == len(parts):
                print(f"[forced_sig {time.time()-t0:5.1f}s] {k}/{len(parts)} parts | "
                      f"train={len(res['train']['forced_sig'])} test={len(res['test']['forced_sig'])} bad={len(bad)}",
                      flush=True)
    res["bad_partitions"] = bad
    return res


def build_nu_sample(
    flavor_mode: str,
    parts: List[int],
    pattern: str,
    geofile: str,
    keep_fracs: Dict[str, float],
    workers: int,
) -> Dict[str, Any]:
    cats = tuple(keep_fracs.keys())
    res = {
        s: {
            "events": {c: [] for c in cats},
            "meta": {
                "partitions": 0,
                "lumi_fb": 0.0,
                "n_events": 0,
                "n_total": {c: 0 for c in cats},
                "n_pass": {c: 0 for c in cats},
                "w_pass": {c: 0.0 for c in cats},
                "n_kept": {c: 0 for c in cats},
                "w_kept": {c: 0.0 for c in cats},
                "keep_frac": dict(keep_fracs),
            },
        }
        for s in ("train", "test")
    }
    if flavor_mode == "nu14":
        for s in ("train", "test"):
            res[s]["meta"].update({"n_sig_dsacc": 0, "w_sig_dsacc": 0.0})
    else:
        for s in ("train", "test"):
            res[s]["meta"]["n_nu12_charm_dirmu"] = 0

    bad = []
    t0 = time.time()
    tasks = [(p, pattern, flavor_mode, keep_fracs) for p in parts]
    with Pool(workers, initializer=_init_worker, initargs=(geofile,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_process_nu_partition, tasks), 1):
            if r["status"] != "ok":
                bad.append((r["part"], r["status"]))
                continue
            s = res[_split_of(r["part"])]
            m = s["meta"]
            m["partitions"] += 1
            m["n_events"] += r["n_events"]
            for c in cats:
                m["n_total"][c] += r["n_total"][c]
                m["n_pass"][c] += r["n_pass"][c]
                m["w_pass"][c] += r["w_pass"][c]
                evs = r["events"][c]
                m["n_kept"][c] += len(evs)
                m["w_kept"][c] += sum(ev["weight"] for ev in evs)
                s["events"][c].extend(evs)
            if flavor_mode == "nu14":
                m["n_sig_dsacc"] += r["n_sig_dsacc"]
                m["w_sig_dsacc"] += r["w_sig_dsacc"]
            else:
                m["n_nu12_charm_dirmu"] += r["n_nu12_charm_dirmu"]
            if k % 100 == 0 or k == len(parts):
                print(f"[{flavor_mode} {time.time()-t0:5.1f}s] {k}/{len(parts)} parts | "
                      f"train_pass={res['train']['meta']['n_pass']} bad={len(bad)}", flush=True)

    for s in ("train", "test"):
        m = res[s]["meta"]
        m["lumi_fb"] = m["partitions"] * GENIE_LUMI_PER_PARTITION_FB
    res["bad_partitions"] = bad
    return res


def _dump_pickle(out_dir: str, name: str, obj: Any) -> None:
    path = os.path.join(out_dir, name)
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(path + ".tmp", path)
    print(f"[*] wrote {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=EOS + "/plots/hough_tuning/digi_v5")
    ap.add_argument("--signals-pattern", default=SIGNALS_PATTERN)
    ap.add_argument("--nu14-pattern", default=NU14_PATTERN)
    ap.add_argument("--nu12-pattern", default=NU12_PATTERN)
    ap.add_argument("--geofile", default=DEFAULT_GEOFILE)
    ap.add_argument("--signal-partitions", default="auto", help="Range/list or 'auto' (default: auto)")
    ap.add_argument("--nu14-partitions", default="1-1000")
    ap.add_argument("--nu12-partitions", default="1-1000")
    ap.add_argument("--nu14-bkg-keep-frac", type=float, default=0.40)
    ap.add_argument("--nu14-ind-keep-frac", type=float, default=1.0)
    ap.add_argument("--nu12-bkg-keep-frac", type=float, default=1.0)
    ap.add_argument("-w", "--workers", type=int, default=12)
    ap.add_argument("--skip", nargs="*", default=[], choices=["signals", "nu14", "nu12"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta_path = os.path.join(args.out_dir, "meta.json")
    meta_all = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta_all["schema"] = "digi_v5"
    meta_all["genie_lumi_per_partition_fb"] = GENIE_LUMI_PER_PARTITION_FB
    meta_all["charm_mu_br"] = CHARM_MU_BR

    if "signals" not in args.skip:
        sig_parts = (_discover_numeric_partitions(args.signals_pattern)
                     if args.signal_partitions == "auto" else _parse_partitions(args.signal_partitions))
        if not sig_parts:
            raise RuntimeError(f"No partitions found for {args.signals_pattern}")
        print(f"[*] Discovered {len(sig_parts)} forced signal partitions", flush=True)
        gs = build_forced_signals(sig_parts, args.signals_pattern, args.geofile, args.workers)
        for s in ("train", "test"):
            _dump_pickle(args.out_dir, f"forced_sig_{s}.pkl", gs[s]["forced_sig"])
            meta_all[f"forced_sig_{s}"] = gs[s]["meta"]
        meta_all["forced_sig_bad_partitions"] = gs["bad_partitions"]

    if "nu14" not in args.skip:
        p14 = _parse_partitions(args.nu14_partitions)
        kf14 = {"sig": 1.0, "ind": args.nu14_ind_keep_frac, "bkg": args.nu14_bkg_keep_frac}
        g14 = build_nu_sample("nu14", p14, args.nu14_pattern, args.geofile, kf14, args.workers)
        for s in ("train", "test"):
            for c in ("sig", "ind", "bkg"):
                _dump_pickle(args.out_dir, f"nu14_{c}_{s}.pkl", g14[s]["events"][c])
            meta_all[f"nu14_{s}"] = g14[s]["meta"]
        meta_all["nu14_bad_partitions"] = g14["bad_partitions"]

    if "nu12" not in args.skip:
        p12 = _parse_partitions(args.nu12_partitions)
        kf12 = {"bkg": args.nu12_bkg_keep_frac}
        g12 = build_nu_sample("nu12", p12, args.nu12_pattern, args.geofile, kf12, args.workers)
        for s in ("train", "test"):
            _dump_pickle(args.out_dir, f"nu12_bkg_{s}.pkl", g12[s]["events"]["bkg"])
            meta_all[f"nu12_{s}"] = g12[s]["meta"]
        meta_all["nu12_bad_partitions"] = g12["bad_partitions"]

    with open(meta_path + ".tmp", "w") as fh:
        json.dump(meta_all, fh, indent=2)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"[*] Saved metadata -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
