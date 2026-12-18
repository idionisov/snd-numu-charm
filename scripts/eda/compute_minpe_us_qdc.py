#!/usr/bin/env python3
"""
scripts/eda/compute_minpe_us_qdc.py
-----------------------------------
US QDC per plane computed with the MinPE model, for merging into the feature parquet
(`extract_parquet.py --minpe-us-qdc`).

The MinPE redigitization (scripts/qdc_calib/redigitize_newp8_minpe.py) only decides which bars fire and
keeps the sndsw charges of the surviving hits (energy loss x attenuation x constant). Here every US hit
present in Digi_MuFilterHits (i.e. a bar MinPE fired) gets its per-SiPM QDC from
MinPE.get_sipm_qdc: light yield, transport, photostatistics-free mean charge, TOFPET charge->QDC with the
zero offset and integrator saturation. Summed like MuFilterHit::GetAllSignals() defaults: large SiPMs only,
positive values only. MinPE is configured as in the redigitization (2022, k-factors v2; bar positions
from --geofile, else nominal, which for US differs by at most 3 mm), and the same MC-point time cluster (the
first) is used.

Output: one row per event with keys (partition, mc_entry = mctruth.entry) and
us_qdc_plane1..5, us_total_qdc (MinPE).

Usage:
  python3 scripts/eda/compute_minpe_us_qdc.py \
      -i "/eos/user/i/idioniso/snd-numu-charm/prefiltered/newP8_minpe/essentials/*/sndLHC.Genie-TGeant4_MCEB_digMinPE_2MuTrks_truth.root" \
      -o /eos/user/i/idioniso/snd-numu-charm/data/minpe_us_qdc_newP8_minpe.parquet -j 10
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

_calc = None


def _init(geofile=None):
    global _calc
    import warnings
    warnings.filterwarnings("ignore", message="MinPE: no SndlhcGeo")
    from snd import load_trident_libraries
    load_trident_libraries(_repo_root)
    import scripts.qdc_calib.min_pe as mpe
    _calc = mpe.MinPE(year=2022, is_testbeam=False, include_dispersion=True,
                      k_factors_csv=os.path.join(_repo_root, "config/sipm_photoelectron_reduction_factors_v2.csv"),
                      geofile=geofile)


def partition_of(path: str) -> int:
    m = re.search(r"/(\d+)/[^/]+$", path)
    return int(m.group(1)) if m else 0


def process_file(path: str):
    import ROOT
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        print(f"WARNING: cannot open {path}", flush=True)
        return []
    t, mc = f.Get("cbmsim"), f.Get("mctruth")
    part = partition_of(path)
    rows = []
    for i in range(t.GetEntries()):
        t.GetEntry(i)
        mc_entry = i
        if mc:
            mc.GetEntry(i)
            mc_entry = int(mc.entry)
        by_bar = _calc.group_mcpoints_by_bar(t.MuFilterPoint)
        q = np.zeros(5)
        for h in t.Digi_MuFilterHits:
            if not h.isValid() or h.GetSystem() != 2:
                continue
            det = h.GetDetectorID()
            plane = (det % 10000) // 1000
            clusters = by_bar.get(det, [])
            if not clusters or not 0 <= plane < 5:
                continue
            qdc = _calc.get_sipm_qdc(clusters[0], det_id=det)
            q[plane] += sum(v for ch, v in enumerate(qdc) if v > 0 and not _calc.is_small_sipm(det, ch))
        r = dict(partition=part, mc_entry=mc_entry)
        for p in range(5):
            r[f"us_qdc_plane{p + 1}"] = float(q[p])
        r["us_total_qdc"] = float(q.sum())
        rows.append(r)
    f.Close()
    return rows


def resolve_files(pattern: str) -> list[str]:
    """One directory listing for "<base>/*/<file>" (a glob over the EOS fuse mount takes minutes)."""
    base, star, name = pattern.rpartition("/*/")
    if star and "*" not in base and "*" not in name:
        return [os.path.join(base, d, name) for d in os.listdir(base) if d.isdigit()]
    return glob.glob(pattern)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("-n", "--max-files", type=int, default=None)
    ap.add_argument("-g", "--geofile", default=None,
                    help="geometry file of the production for the bar positions (default: nominal positions; "
                         "US is right to 3 mm either way)")
    args = ap.parse_args()

    files = sorted(resolve_files(args.input), key=partition_of)
    if args.max_files:
        files = files[: args.max_files]
    print(f"{len(files)} files", flush=True)
    rows, t0 = [], time.time()
    with Pool(args.jobs, initializer=_init, initargs=(args.geofile,)) as pool:
        for k, res in enumerate(pool.imap_unordered(process_file, files, chunksize=1), 1):
            rows.extend(res)
            if k % 25 == 0 or k == len(files):
                print(f"  {k}/{len(files)} files, {len(rows)} events, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows).sort_values(["partition", "mc_entry"]).reset_index(drop=True)
    dup = df.duplicated(["partition", "mc_entry"]).sum()
    if dup:
        print(f"WARNING: {dup} duplicated (partition, mc_entry) keys", flush=True)
    tmp = args.output + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, args.output)
    print(f"wrote {len(df)} events -> {args.output}")


if __name__ == "__main__":
    main()
