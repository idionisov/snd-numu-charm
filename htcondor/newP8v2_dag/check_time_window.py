#!/usr/bin/env python3
"""Guard against MC files that are not time-windowed.

Reports, per cbmsim entry, the spread (max - min) of ScifiPoint/MuFilterPoint times or of the
Digi_ScifiHits/Digi_MuFilterHits times, and exits 1 if any entry exceeds --max-span [ns].
A first-25 ns MCEB file has spreads up to ~27 ns (the window is on arrival time at the SiPM, i.e.
point time plus light propagation). Before the sndsw MCEventBuilder fix of Dec 2026, ~0.5% of events
reached 35-62 ns because SciFi and MuFilter windows were paired by order, not by absolute time.
Without the window at all they reach 1e10+ ns
(neutron captures, slow decays), as in the Oct 2026 newP8 "MCEB" files, whose digis were made from
transplanted raw points.

Usage: check_time_window.py FILE {points,digis} [--max-span 40]
"""
import argparse
import sys

import numpy as np
import ROOT

ROOT.gErrorIgnoreLevel = ROOT.kError
ROOT.gSystem.Load("libshipLHC")


def entry_times(tree, what):
    if what == "points":
        ts = [p.GetTime() for p in tree.ScifiPoint] + [p.GetTime() for p in tree.MuFilterPoint]
    else:
        ts = [h.GetTime() for h in tree.Digi_ScifiHits]
        for h in tree.Digi_MuFilterHits:
            ts.extend(t for _, t in h.GetAllTimes())
    return np.asarray(ts, dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("what", choices=("points", "digis"))
    ap.add_argument("--max-span", type=float, default=40.0, help="largest allowed per-entry time spread [ns]")
    args = ap.parse_args()

    f = ROOT.TFile.Open(args.file)
    if not f or f.IsZombie():
        print(f"[check_time_window] cannot open {args.file}")
        return 2
    tree = f.Get("cbmsim")  # latest cycle: what the next step would read
    if not tree:
        print(f"[check_time_window] no cbmsim in {args.file}")
        return 2

    spans = []
    for i in range(tree.GetEntries()):
        tree.GetEntry(i)
        ts = entry_times(tree, args.what)
        if ts.size:
            spans.append(float(np.ptp(ts)))
    if not spans:
        print(f"[check_time_window] {args.file}: no {args.what} found")
        return 2
    spans = np.asarray(spans)
    n_bad = int((spans > args.max_span).sum())
    print(f"[check_time_window] {args.file} ({args.what}): {spans.size} entries, "
          f"span median {np.median(spans):.1f} ns, max {spans.max():.3g} ns, "
          f"{n_bad} above {args.max_span:g} ns")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
