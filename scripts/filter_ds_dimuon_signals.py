#!/usr/bin/env python3
"""
scripts/filter_ds_dimuon_signals.py
------------------------------------
Filter an MCEB + v5-digitized + mctruth-mapped ROOT file so ONLY true signal
events where BOTH muons cross the Downstream MuFilter (DS) are kept.

Selection (evaluated per entry on cbmsim + mctruth):
  1. mctruth.is_cc == 1 and mctruth.has_charm == 1
  2. mctruth.charm_has_direct_muon == 1 and mctruth.is_direct_charm_decay == 1
  3. mctruth.mu1_in_ds_acceptance == 1 and mctruth.mu2_in_ds_acceptance == 1
     and mctruth.dimuon_in_ds_acceptance == 1
  4. Unique DS plane traversal check on cbmsim.MuFilterPoint (system == 3):
     both primary_lepton_track_id (mu1) and mu2_track_id must hit
     >= min_h_planes distinct horizontal DS planes (bar < 60) and
     >= min_v_planes distinct vertical DS planes (bar >= 60).

Output preserves:
  - cbmsim (cloned from cbmsim;2 / latest cbmsim with transplanted MCTrack + v5 digis)
  - mctruth (all 156 branches, with mctruth.entry re-indexed 0..N_kept-1)
  - FairRoot metadata: BranchList, TimeBasedBranchList, FileHeader, cbmout
"""

from __future__ import annotations

import argparse
import array
import os
import shutil
import tempfile
from typing import Set, Tuple

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gErrorIgnoreLevel = ROOT.kError


def _unique_ds_planes(mu_filter_points, trk_id: int) -> Tuple[Set[int], Set[int]]:
    h_planes: Set[int] = set()
    v_planes: Set[int] = set()
    if trk_id < 0 or not mu_filter_points:
        return h_planes, v_planes
    for pt in mu_filter_points:
        if pt.GetTrackID() != trk_id:
            continue
        did = pt.GetDetectorID()
        if (did // 10000) != 3:
            continue
        plane = (did % 10000) // 1000
        bar = did % 1000
        if bar < 60:
            h_planes.add(plane)
        else:
            v_planes.add(plane)
    return h_planes, v_planes


def filter_signal_file(
    input_path: str,
    output_path: str,
    min_h_planes: int = 3,
    min_v_planes: int = 3,
    require_opposite_sign: bool = True,
    write_empty: bool = True,
) -> dict:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input ROOT file not found: {input_path}")

    f_in = ROOT.TFile.Open(input_path, "READ")
    if not f_in or f_in.IsZombie():
        raise RuntimeError(f"Could not open input ROOT file: {input_path}")

    t_cbm = f_in.Get("cbmsim;2") or f_in.Get("cbmsim")
    t_truth = f_in.Get("mctruth") or f_in.Get("truth")
    if not t_cbm or not t_truth:
        f_in.Close()
        raise RuntimeError(f"Missing cbmsim or mctruth in {input_path}")

    n_tot = int(t_truth.GetEntries())
    if int(t_cbm.GetEntries()) != n_tot:
        n_cbm = int(t_cbm.GetEntries())
        f_in.Close()
        raise RuntimeError(f"Entry mismatch cbmsim ({n_cbm}) != mctruth ({n_tot}) in {input_path}")

    # Fast pre-scan using only MuFilterPoint on a separate tree handle so t_cbm
    # never gets SetBranchStatus("*", 0) before CloneTree (which resets EventHeader).
    f_scan = ROOT.TFile.Open(input_path, "READ")
    t_scan = f_scan.Get("cbmsim;2") or f_scan.Get("cbmsim")
    keep_indices = []
    try:
        t_scan.SetBranchStatus("*", 0)
        if t_scan.GetBranch("MuFilterPoint"):
            t_scan.SetBranchStatus("MuFilterPoint*", 1)

        for i in range(n_tot):
            t_truth.GetEntry(i)
            if int(getattr(t_truth, "is_cc", 0)) != 1:
                continue
            if int(getattr(t_truth, "has_charm", 0)) != 1:
                continue
            if int(getattr(t_truth, "charm_has_direct_muon", 0)) != 1:
                continue
            if int(getattr(t_truth, "is_direct_charm_decay", 0)) != 1:
                continue
            if int(getattr(t_truth, "mu1_in_ds_acceptance", 0)) != 1:
                continue
            if int(getattr(t_truth, "mu2_in_ds_acceptance", 0)) != 1:
                continue
            if int(getattr(t_truth, "dimuon_in_ds_acceptance", 0)) != 1:
                continue
            if require_opposite_sign and int(getattr(t_truth, "is_opposite_sign", 0)) != 1:
                continue

            t_scan.GetEntry(i)
            mf_pts = getattr(t_scan, "MuFilterPoint", None)
            mu1_id = int(getattr(t_truth, "primary_lepton_track_id", -1))
            mu2_id = int(getattr(t_truth, "mu2_track_id", -1))
            h1, v1 = _unique_ds_planes(mf_pts, mu1_id)
            h2, v2 = _unique_ds_planes(mf_pts, mu2_id)
            if len(h1) >= min_h_planes and len(v1) >= min_v_planes and len(h2) >= min_h_planes and len(v2) >= min_v_planes:
                keep_indices.append(i)
    finally:
        f_scan.Close()

    if not keep_indices and not write_empty:
        f_in.Close()
        return {"total": n_tot, "kept": 0, "wrote": False}

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fd, tmp_out = tempfile.mkstemp(suffix=".root", prefix="sig_filter_")
    os.close(fd)

    try:
        f_out = ROOT.TFile.Open(tmp_out, "RECREATE")
        if not f_out or f_out.IsZombie():
            raise RuntimeError(f"Could not create temp output file {tmp_out}")

        out_cbm = t_cbm.CloneTree(0)
        out_cbm.SetName("cbmsim")
        out_cbm.SetMaxTreeSize(1000000000000)
        out_cbm.SetAutoSave(0)

        out_truth = t_truth.CloneTree(0)
        out_truth.SetName("mctruth")
        out_truth.SetMaxTreeSize(1000000000000)
        out_truth.SetAutoSave(0)

        # Keep mctruth.entry re-indexed 0..N_kept-1 so mc_entry == rdfentry_
        has_entry_branch = bool(out_truth.GetBranch("entry"))
        entry_buf = array.array("i", [0])
        if has_entry_branch:
            out_truth.SetBranchAddress("entry", entry_buf)

        for new_idx, old_idx in enumerate(keep_indices):
            t_cbm.GetEntry(old_idx)
            out_cbm.Fill()
            t_truth.GetEntry(old_idx)
            if has_entry_branch:
                entry_buf[0] = new_idx
            out_truth.Fill()

        f_out.cd()
        out_cbm.Write("cbmsim")
        out_truth.Write("mctruth")

        for meta_name in ("BranchList", "TimeBasedBranchList", "FileHeader", "cbmout"):
            obj = f_in.Get(meta_name)
            if obj is None:
                continue
            if obj.InheritsFrom("TCollection"):
                obj.Write(meta_name, ROOT.TObject.kSingleKey)
            else:
                obj.Write(meta_name)

        f_out.Close()
        shutil.move(tmp_out, output_path)
    finally:
        f_in.Close()
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass

    return {"total": n_tot, "kept": len(keep_indices), "wrote": True}


def main():
    parser = argparse.ArgumentParser(description="Filter MCEB+digCPP+mctruth file to both-muons-in-DS charm signals.")
    parser.add_argument("-i", "--input", required=True, help="Input *_MCEB_digCPP.root file")
    parser.add_argument("-o", "--output", required=True, help="Output filtered ROOT file (can equal --input)")
    parser.add_argument("--min-h-planes", type=int, default=3, help="Min unique horizontal DS planes per muon (default: 3)")
    parser.add_argument("--min-v-planes", type=int, default=3, help="Min unique vertical DS planes per muon (default: 3)")
    parser.add_argument("--allow-same-sign", action="store_true", help="Do not require opposite-sign dimuon")
    parser.add_argument("--no-empty", action="store_true", help="Skip writing file if 0 signal events pass")
    args = parser.parse_args()

    res = filter_signal_file(
        args.input,
        args.output,
        min_h_planes=args.min_h_planes,
        min_v_planes=args.min_v_planes,
        require_opposite_sign=not args.allow_same_sign,
        write_empty=not args.no_empty,
    )
    print(f"Filtered {args.input}: kept {res['kept']} / {res['total']} events -> {args.output}")


if __name__ == "__main__":
    main()
