#!/usr/bin/env python3
"""
Add FLUKA/run auxiliary branches required by sndsw GenieGenerator (--Genie 4)
to a gntpc-converted GENIE gst ROOT file, with optional slice selection.
"""

import argparse
import array
import os

import ROOT

ROOT.gROOT.SetBatch(True)

AUX_BRANCHES = ("FlukaRun", "evtNumber", "FlukaID", "generationN", "age", "FLUKA_weight")


def add_gst_aux(input_path: str, output_path: str, run_id: int, start: int = 0, count: int = -1) -> int:
    f_in = ROOT.TFile.Open(input_path, "READ")
    if not f_in or f_in.IsZombie():
        raise RuntimeError(f"Failed to open input gst file: {input_path}")

    t_in = f_in.Get("gst")
    if not t_in:
        f_in.Close()
        raise RuntimeError(f"No 'gst' tree in {input_path}")

    n_avail = int(t_in.GetEntries())
    if start < 0 or start >= n_avail:
        f_in.Close()
        raise ValueError(f"Invalid start index {start} for {n_avail} entries in {input_path}")

    n_out = (n_avail - start) if count < 0 else min(count, n_avail - start)
    if n_out <= 0:
        f_in.Close()
        raise ValueError(f"Requested slice [{start}, +{count}) yields {n_out} entries")

    for name in AUX_BRANCHES:
        if t_in.GetBranch(name):
            t_in.SetBranchStatus(name, 0)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    f_out = ROOT.TFile.Open(output_path, "RECREATE")
    t_out = t_in.CloneTree(0)
    t_out.SetMaxTreeSize(1000000000000)

    b_run = array.array("i", [run_id])
    b_evt = array.array("i", [0])
    b_fid = array.array("i", [0])
    b_gen = array.array("i", [1])
    b_age = array.array("d", [0.0])
    b_wgt = array.array("d", [1.0])

    t_out.Branch("FlukaRun", b_run, "FlukaRun/I")
    t_out.Branch("evtNumber", b_evt, "evtNumber/I")
    t_out.Branch("FlukaID", b_fid, "FlukaID/I")
    t_out.Branch("generationN", b_gen, "generationN/I")
    t_out.Branch("age", b_age, "age/D")
    t_out.Branch("FLUKA_weight", b_wgt, "FLUKA_weight/D")

    for local_i, src_i in enumerate(range(start, start + n_out)):
        t_in.GetEntry(src_i)
        b_run[0] = run_id
        b_evt[0] = local_i
        b_fid[0] = int(t_in.neu)
        b_gen[0] = 1
        b_age[0] = 0.0
        b_wgt[0] = 1.0
        t_out.Fill()

    f_out.cd()
    t_out.Write("gst")
    f_out.Close()
    f_in.Close()
    return n_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Add GenieGenerator auxiliary branches to gst tree.")
    parser.add_argument("-i", "--input", required=True, help="Input gst ROOT file")
    parser.add_argument("-o", "--output", required=True, help="Output gst ROOT file")
    parser.add_argument("--run-id", type=int, default=1, help="Run ID written to FlukaRun (default: 1)")
    parser.add_argument("--start", type=int, default=0, help="Start entry index (default: 0)")
    parser.add_argument("--count", type=int, default=-1, help="Number of entries (-1 = all remaining)")
    args = parser.parse_args()

    n_written = add_gst_aux(args.input, args.output, args.run_id, args.start, args.count)
    print(f"Wrote {n_written} entries (FlukaRun={args.run_id}) -> {args.output}")


if __name__ == "__main__":
    main()
