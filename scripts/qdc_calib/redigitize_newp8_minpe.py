#!/usr/bin/env python3
"""Create MinPE-redigitized (TI18 2022) copies of newP8 sndLHC.Genie-TGeant4_dig.root.

- Reads latest `cbmsim` cycle (never touches source files).
- Writes `sndLHC.Genie-TGeant4_digMinPE.root` into `newP8_minpe/<part>/`.
- Drops `RecoTracks*` branches when present (re-reconstruction required after redigitization).
- Preserves original `Digi_MuFilterHits` in `Digi_MuFilterHits_Raw`.

Usage:
  python3 scripts/qdc_calib/redigitize_newp8_minpe.py --partitions 1
  python3 scripts/qdc_calib/redigitize_newp8_minpe.py --partitions 1-1000
  python3 scripts/qdc_calib/redigitize_newp8_minpe.py --partitions 1 --year 2024 --src-root ... --dst-root ...

--year 2024 (2024_up productions) keeps the third Veto plane (det_id 12000-12006), which MinPE drops for
year < 2024. The detector response stays the TI18 2022 one for every year: per-channel front end conf_221026_
and the run 4958-5408 k-factors. Veto plane 2 has no 2022 calibration; its channels get the median k of the
other Veto channels (instead of k = 1) and the nominal front end.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import List, Optional

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.PyConfig.IgnoreCommandLineOptions = True

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snd import load_trident_libraries
load_trident_libraries(str(REPO_ROOT))

# Copy-construct a MuFilterHit into a TClonesArray slot. `ROOT.MuFilterHit(h).Copy(dst)` from Python
# falls back to TObject::Copy and leaves the destination hit uninitialized (detID -1, garbage fields).
ROOT.gInterpreter.Declare("""
#include "TClonesArray.h"
namespace minpe_util {
inline void copy_hit(TClonesArray& arr, int i, const MuFilterHit& h) { new (arr[i]) MuFilterHit(h); }
}
""")


def copy_hit(arr, i: int, hit) -> None:
    """Store a full copy of `hit` at index `i` of the MuFilterHit TClonesArray `arr`."""
    ROOT.minpe_util.copy_hit(arr, i, hit)

import scripts.qdc_calib.min_pe as mpe

SRC_ROOT = Path("/eos/user/i/idioniso/snd-numu-charm/data/newP8")
DST_ROOT = Path("/eos/user/i/idioniso/snd-numu-charm/data/newP8_minpe")

SRC_FILE = "sndLHC.Genie-TGeant4_dig.root"
DST_FILE = "sndLHC.Genie-TGeant4_digMinPE.root"


def parse_partitions(spec: str) -> List[int]:
    out = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif chunk.isdigit():
            out.add(int(chunk))
    return sorted(out)


def bar_fires(calc: mpe.MinPE, det_id: int, by_bar: dict, rng: np.random.Generator) -> bool:
    """MinPE decision for one MuFilter bar: True if any large-SiPM channel fires.

    `by_bar` is `calc.group_mcpoints_by_bar(MuFilterPoint)`. Bars without MC points never fire.
    Shared by whole-file redigitization and per-event users (e.g. Hough-tuning sample builders).
    """
    clusters = by_bar.get(det_id, [])
    if not clusters:
        return False
    pes = calc.get_sipm_pes(clusters[0], det_id=det_id)
    return any(
        not calc.is_small_sipm(det_id, ch) and calc.channel_fires(det_id, ch, pe, rng)
        for ch, pe in enumerate(pes)
    )


def redigitize_file(
    src_path: Path,
    dst_path: Path,
    calc: mpe.MinPE,
    max_events: Optional[int] = None,
    scratch_dir: Optional[Path] = None,
) -> bool:
    if not src_path.exists():
        print(f"[!] Missing source file: {src_path}", flush=True)
        return False

    t0 = time.time()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(str(src_path).encode()))

    local_src = src_path
    local_out = dst_path.parent / f".{dst_path.name}.tmp.{os.getpid()}"
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        local_src = scratch_dir / f"{src_path.parent.name}_{src_path.name}"
        shutil.copy2(src_path, local_src)
        local_out = scratch_dir / f"{dst_path.parent.name}_{dst_path.name}"

    f_src = ROOT.TFile.Open(str(local_src), "READ")
    if not f_src or f_src.IsZombie():
        print(f"[!] Cannot open {local_src}", flush=True)
        return False

    # Always read latest cycle `cbmsim` (earlier AutoSave cycles can lack Digi_MuFilterHits)
    t_src = f_src.Get("cbmsim")
    if not t_src:
        print(f"[!] No cbmsim in {local_src}", flush=True)
        f_src.Close()
        return False

    # Drop stale RecoTracks* branches
    dropped_tracks = []
    for br in t_src.GetListOfBranches():
        bname = br.GetName()
        if bname.startswith("RecoTracks") or bname == "RecoTracks":
            t_src.SetBranchStatus(bname, 0)
            dropped_tracks.append(bname)

    n_entries = int(t_src.GetEntries())
    if max_events is not None and max_events > 0:
        n_entries = min(n_entries, max_events)

    f_dst = ROOT.TFile.Open(str(local_out), "RECREATE")
    if not f_dst or f_dst.IsZombie():
        print(f"[!] Cannot open output {local_out}", flush=True)
        f_src.Close()
        return False
    f_dst.cd()

    for k in f_src.GetListOfKeys():
        name = k.GetName()
        if name != "cbmsim":
            obj = k.ReadObj()
            if isinstance(obj, ROOT.TTree):
                # Clone baskets properly; obj.Write() only writes the TTree header
                obj.CloneTree(-1, "fast").Write(name, ROOT.TObject.kOverwrite)
            else:
                obj.Write(name, ROOT.TObject.kSingleKey)

    has_digi = bool(t_src.GetBranch("Digi_MuFilterHits"))
    has_raw = bool(t_src.GetBranch("Digi_MuFilterHits_Raw"))

    # Attach the input hits before cloning: SetBranchAddress on a tree whose clone lacks the
    # branch segfaults in TTree::SetBranchAddressImp.
    orig_hits = ROOT.TClonesArray("MuFilterHit")
    if has_digi:
        t_src.SetBranchAddress("Digi_MuFilterHits", orig_hits)
    elif has_raw:
        t_src.SetBranchAddress("Digi_MuFilterHits_Raw", orig_hits)

    # Clone all other branches without Digi_MuFilterHits. The branch is split, so its sub-branches
    # must be disabled too: otherwise CloneTree keeps a copy of the original hits under the same
    # name, and readers that look the branch up by name get the original hits instead of MinPE.
    digi_names = []
    if has_digi:
        digi_names = ["Digi_MuFilterHits"] + [
            b.GetName() for b in t_src.GetBranch("Digi_MuFilterHits").GetListOfBranches()]
        for name in digi_names:
            t_src.SetBranchStatus(name, 0)
    t_new = t_src.CloneTree(0)
    for name in digi_names:
        t_src.SetBranchStatus(name, 1)
    if any(b.GetName() == "Digi_MuFilterHits" for b in t_new.GetListOfBranches()):
        raise RuntimeError("CloneTree kept the original Digi_MuFilterHits branch")

    raw_hits = ROOT.TClonesArray("MuFilterHit") if (has_digi and not has_raw) else None
    if raw_hits is not None:
        t_new.Branch("Digi_MuFilterHits_Raw", raw_hits)

    cal_hits = ROOT.TClonesArray("MuFilterHit")
    t_new.Branch("Digi_MuFilterHits", cal_hits)

    total_orig = 0
    total_cal = 0
    has_any_orig = has_digi or has_raw

    for i in range(n_entries):
        t_src.GetEntry(i)
        cal_hits.Delete()
        if raw_hits is not None:
            raw_hits.Delete()

        by_bar = calc.group_mcpoints_by_bar(t_src.MuFilterPoint)
        if has_any_orig:
            n_orig = orig_hits.GetEntriesFast()
            total_orig += n_orig
            hit_idx = 0
            for j in range(n_orig):
                h = orig_hits.At(j)
                if raw_hits is not None:
                    copy_hit(raw_hits, j, h)
                if bar_fires(calc, h.GetDetectorID(), by_bar, rng):
                    copy_hit(cal_hits, hit_idx, h)
                    hit_idx += 1
            total_cal += cal_hits.GetEntriesFast()
        else:
            hit_idx = 0
            for did in by_bar:
                if bar_fires(calc, did, by_bar, rng):
                    new_h = cal_hits.ConstructedAt(hit_idx)
                    new_h.SetDetectorID(did)
                    hit_idx += 1
            total_cal += cal_hits.GetEntriesFast()

        t_new.Fill()

    t_new.Write("cbmsim", ROOT.TObject.kOverwrite)
    f_dst.Close()
    f_src.Close()

    # Verify written ROOT file before promoting to final EOS destination
    f_chk = ROOT.TFile.Open(str(local_out), "READ")
    if not f_chk or f_chk.IsZombie():
        print(f"[!] Verification failed (zombie output): {local_out}", flush=True)
        return False
    t_chk = f_chk.Get("cbmsim")
    ok_chk = bool(t_chk and t_chk.GetEntries() == n_entries and t_chk.GetBranch("Digi_MuFilterHits"))
    if ok_chk:
        # Exactly one Digi_MuFilterHits branch, and reading it by name returns the MinPE hits
        n_digi = sum(b.GetName() == "Digi_MuFilterHits" for b in t_chk.GetListOfBranches())
        n_read = t_chk.Draw("Digi_MuFilterHits.fDetectorID", "", "goff") if total_cal > 0 else 0
        if n_digi != 1 or n_read != total_cal:
            print(f"[!] Verification failed: {n_digi} Digi_MuFilterHits branches, "
                  f"{n_read} hits read back vs {total_cal} written: {local_out}", flush=True)
            ok_chk = False
    f_chk.Close()
    if not ok_chk:
        print(f"[!] Verification failed (missing cbmsim/Digi_MuFilterHits or entry mismatch): {local_out}", flush=True)
        return False

    eos_tmp = dst_path.parent / f".{dst_path.name}.tmp.{os.getpid()}"
    if scratch_dir is not None:
        shutil.copy2(local_out, eos_tmp)
        os.replace(eos_tmp, dst_path)
    else:
        os.replace(local_out, dst_path)

    elapsed = time.time() - t0
    ret = (100.0 * total_cal / total_orig) if total_orig > 0 else 100.0
    drop_info = f" | dropped={dropped_tracks}" if dropped_tracks else ""
    print(f"[✓] {dst_path.parent.name}/{dst_path.name}: {n_entries} ev in {elapsed:.1f}s | Hits {total_orig}->{total_cal} ({ret:.1f}%){drop_info}", flush=True)
    return True


def ensure_symlinks(src_dir: Path, dst_dir: Path, filenames: List[str]) -> bool:
    dst_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in filenames:
        src = src_dir / name
        dst = dst_dir / name
        if not src.exists():
            print(f"[!] Missing symlink target: {src}", flush=True)
            ok = False
            continue
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and dst.resolve() == src.resolve():
                continue
            dst.unlink()
        dst.symlink_to(src)
    return ok


def process_partition(
    part: int,
    calc: mpe.MinPE,
    src_root: Path = SRC_ROOT,
    dst_root: Path = DST_ROOT,
    src_name: str = SRC_FILE,
    dst_name: str = DST_FILE,
    symlink_files: Optional[List[str]] = None,
    max_events: Optional[int] = None,
    scratch_dir: Optional[Path] = None,
) -> int:
    src_dir = src_root / str(part)
    dst_dir = dst_root / str(part)
    src_file = src_dir / src_name
    dst_file = dst_dir / dst_name
    if not src_file.exists():
        print(f"[!] Missing source file: {src_file}", flush=True)
        return 0
    if symlink_files and not ensure_symlinks(src_dir, dst_dir, symlink_files):
        return 0
    return 1 if redigitize_file(src_file, dst_file, calc, max_events=max_events, scratch_dir=scratch_dir) else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partitions", type=str, required=True, help="e.g. 1 or 1-1000")
    parser.add_argument("--src-root", type=Path, default=SRC_ROOT)
    parser.add_argument("--dst-root", type=Path, default=DST_ROOT)
    parser.add_argument("--src-file", type=str, default=SRC_FILE)
    parser.add_argument("--dst-file", type=str, default=DST_FILE)
    parser.add_argument(
        "--symlink-files",
        nargs="*",
        default=None,
        help="Optional filenames in <src-root>/<part>/ to symlink into <dst-root>/<part>/",
    )
    parser.add_argument("--scratch-dir", type=Path, default=None, help="Local scratch directory for ROOT I/O")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--year", type=int, default=2022,
                        help="detector configuration of the MC production (2024: with Veto plane 2)")
    parser.add_argument("--geofile", type=str, default="auto",
                        help="geometry file for the bar positions; 'auto': geofile_full*.root in the first "
                             "partition's source directory; 'none': nominal positions (Veto about 11 cm off)")
    args = parser.parse_args()
    parts = parse_partitions(args.partitions)

    geofile = None
    if args.geofile == "auto":
        found = sorted((args.src_root / str(parts[0])).glob("geofile_full*.root"))
        geofile = str(found[0]) if found else None
        if geofile is None:
            print(f"[!] no geofile_full*.root in {args.src_root / str(parts[0])}: nominal bar positions", flush=True)
    elif args.geofile.lower() != "none":
        geofile = args.geofile

    calc = mpe.MinPE(
        year=args.year,
        is_testbeam=False,
        include_dispersion=True,
        k_factors_csv=str(REPO_ROOT / "config/sipm_photoelectron_reduction_factors_v2.csv"),
        frontend="conf_221026_",          # TI18 2022 front end for every year (MinPE default: none for year != 2022)
        geofile=geofile,
    )
    if geofile:
        print(f"[*] bar positions of {len(calc._bar_ends)} bars from {geofile}", flush=True)
    if args.year >= 2024:
        veto_k = [k for (did, _), k in calc._k_factors.items() if did // 10000 == 1 and (did // 1000) % 10 < 2]
        k_med = float(np.median(veto_k))
        n_veto2 = 0
        for bar in range(7):
            for ch in range(8):                  # single-ended: 8 SiPMs at the top
                if (12000 + bar, ch) not in calc._k_factors:
                    calc._k_factors[(12000 + bar, ch)] = k_med
                    n_veto2 += 1
        print(f"[*] year {args.year}: Veto plane 2 k = {k_med:.4f} (median of {len(veto_k)} Veto plane 0-1 "
              f"channels) for {n_veto2} channels", flush=True)
    t0 = time.time()
    total_ok = 0
    for p in parts:
        total_ok += process_partition(
            p,
            calc,
            src_root=args.src_root,
            dst_root=args.dst_root,
            src_name=args.src_file,
            dst_name=args.dst_file,
            symlink_files=args.symlink_files,
            max_events=args.max_events,
            scratch_dir=args.scratch_dir,
        )
    print(f"[*] Done: {total_ok} files across {len(parts)} partition(s) in {time.time() - t0:.1f}s.", flush=True)
    if total_ok != len(parts):
        sys.exit(1)


if __name__ == "__main__":
    main()
