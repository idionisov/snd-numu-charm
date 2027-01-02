#!/usr/bin/env python3
"""Split a large FairShip ROOT simulation file into fixed-size chunk ROOT files.

Reads the input cbmsim TTree sequentially once, writing independent chunk files
containing slices [start, stop) along with the top-level FairRoot metadata keys
so downstream MCEventBuilder and map_mctruth_to_mceb stages process small local
scratch files (~37 MB) instead of seeking over EOS FUSE.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ROOT


def _eos_url(path: str) -> str:
    if path.startswith("/eos/user/"):
        return f"root://eosuser.cern.ch/{path}"
    if path.startswith("/eos/experiment/"):
        return f"root://eospublic.cern.ch/{path}"
    return path


def _eos_existing_sizes(eos_dir: str, xrdfs_bin: str) -> Dict[str, int]:
    """Query existing file sizes in an EOS directory via xrdfs ls -l."""
    if not eos_dir.startswith("/eos/"):
        out = {}
        d = Path(eos_dir)
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file():
                    out[p.name] = p.stat().st_size
        return out

    url = _eos_url(eos_dir)
    host = url.split("//eos/", 1)[0]
    remote_dir = "/eos/" + url.split("//eos/", 1)[1]
    res = subprocess.run(
        [xrdfs_bin, host, "ls", "-l", remote_dir],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        return {}
    sizes: Dict[str, int] = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        # xrdfs ls -l format: <perms> <user> <group> <size> <date> <time> <path_or_name>
        if len(parts) >= 7 and not parts[0].startswith("d"):
            try:
                sz = int(parts[3])
                name = os.path.basename(parts[-1])
                sizes[name] = sz
            except ValueError:
                continue
    return sizes


def _upload_file(local_path: str, eos_dir: str, xrdcp_bin: str, xrdfs_bin: str) -> None:
    """Upload a local chunk file to EOS (with adler32 + size check) or copy locally."""
    fname = os.path.basename(local_path)
    dst = os.path.join(eos_dir, fname)
    local_size = os.path.getsize(local_path)
    if not eos_dir.startswith("/eos/"):
        os.makedirs(eos_dir, exist_ok=True)
        subprocess.run(["cp", "-f", local_path, dst], check=True)
        return

    dst_url = _eos_url(dst)
    subprocess.run(
        [xrdcp_bin, "-f", "-s", "--path", "--cksum", "adler32", local_path, dst_url],
        check=True,
    )
    host = dst_url.split("//eos/", 1)[0]
    remote_path = "/eos/" + dst_url.split("//eos/", 1)[1]
    stat_res = subprocess.run(
        [xrdfs_bin, host, "stat", remote_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    remote_size = -1
    for line in stat_res.stdout.splitlines():
        if line.strip().startswith("Size:"):
            remote_size = int(line.split(":", 1)[1].strip())
            break
    if remote_size != local_size:
        raise RuntimeError(f"EOS size mismatch for {dst}: local={local_size}, remote={remote_size}")


def _collect_metadata_keys(f_in: ROOT.TFile) -> List[Tuple[str, ROOT.TObject, int]]:
    """Read top-level FairRoot metadata keys (BranchList, FileHeader, cbmroot, etc.)."""
    seen = {}
    for k in f_in.GetListOfKeys():
        name = k.GetName()
        if name in ("cbmsim", "mctruth"):
            continue
        cyc = int(k.GetCycle())
        if name not in seen or cyc > seen[name][0]:
            seen[name] = (cyc, k)

    ROOT.gROOT.cd()
    meta: List[Tuple[str, ROOT.TObject, int]] = []
    for name, (_, k) in seen.items():
        obj = k.ReadObj()
        if obj is None or ROOT.addressof(obj) == 0:
            continue
        if obj.InheritsFrom("TTree"):
            obj.SetDirectory(0)
        write_opt = ROOT.TObject.kSingleKey if obj.InheritsFrom("TCollection") else 0
        meta.append((name, obj, write_opt))
    return meta


def split_root_chunks(
    input_file: str,
    out_dir: str,
    chunk_size: int = 10000,
    compress: int = 404,
    upload_eos_dir: Optional[str] = None,
    skip_existing: bool = True,
    max_parts: Optional[int] = None,
    xrdcp_bin: str = "xrdcp",
    xrdfs_bin: str = "xrdfs",
) -> int:
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)

    f_in = ROOT.TFile.Open(input_file, "READ")
    if not f_in or f_in.IsZombie():
        raise RuntimeError(f"Cannot open input ROOT file: {input_file}")

    t_in = f_in.Get("cbmsim")
    if not t_in:
        f_in.Close()
        raise RuntimeError(f"'cbmsim' TTree not found in {input_file}")

    n_total = int(t_in.GetEntries())
    if n_total <= 0:
        f_in.Close()
        raise RuntimeError(f"'cbmsim' is empty in {input_file}")

    t_in.SetBranchStatus("*", 1)
    t_in.SetCacheSize(64 * 1024 * 1024)
    t_in.AddBranchToCache("*", True)
    meta_objs = _collect_metadata_keys(f_in)

    n_chunks = (n_total + chunk_size - 1) // chunk_size
    if max_parts is not None:
        n_chunks = min(n_chunks, int(max_parts))

    existing_sizes = (
        _eos_existing_sizes(upload_eos_dir, xrdfs_bin)
        if (skip_existing and upload_eos_dir)
        else {}
    )

    print(
        f"[split_pmu_chunks] input={input_file} entries={n_total} chunk_size={chunk_size} "
        f"chunks={n_chunks} compress={compress}",
        flush=True,
    )

    written = 0
    skipped = 0
    for p in range(1, n_chunks + 1):
        fname = f"chunk_{p}.root"
        local_chunk = os.path.join(out_dir, fname)

        if skip_existing:
            if upload_eos_dir and existing_sizes.get(fname, 0) > 0:
                skipped += 1
                continue
            if not upload_eos_dir and os.path.isfile(local_chunk) and os.path.getsize(local_chunk) > 0:
                skipped += 1
                continue

        lo = (p - 1) * chunk_size
        hi = min(n_total, lo + chunk_size)
        if lo >= n_total:
            break

        t_c0 = time.time()
        f_out = ROOT.TFile.Open(local_chunk, "RECREATE", "", compress)
        if not f_out or f_out.IsZombie():
            raise RuntimeError(f"Failed creating {local_chunk}")

        f_out.cd()
        for name, obj, write_opt in meta_objs:
            obj.Write(name, write_opt)

        t_out = t_in.CloneTree(0)
        t_out.SetMaxTreeSize(1000000000000)
        t_out.SetAutoSave(0)
        for i in range(lo, hi):
            t_in.GetEntry(i)
            t_out.Fill()
        t_out.Write("cbmsim")
        f_out.Close()

        sz_mb = os.path.getsize(local_chunk) / (1024 * 1024)
        if upload_eos_dir:
            _upload_file(local_chunk, upload_eos_dir, xrdcp_bin, xrdfs_bin)
            os.remove(local_chunk)

        written += 1
        if p <= 3 or p == n_chunks or p % 10 == 0:
            print(
                f"  [chunk {p:3d}/{n_chunks}] entries=[{lo},{hi}) ({hi - lo}) "
                f"size={sz_mb:.1f} MB in {time.time() - t_c0:.2f}s "
                f"(elapsed {time.time() - t_start:.1f}s)",
                flush=True,
            )

    f_in.Close()
    print(
        f"[split_pmu_chunks] done in {time.time() - t_start:.1f}s: "
        f"written={written}, skipped={skipped}, total_chunks={n_chunks}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Split FairShip ROOT cbmsim into chunk files.")
    ap.add_argument("-i", "--input", required=True, help="Local input simulation ROOT file")
    ap.add_argument("-o", "--out-dir", required=True, help="Local scratch dir for chunk_<p>.root")
    ap.add_argument("--chunk-size", type=int, default=10000, help="Entries per chunk (default: 10000)")
    ap.add_argument("--compress", type=int, default=404, help="ROOT compression settings (default: 404 = LZ4-4)")
    ap.add_argument("--upload-eos-dir", default=None, help="If set, upload each chunk here and remove local copy")
    ap.add_argument("--force", action="store_true", help="Overwrite existing chunks")
    ap.add_argument("--max-parts", type=int, default=None, help="Limit total chunks (for testing)")
    ap.add_argument("--xrdcp", default="xrdcp", help="Path to xrdcp binary")
    ap.add_argument("--xrdfs", default="xrdfs", help="Path to xrdfs binary")
    args = ap.parse_args()

    return split_root_chunks(
        input_file=args.input,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        compress=args.compress,
        upload_eos_dir=args.upload_eos_dir,
        skip_existing=not args.force,
        max_parts=args.max_parts,
        xrdcp_bin=args.xrdcp,
        xrdfs_bin=args.xrdfs,
    )


if __name__ == "__main__":
    sys.exit(main())
