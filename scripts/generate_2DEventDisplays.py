#!/usr/bin/env python3
"""
scripts/generate_2DEventDisplays.py
-----------------------------------
Generates 2D interactive event displays (XZ top view, YZ side view) for SND@LHC events.

Operating Modes:
1. Real Data Mode (Default):
   - Truth overlays and truth kinematics are disabled.
   - Event displays are stored in top-level TDirectory named Run<####>
     (e.g. Run0027, Run100522), extracted from event.EventHeader.GetRunId().
   - Tree auto-detects 'rawConv' or 'cbmsim' (or --tree-name).

2. Monte Carlo Truth Mode (--mc-truth):
   - Truth tracks, interaction vertices, and kinematics summary tables are rendered.
   - Event displays are dynamically distributed into a structured multi-tiered TDirectory hierarchy:
       MCTruth / <flavor> / <current> / <mu_mult> / <acceptance_dir> / <neutrino_process_id_or_label> / <subsequent_process_category>

     Examples:
       - MCTruth/numu/CC/0mu/other/ch42_pi+_pi-_p/noCharm_0mu
       - MCTruth/numu/CC/1mu/inDSAcceptance/ch1_mu-_p/noCharm_1mu
       - MCTruth/numu/CC/1mu/other/ch2_mu-_p_pi0/noCharm_1mu
       - MCTruth/numu/CC/2mu/inDSAcceptance/ch15_mu-_D0_p/D0_directToMu_2mu
       - MCTruth/numu/CC/2mu/other/ch27_mu-_D+_n/DPlus_hadronic_downstreamMu_2mu

Event Selection:
- By default (no --events), runs on ALL events in the input ROOT files.
- If --events <ev1> <ev2> ... is supplied, only those event numbers or entry indices
  are processed.

Usage examples:
  # Real data default (all events, stored under Run<####>):
  python3 scripts/generate_2DEventDisplays.py \\
      -i /eos/experiment/sndlhc/convertedData/physics/2022/run_00100522/sndLHC.raw.root \\
      -o ./event_displays/data_event_displays.root

  # Specific events only:
  python3 scripts/generate_2DEventDisplays.py \\
      -i /eos/user/i/idioniso/snd-numu-charm/data/111/sndLHC.Genie-TGeant4_digCPP_truth.root \\
      -o ./event_displays/selected_displays.root \\
      --mc-truth \\
      --events 0 5 12

  # Full Monte Carlo truth mode across dataset:
  python3 scripts/generate_2DEventDisplays.py \\
      -i /eos/user/i/idioniso/snd-numu-charm/data \\
      -o ./event_displays/mc_event_displays.root \\
      --mc-truth \\
      -j 8
"""

import os
import sys
import re
import time
import shutil
import tempfile
import argparse
from typing import List, Optional, Set, Dict, Any
from concurrent.futures import ProcessPoolExecutor, as_completed
import ROOT

# Ensure ROOT operates in batch mode and uses the official SND@LHC Viridis color palette
ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetPalette(ROOT.kViridis)

# Add project root to sys.path so 'snd' package can be imported
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from snd import (
    load_config,
    resolve_input_files,
    resolve_tdirectory_hierarchy,
    resolve_mctruth_directory_hierarchy,
    get_or_create_tdirectory,
    get_event_header_number,
    get_event_header_run_id,
    get_geofile_for_run,
    count_mu2_ds_mcpoints,
)

DEFAULT_GEOFILE = "/eos/experiment/sndlhc/convertedData/physics/2022/geofile_sndlhc_TI18_V4_2022.root"


def copy_tcanvases_recursive(src_dir, dest_dir) -> None:
    """
    Recursively copies all TCanvases and directory structures from src_dir to dest_dir.
    """
    import ROOT
    ROOT.gErrorIgnoreLevel = ROOT.kBreak

    for key in src_dir.GetListOfKeys():
        cls_name = key.GetClassName()
        if cls_name == "TCanvas":
            obj = key.ReadObj()
            if obj and not (hasattr(obj, "IsZombie") and obj.IsZombie()):
                dest_dir.cd()
                ROOT.TColor.DefinedColors(1)
                obj.Write(key.GetName(), ROOT.TObject.kOverwrite)
                ROOT.gROOT.GetListOfCanvases().Remove(obj)
                ROOT.SetOwnership(obj, False)
        elif "TDirectory" in cls_name:
            sub_src = key.ReadObj()
            if sub_src:
                sub_name = key.GetName()
                sub_dest = dest_dir.GetDirectory(sub_name)
                if not sub_dest:
                    sub_dest = dest_dir.mkdir(sub_name)
                copy_tcanvases_recursive(sub_src, sub_dest)


_WORKER_DISPLAY_CACHE: Dict[str, Any] = {}


def process_single_file_worker(args_tuple):
    """
    Worker function executed in a separate process.
    Initializes Snd2DEventDisplay with its own TGeoManager/ROOT context.
    Writes event displays to a worker-local temporary ROOT file.
    """
    (
        input_path,
        run_num,
        geofile_to_use,
        temp_dir,
        canvas_name_format,
        mc_truth,
        events_filter,
        candidates_only,
        base_tdirectory_parts,
        tree_name,
        color_by_qdc_and_density,
        max_density,
        max_qdc,
        max_events,
        save_images,
        images_dir,
        split_acceptance,
        min_ds_hor_points,
        min_ds_ver_points,
        in_acc_name,
        other_name,
        reco_muons,
        processor_cfg,
        truth_source,
    ) = args_tuple[:24]  # args_tuple[24] (draw_logo) and [25] (color modes) are read below

    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetPalette(ROOT.kViridis)
    ROOT.gErrorIgnoreLevel = ROOT.kBreak
    from snd import (
        Snd2DEventDisplay,
        get_event_header_number,
        get_event_header_run_id,
        is_dimuon_in_ds_acceptance,
        resolve_mctruth_directory_hierarchy,
    )

    fname = os.path.basename(input_path)

    result = {
        "file": fname,
        "run_num": run_num,
        "total_entries": 0,
        "saved_displays": 0,
        "saved_in_acceptance": 0,
        "saved_other": 0,
        "temp_root": None,
        "canvas_names": [],
        "status": "OK",
        "error": None,
    }

    try:
        fin = ROOT.TFile.Open(input_path, "READ")
        if not fin or fin.IsZombie():
            result["status"] = "ERROR"
            result["error"] = f"Could not open input file {input_path}"
            return result

        # Discover primary TTree
        tree = None
        if tree_name:
            tree = fin.Get(tree_name)
        else:
            for candidate in ["cbmsim", "rawConv"]:
                tree = fin.Get(candidate)
                if tree:
                    break
            if not tree:
                for k in fin.GetListOfKeys():
                    if k.GetClassName() == "TTree" and k.GetName() not in ("truth", "mctruth", "mc_truth"):
                        tree = fin.Get(k.GetName())
                        break

        if not tree:
            result["status"] = "ERROR"
            result["error"] = f"No suitable TTree found in {input_path}"
            fin.Close()
            return result

        # Deactivate unused linker map branches to avoid deserialization errors and speed up reading
        tree.SetBranchStatus("Digi_ScifiHits2MCPoints*", 0)
        tree.SetBranchStatus("Digi_MuFilterHits2MCPoints*", 0)

        # Friend truth tree if available and not already containing truth branches
        truth_tree = fin.Get("mctruth") or fin.Get("mc_truth") or fin.Get("truth")
        if truth_tree and not hasattr(tree, "nu_pdg"):
            tree.AddFriend(truth_tree.GetName())

        total_entries = tree.GetEntries()
        result["total_entries"] = total_entries

        # Determine events to process
        target_events_set: Optional[Set[int]] = set(events_filter) if events_filter is not None else None
        selected_entries = []

        if target_events_set is not None:
            if total_entries == 0:
                fin.Close()
                return result

            # Boundary probe on first and last event
            tree.GetEntry(0)
            first_ev = get_event_header_number(tree, default_idx=0)
            tree.GetEntry(total_entries - 1)
            last_ev = get_event_header_number(tree, default_idx=total_entries - 1)

            min_ev = min(first_ev, last_ev)
            max_ev = max(first_ev, last_ev)

            has_index_match = any(0 <= t < total_entries for t in target_events_set)
            has_ev_match = any(min_ev <= t <= max_ev for t in target_events_set)

            if not has_index_match and not has_ev_match:
                fin.Close()
                return result

            # Probe candidate entries first (direct estimated index jump)
            candidate_entries = set()
            for target in target_events_set:
                if 0 <= target < total_entries:
                    candidate_entries.add(target)
                if min_ev <= target <= max_ev:
                    est_entry = int(target - first_ev)
                    if 0 <= est_entry < total_entries:
                        candidate_entries.add(est_entry)

            matched_targets = set()
            for cand in sorted(candidate_entries):
                tree.GetEntry(cand)
                ev_num = get_event_header_number(tree, default_idx=cand)
                if cand in target_events_set or ev_num in target_events_set:
                    if candidates_only and mc_truth:
                        if hasattr(tree, "has_candidate") and not bool(tree.has_candidate):
                            continue
                        elif hasattr(tree, "charm_pdg") and tree.charm_pdg == 0:
                            continue
                    selected_entries.append((cand, ev_num))
                    matched_targets.add(cand)
                    matched_targets.add(ev_num)

            remaining_targets = target_events_set - matched_targets
            if remaining_targets:
                for iev in range(total_entries):
                    if max_events is not None and len(selected_entries) >= max_events:
                        break
                    if iev in candidate_entries:
                        continue
                    tree.GetEntry(iev)
                    ev_num = get_event_header_number(tree, default_idx=iev)
                    if iev in remaining_targets or ev_num in remaining_targets:
                        if candidates_only and mc_truth:
                            if hasattr(tree, "has_candidate") and not bool(tree.has_candidate):
                                continue
                            elif hasattr(tree, "charm_pdg") and tree.charm_pdg == 0:
                                continue
                        selected_entries.append((iev, ev_num))
        else:
            for iev in range(total_entries):
                if max_events is not None and len(selected_entries) >= max_events:
                    break
                tree.GetEntry(iev)
                ev_num = get_event_header_number(tree, default_idx=iev)
                if candidates_only and mc_truth:
                    if hasattr(tree, "has_candidate") and not bool(tree.has_candidate):
                        continue
                    elif hasattr(tree, "charm_pdg") and tree.charm_pdg == 0:
                        continue
                selected_entries.append((iev, ev_num))

        if not selected_entries:
            fin.Close()
            return result

        # Create temporary ROOT file to store canvases for this worker
        temp_fd, temp_path = tempfile.mkstemp(suffix=".root", prefix=f"disp_r{run_num}_", dir=temp_dir)
        os.close(temp_fd)
        ftemp = ROOT.TFile.Open(temp_path, "RECREATE")

        # Initialize or retrieve cached display engine
        global _WORKER_DISPLAY_CACHE
        draw_logo = args_tuple[24] if len(args_tuple) > 24 else False
        color_modes = args_tuple[25] if len(args_tuple) > 25 else ("split",)
        displays = []
        for mode in color_modes:
            cache_key = f"{geofile_to_use}_{color_by_qdc_and_density}_{max_density}_{max_qdc}_{mode}"
            disp = _WORKER_DISPLAY_CACHE.get(cache_key)
            if disp is None:
                disp = Snd2DEventDisplay(
                    geo_file=geofile_to_use,
                    color_by_qdc_and_density=color_by_qdc_and_density,
                    max_density=max_density,
                    max_qdc=max_qdc,
                    draw_logo=draw_logo,
                    mufi_color_mode=mode,
                )
                _WORKER_DISPLAY_CACHE[cache_key] = disp
            displays.append((mode, disp))
        display = displays[0][1]

        # Open optional external truth source file if provided
        f_truth = None
        t_truth = None
        truth_event_map = {}
        if truth_source:
            truth_path = truth_source % run_num if "%s" in truth_source else truth_source
            if os.path.exists(truth_path) and os.path.abspath(truth_path) != os.path.abspath(input_path):
                f_truth = ROOT.TFile.Open(truth_path, "READ")
                if f_truth and not f_truth.IsZombie():
                    t_truth = f_truth.Get("cbmsim") or f_truth.Get("rawConv") or f_truth.Get("events")
                    if t_truth:
                        t_truth.SetBranchStatus("*", 0)
                        t_truth.SetBranchStatus("EventHeader*", 1)
                        for ti in range(t_truth.GetEntries()):
                            t_truth.GetEntry(ti)
                            thdr = getattr(t_truth, "EventHeader", None)
                            if thdr and hasattr(thdr, "GetEventNumber"):
                                truth_event_map[int(thdr.GetEventNumber())] = ti
                            else:
                                truth_event_map[ti] = ti
                        t_truth.SetBranchStatus("*", 1)
                        t_truth.SetBranchStatus("Digi_ScifiHits2MCPoints*", 0)
                        t_truth.SetBranchStatus("Digi_MuFilterHits2MCPoints*", 0)

        # Build fallback truth processor if running in MC truth mode without pre-extracted truth branches
        truth_processor = None
        if mc_truth and not hasattr(tree, "nu_pdg"):
            try:
                from snd import build_processor
                truth_processor = build_processor(processor_cfg or {})
            except Exception:
                truth_processor = None

        for iev, event_num in selected_entries:
            tree.GetEntry(iev)
            ev_run_id = get_event_header_run_id(tree, default_run=run_num)

            # Determine TDirectory hierarchy
            if base_tdirectory_parts is not None:
                # Custom base directory specified via CLI (--tdirectory)
                base_parts = list(base_tdirectory_parts)
                if mc_truth and split_acceptance:
                    is_in_acceptance = is_dimuon_in_ds_acceptance(
                        tree,
                        min_hor_points=min_ds_hor_points,
                        min_ver_points=min_ds_ver_points,
                    )
                    category = in_acc_name if is_in_acceptance else other_name
                    target_parts = base_parts + [category]
                else:
                    is_in_acceptance = False
                    category = base_parts[-1]
                    target_parts = base_parts
            elif mc_truth:
                # Dynamic MC truth hierarchy:
                # MCTruth / <flavor> / <current> / <mu_mult> / <acceptance> / <process> / <category>
                target_parts = resolve_mctruth_directory_hierarchy(
                    tree,
                    processor=truth_processor,
                    min_ds_hor_points=min_ds_hor_points,
                    min_ds_ver_points=min_ds_ver_points,
                    top_name="MCTruth",
                    in_acceptance_name=in_acc_name,
                    not_in_acceptance_name=other_name,
                )
                is_in_acceptance = (in_acc_name in target_parts)
                if not split_acceptance:
                    del target_parts[4]
                category = target_parts[-1]
            else:
                # Real data mode default: Run<####>
                if isinstance(ev_run_id, int) and 0 <= ev_run_id < 10000:
                    run_dir_name = f"Run{ev_run_id:04d}"
                else:
                    run_dir_name = f"Run{ev_run_id}"
                target_parts = [run_dir_name]
                category = run_dir_name
                is_in_acceptance = False

            if mc_truth and (ev_run_id <= 1 or str(ev_run_id) == str(run_num)):
                display_run_id = run_num if run_num else ev_run_id
            else:
                display_run_id = ev_run_id

            canvas_name = canvas_name_format.format(run_num=display_run_id, event_num=event_num)
            if mc_truth:
                hierarchy_label = "/".join(target_parts[1:])
                canvas_title = f"SND@LHC Run {display_run_id} Event {event_num} ({hierarchy_label})"
            else:
                canvas_title = f"SND@LHC Run {ev_run_id} Event {event_num}"

            active_truth_tree = None
            if t_truth is not None:
                ti = truth_event_map.get(event_num)
                if ti is not None:
                    t_truth.GetEntry(ti)
                    active_truth_tree = t_truth

            # One canvas per color mode, all in the same TDirectory; the first keeps the plain name
            target_tdir = get_or_create_tdirectory(ftemp, target_parts)
            mode_canvases = []
            for k_mode, (mode, disp) in enumerate(displays):
                c_name = canvas_name if k_mode == 0 else f"{canvas_name}_{mode}"
                if active_truth_tree is not None:
                    t_truth.GetEntry(truth_event_map[event_num])
                c = disp.draw_event(
                    tree,
                    event_idx=iev,
                    canvas_name=c_name,
                    canvas_title=canvas_title if k_mode == 0 else f"{canvas_title} [{mode} colors]",
                    run_number=display_run_id,
                    event_number=event_num,
                    show_mc_truth=mc_truth,
                    draw_reco_tracks=reco_muons,
                    truth_tree=active_truth_tree,
                )
                target_tdir.cd()
                ROOT.TColor.DefinedColors(1)
                c.Write(c_name)
                ROOT.gROOT.GetListOfCanvases().Remove(c)
                ROOT.SetOwnership(c, False)
                mode_canvases.append((c_name, c))
            canvas = mode_canvases[0][1]

            result["saved_displays"] += 1
            if mc_truth and split_acceptance:
                if is_in_acceptance:
                    result["saved_in_acceptance"] += 1
                else:
                    result["saved_other"] += 1
            result["canvas_names"].append((canvas_name, "/".join(target_parts)))

            if save_images:
                sub_img_dir = os.path.join(images_dir, *target_parts)
                os.makedirs(sub_img_dir, exist_ok=True)
                for c_name, c in mode_canvases:
                    c.Print(os.path.join(sub_img_dir, f"{c_name}.png"))

        ftemp.cd()
        ROOT.gROOT.GetListOfColors().Write("ListOfColors", ROOT.TObject.kSingleKey)
        ftemp.Write()
        ftemp.Close()
        fin.Close()
        if f_truth is not None:
            f_truth.Close()
        result["temp_root"] = temp_path

    except Exception as e:
        result["status"] = "ERROR"
        result["error"] = str(e)

    return result


def main():
    default_config_path = os.path.join(PROJECT_ROOT, "config", "filter_numu_charm_config.yaml")

    parser = argparse.ArgumentParser(
        description="Generate 2D interactive event displays for SND@LHC events (real data or MC truth).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default=default_config_path,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "-i", "--input",
        type=str,
        default=None,
        help="Input dataset directory (containing partition subdirs 0..399), file pattern, or single ROOT file",
    )
    parser.add_argument(
        "-o", "--output-file",
        type=str,
        default=None,
        help="Output single ROOT file containing all event display TCanvases",
    )
    parser.add_argument(
        "-g", "--geofile",
        type=str,
        default=None,
        help="Custom detector geometry ROOT file (default: auto-detected from SNDSW geo_paths.csv by run/year or local simulation geofile)",
    )
    parser.add_argument(
        "-j", "--jobs",
        type=int,
        default=4,
        help="Number of parallel worker processes",
    )
    parser.add_argument(
        "--mc-truth",
        action="store_true",
        default=False,
        help="Enable Monte Carlo truth overlay and dynamic multi-tiered TDirectory hierarchy: MCTruth/<flavor>/<current>/<process>/<category>_<N>mu/<acceptance>",
    )
    parser.add_argument(
        "--truth-source",
        type=str,
        default=None,
        help="Path or pattern (with %s for partition/run) to external unpruned truth simulation file(s) containing complete MCTrack array (defaults to input file if not provided)",
    )
    parser.add_argument(
        "--recoMuons", "--reco-muons", "--muonReco", "--muon-reco",
        dest="reco_muons",
        action="store_true",
        default=False,
        help="Plot reconstructed muon tracks from Reco_MuonTracks branch",
    )
    parser.add_argument(
        "-u", "--update",
        action="store_true",
        default=False,
        help="Open output ROOT file in UPDATE mode to append into existing TDirectories without wiping existing files/histograms",
    )
    parser.add_argument(
        "--events",
        nargs="+",
        type=int,
        default=None,
        help="Specific event numbers or entry indices to display (default: all events)",
    )
    parser.add_argument(
        "--tree-name",
        type=str,
        default=None,
        help="Explicit name of the TTree to read (auto-detects 'cbmsim' or 'rawConv' if omitted)",
    )
    parser.add_argument(
        "--tdirectory",
        type=str,
        default=None,
        help="Custom base TDirectory hierarchy (overrides dynamic Run<####> or MCTruth/... hierarchy)",
    )
    parser.add_argument(
        "--candidates-only",
        action="store_true",
        default=False,
        help="Only display candidate events (has_candidate=1 in MC)",
    )
    parser.add_argument(
        "--min-ds-points",
        type=int,
        default=None,
        help="Minimum number of DS MCPoints for muons to be in DSAcceptance (default: 3)",
    )
    parser.add_argument(
        "--min-ds-hor-points",
        type=int,
        default=None,
        help="Minimum number of horizontal plane DS MCPoints for muons to be in DSAcceptance (default: 3)",
    )
    parser.add_argument(
        "--min-ds-ver-points",
        type=int,
        default=None,
        help="Minimum number of vertical plane DS MCPoints for muons to be in DSAcceptance (default: 3)",
    )
    parser.add_argument(
        "--no-acceptance-split",
        action="store_true",
        help="Disable splitting into inDSAcceptance and notInDSAcceptance subdirectories",
    )
    parser.add_argument(
        "--in-acceptance-dir",
        type=str,
        default=None,
        help="Subdirectory name for events in acceptance (default: 'inDSAcceptance')",
    )
    parser.add_argument(
        "--other-dir",
        type=str,
        default=None,
        help="Subdirectory name for events not in acceptance (default: 'other')",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        default=None,
        help="Also export PNG images along with the ROOT file",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Directory to save exported PNG images",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum number of input files to process",
    )
    parser.add_argument(
        "-n", "--max-events-per-file",
        dest="max_events_per_file",
        type=int,
        default=None,
        help="Maximum events to display per file",
    )
    parser.add_argument(
        "--no-qdc-density",
        action="store_true",
        help="Disable hit density and QDC color coding, using solid colors instead",
    )
    parser.add_argument(
        "--color-modes",
        default=None,
        help="Comma-separated hit coloring modes, one canvas per mode in the same TDirectory: 'split' = SciFi "
             "density, US QDC, veto/DS flight-corrected time; 'time' = all hits by time; 'qdc'; 'none'. The first "
             "mode keeps the plain canvas name, the others get a _<mode> suffix. Default: config "
             "event_displays.color_modes, else 'split'",
    )
    parser.add_argument(
        "--max-density",
        type=int,
        default=None,
        help="Maximum SciFi hit density for color scale [hits/cm]",
    )
    parser.add_argument(
        "--max-qdc",
        type=float,
        default=None,
        help="Maximum MuFilter QDC for color scale [QDC units]",
    )
    parser.add_argument(
        "--draw-logo",
        action="store_true",
        default=False,
        help="Draw SND@LHC experiment logo in the display",
    )

    args = parser.parse_args()

    # Load configuration
    cfg = {}
    if os.path.exists(args.config):
        cfg = load_config(args.config)
    disp_cfg = cfg.get("event_displays", {})

    # Determine parameter values
    input_path = args.input if args.input is not None else disp_cfg.get("input_dir", "/eos/user/i/idioniso/snd-numu-charm/data")
    output_file = args.output_file if args.output_file is not None else disp_cfg.get("output_file", "event_displays/2DEventDisplays.root")
    canvas_name_format = disp_cfg.get("canvas_name_format", "c_run{run_num}_ev{event_num}")

    candidates_only = args.candidates_only

    # Acceptance subdirectories config (only relevant in MC mode)
    acc_cfg = disp_cfg.get("acceptance_subdirs", {})
    if not args.mc_truth or args.no_acceptance_split:
        split_acceptance = False
    else:
        split_acceptance = bool(acc_cfg.get("enabled", True))

    min_ds_points = args.min_ds_points if args.min_ds_points is not None else int(acc_cfg.get("min_ds_points", 3))
    min_ds_hor_points = args.min_ds_hor_points if args.min_ds_hor_points is not None else int(acc_cfg.get("min_ds_hor_points", min_ds_points))
    min_ds_ver_points = args.min_ds_ver_points if args.min_ds_ver_points is not None else int(acc_cfg.get("min_ds_ver_points", min_ds_points))
    in_acc_name = args.in_acceptance_dir or acc_cfg.get("in_acceptance", "inDSAcceptance")
    other_name = args.other_dir or acc_cfg.get("other", "other")

    save_images = args.save_images if args.save_images is not None else bool(disp_cfg.get("save_images", False))
    images_dir = args.images_dir if args.images_dir is not None else disp_cfg.get("images_dir", "event_displays/images")
    if not os.path.isabs(images_dir):
        images_dir = os.path.abspath(images_dir)

    color_by_qdc_and_density = not args.no_qdc_density if args.no_qdc_density else bool(disp_cfg.get("color_by_qdc_and_density", True))
    max_density = args.max_density if args.max_density is not None else int(disp_cfg.get("max_density", 40))
    max_qdc = args.max_qdc if args.max_qdc is not None else float(disp_cfg.get("max_qdc", 3200.0))
    color_modes = [m.strip() for m in (args.color_modes or str(disp_cfg.get("color_modes", "split"))).split(",") if m.strip()]
    bad = [m for m in color_modes if m not in ("split", "time", "qdc", "none")]
    if bad or not color_modes:
        parser.error(f"unknown color mode(s) {bad}; choose from split, time, qdc, none")

    # Resolve base TDirectory hierarchy
    if args.tdirectory:
        base_tdirectory_parts = [p.strip() for p in args.tdirectory.replace("->", "/").split("/") if p.strip()]
        hierarchy_display_str = "/".join(base_tdirectory_parts)
    elif args.mc_truth:
        base_tdirectory_parts = None
        hierarchy_display_str = "MCTruth/<flavor>/<current>/<mu_mult>/<acceptance>/<process_id>/<category> (dynamic per-event)"
    else:
        # Real data default: dynamically determined per-event as Run<####>
        base_tdirectory_parts = None
        hierarchy_display_str = "Run<####> (per event run number)"

    # Locate input files
    input_files = resolve_input_files(input_path, max_files=args.max_files or -1)

    print("=" * 78)
    print(" SND@LHC 2D Event Display Generator")
    print("=" * 78)
    print(f" Mode:                 {'Monte Carlo Simulation (--mc-truth)' if args.mc_truth else 'Real Data (Default)'}")
    if args.truth_source:
        print(f" Truth Source:         {args.truth_source}")
    print(f" Config File:          {args.config}")
    print(f" Input Target:         {input_path}")
    print(f" Files Matched:        {len(input_files)}")
    print(f" Single Output ROOT:   {os.path.abspath(output_file)}")
    print(f" Base TDirectory:      {hierarchy_display_str}")
    if args.events:
        print(f" Events Filter:        {args.events}")
    else:
        print(f" Events Filter:        All events")
    if split_acceptance:
        print(f" Acceptance Splitting: Enabled (Min DS points: hor>={min_ds_hor_points}, ver>={min_ds_ver_points})")
        print(f"   In-Acceptance Dir:  {in_acc_name}")
        print(f"   Other Dir:          {other_name}")
    else:
        print(f" Acceptance Splitting: Disabled")
    print(f" Canvas Name Format:   {canvas_name_format}")
    print(f" Filter Candidates:    {'Candidates only (has_candidate=1)' if candidates_only else 'All events'}")
    print(f" Plot Reco Tracks:     {args.reco_muons}")
    print(f" QDC / Density Colors: {color_by_qdc_and_density} (Max Dens: {max_density}, Max QDC: {max_qdc})")
    print(f" Color Modes:          {', '.join(color_modes)} (one canvas per mode)")
    print(f" Parallel Workers:     {args.jobs}")
    print(f" Save PNG Images:      {save_images}" + (f" -> {images_dir}" if save_images else ""))
    print("=" * 78)

    # Prepare temp directory for worker temporary ROOT files
    temp_dir = tempfile.mkdtemp(prefix="snd_event_displays_")

    processor_cfg = cfg.get("processor", {})

    # Build tasks for workers
    tasks = []
    for fpath in input_files:
        # Determine fallback run number from parent directory (e.g. partition folder '0'..'399' or 'run_006596')
        parent_name = os.path.basename(os.path.dirname(os.path.abspath(fpath)))
        if parent_name.isdigit():
            run_num = parent_name
        else:
            m = re.search(r'(?:run|signal)?[_-]?(\d+)', os.path.basename(fpath))
            if not m:
                m = re.search(r'run_0*(\d+)', fpath)
            run_num = m.group(1) if m else parent_name

        # Resolve detector geometry using SNDSW geo_paths.csv mapping or local simulation geofile
        if args.geofile:
            geofile_to_use = args.geofile
        else:
            geofile_to_use = get_geofile_for_run(
                run_number=run_num,
                input_path=fpath,
                default_geofile=args.geofile,
            )

        tasks.append((
            fpath,
            run_num,
            geofile_to_use,
            temp_dir,
            canvas_name_format,
            args.mc_truth,
            args.events,
            candidates_only,
            base_tdirectory_parts,
            args.tree_name,
            color_by_qdc_and_density,
            max_density,
            max_qdc,
            args.max_events_per_file,
            save_images,
            images_dir,
            split_acceptance,
            min_ds_hor_points,
            min_ds_ver_points,
            in_acc_name,
            other_name,
            args.reco_muons,
            processor_cfg,
            args.truth_source,
            args.draw_logo,
            tuple(color_modes),
        ))

    total_saved = 0
    total_in_acc = 0
    total_other = 0
    total_processed = 0
    start_time = time.time()
    worker_results = []

    try:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(process_single_file_worker, t): t[0] for t in tasks}

            for fut in as_completed(futures):
                res = fut.result()
                total_processed += 1
                worker_results.append(res)

                if res["status"] == "OK":
                    saved_in_file = res["saved_displays"]
                    if saved_in_file > 0:
                        if split_acceptance:
                            print(f" [{total_processed}/{len(input_files)}] {res['file']} (run {res['run_num']}): "
                                  f"+{saved_in_file} displays ({in_acc_name}: {res['saved_in_acceptance']}, {other_name}: {res['saved_other']})")
                        else:
                            print(f" [{total_processed}/{len(input_files)}] {res['file']} (run {res['run_num']}): "
                                  f"+{saved_in_file} displays")
                    else:
                        print(f" [{total_processed}/{len(input_files)}] {res['file']} (run {res['run_num']}): 0 events selected.")
                else:
                    print(f" [{total_processed}/{len(input_files)}] {res['file']}: ERROR: {res['error']}")

        # Merge worker outputs into single final ROOT file after all workers finish
        import ROOT
        ROOT.gROOT.SetBatch(True)
        ROOT.gErrorIgnoreLevel = ROOT.kBreak

        out_root_abs = os.path.abspath(output_file)
        os.makedirs(os.path.dirname(out_root_abs), exist_ok=True)
        fout_mode = "UPDATE" if args.update and os.path.exists(out_root_abs) else "RECREATE"
        fout = ROOT.TFile.Open(out_root_abs, fout_mode)

        for res in worker_results:
            if res["status"] != "OK":
                continue
            temp_root = res.get("temp_root")
            saved_in_file = res.get("saved_displays", 0)
            if saved_in_file > 0 and temp_root and os.path.exists(temp_root):
                ftemp = ROOT.TFile.Open(temp_root, "READ")
                if ftemp and not ftemp.IsZombie():
                    copy_tcanvases_recursive(ftemp, fout)
                    ftemp.Close()

                try:
                    os.remove(temp_root)
                except OSError:
                    pass

                total_saved += saved_in_file
                total_in_acc += res["saved_in_acceptance"]
                total_other += res["saved_other"]

        # Flush and close single output ROOT file
        fout.cd()
        ROOT.gROOT.GetListOfColors().Write("ListOfColors", ROOT.TObject.kSingleKey)
        fout.Write()
        fout.Close()

    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir, ignore_errors=True)

    elapsed = time.time() - start_time
    print("=" * 78)
    print(f" Completed! Saved {total_saved} event displays in {elapsed:.1f} seconds.")
    print(f" Single Output ROOT File: {out_root_abs}")
    print(f" Hierarchy:               {hierarchy_display_str}")
    if split_acceptance:
        print(f"   -> {in_acc_name}:     {total_in_acc} displays")
        print(f"   -> {other_name}:  {total_other} displays")
    if save_images:
        print(f" Exported PNG Images:     {images_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
