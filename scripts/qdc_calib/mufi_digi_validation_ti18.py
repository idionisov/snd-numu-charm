#!/usr/bin/env python3
"""
mufi_digi_validation_ti18.py
----------------------------
TI18 validation of the MuFilter digitization model: the 2022 PMU simulation digitized with MinPE
(light production and transport, photostatistics, TOFPET2 threshold on the peak, QDC), compared with
run 5408 through the same selection and histograms as mufi_digi_motivation.py (whose cache provides the
data and the sndsw-digitized MC). Cache for slides/mufi_digi.ipynb, section 7.

Model variants (as in compare_tb_digitization.py, with the TI18 k-factors):
  nooff : tau_in = 4.5 ns, no QDC zero offset, k from config/sipm_photoelectron_reduction_factors_model_nooffset.csv
  off   : tau_in = 10 ns, QDC zero offset (min_pe.QDC_ZERO_OFFSET_PC), k from ..._model_offset.csv
Per bar and SiPM: expected charge and peak (MinPE.get_sipm_charge_and_peak, f_peak included), observed p.e.
~ Poisson(charge), the channel fires if observed peak >= threshold in p.e. for thr_T1/thr_T2 = 30/10 (run
5408 settings, all large SiPMs), QDC = N_obs / (p.e. per QDC at G_Q = 2.50) - offset. No pedestal noise
(not measured at TI18). A bar is hit if one of its large SiPMs fires; the small US SiPMs are not modelled.

The selection (any / through / scifi) uses the model hits of Veto and DS and the MC SciFi digits, exactly as
the data selection uses the recorded hits.

Usage:
    python3 scripts/qdc_calib/mufi_digi_validation_ti18.py [-j 16] [--max-events N]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "qdc_calib"))

MC_FILE = ("/eos/user/i/idioniso/snd-numu-charm/data/pmu2022/"
           "sndLHC.Ntuple-TGeant4-160urad_100e6pp_FlukaEcut10_MCEB_digCPP_2MuTrks_truth.root")
G_Q = 2.50
THR = {"thr_t1": 30, "thr_t2": 10}
MODELS = {"nooff": dict(tau_in=4.5, offset=False, k_csv="config/sipm_photoelectron_reduction_factors_model_nooffset.csv"),
          "off": dict(tau_in=10.0, offset=True, k_csv="config/sipm_photoelectron_reduction_factors_model_offset.csv"),
          # current MinPE defaults: SiPM.ti18_2022, TOFPET.ti18_2022 (T1, T2 and E required), per-channel front end
          # conf_221026_ with discriminator noise (channel_fires), electronics pulse, q_off 3.93 QDC, k from the _v2 file
          "current": dict(current=True, k_csv="config/sipm_photoelectron_reduction_factors_v2.csv")}
SELECTIONS = ("any", "through", "scifi")
MULT = {**{f"veto{p}": (21, -0.5, 20.5) for p in range(2)}, **{f"us{p}": (11, -0.5, 10.5) for p in range(5)},
        **{f"dsh{p}": (31, -0.5, 30.5) for p in range(3)}, **{f"dsv{p}": (31, -0.5, 30.5) for p in range(4)},
        "veto": (31, -0.5, 30.5), "us": (51, -0.5, 50.5), "ds": (101, -0.5, 100.5)}
QDC = {f"qdc_{c}": (1360, -20.0, 320.0) for c in ("veto", "us_large", "ds")}
QDC.update({"qdc_us_side": (1050, -50.0, 1000.0), "qdc_us_bar": (1050, -50.0, 2000.0)})
NSIG = {"nsig_us_large": (13, -0.5, 12.5)}
HISTS = {**{f"mult_{k}": v for k, v in MULT.items()}, **QDC, **NSIG}
EDGES = {k: np.linspace(lo, hi, nb + 1) for k, (nb, lo, hi) in HISTS.items()}


RUN_MODELS = tuple(MODELS)
APPLY_QDC_RESPONSE = False


def _set_models(names, qdc_response=False):
    global RUN_MODELS, APPLY_QDC_RESPONSE
    RUN_MODELS = tuple(names)
    APPLY_QDC_RESPONSE = bool(qdc_response)


def run_chunk(args):
    entries, weights, seed = args
    warnings.simplefilter("ignore")
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from snd import load_trident_libraries
    load_trident_libraries(REPO)
    import min_pe as mpe

    models = {}
    for name, cfg in MODELS.items():
        if name not in RUN_MODELS:
            continue
        if cfg.get("current"):
            cm = mpe.MinPE(year=2022, k_factors_csv=os.path.join(REPO, cfg["k_csv"]))
            models[name] = (cm, None, None)
            continue
        cm = mpe.MinPE(year=2022, include_dispersion=True, electronics_model=True, tau_in_ns=cfg["tau_in"])
        cm.load_reduction_factors(os.path.join(REPO, cfg["k_csv"]))
        q_off = mpe.qdc_zero_offset(G_Q) if cfg["offset"] else 0.0
        models[name] = (cm, q_off, cm.get_sipm_threshold_pe(THR))
    grouper = next(iter(models.values()))[0]
    pe_per_qdc = mpe.qdc_to_pe(G_Q)
    rng = np.random.default_rng(seed)

    out = {f"{m}_{s}_{h}": np.zeros(len(EDGES[h]) - 1) for m in models for s in SELECTIONS for h in HISTS}
    out.update({f"{m}_{s}_{h}_w2": np.zeros(len(EDGES[h]) - 1) for m in models for s in SELECTIONS for h in HISTS})
    out.update({f"{m}_{s}_n": 0.0 for m in models for s in SELECTIONS})

    f = ROOT.TFile.Open(MC_FILE)
    t = f.Get("cbmsim")
    t.SetBranchStatus("*", 0)
    for b in ("MuFilterPoint*", "Digi_ScifiHits*"):
        t.SetBranchStatus(b, 1)
    for ie, w in zip(entries, weights):
        t.GetEntry(int(ie))
        sfv = np.zeros((6, 2), dtype=bool)
        for s in t.Digi_ScifiHits:
            if s.isValid():
                st = s.GetStation()
                if 1 <= st <= 5:
                    sfv[st, 1 if s.isVertical() else 0] = True
        scifi_all = bool(sfv[1:, :].all())
        by_bar = grouper.group_mcpoints_by_bar(t.MuFilterPoint)

        for mname, (cm, q_off, thr) in models.items():
            m_veto, m_us, m_dsh, m_dsv = [0] * 2, [0] * 5, [0] * 3, [0] * 4
            vals = {h: [] for h in QDC}
            vals.update({h: [] for h in NSIG})
            n_mf = 0
            for did, clusters in by_bar.items():
                sysid, pl, bar = did // 10000, (did // 1000) % 10, did % 1000
                if sysid == 1 and pl > 1:
                    continue
                charge, peaks = cm.get_sipm_charge_and_peak(clusters[0], det_id=did)
                n_obs = cm.sample_observed_pes(charge, rng)
                sig = []
                for ch in range(len(charge)):
                    if cm.is_small_sipm(did, ch) or charge[ch] <= 0.0:
                        continue
                    if thr is None:                       # current model: per-channel front end and noise
                        if cm.channel_fires(did, ch, n_obs[ch] * peaks[ch] / charge[ch], rng):
                            tp = cm.channel_tofpet(None, did, ch)
                            q_val = n_obs[ch] / cm.sipm.pe_per_qdc(tp.pc_per_qdc) - tp.q_off_qdc
                            if APPLY_QDC_RESPONSE:
                                q_val = mpe.apply_tofpet_qdc_response(q_val)
                            sig.append((ch, q_val))
                    elif n_obs[ch] * peaks[ch] / charge[ch] >= thr:
                        sig.append((ch, n_obs[ch] / pe_per_qdc - q_off))
                if not sig:
                    continue
                n_mf += 1
                if sysid == 1:
                    m_veto[pl] += 1
                    vals["qdc_veto"] += [q for _, q in sig]
                elif sysid == 2:
                    m_us[pl] += 1
                    vals["qdc_us_large"] += [q for _, q in sig]
                    side = [sum(q for ch, q in sig if ch < 8), sum(q for ch, q in sig if ch >= 8)]
                    vals["qdc_us_side"] += side
                    vals["qdc_us_bar"].append(side[0] + side[1])
                    vals["nsig_us_large"].append(len(sig))
                elif sysid == 3:
                    if bar >= 60:
                        if pl <= 3:
                            m_dsv[pl] += 1
                    elif pl <= 2:
                        m_dsh[pl] += 1
                    vals["qdc_ds"] += [q for _, q in sig]
            veto = sum(m_veto)
            through = veto >= 1 and m_dsh[2] >= 1 and m_dsv[3] >= 1
            sel = {"any": n_mf >= 1, "through": through, "scifi": through and scifi_all}
            mult = {**{f"mult_veto{p}": m_veto[p] for p in range(2)}, **{f"mult_us{p}": m_us[p] for p in range(5)},
                    **{f"mult_dsh{p}": m_dsh[p] for p in range(3)}, **{f"mult_dsv{p}": m_dsv[p] for p in range(4)},
                    "mult_veto": veto, "mult_us": sum(m_us), "mult_ds": sum(m_dsh) + sum(m_dsv)}
            for s, ok in sel.items():
                if not ok:
                    continue
                out[f"{mname}_{s}_n"] += w
                for h, v in list(mult.items()) + list(vals.items()):
                    hh, _ = np.histogram(np.atleast_1d(v), EDGES[h])
                    out[f"{mname}_{s}_{h}"] += w * hh
                    out[f"{mname}_{s}_{h}_w2"] += w * w * hh
    f.Close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=16)
    ap.add_argument("--max-events", type=int, default=0, help="test: only the first N weighted entries")
    ap.add_argument("--out", default=os.path.join(REPO, "slides", "mufi_digi_validation_ti18.npz"))
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated subset of " + ",".join(MODELS))
    ap.add_argument("--qdc-response", action="store_true", help="apply TOFPET2 QDC floor & Q_sat saturation")
    args = ap.parse_args()
    global RUN_MODELS, APPLY_QDC_RESPONSE
    RUN_MODELS = tuple(args.models.split(","))
    APPLY_QDC_RESPONSE = bool(args.qdc_response)
    t0 = time.time()
    import ROOT
    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(MC_FILE)
    t = f.Get("mctruth")
    t.SetEstimate(t.GetEntries() + 1)
    n = t.Draw("mc_weight", "", "goff")
    w = np.frombuffer(t.GetV1(), count=n).copy()
    f.Close()
    idx = np.flatnonzero(w > 0)
    if args.max_events:
        idx = idx[:args.max_events]
    print(f"MC: {idx.size} weighted entries", flush=True)
    chunks = np.array_split(idx, args.jobs * 4)
    with mp.Pool(args.jobs, initializer=_set_models, initargs=(RUN_MODELS, APPLY_QDC_RESPONSE)) as pool:
        res = pool.map(run_chunk, [(c, w[c], i) for i, c in enumerate(chunks)])
    tot = {}
    for r in res:
        for k, v in r.items():
            tot[k] = tot.get(k, 0) + v
    out = {k: np.asarray(v) for k, v in tot.items()}
    out.update({f"edges_{k}": v for k, v in EDGES.items()})
    out["models"] = np.array(list(RUN_MODELS))
    out["n_mc_entries"] = np.array(idx.size)
    np.savez_compressed(args.out, **out)
    for m in RUN_MODELS:
        print(m, {s: round(float(out[f"{m}_{s}_n"]), 1) for s in SELECTIONS})
    print(f"-> {args.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
