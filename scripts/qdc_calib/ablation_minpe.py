#!/usr/bin/env python3
"""Leave-one-out ablation of the MuFilter MinPE digitization model against TI18 data (run 5408).

For every variant one correction is switched off, the per-channel k-factors are refitted on the MIP calibration
(k = qdc_to_npe(QDC_MIP) / mip_expected_pe, with the variant's own model), the 2022 PMU simulation is digitized
through the TI18 validation event loop (mufi_digi_validation_ti18.py: same selections and histograms) and every
histogram is compared in shape with the data cached in slides/mufi_digi_motivation.npz.

Because the k-factors are refitted, a factor that only changes the overall light of a channel is absorbed by k and
shows no effect: only factors that change a shape (light vs position along the bar, vs dE/dx, peak vs charge,
high-QDC end, ...) can show up. That is the point of the refit: without it every ablation fails on normalisation.

Full model = current MinPE defaults (TI18 2022 SiPM and TOFPET, per-channel front end with discriminator noise,
Birks-Onsager quenching, light transport with mirrors and far-end reflection, Fresnel, f_peak from the arrival-time
spread with rise time, k-factors) + saturation (US: per-channel bar lambda-saturation of validate_ti18_pmu.py with
config/ti18_sipm_params_per_channel.csv; Veto/DS: TOFPET QDC integrator ceiling) + the US f(Q_pl) cut of
validate_ti18_pmu.py (bar charge > f(Q_pl) Q_pl, f = 0.10 Q_pl / (Q_pl + 3200); channel charge > 0.006 Q_pl).

Output (ROOT):
  h2_chi2ndf_<sel>       chi2/ndf of every variant (y) for every observable (x), shape comparison with data
  h2_dchi2_<sel>         chi2(variant) - chi2(full): > 0 means removing the factor makes the agreement worse
  h2_tvd_<sel>, h2_dtvd_<sel>  total-variation distance of the shapes, 0.5 sum|d - m| (0..1), and its change vs full:
                         independent of the data statistics (the chi2 of millions of data events is dominated by any
                         model mismatch), so it can be summed over observables (h_dtvd_total_<sel>)
  h_dchi2_total_<sel>    per variant, the sum over observables of delta chi2
  <sel>/<obs>/h_data, h_<variant>   normalised histograms;  c_<sel>_<obs> overlays
  k/h_k_<variant>        refitted k-factors, k/h_kratio_<variant>  k(variant) / k(full)

Usage:
  ablation_minpe.py [-j 16] [--max-events N] [--variants full,no_onsager,...] [-o plots/minpe_ablation.root]
  ablation_minpe.py --list

Split running (HTCondor, htcondor/minpe_ablation): each job fills the histograms of one slice of the events,
  ablation_minpe.py -j 1 --variants <v> --chunk I --n-chunks N --save-npz <v>_chunkI.npz
and the slices are summed and compared with the data in one go (needs slides/mufi_digi_motivation.npz):
  ablation_minpe.py --from-npz '/path/to/npz/*.npz' -o plots/minpe_ablation.root
The random draws depend only on the event (not on the slice or the variant), so the split result equals the
single-process one.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "qdc_calib"))

import mufi_digi_validation_ti18 as val  # noqa: E402  (MC file, histogram definitions, selections)

CALIB_JSON = ("/eos/experiment/sndlhc/calibration/MuFilter/SiPMqdcCalibration/"
              "SiPMqdcCalibrationConstants_r4958-5408.json")
E_MIP = {1: 1.65, 2: 1.70, 3: 1.70}          # as generate_sipm_photoelectron_reduction_factors.py
DATA_NPZ = os.path.join(REPO, "slides", "mufi_digi_motivation.npz")
US_PARAMS = os.path.join(REPO, "config", "ti18_sipm_params_per_channel.csv")

# f(Q_pl) and lambda-saturation parameters (validate_ti18_pmu.py)
FRAC_BAR_MAX, FRAC_BAR_Q0, CH_FRAC = 0.100, 3200.0, 0.006
ALPHA_BAR_LAM, BETA_LAM = 5.0, 0.65

# name: (label, MinPE kwargs, options)
#   options: k = "refit" | "class_median";  sat = True/False (lambda-sat + QDC ceiling);  fqpl = True/False
VARIANTS = {
    "full": ("Full model", {}, {}),
    "no_birks_onsager": ("No quenching (Birks + Onsager)", dict(include_birks=False), {}),
    "no_onsager": ("No Onsager (Birks only)", dict(include_onsager=False), {}),
    "legacy_attenuation": ("Attenuation: single exponential", dict(attenuation_model="legacy"), {}),
    "no_mirror": ("No Mylar end mirror", dict(include_mirror=False), {}),
    "no_fresnel": ("No Fresnel (transmission, far-end refl.)", dict(include_fresnel=False), {}),
    "legacy_electronics": ("No SiPM+TOFPET pulse model", dict(electronics_model=False), {}),
    "no_frontend_channels": ("No per-channel front end", dict(frontend=None), {}),
    "no_threshold_noise": ("No discriminator noise", dict(threshold_noise=False), {}),
    "no_k_per_channel": ("k: class median, not per channel", {}, dict(k="class_median")),
    "no_dispersion": ("No f_peak (arrival-time spread)", dict(include_dispersion=False), {}),
    "no_rise_time": ("No scintillation rise time", dict(include_rise_time=False), {}),
    # f_peak is >= 0.987 (median 0.9999) with the electronics pulse (tau_in ~ 52 ns >> arrival spread): show what it
    # does with the legacy scintillation-only pulse, against legacy_electronics
    "legacy_electronics_no_dispersion": ("Legacy pulse and no f_{peak}",
                                         dict(electronics_model=False, include_dispersion=False), {}),
    "no_saturation": ("No saturation (#lambda-sat, QDC ceiling)", dict(qdc_saturation=False), dict(sat=False)),
    "no_fqpl": ("No f(Q_{pl}) cut", {}, dict(fqpl=False)),
}

REBIN_QDC = 8                       # QDC histograms: 0.25 QDC bins -> 2 QDC for the chi2
SEED = 20261218                     # random draws seeded by (SEED, entry): identical however the events are split


# ----------------------------------------------------------------------------------------------------------------
def make_model(name, k_factors=None):
    import min_pe as mpe
    _, kw, _ = VARIANTS[name]
    cm = mpe.MinPE(year=2022, **kw)
    if k_factors is not None:
        cm._k_factors = dict(k_factors)
    return cm


def k_class(cm, det_id, sipm):
    s, pl, bar = cm.decode_detector_id(det_id)
    if s == 1:
        return "veto"
    if s == 2:
        return "us_gel" if cm.has_gel(det_id, sipm) else "us_air"
    return "ds_ver" if bar >= 60 else "ds_hor"


def refit_k(name):
    """k per (det_id, sipm) for variant `name`: MIP calibration p.e. / model MIP p.e."""
    warnings.simplefilter("ignore")
    cm = make_model(name)
    cm._k_factors = {}
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    k = {}
    for key, qdc in calib.items():
        if len(key) <= 2 or float(qdc) <= 0:
            continue
        kid = int(key)
        det, sipm = kid // 100, kid % 100
        s, pl, _ = cm.decode_detector_id(det)
        if (s == 1 and pl >= 2) or cm.is_small_sipm(det, sipm):
            continue
        th = cm.mip_expected_pe(det, sipm, E_MIP.get(s, 1.70))
        if th > 0:
            k[(det, sipm)] = float(cm.qdc_to_npe(float(qdc), det, sipm)) / th
    if VARIANTS[name][2].get("k") == "class_median":
        cls = {key: k_class(cm, *key) for key in k}
        med = {c: float(np.median([v for kk, v in k.items() if cls[kk] == c])) for c in set(cls.values())}
        k = {kk: med[cls[kk]] for kk in k}
    return name, k


def load_us_params():
    """Per US channel (det_id, ch): q_off, q_max, lambda (validate_ti18_pmu.py fits)."""
    import csv
    out = {}
    with open(US_PARAMS) as f:
        for r in csv.DictReader(f):
            out[(int(r["detector_id"]), int(r["sipm_ch"]))] = (float(r["q_off"]), float(r["q_max_ch"]),
                                                              float(r["lambda_i"]))
    lam_med = float(np.median([v[2] for v in out.values()]))
    return out, lam_med


# ----------------------------------------------------------------------------------------------------------------
_W = {}


def _init(names, kmaps):
    _W["names"] = names
    _W["kmaps"] = kmaps


def lambda_sat(did, q_pos, us_par, lam_med):
    """Bar lambda-saturation of validate_ti18_pmu.run_us for the large SiPMs of one US bar. q_pos: {ch: linear QDC}."""
    chans = [c for c in q_pos if (did, c) in us_par]
    if not chans:
        return dict(q_pos)
    qmax = {c: us_par[(did, c)][1] for c in chans}
    q_bar = sum(q_pos[c] for c in chans)
    qbm = ALPHA_BAR_LAM * sum(qmax.values())
    fb = min(q_bar / max(qbm, 1.0), 1.0)
    out = dict(q_pos)
    for c in chans:
        lam = BETA_LAM * (us_par[(did, c)][2] / lam_med) * (
            (q_pos[c] / max(q_bar, 1e-6)) * (qbm / max(qmax[c], 1.0)) if q_bar > 0 else 1.0)
        out[c] = (1.0 - (1.0 - fb) ** lam) * qmax[c]
    return out


def run_chunk(args):
    entries, weights, seed = args
    warnings.simplefilter("ignore")
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from snd import load_trident_libraries
    load_trident_libraries(REPO)
    import min_pe as mpe

    names = _W["names"]
    models = {n: make_model(n, _W["kmaps"][n]) for n in names}
    opts = {n: VARIANTS[n][2] for n in names}
    us_par, lam_med = load_us_params()
    grouper = models[names[0]]
    H, E, SEL = val.HISTS, val.EDGES, val.SELECTIONS

    out = {f"{m}_{s}_{h}": np.zeros(len(E[h]) - 1) for m in names for s in SEL for h in H}
    out.update({f"{m}_{s}_{h}_w2": np.zeros(len(E[h]) - 1) for m in names for s in SEL for h in H})
    out.update({f"{m}_{s}_n": 0.0 for m in names for s in SEL})

    f = ROOT.TFile.Open(val.MC_FILE)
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

        for mname in names:
            cm, o = models[mname], opts[mname]
            sat, fqpl = o.get("sat", True), o.get("fqpl", True)
            rng = np.random.default_rng([seed, int(ie)])         # same draws for every variant of an event
            bars = []                                            # (did, {ch: q_val})
            for did, clusters in by_bar.items():
                sysid, pl, bar = did // 10000, (did // 1000) % 10, did % 1000
                if sysid == 1 and pl > 1:
                    continue
                charge, peaks = cm.get_sipm_charge_and_peak(clusters[0], det_id=did)
                n_obs = cm.sample_observed_pes(charge, rng)
                q_lin, qoff, fired = {}, {}, []
                for ch in range(len(charge)):
                    if cm.is_small_sipm(did, ch) or charge[ch] <= 0.0:
                        continue
                    tp = cm.channel_tofpet(None, did, ch)
                    q_lin[ch] = n_obs[ch] / cm.sipm.pe_per_qdc(tp.pc_per_qdc)
                    qoff[ch] = tp.q_off_qdc
                    if cm.channel_fires(did, ch, n_obs[ch] * peaks[ch] / charge[ch], rng):
                        fired.append(ch)
                if not fired:
                    continue
                if sat and sysid == 2:
                    q_sat = lambda_sat(did, q_lin, us_par, lam_med)
                elif sat:
                    q_sat = {c: float(mpe.apply_tofpet_qdc_response(q, q_floor=None)) for c, q in q_lin.items()}
                else:
                    q_sat = q_lin
                bars.append((did, {c: q_sat[c] - qoff[c] for c in fired}, {c: q_sat[c] for c in fired}))

            if fqpl:                                             # US f(Q_pl): bar and channel cut on plane charge
                plane_q = {}
                for did, _, qs in bars:
                    if did // 10000 == 2:
                        plane_q[(did // 1000) % 10] = plane_q.get((did // 1000) % 10, 0.0) + sum(qs.values())
                kept = []
                for did, sig, qs in bars:
                    if did // 10000 == 2:
                        plq = plane_q[(did // 1000) % 10]
                        feff = FRAC_BAR_MAX * plq / (plq + FRAC_BAR_Q0)
                        if not (plq > 0 and sum(qs.values()) > feff * plq):
                            continue
                        sig = {c: q for c, q in sig.items() if qs[c] > CH_FRAC * plq}
                        if not sig:
                            continue
                    kept.append((did, sig, qs))
                bars = kept

            m_veto, m_us, m_dsh, m_dsv = [0] * 2, [0] * 5, [0] * 3, [0] * 4
            vals = {h: [] for h in val.QDC}
            vals.update({h: [] for h in val.NSIG})
            n_mf = 0
            for did, sig, _ in bars:
                sysid, pl, bar = did // 10000, (did // 1000) % 10, did % 1000
                n_mf += 1
                qv = list(sig.values())
                if sysid == 1:
                    m_veto[pl] += 1
                    vals["qdc_veto"] += qv
                elif sysid == 2:
                    m_us[pl] += 1
                    vals["qdc_us_large"] += qv
                    side = [sum(q for c, q in sig.items() if c < 8), sum(q for c, q in sig.items() if c >= 8)]
                    vals["qdc_us_side"] += side
                    vals["qdc_us_bar"].append(side[0] + side[1])
                    vals["nsig_us_large"].append(len(sig))
                elif sysid == 3:
                    if bar >= 60:
                        if pl <= 3:
                            m_dsv[pl] += 1
                    elif pl <= 2:
                        m_dsh[pl] += 1
                    vals["qdc_ds"] += qv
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
                    hh, _ = np.histogram(np.atleast_1d(v), E[h])
                    out[f"{mname}_{s}_{h}"] += w * hh
                    out[f"{mname}_{s}_{h}_w2"] += w * w * hh
    f.Close()
    return out


# ----------------------------------------------------------------------------------------------------------------
def rebin(a, h):
    if not h.startswith("qdc_"):
        return a
    n = (a.size // REBIN_QDC) * REBIN_QDC
    return a[:n].reshape(-1, REBIN_QDC).sum(1)


def shape_chi2(d, d2, m, m2):
    """Shape chi2 of two weighted histograms, each normalised to unit area. Returns (chi2, ndf)."""
    sd, sm = d.sum(), m.sum()
    if sd <= 0 or sm <= 0:
        return np.nan, 0
    dn, mn = d / sd, m / sm
    var = d2 / sd ** 2 + m2 / sm ** 2
    ok = (d + m > 0) & (var > 0)
    if ok.sum() < 2:
        return np.nan, 0
    return float(((dn[ok] - mn[ok]) ** 2 / var[ok]).sum()), int(ok.sum() - 1)


def tv_distance(d, m):
    """Total-variation distance of the two shapes, 0.5 sum |d/sum d - m/sum m|: 0 identical, 1 disjoint.
    Independent of the data statistics, so it can be summed over observables."""
    sd, sm = d.sum(), m.sum()
    if sd <= 0 or sm <= 0:
        return np.nan
    return float(0.5 * np.abs(d / sd - m / sm).sum())


def write_root(path, res, data, kmaps, names, sels):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)
    obs = [h for h in val.HISTS if f"data_{sels[0]}_{h}" in data]
    fo = ROOT.TFile(path, "RECREATE")
    cols = [ROOT.kBlack, ROOT.kRed + 1, ROOT.kAzure + 1, ROOT.kGreen + 2, ROOT.kOrange + 7, ROOT.kViolet + 1,
            ROOT.kCyan + 2, ROOT.kMagenta + 1, ROOT.kYellow + 3, ROOT.kSpring - 6, ROOT.kPink + 6, ROOT.kTeal + 3,
            ROOT.kGray + 2, ROOT.kBlue + 3, ROOT.kRed - 7]
    summary = {}
    for s in sels:
        chi = np.full((len(names), len(obs)), np.nan)
        tvd = np.full((len(names), len(obs)), np.nan)
        ndf = np.zeros((len(names), len(obs)), dtype=int)
        d_s = fo.mkdir(s)
        for j, h in enumerate(obs):
            d = rebin(data[f"data_{s}_{h}"], h)
            d2 = rebin(data.get(f"data_{s}_{h}_w2", data[f"data_{s}_{h}"]), h)
            e = val.EDGES[h]
            e = e[::REBIN_QDC][: d.size + 1] if h.startswith("qdc_") else e
            dd = d_s.mkdir(h)
            dd.cd()
            hists = []
            for i, n in enumerate(["data"] + names):
                a, a2 = (d, d2) if n == "data" else (rebin(res[f"{n}_{s}_{h}"], h), rebin(res[f"{n}_{s}_{h}_w2"], h))
                if n != "data":
                    chi[i - 1, j], ndf[i - 1, j] = shape_chi2(d, d2, a, a2)
                    tvd[i - 1, j] = tv_distance(d, a)
                hh = ROOT.TH1D(f"h_{n}", f"{n};{h};normalised", len(e) - 1, np.ascontiguousarray(e, dtype=np.float64))
                tot = a.sum()
                for b in range(a.size):
                    if tot > 0:
                        hh.SetBinContent(b + 1, a[b] / tot)
                        hh.SetBinError(b + 1, np.sqrt(a2[b]) / tot)
                hh.SetLineColor(cols[i % len(cols)])
                hh.SetMarkerColor(cols[i % len(cols)])
                hh.SetLineWidth(2 if n in ("data", "full") else 1)
                hh.Write()
                hists.append((n, hh))
            c = ROOT.TCanvas(f"c_{s}_{h}", f"{s} {h}", 1000, 700)
            c.SetLogy()
            for i, (n, hh) in enumerate(hists):
                hh.SetStats(0)
                hh.Draw("E1" if n == "data" else "hist same")
            leg = ROOT.TLegend(0.60, 0.45, 0.95, 0.92)
            leg.SetBorderSize(0)
            leg.SetFillStyle(0)
            leg.SetTextSize(0.022)
            for i, (n, hh) in enumerate(hists):
                lab = "data (run 5408)" if n == "data" else (
                    f"{VARIANTS[n][0]}: TVD {tvd[i - 1, j]:.3f}, #chi^{{2}}/ndf {chi[i - 1, j]:.0f}/{ndf[i - 1, j]}")
                leg.AddEntry(hh, lab, "lep" if n == "data" else "l")
            leg.Draw()
            c.Write()
        fo.cd()
        ref = names.index("full") if "full" in names else None
        for tag, mat in (("chi2ndf", chi / np.maximum(ndf, 1)),
                         ("dchi2", chi - chi[ref][None, :] if ref is not None else chi),
                         ("tvd", tvd),
                         ("dtvd", tvd - tvd[ref][None, :] if ref is not None else tvd)):
            h2 = ROOT.TH2D(f"h2_{tag}_{s}", f"{tag}, selection {s};;", len(obs), 0, len(obs), len(names), 0, len(names))
            for j, h in enumerate(obs):
                h2.GetXaxis().SetBinLabel(j + 1, h)
            for i, n in enumerate(names):
                h2.GetYaxis().SetBinLabel(i + 1, VARIANTS[n][0])
                for j in range(len(obs)):
                    if np.isfinite(mat[i, j]):
                        h2.SetBinContent(j + 1, i + 1, mat[i, j])
            h2.SetStats(0)
            h2.Write()
        if "full" in names:
            dtot = np.nansum(chi - chi[names.index("full")][None, :], axis=1)
            h1 = ROOT.TH1D(f"h_dchi2_total_{s}", f"#Sigma_{{obs}} #Delta#chi^{{2}} vs full model, {s};;#Delta#chi^{{2}}",
                           len(names), 0, len(names))
            for i, n in enumerate(names):
                h1.GetXaxis().SetBinLabel(i + 1, VARIANTS[n][0])
                h1.SetBinContent(i + 1, dtot[i])
            h1.SetStats(0)
            h1.Write()
            summary[s] = dict(zip(names, dtot))
            dt = np.nansum(tvd - tvd[ref][None, :], axis=1)
            h1 = ROOT.TH1D(f"h_dtvd_total_{s}", f"#Sigma_{{obs}} #Delta TVD vs full model, {s};;#Delta TVD",
                           len(names), 0, len(names))
            for i, n in enumerate(names):
                h1.GetXaxis().SetBinLabel(i + 1, VARIANTS[n][0])
                h1.SetBinContent(i + 1, dt[i])
            h1.SetStats(0)
            h1.Write()
            summary[f"tvd_{s}"] = tvd
        summary[f"chi_{s}"] = (chi, ndf, obs)
    dk = fo.mkdir("k")
    dk.cd()
    kfull = kmaps.get("full")
    for n in names:
        v = np.array(list(kmaps[n].values()))
        hk = ROOT.TH1D(f"h_k_{n}", f"k, {VARIANTS[n][0]};k;channels", 200, 0, 4)
        hk.FillN(v.size, v, np.ones(v.size))
        hk.Write()
        if kfull is not None:
            r = np.array([kmaps[n][kk] / kfull[kk] for kk in kmaps[n] if kk in kfull and kfull[kk] > 0])
            hr = ROOT.TH1D(f"h_kratio_{n}", f"k({n}) / k(full);ratio;channels", 200, 0, 2)
            hr.FillN(r.size, r, np.ones(r.size))
            hr.Write()
    fo.Close()
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-j", "--jobs", type=int, default=16)
    ap.add_argument("--max-events", type=int, default=0, help="test: only the first N weighted MC entries")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--selections", default="through,any,scifi")
    ap.add_argument("-o", "--output", default=os.path.join(REPO, "plots", "minpe_ablation.root"))
    ap.add_argument("--save-npz", default="", help="also save the raw histograms (to merge or re-plot)")
    ap.add_argument("--from-npz", default="",
                    help="skip the event loop: sum and plot histograms saved with --save-npz "
                         "(comma-separated files and/or quoted glob patterns)")
    ap.add_argument("--chunk", type=int, default=-1,
                    help="process only slice CHUNK (0-based) of --n-chunks of the weighted MC entries; needs "
                         "--save-npz, skips the data comparison")
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for n, (lab, kw, o) in VARIANTS.items():
            print(f"{n:22s} {lab:45s} {kw} {o}")
        return
    names = [n.strip() for n in args.variants.split(",") if n.strip()]
    for n in names:
        if n not in VARIANTS:
            raise SystemExit(f"unknown variant {n}; --list")
    sels = [s for s in args.selections.split(",") if s]
    if args.chunk >= 0 and not (args.save_npz and 0 <= args.chunk < args.n_chunks):
        raise SystemExit("--chunk needs --save-npz and 0 <= chunk < n-chunks")
    t0 = time.time()

    if min(args.jobs, len(names)) == 1:
        kmaps = dict(map(refit_k, names))
    else:
        with mp.Pool(min(args.jobs, len(names))) as pool:
            kmaps = dict(pool.map(refit_k, names))
    for n in names:
        v = np.array(list(kmaps[n].values()))
        print(f"  k refit {n:22s} {v.size} channels, median {np.median(v):.3f}", flush=True)
    print(f"k-factors refitted ({time.time() - t0:.0f} s)", flush=True)

    if args.from_npz:
        res = load_npz(args.from_npz)
        names = [n for n in names if f"{n}_through_n" in res]
    else:
        res = event_loop(args, names, kmaps, t0)
    if args.save_npz and not args.from_npz:
        tmp = args.save_npz + ".part.npz"            # np.savez appends .npz; rename once complete
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in res.items()})
        os.replace(tmp, args.save_npz)
        print(f"Wrote {args.save_npz}", flush=True)
    if args.chunk >= 0:
        return
    finish(args, res, kmaps, names, sels)


def load_npz(spec):
    """Sum the histograms of the npz files in `spec` (comma-separated files / glob patterns), checking that no slice
    of a variant appears twice and that every variant has all its slices."""
    import glob
    files = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            files += sorted(glob.glob(part)) if any(c in part for c in "*?[") else [part]
    if not files:
        raise SystemExit(f"--from-npz: no files match {spec}")
    res, seen = {}, {}
    for fn in files:
        with np.load(fn) as z:
            for k in z.files:
                if k.startswith("_chunk_"):              # _chunk_<variant>_<i>_<n>
                    v, i, n = k[len("_chunk_"):].rsplit("_", 2)
                    if (v, int(i)) in seen.get(int(n), {}):
                        raise SystemExit(f"slice {i}/{n} of {v} appears twice ({fn})")
                    seen.setdefault(int(n), {})[(v, int(i))] = fn
                    continue
                res[k] = res.get(k, 0) + z[k]
    for n, d in seen.items():
        for v in sorted({v for v, _ in d}):
            missing = [i for i in range(n) if (v, i) not in d]
            if missing:
                print(f"WARNING: {v}: {len(missing)} of {n} slices missing: {missing}", flush=True)
    print(f"Summed {len(files)} npz files", flush=True)
    return res


def event_loop(args, names, kmaps, t0):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(val.MC_FILE)
    t = f.Get("mctruth")
    t.SetEstimate(t.GetEntries() + 1)
    n = t.Draw("mc_weight", "", "goff")
    w = np.frombuffer(t.GetV1(), count=n).copy()
    f.Close()
    idx = np.flatnonzero(w > 0)
    if args.max_events:
        idx = idx[:args.max_events]
    if args.chunk >= 0:
        idx = np.array_split(idx, args.n_chunks)[args.chunk]
        print(f"slice {args.chunk} of {args.n_chunks}", flush=True)
    print(f"MC: {idx.size} weighted entries, {len(names)} variants", flush=True)
    chunks = [c for c in np.array_split(idx, args.jobs * 4) if c.size]
    if args.jobs == 1:                                   # no worker process (Condor jobs: one core, less memory)
        _init(names, kmaps)
        parts = [run_chunk((c, w[c], SEED)) for c in chunks]
    else:
        with mp.Pool(args.jobs, initializer=_init, initargs=(names, kmaps)) as pool:
            parts = pool.map(run_chunk, [(c, w[c], SEED) for c in chunks])
    res = {}
    for r in parts:
        for k, v in r.items():
            res[k] = res.get(k, 0) + v
    if args.chunk >= 0:
        for n in names:
            res[f"_chunk_{n}_{args.chunk}_{args.n_chunks}"] = 1
    print(f"event loop done ({time.time() - t0:.0f} s)", flush=True)
    return res


def finish(args, res, kmaps, names, sels):
    data = dict(np.load(DATA_NPZ))
    for h in val.HISTS:
        key = f"edges_{h}"
        if key in data and not np.allclose(data[key], val.EDGES[h]):
            raise SystemExit(f"binning of {h} differs between {DATA_NPZ} and the validation")
    summary = write_root(args.output, res, data, kmaps, names, sels)
    print(f"\nWrote {args.output}")
    for s in sels:
        if s not in summary:
            continue
        chi, ndf, obs = summary[f"chi_{s}"]
        tvd = summary[f"tvd_{s}"]
        r = names.index("full") if "full" in names else 0
        print(f"\nselection {s}: summed over {len(obs)} observables (delta = variant - full; > 0: removing it is worse)")
        print(f"  {'variant':45s} {'TVD':>7s} {'dTVD':>8s} {'chi2':>12s} {'dchi2':>12s}")
        for i, nm in enumerate(names):
            print(f"  {VARIANTS[nm][0]:45s} {np.nansum(tvd[i]):7.3f} {np.nansum(tvd[i] - tvd[r]):+8.3f} "
                  f"{np.nansum(chi[i]):12.0f} {summary[s][nm]:+12.0f}")


if __name__ == "__main__":
    main()
