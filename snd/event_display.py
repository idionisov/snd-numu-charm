#!/usr/bin/env python3
"""
snd.event_display
-----------------
Self-contained 2D Event Display for SND@LHC signal events (XZ and YZ projections).
Faithfully reproduces the official SND@LHC event display look-and-feel:
  - Exact detector geometry outlines and colors (Fe blocks in kGreen-6, Scifi/MuFilter in kBlue+1/kRed)
  - Color-coding for SciFi hit densities (hits/cm) and MuFilter QDC units using the official Viridis palette
  - Official CERN & SND@LHC logo banner and Run/Event info subpads
  - Original hit density & QDC gradient legend matching 2dEventDisplay.py
  - MC truth tracks (Primary muon mu1 in kBlue, Charm decay muon mu2 in kRed, charm flight in kGreen+2)
  - Physics truth kinematics summary box & track legend
"""

import os
import sys
import math
from array import array
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import ROOT

# Ensure ROOT operates in batch mode and uses the official SND@LHC Viridis color palette
ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetPalette(ROOT.kViridis)

DEFAULT_GEOFILE = "/eos/experiment/sndlhc/convertedData/physics/2022/geofile_sndlhc_TI18_V4_2022.root"

LOGO_PATHS = [
    os.path.expandvars("$SNDSW_ROOT/shipLHC/Large__SND_Logo_black_cut.png"),
    "/afs/cern.ch/user/i/idioniso/snd_master/sndsw/shipLHC/Large__SND_Logo_black_cut.png",
    "/cvmfs/sndlhc.cern.ch/SNDLHC-2025/Oct7/sw/slc9_x86-64/sndsw/master-local1/shipLHC/Large__SND_Logo_black_cut.png",
]

# MC-truth paths of non-charm muons in the DS and of hadrons crossing the whole DS
DS_MUON_COLOR = ROOT.TColor.GetColor("#8000C0")  # purple (kViolet+1 is used for K0 intermediates)
DS_HADRON_COLOR = ROOT.TColor.GetColor("#8B4513")  # brown

PDG_NAMES = {
    14: "#nu_{#mu}",
    -14: "#bar{#nu}_{#mu}",
    13: "#mu^{-}",
    -13: "#mu^{+}",
    411: "D^{+}",
    -411: "D^{-}",
    421: "D^{0}",
    -421: "#bar{D}^{0}",
    431: "D_{s}^{+}",
    -431: "D_{s}^{-}",
    4122: "#Lambda_{c}^{+}",
    -4122: "#bar{#Lambda}_{c}^{-}",
}


def get_particle_style(pdg: int) -> Tuple[str, str, int, int]:
    """
    Returns (species_key, display_name, line_style, line_color) for a given particle PDG code.
    Assigns different linestyles and distinct colors to different particle species:
      - Charged Pions (pi+/-): Linestyle 7 (long dash), kCyan+2
      - Charged Kaons (K+/-): Linestyle 4 (dash-dot), kOrange+7
      - Neutral Kaons (K0/KS/KL): Linestyle 5 (long dash-dot), kViolet+1
      - Neutral Pions (pi0): Linestyle 3 (dotted), kGray+2
      - Baryons (p, n, Lambda): Linestyle 9 (alternate dash), kMagenta-4
      - Charmed resonances (D*): Linestyle 6 (dash double-dot), kPink-3
      - Light mesons (rho, omega, eta): Linestyle 8 (medium dash), kSpring+4
      - Fallback: Linestyle 10 (dense dotted), kGray+3
    """
    abs_pdg = abs(pdg)

    # Charged Pions
    if abs_pdg == 211:
        name = "#pi^{+}" if pdg > 0 else "#pi^{-}"
        return ("pion_charged", name, 7, ROOT.kCyan + 2)

    # Neutral Pions
    elif abs_pdg == 111:
        return ("pion_neutral", "#pi^{0}", 3, ROOT.kGray + 2)

    # Charged Kaons
    elif abs_pdg == 321:
        name = "K^{+}" if pdg > 0 else "K^{-}"
        return ("kaon_charged", name, 4, ROOT.kOrange + 7)

    # Neutral Kaons (K0, K_S, K_L)
    elif abs_pdg in [311, 310, 130]:
        if abs_pdg == 310:
            name = "K_{S}^{0}"
        elif abs_pdg == 130:
            name = "K_{L}^{0}"
        else:
            name = "K^{0}"
        return ("kaon_neutral", name, 5, ROOT.kViolet + 1)

    # Photons / electrons
    elif abs_pdg == 22:
        return ("gamma", "#gamma", 6, ROOT.kYellow + 2)
    elif abs_pdg == 11:
        name = "e^{-}" if pdg > 0 else "e^{+}"
        return ("electron", name, 8, ROOT.kPink + 7)

    # Muons
    elif abs_pdg == 13:
        name = "#mu^{-}" if pdg > 0 else "#mu^{+}"
        return ("muon", name, 1, ROOT.kRed)

    # Charmed mesons / resonances (D*, etc.)
    elif abs_pdg in [413, 423, 433]:
        name = "D^{*}"
        return ("d_star", name, 6, ROOT.kPink - 3)

    # Light vector / pseudoscalar mesons (rho, omega, phi, eta)
    elif abs_pdg in [213, 113, 221, 331, 223, 333]:
        if abs_pdg == 213:
            name = "#rho^{#pm}"
        elif abs_pdg == 113:
            name = "#rho^{0}"
        elif abs_pdg == 221:
            name = "#eta"
        elif abs_pdg == 223:
            name = "#omega"
        else:
            name = "Meson"
        return ("meson_light", name, 8, ROOT.kSpring + 4)

    # Nucleons / Baryons (p, n, Lambda, Sigma)
    elif abs_pdg in [2212, 2112, 3122, 3222, 3212, 3112]:
        if abs_pdg == 2212:
            name = "p"
        elif abs_pdg == 2112:
            name = "n"
        elif abs_pdg == 3122:
            name = "#Lambda^{0}"
        else:
            name = "Baryon"
        return (f"baryon_{abs_pdg}", name, 9, ROOT.kMagenta - 4)

    # Fallback
    else:
        return (f"pdg_{abs_pdg}", f"PDG {pdg}", 10, ROOT.kGray + 3)


def get_scifi_hit_density(points, x_range: float = 0.5):
    """
    Takes list of (z, coord) and returns array with number of hits within x_range cm.
    Matches getSciFiHitDensity in official 2dEventDisplay.py.
    """
    n = len(points)
    ret = []
    r2 = x_range * x_range
    for i in range(n):
        z_i, c_i = points[i]
        density = 0
        for j in range(n):
            z_j, c_j = points[j]
            if ((z_i - z_j) ** 2 + (c_i - c_j) ** 2) <= r2:
                density += 1
        ret.append(density)
    return ret


# ---------------------------------------------------------------------------
# MuFilter hit time coloring
# ---------------------------------------------------------------------------
C_LIGHT_CM_NS = 29.9792458
# Flight-corrected hit time dt = (t - z/c) - t0 [ns] -> color. Forward-going relativistic particles (muons) have
# the same dt in every plane (dark), backsplash and slow shower leakage arrive late (red -> gold), early hits are blue.
# Stops are spaced evenly on the legend bar; dt is interpolated linearly between them and clipped at the ends.
COLOR_MODES = ("split", "time", "qdc", "none")
TIME_CMAP_STOPS = [
    (-6.0, "#9ecae1"),
    (-2.0, "#2171b5"),
    (0.0, "#111111"),
    (2.0, "#7f0000"),
    (5.0, "#d7301f"),
    (10.0, "#f46d43"),
    (15.0, "#fdae61"),
    (25.0, "#e0b000"),
]
_TIME_COLOR_CACHE: Dict[int, int] = {}
_TIME_CMAP_LEVELS = 140


def _hex_to_rgb(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def time_cmap_position(dt: float) -> float:
    """Position in [0, 1] of dt on the (piecewise-linear, evenly spaced stops) time color bar."""
    ts = [t for t, _ in TIME_CMAP_STOPS]
    n = len(ts) - 1
    if dt <= ts[0]:
        return 0.0
    if dt >= ts[-1]:
        return 1.0
    for k in range(n):
        if dt <= ts[k + 1]:
            return (k + (dt - ts[k]) / (ts[k + 1] - ts[k])) / n
    return 1.0


def time_cmap_color(pos: float) -> int:
    """ROOT color index for a position in [0, 1] of the time color bar (quantized, cached)."""
    level = int(round(min(max(pos, 0.0), 1.0) * (_TIME_CMAP_LEVELS - 1)))
    col = _TIME_COLOR_CACHE.get(level)
    if col is not None:
        return col
    n = len(TIME_CMAP_STOPS) - 1
    x = level / (_TIME_CMAP_LEVELS - 1) * n
    k = min(int(x), n - 1)
    f = x - k
    c0, c1 = _hex_to_rgb(TIME_CMAP_STOPS[k][1]), _hex_to_rgb(TIME_CMAP_STOPS[k + 1][1])
    r, g, b = (c0[i] + f * (c1[i] - c0[i]) for i in range(3))
    col = ROOT.TColor.GetColor(float(r), float(g), float(b))
    _TIME_COLOR_CACHE[level] = col
    return col


def time_color(dt: float) -> int:
    return time_cmap_color(time_cmap_position(dt))


class Snd2DEventDisplay:
    """
    Self-contained 2D Event Display mimicking the official sndsw EventDisplay_Task look-and-feel.
    Includes hit density coloring for SciFi and QDC coloring for MuFilter.
    """

    def __init__(
        self,
        geo_file: str = DEFAULT_GEOFILE,
        z_start: float = 250.0,
        z_length: float = 350.0,
        x_min: float = -100.0,
        x_max: float = 10.0,
        y_min: float = -30.0,
        y_max: float = 80.0,
        color_by_qdc_and_density: bool = True,
        max_density: int = 40,
        max_qdc: float = 3200.0,
        draw_logo: bool = False,
        draw_text: bool = True,
        mufi_color_mode: str = "split",
    ):
        ROOT.gStyle.SetPalette(ROOT.kViridis)
        self.geo_file = geo_file
        self.z_min = z_start
        self.z_max = z_start + z_length
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.color_by_qdc_and_density = color_by_qdc_and_density
        self.max_density = max_density
        self.max_qdc = max_qdc
        self.draw_logo = draw_logo
        self.draw_text = draw_text
        # Hit coloring:
        #   "split" (default): SciFi by hit density, US by QDC, veto and DS by flight-corrected hit time
        #   "time": SciFi, veto, US and DS all by flight-corrected hit time
        #   "qdc":  SciFi by density, all MuFilter by QDC;  "none": solid colors
        if mufi_color_mode not in COLOR_MODES:
            raise ValueError(f"mufi_color_mode must be one of {COLOR_MODES}, not {mufi_color_mode!r}")
        self.mufi_color_mode = mufi_color_mode
        self.prop_speed = {"ds": 14.0, "vus": 15.0, "scifi": 15.0}  # cm/ns, replaced by geometry values

        self.geo = None
        self.scifi_mod = None
        self.mufilter_mod = None

        self._vec_a = ROOT.TVector3()
        self._vec_b = ROOT.TVector3()

        # Locate logo file
        self.logo_path = None
        for p in LOGO_PATHS:
            if os.path.exists(p):
                self.logo_path = p
                break

        # Setup geometry and baseline outlines
        self._init_geometry()

    def _setup_detector_node_defs(self):
        """Dynamically populate detector nodes and color mappings from loaded TGeoManager."""
        self.nodes = {}
        top = ROOT.gGeoManager.GetTopVolume()
        det = top.FindNode("Detector_0")
        if not det:
            return

        def _scan(vol, prefix):
            for i in range(vol.GetNdaughters()):
                node = vol.GetNode(i)
                name = node.GetName()
                path = f"{prefix}/{name}" if prefix else name
                if "volFeBlockEnd" in name or "volFeBlock" in name:
                    self.nodes[path] = ROOT.kGreen - 6
                elif any(b in name for b in ["subVetoBox", "subUSBox", "subDSBox", "volWallborder"]):
                    self.nodes[path] = ROOT.kGray + 1
                elif "volVetoPlane" in name or "volVetoBar" in name:
                    self.nodes[path] = ROOT.kRed
                elif any(d in name for d in ["volMuUpstreamDet", "volMuDownstreamDet", "ScifiVolume", "volMuUpstreamBar", "volMuDownstreamBar"]):
                    self.nodes[path] = ROOT.kBlue + 1
                subvol = node.GetVolume()
                if subvol.GetNdaughters() > 0:
                    _scan(subvol, path)

        _scan(det.GetVolume(), "")

        self.pass_nodes = {"Block", "Wall", "FeTarget"}
        self.x_nodes = {"UpstreamBar", "VetoBar", "hor"}
        self.proj_idx = {"X": 0, "Y": 1}

    def _init_geometry(self):
        """Loads geometry and builds baseline polylines for detector outlines."""
        import SndlhcGeo

        if not os.path.exists(self.geo_file):
            raise FileNotFoundError(f"Geofile not found at {self.geo_file}")

        self.geo = SndlhcGeo.GeoInterface(self.geo_file)
        self.scifi_mod = self.geo.modules.get("Scifi")
        self.mufilter_mod = self.geo.modules.get("MuFilter")
        for key, mod, par in (("ds", self.mufilter_mod, "MuFilter/DsPropSpeed"),
                              ("vus", self.mufilter_mod, "MuFilter/VandUpPropSpeed"),
                              ("scifi", self.scifi_mod, "Scifi/signalSpeed")):
            try:
                v = float(mod.GetConfParF(par))
                if v > 0:
                    self.prop_speed[key] = v
            except Exception:
                pass

        self._setup_detector_node_defs()

        nav = ROOT.gGeoManager.GetCurrentNavigator()
        self.detector_polylines = {"X": {}, "Y": {}}

        for node_suffix, color in self.nodes.items():
            node_path = "/cave_1/Detector_0/" + node_suffix
            for p in ["X", "Y"]:
                if not nav.cd(node_path):
                    continue
                node_obj = nav.GetCurrentNode()
                shape = node_obj.GetVolume().GetShape()
                dx, dy, dz = shape.GetDX(), shape.GetDY(), shape.GetDZ()
                ox, oy, oz = shape.GetOrigin()[0], shape.GetOrigin()[1], shape.GetOrigin()[2]

                p_pts = {}
                if p == "X" and not any(xn in node_path for xn in self.x_nodes):
                    p_pts["LB"] = array("d", [-dx + ox, oy, -dz + oz])
                    p_pts["LT"] = array("d", [dx + ox, oy, -dz + oz])
                    p_pts["RB"] = array("d", [-dx + ox, oy, dz + oz])
                    p_pts["RT"] = array("d", [dx + ox, oy, dz + oz])
                elif p == "Y" and "ver" not in node_path:
                    p_pts["LB"] = array("d", [ox, -dy + oy, -dz + oz])
                    p_pts["LT"] = array("d", [ox, dy + oy, -dz + oz])
                    p_pts["RB"] = array("d", [ox, -dy + oy, dz + oz])
                    p_pts["RT"] = array("d", [ox, dy + oy, dz + oz])
                else:
                    continue

                m_pts = {}
                for key, pt in p_pts.items():
                    m_pts[key] = array("d", [0.0, 0.0, 0.0])
                    nav.LocalToMaster(pt, m_pts[key])

                poly = ROOT.TPolyLine()
                c_idx = self.proj_idx[p]
                poly.SetPoint(0, m_pts["LB"][2], m_pts["LB"][c_idx])
                poly.SetPoint(1, m_pts["LT"][2], m_pts["LT"][c_idx])
                poly.SetPoint(2, m_pts["RT"][2], m_pts["RT"][c_idx])
                poly.SetPoint(3, m_pts["RB"][2], m_pts["RB"][c_idx])
                poly.SetPoint(4, m_pts["LB"][2], m_pts["LB"][c_idx])
                poly.SetLineColor(color)
                poly.SetLineWidth(1)
                # Fill iron blocks and walls with alpha 0.5 matching original display
                if any(pn in node_path for pn in self.pass_nodes):
                    poly.SetFillColorAlpha(color, 0.5)
                else:
                    poly.SetFillStyle(0)

                self.detector_polylines[p][node_path] = poly

    def _draw_detectors(self, pad_x, pad_y):
        """Draws baseline detector outlines into XZ and YZ pads matching 2dEventDisplay.py."""
        pad_x.cd()
        for node_path, poly in self.detector_polylines["X"].items():
            if any(pn in node_path for pn in self.pass_nodes):
                poly.DrawClone("f same")
            poly.DrawClone("same")

        pad_y.cd()
        for node_path, poly in self.detector_polylines["Y"].items():
            if any(pn in node_path for pn in self.pass_nodes):
                poly.DrawClone("f same")
            poly.DrawClone("same")

    def _draw_logo_and_info(self, pad, pad_num: int, run_number: int, event_number: int):
        """Draws the official SND@LHC logo and Run/Event text matching 2dEventDisplay.py:1241-1275."""
        pad.cd()
        drawn_objs = []

        if self.draw_logo and self.logo_path:
            pad_logo = ROOT.TPad(f"logo_{pad_num}", f"logo_{pad_num}", 0.1, 0.1, 0.2, 0.3)
            pad_logo.SetBorderSize(0)
            pad_logo.SetFillStyle(4000)
            pad_logo.SetFillColorAlpha(0, 0)
            pad_logo.Draw()
            pad_logo.cd()
            logo_img = ROOT.TImage.Open(self.logo_path)
            if logo_img:
                logo_img.SetConstRatio(True)
                logo_img.Draw()
                drawn_objs.extend([pad_logo, logo_img])
            pad.cd()

        if self.draw_text:
            x_start = 0.10 if not (self.draw_logo and self.logo_path) else 0.19
            pad_text = ROOT.TPad(f"info_{pad_num}", f"info_{pad_num}", x_start, 0.1, 0.6, 0.3)
            pad_text.SetBorderSize(0)
            pad_text.SetFillStyle(4000)
            pad_text.SetFillColorAlpha(0, 0)
            pad_text.Draw()
            pad_text.cd()
            text_info = ROOT.TLatex()
            text_info.SetTextAlign(11)
            text_info.SetTextFont(42)
            text_info.SetTextSize(0.15)
            text_info.DrawLatex(0.0, 0.6, "SND@LHC Experiment, CERN")
            text_info.DrawLatex(0.0, 0.4, f"Run / Event: {run_number} / {event_number}")
            drawn_objs.extend([pad_text, text_info])
            pad.cd()

        return drawn_objs

    def _draw_density_and_qdc_legend(self, pad, show_qdc: bool = True):
        """
        Draws hit density (SciFi) and QDC (MuFilter) color scales in the lower panel.
        Matches drawLegend in 2dEventDisplay.py:264-297.
        """
        pad.cd()
        drawn_objs = []
        n_legend_points = 5

        pad_leg = ROOT.TPad(f"legend_{pad.GetName()}", "legend", 0.4, 0.15, 0.4 + 0.27, 0.15 + 0.25)
        pad_leg.SetBorderSize(0)
        pad_leg.SetFillStyle(4000)
        pad_leg.Draw()
        pad_leg.cd()

        text_leg = ROOT.TLatex()
        text_leg.SetTextAlign(11)
        text_leg.SetTextFont(42)
        text_leg.SetTextSize(0.15)

        palette = ROOT.TColor.GetPalette()
        n_pal = len(palette)

        for i in range(n_legend_points):
            dens_val = int(i * self.max_density / (n_legend_points - 1))
            qdc_val = int(i * self.max_qdc / (n_legend_points - 1))
            x_pos = (i + 0.3) * (1.0 / (n_legend_points + 2.0))
            marker_x = (i + 0.15) * (1.0 / (n_legend_points + 2.0))

            if i < (n_legend_points - 1):
                text_leg.DrawLatex(x_pos, 0.2, f"{dens_val}")
                if show_qdc:
                    text_leg.DrawLatex(x_pos, 0.0, f"{qdc_val}")
            else:
                text_leg.DrawLatex(x_pos, 0.2, f"{dens_val} SciFi hits/cm")
                if show_qdc:
                    text_leg.DrawLatex(x_pos, 0.0, f"{qdc_val} QDC units")

            # SciFi Density Ellipse matching 2dEventDisplay.py:285-290
            scifi_color_idx = int(float(dens_val) / self.max_density * (n_pal - 1))
            el = ROOT.TEllipse(marker_x, 0.26, 0.05 / 4.0, 0.05)
            el.SetFillColor(palette[scifi_color_idx])
            el.Draw("same")
            drawn_objs.append(el)

            # MuFilter QDC Box matching 2dEventDisplay.py:292-297
            if not show_qdc:
                continue
            qdc_color_idx = int(float(qdc_val) / self.max_qdc * (n_pal - 1))
            box = ROOT.TBox(marker_x - 0.05 / 4.0, 0.06 - 0.05, marker_x + 0.05 / 4.0, 0.06 + 0.05)
            box.SetFillColor(palette[qdc_color_idx])
            box.Draw("same")
            drawn_objs.append(box)

        drawn_objs.extend([pad_leg, text_leg])
        pad.cd()
        return drawn_objs

    def _extract_truth(self, tree, truth_tree=None):
        """Extracts truth information from tree event, optionally falling back to truth_tree."""
        truth = {
            "nu_e": 0.0,
            "nu_pdg": 0,
            "vtx": (0.0, 0.0, -9999.0),
            "charm_pdg": 0,
            "decay_length_3d": 0.0,
            "mu1_p": 0.0,
            "mu2_p": 0.0,
            "dimuon_mass": 0.0,
            "dimuon_opening_angle_mrad": 0.0,
            "has_candidate": False,
        }

        # Check sources for flat truth branches (priority: tree, then truth_tree)
        sources = [tree]
        if truth_tree is not None and truth_tree is not tree:
            sources.append(truth_tree)

        for src in sources:
            if truth["nu_e"] == 0.0 and hasattr(src, "nu_e"):
                truth["nu_e"] = float(src.nu_e)
            if truth["vtx"][2] < -9000.0 and hasattr(src, "vtx_x"):
                truth["vtx"] = (float(src.vtx_x), float(src.vtx_y), float(src.vtx_z))
            if truth["charm_pdg"] == 0 and hasattr(src, "charm_pdg"):
                truth["charm_pdg"] = int(src.charm_pdg)
            if truth["decay_length_3d"] == 0.0 and hasattr(src, "decay_length_3d"):
                truth["decay_length_3d"] = float(src.decay_length_3d)
            if truth["mu1_p"] == 0.0 and hasattr(src, "mu1_p"):
                truth["mu1_p"] = float(src.mu1_p)
            if truth["mu2_p"] == 0.0 and hasattr(src, "mu2_p"):
                truth["mu2_p"] = float(src.mu2_p)
            if truth["dimuon_mass"] == 0.0 and hasattr(src, "dimuon_mass"):
                truth["dimuon_mass"] = float(src.dimuon_mass)
            if truth["dimuon_opening_angle_mrad"] == 0.0 and hasattr(src, "dimuon_opening_angle_mrad"):
                truth["dimuon_opening_angle_mrad"] = float(src.dimuon_opening_angle_mrad)
            if truth["nu_pdg"] == 0 and hasattr(src, "nu_pdg"):
                truth["nu_pdg"] = int(src.nu_pdg)
            if not truth["has_candidate"] and hasattr(src, "has_candidate"):
                truth["has_candidate"] = bool(src.has_candidate)
            if "is_cc" not in truth and hasattr(src, "is_cc"):
                truth["is_cc"] = bool(src.is_cc)
            if "is_nc" not in truth and hasattr(src, "is_nc"):
                truth["is_nc"] = bool(src.is_nc)
            if "is_numu_cc" not in truth and hasattr(src, "is_numu_cc"):
                truth["is_numu_cc"] = bool(src.is_numu_cc)
            if "is_anti_numu_cc" not in truth and hasattr(src, "is_anti_numu_cc"):
                truth["is_anti_numu_cc"] = bool(src.is_anti_numu_cc)

        # Physical consistency check: A primary prompt muon only exists in CC interactions
        if truth.get("mu1_p", 0.0) > 0.0:
            truth["is_cc"] = True
            truth["is_nc"] = False

        # Fallback to direct MCTrack inspection when flat truth branches are not present or incomplete
        mctrk_source = truth_tree if (truth_tree is not None and hasattr(truth_tree, "MCTrack") and truth_tree.MCTrack.GetEntries() > 0) else tree
        if truth["nu_pdg"] == 0 and hasattr(mctrk_source, "MCTrack") and len(mctrk_source.MCTrack) > 0:
            truth["nu_pdg"] = int(mctrk_source.MCTrack[0].GetPdgCode())

        abs_in_pdg = abs(truth.get("nu_pdg", 0))
        is_neutrino = abs_in_pdg in [12, 14, 16]
        truth["is_neutrino"] = is_neutrino
        if not is_neutrino and abs_in_pdg > 0:
            truth["is_cc"] = False
            truth["is_nc"] = False
            if abs_in_pdg == 13:
                truth["is_muon_sim"] = True

        if (truth["nu_e"] == 0.0 or truth["vtx"][2] < -9000.0 or truth["charm_pdg"] == 0) and hasattr(mctrk_source, "MCTrack") and len(mctrk_source.MCTrack) > 0:
            nu_trk = mctrk_source.MCTrack[0]
            if truth["nu_e"] == 0.0:
                truth["nu_e"] = float(nu_trk.GetEnergy())
            if truth["vtx"][2] < -9000.0:
                truth["vtx"] = (float(nu_trk.GetStartX()), float(nu_trk.GetStartY()), float(nu_trk.GetStartZ()))
            nu_pdg = nu_trk.GetPdgCode()

            mu1_trk = None
            max_p = -1.0
            is_cc = False
            charm_trk = None
            charm_id = -1
            for i, trk in enumerate(mctrk_source.MCTrack):
                if trk.GetMotherId() == 0:
                    abs_pdg = abs(trk.GetPdgCode())
                    if abs_pdg in [11, 13, 15]:
                        is_cc = True
                        if abs_pdg == 13 and trk.GetP() > max_p:
                            max_p = trk.GetP()
                            mu1_trk = trk
                    if abs_pdg in [411, 421, 431, 4122, 4232, 4132, 4332] and trk.GetP() > 0.0:
                        if charm_trk is None:
                            charm_trk = trk
                            charm_id = i

            if "is_cc" not in truth:
                truth["is_cc"] = is_cc
                truth["is_nc"] = not is_cc

            # Particle gun fallback: primary muons with motherId < 0
            if mu1_trk is None:
                pg_muons = [t for t in mctrk_source.MCTrack if abs(t.GetPdgCode()) == 13 and t.GetMotherId() < 0]
                if len(pg_muons) >= 2:
                    truth["is_particle_gun"] = True
                    mu1_trk = pg_muons[0]
                    mu2_trk = pg_muons[1]
                    truth["mu1_p"] = float(mu1_trk.GetP())
                    truth["mu2_p"] = float(mu2_trk.GetP())
                    truth["has_candidate"] = True
                    truth["vtx"] = (float(mu1_trk.GetStartX()), float(mu1_trk.GetStartY()), float(mu1_trk.GetStartZ()))
                    p1 = ROOT.TVector3(mu1_trk.GetPx(), mu1_trk.GetPy(), mu1_trk.GetPz())
                    p2 = ROOT.TVector3(mu2_trk.GetPx(), mu2_trk.GetPy(), mu2_trk.GetPz())
                    if p1.Mag() > 0 and p2.Mag() > 0:
                        truth["dimuon_opening_angle_mrad"] = float(p1.Angle(p2) * 1000.0)
                    lv1 = ROOT.TLorentzVector(mu1_trk.GetPx(), mu1_trk.GetPy(), mu1_trk.GetPz(), mu1_trk.GetEnergy())
                    lv2 = ROOT.TLorentzVector(mu2_trk.GetPx(), mu2_trk.GetPy(), mu2_trk.GetPz(), mu2_trk.GetEnergy())
                    truth["dimuon_mass"] = float((lv1 + lv2).M())

            if mu1_trk is not None and truth["mu1_p"] == 0.0:
                truth["mu1_p"] = float(mu1_trk.GetP())
                if nu_pdg == 14:
                    truth["is_numu_cc"] = True
                elif nu_pdg == -14:
                    truth["is_anti_numu_cc"] = True

            if charm_trk is not None and charm_id >= 0 and truth["charm_pdg"] == 0:
                truth["charm_pdg"] = int(charm_trk.GetPdgCode())
                c_start = (charm_trk.GetStartX(), charm_trk.GetStartY(), charm_trk.GetStartZ())
                if c_start[2] < 280.0 and truth["vtx"][2] > -9000.0:
                    c_start = truth["vtx"]
                c_end = None
                for d_trk in mctrk_source.MCTrack:
                    if d_trk.GetMotherId() == charm_id and d_trk.GetStartZ() >= 280.0:
                        c_end = (d_trk.GetStartX(), d_trk.GetStartY(), d_trk.GetStartZ())
                        break
                if c_end is not None:
                    dx = c_end[0] - c_start[0]
                    dy = c_end[1] - c_start[1]
                    dz = c_end[2] - c_start[2]
                    truth["decay_length_3d"] = float((dx * dx + dy * dy + dz * dz) ** 0.5)

            from .filter import find_truth_mu2_track_id
            mu2_id = find_truth_mu2_track_id(tree)
            if 0 <= mu2_id < len(tree.MCTrack):
                mu2_trk = tree.MCTrack[mu2_id]
                truth["mu2_p"] = float(mu2_trk.GetP())
                truth["has_candidate"] = True
                if mu1_trk is not None:
                    p1 = ROOT.TVector3(mu1_trk.GetPx(), mu1_trk.GetPy(), mu1_trk.GetPz())
                    p2 = ROOT.TVector3(mu2_trk.GetPx(), mu2_trk.GetPy(), mu2_trk.GetPz())
                    if p1.Mag() > 0 and p2.Mag() > 0:
                        truth["dimuon_opening_angle_mrad"] = float(p1.Angle(p2) * 1000.0)
                    lv1 = ROOT.TLorentzVector(mu1_trk.GetPx(), mu1_trk.GetPy(), mu1_trk.GetPz(), mu1_trk.GetEnergy())
                    lv2 = ROOT.TLorentzVector(mu2_trk.GetPx(), mu2_trk.GetPy(), mu2_trk.GetPz(), mu2_trk.GetEnergy())
                    truth["dimuon_mass"] = float((lv1 + lv2).M())

        return truth

    def _extrapolate_track(self, p0, trk, max_len: float = 60.0):
        """
        Extrapolates track along its physical 3D momentum direction.
        Avoids dividing by Pz (singularities when Pz -> 0 or transverse).
        """
        p_tot = trk.GetP()
        if p_tot < 0.005:
            return None
        flight_len = min(max_len, max(5.0, 40.0 * p_tot))
        dx = flight_len * trk.GetPx() / p_tot
        dy = flight_len * trk.GetPy() / p_tot
        dz = flight_len * trk.GetPz() / p_tot
        x1 = min(self.x_max, max(self.x_min, p0[0] + dx))
        y1 = min(self.y_max, max(self.y_min, p0[1] + dy))
        z1 = min(self.z_max, max(self.z_min, p0[2] + dz))
        return (x1, y1, z1)

    def _find_truth_tracks(self, tree, truth_info, truth_tree=None):
        """Finds trajectory coordinates for mu1, charm, mu2, and intermediate decay particles."""
        tracks = {
            "mu1": None,
            "charm": None,
            "mu2": None,
            "vtx": truth_info["vtx"],
            "charm_decay": None,
            "intermediate_chain": [],
        }

        mctrk_source = truth_tree if (truth_tree is not None and hasattr(truth_tree, "MCTrack") and truth_tree.MCTrack.GetEntries() > 0) else tree

        vtx = truth_info["vtx"]
        if vtx[2] < -9000.0 and hasattr(mctrk_source, "MCTrack") and mctrk_source.MCTrack.GetEntries() > 0:
            vtx = (mctrk_source.MCTrack[0].GetStartX(), mctrk_source.MCTrack[0].GetStartY(), mctrk_source.MCTrack[0].GetStartZ())
            tracks["vtx"] = vtx

        mu1_trk = None
        charm_trk = None
        mu2_trk = None
        intermediate_chain = []

        if hasattr(mctrk_source, "MCTrack") and mctrk_source.MCTrack.GetEntries() > 0:
            n_tracks = mctrk_source.MCTrack.GetEntries()

            # 1. Primary prompt muon (mu1)
            mu1_id = -1
            if hasattr(tree, "mu1_track_id"):
                try:
                    mu1_id = int(tree.mu1_track_id)
                except Exception:
                    mu1_id = -1
            if (mu1_id < 0 or mu1_id >= n_tracks) and hasattr(mctrk_source, "mu1_track_id"):
                try:
                    mu1_id = int(mctrk_source.mu1_track_id)
                except Exception:
                    mu1_id = -1
            if mu1_id < 0 or mu1_id >= n_tracks:
                max_p = -1.0
                for i, trk in enumerate(mctrk_source.MCTrack):
                    if abs(trk.GetPdgCode()) == 13 and trk.GetMotherId() == 0 and trk.GetP() > 0.0:
                        if trk.GetP() > max_p:
                            max_p = trk.GetP()
                            mu1_id = i
            if 0 <= mu1_id < n_tracks:
                cand = mctrk_source.MCTrack[mu1_id]
                if cand.GetP() > 0.0 and cand.GetStartZ() >= 280.0:
                    mu1_trk = (mu1_id, cand)

            # 2. Primary charm hadron
            charm_id = -1
            if hasattr(tree, "charm_track_id"):
                try:
                    charm_id = int(tree.charm_track_id)
                except Exception:
                    charm_id = -1
            if (charm_id < 0 or charm_id >= n_tracks) and hasattr(mctrk_source, "charm_track_id"):
                try:
                    charm_id = int(mctrk_source.charm_track_id)
                except Exception:
                    charm_id = -1
            if charm_id < 0 or charm_id >= n_tracks:
                for i, trk in enumerate(mctrk_source.MCTrack):
                    abs_pdg = abs(trk.GetPdgCode())
                    if abs_pdg in [411, 421, 431, 4122, 4232, 4132, 4332] and trk.GetMotherId() == 0 and trk.GetP() > 0.0:
                        charm_id = i
                        break
            if 0 <= charm_id < n_tracks:
                cand = mctrk_source.MCTrack[charm_id]
                if cand.GetP() > 0.0:
                    charm_trk = (charm_id, cand)

            # 3. Secondary Muon (mu2): identified via unified find_truth_mu2_track_id
            from .filter import find_truth_mu2_track_id
            mu2_id = find_truth_mu2_track_id(tree)
            if mu2_id < 0 and mctrk_source is not tree:
                mu2_id = find_truth_mu2_track_id(mctrk_source)
            if 0 <= mu2_id < n_tracks:
                cand = mctrk_source.MCTrack[mu2_id]
                if cand.GetP() > 0.0 and cand.GetStartZ() >= 280.0:
                    mu2_trk = (mu2_id, cand)

            # Particle gun fallback: primary muons with motherId < 0
            if mu1_trk is None or mu2_trk is None:
                pg_mu_ids = [
                    i for i, trk in enumerate(mctrk_source.MCTrack)
                    if abs(trk.GetPdgCode()) == 13 and trk.GetMotherId() < 0 and trk.GetP() > 0.0
                ]
                if len(pg_mu_ids) >= 2:
                    mu1_id, mu2_id = pg_mu_ids[0], pg_mu_ids[1]
                    mu1_trk = (mu1_id, mctrk_source.MCTrack[mu1_id])
                    mu2_trk = (mu2_id, mctrk_source.MCTrack[mu2_id])

            # Update truth_info if mu2_trk discovered
            if mu2_trk is not None and truth_info.get("mu2_p", 0.0) <= 0.0:
                truth_info["mu2_p"] = float(mu2_trk[1].GetP())
                truth_info["has_candidate"] = True

            # 4. Extract chain of in-between particles that produced the second muon
            if charm_trk is not None and mu2_trk is not None:
                c_id = charm_trk[0]
                m_id = mu2_trk[0]
                curr_mid = mctrk_source.MCTrack[m_id].GetMotherId()
                chain_ids = []
                visited = {m_id}
                while 0 <= curr_mid < n_tracks and curr_mid not in visited:
                    visited.add(curr_mid)
                    if curr_mid == c_id:
                        break
                    chain_ids.append(curr_mid)
                    curr_mid = mctrk_source.MCTrack[curr_mid].GetMotherId()
                chain_ids.reverse()

                pt_sources = [mctrk_source] if mctrk_source is tree else [mctrk_source, tree]
                for idx_c, trk_id in enumerate(chain_ids):
                    itrk = mctrk_source.MCTrack[trk_id]
                    p0 = (itrk.GetStartX(), itrk.GetStartY(), itrk.GetStartZ())
                    pts = [p0]
                    for src in pt_sources:
                        if hasattr(src, "ScifiPoint"):
                            for p in src.ScifiPoint:
                                if p.GetTrackID() == trk_id:
                                    pts.append((p.GetX(), p.GetY(), p.GetZ()))
                        if hasattr(src, "MuFilterPoint"):
                            for p in src.MuFilterPoint:
                                if p.GetTrackID() == trk_id:
                                    pts.append((p.GetX(), p.GetY(), p.GetZ()))

                    if idx_c + 1 < len(chain_ids):
                        next_trk = mctrk_source.MCTrack[chain_ids[idx_c + 1]]
                        p_end = (next_trk.GetStartX(), next_trk.GetStartY(), next_trk.GetStartZ())
                    else:
                        p_end = (mu2_trk[1].GetStartX(), mu2_trk[1].GetStartY(), mu2_trk[1].GetStartZ())
                    pts.append(p_end)
                    pts.sort(key=lambda p: p[2])

                    intermediate_chain.append({
                        "track_id": trk_id,
                        "pdg": itrk.GetPdgCode(),
                        "p": itrk.GetP(),
                        "pts": pts,
                    })

        tracks["intermediate_chain"] = intermediate_chain

        pt_sources = [mctrk_source] if mctrk_source is tree else [mctrk_source, tree]

        # Trajectory for Primary Muon
        if mu1_trk is not None:
            trk = mu1_trk[1]
            p0 = (trk.GetStartX(), trk.GetStartY(), trk.GetStartZ())
            pts = [p0]
            for src in pt_sources:
                if hasattr(src, "ScifiPoint"):
                    for p in src.ScifiPoint:
                        if p.GetTrackID() == mu1_trk[0]:
                            pts.append((p.GetX(), p.GetY(), p.GetZ()))
                if hasattr(src, "MuFilterPoint"):
                    for p in src.MuFilterPoint:
                        if p.GetTrackID() == mu1_trk[0]:
                            pts.append((p.GetX(), p.GetY(), p.GetZ()))
            if len(pts) == 1:
                p1 = self._extrapolate_track(p0, trk, max_len=200.0 if trk.GetP() > 5.0 else 60.0)
                if p1:
                    pts.append(p1)
            pts.sort(key=lambda p: p[2])
            tracks["mu1"] = pts

        # Trajectory for Charm
        if charm_trk is not None or truth_info.get("charm_pdg", 0) != 0:
            if charm_trk is not None:
                c_start = (charm_trk[1].GetStartX(), charm_trk[1].GetStartY(), charm_trk[1].GetStartZ())
            else:
                c_start = vtx
            if c_start[2] < 280.0:
                c_start = vtx

            c_decay = None
            if intermediate_chain:
                first_trk = mctrk_source.MCTrack[intermediate_chain[0]["track_id"]]
                c_decay = (first_trk.GetStartX(), first_trk.GetStartY(), first_trk.GetStartZ())
            elif mu2_trk is not None and charm_trk is not None and mu2_trk[1].GetMotherId() == charm_trk[0]:
                c_decay = (mu2_trk[1].GetStartX(), mu2_trk[1].GetStartY(), mu2_trk[1].GetStartZ())
            elif charm_trk is not None:
                # Direct check for charm daughters in MCTrack
                for d_trk in mctrk_source.MCTrack:
                    if d_trk.GetMotherId() == charm_trk[0] and d_trk.GetStartZ() >= 280.0:
                        c_decay = (d_trk.GetStartX(), d_trk.GetStartY(), d_trk.GetStartZ())
                        break
            if c_decay is None and hasattr(tree, "charm_decay_z") and getattr(tree, "charm_decay_z") > 280.0:
                c_decay = (float(tree.charm_decay_x), float(tree.charm_decay_y), float(tree.charm_decay_z))
            elif c_decay is None and hasattr(mctrk_source, "charm_decay_z") and getattr(mctrk_source, "charm_decay_z") > 280.0:
                c_decay = (float(mctrk_source.charm_decay_x), float(mctrk_source.charm_decay_y), float(mctrk_source.charm_decay_z))
            elif c_decay is None and mu2_trk is not None:
                c_decay = (mu2_trk[1].GetStartX(), mu2_trk[1].GetStartY(), mu2_trk[1].GetStartZ())
            elif c_decay is None and truth_info.get("decay_length_3d", 0) > 0 and charm_trk is not None and charm_trk[1].GetP() > 0:
                L = truth_info["decay_length_3d"]
                p = charm_trk[1].GetP()
                c_decay = (
                    c_start[0] + L * charm_trk[1].GetPx() / p,
                    c_start[1] + L * charm_trk[1].GetPy() / p,
                    c_start[2] + L * charm_trk[1].GetPz() / p,
                )

            # Strictly require physical decay vertex coordinates (z >= 280.0)
            if c_decay is not None and c_decay[2] >= 280.0:
                tracks["charm"] = [c_start, c_decay]
                tracks["charm_decay"] = c_decay
                if truth_info.get("decay_length_3d", 0.0) <= 0.0:
                    dx = c_decay[0] - c_start[0]
                    dy = c_decay[1] - c_start[1]
                    dz = c_decay[2] - c_start[2]
                    truth_info["decay_length_3d"] = float((dx * dx + dy * dy + dz * dz) ** 0.5)
            else:
                tracks["charm"] = None
                tracks["charm_decay"] = None

        # Trajectory for Mu2
        if mu2_trk is not None:
            trk = mu2_trk[1]
            p0 = (trk.GetStartX(), trk.GetStartY(), trk.GetStartZ())
            pts = [p0]
            for src in pt_sources:
                if hasattr(src, "ScifiPoint"):
                    for p in src.ScifiPoint:
                        if p.GetTrackID() == mu2_trk[0]:
                            pts.append((p.GetX(), p.GetY(), p.GetZ()))
                if hasattr(src, "MuFilterPoint"):
                    for p in src.MuFilterPoint:
                        if p.GetTrackID() == mu2_trk[0]:
                            pts.append((p.GetX(), p.GetY(), p.GetZ()))
            if len(pts) == 1:
                p1 = self._extrapolate_track(p0, trk, max_len=200.0 if trk.GetP() > 5.0 else 60.0)
                if p1:
                    pts.append(p1)
            pts.sort(key=lambda p: p[2])
            tracks["mu2"] = pts

        tracks["ds_muons"], tracks["ds_hadrons"] = self._find_ds_traversing_tracks(
            mctrk_source, pt_sources,
            skip_ids={t[0] for t in (mu1_trk, mu2_trk) if t is not None})

        return tracks

    @staticmethod
    def _is_charm_pdg(pdg: int) -> bool:
        a = abs(int(pdg))
        if a < 100:
            return False
        if a < 1000:
            return (a // 100) % 10 == 4     # charmed mesons (D, Ds, charmonium)
        return (a // 1000) % 10 == 4        # charmed baryons

    def _find_ds_traversing_tracks(self, mctrk_source, pt_sources, skip_ids=()):
        """MC-truth paths of particles in the DS that are not drawn as mu1/mu2:

        - muons with at least one DS MuFilterPoint and no charm hadron among their ancestors
        - hadrons with MuFilterPoints in both the first and the last DS plane, i.e. they cross the
          whole DS without decaying or being absorbed in it

        Each path is [start vertex, SciFi/MuFilter points...] sorted in z. Returns (muons, hadrons) as
        lists of {"track_id", "pdg", "p", "pts"}.
        """
        if not hasattr(mctrk_source, "MCTrack"):
            return [], []
        n_tracks = mctrk_source.MCTrack.GetEntries()
        if n_tracks == 0:
            return [], []

        ds_planes: Dict[int, set] = {}
        for src in pt_sources:
            if hasattr(src, "MuFilterPoint"):
                for p in src.MuFilterPoint:
                    det = p.GetDetectorID()
                    if det // 10000 == 3:
                        ds_planes.setdefault(p.GetTrackID(), set()).add((det % 10000) // 1000)
        if not ds_planes:
            return [], []
        last_plane = 3  # DS planes 0..3; plane 3 is the last (vertical-only) station

        def from_charm(tid: int) -> bool:
            seen = set()
            mid = mctrk_source.MCTrack[tid].GetMotherId()
            while 0 <= mid < n_tracks and mid not in seen:
                seen.add(mid)
                if self._is_charm_pdg(mctrk_source.MCTrack[mid].GetPdgCode()):
                    return True
                mid = mctrk_source.MCTrack[mid].GetMotherId()
            return False

        non_hadrons = {11, 12, 13, 14, 15, 16, 22}
        muon_ids, hadron_ids = [], []
        for tid, planes in ds_planes.items():
            if not (0 <= tid < n_tracks) or tid in skip_ids:
                continue
            a = abs(mctrk_source.MCTrack[tid].GetPdgCode())
            if a == 13:
                if not from_charm(tid):
                    muon_ids.append(tid)
            elif a not in non_hadrons and a > 100 and 0 in planes and last_plane in planes:
                hadron_ids.append(tid)

        wanted = set(muon_ids) | set(hadron_ids)
        paths = {tid: [] for tid in wanted}
        for src in pt_sources:
            for br in ("ScifiPoint", "MuFilterPoint"):
                if hasattr(src, br):
                    for p in getattr(src, br):
                        tid = p.GetTrackID()
                        if tid in paths:
                            paths[tid].append((p.GetX(), p.GetY(), p.GetZ()))

        def build(ids):
            out = []
            for tid in sorted(ids):
                trk = mctrk_source.MCTrack[tid]
                pts = [(trk.GetStartX(), trk.GetStartY(), trk.GetStartZ())] + paths[tid]
                pts.sort(key=lambda q: q[2])
                out.append({"track_id": tid, "pdg": trk.GetPdgCode(), "p": trk.GetP(), "pts": pts})
            return out

        return build(muon_ids), build(hadron_ids)

    def _scifi_hit_times(self, tree, is_data: bool) -> Dict[int, float]:
        """Flight-corrected SciFi hit times t - z/c [ns], keyed by Digi_ScifiHits index.

        The fibre light travel time to the SiPM (vertical fibres: SiPM at end b, horizontal: end a, as in
        sndScifiHit) is subtracted using the position along the fibre estimated from the other view's hits in
        the same station (median), else the fibre centre. Data times are in TDC clock cycles (6.25 ns).
        """
        if not hasattr(tree, "Digi_ScifiHits"):
            return {}
        tdc = 6.25 if is_data else 1.0
        v = self.prop_speed["scifi"]
        hits = []
        other_view: Dict[Tuple[int, bool], List[float]] = {}  # (station, vertical) -> measured coordinate
        for i_hit, hit in enumerate(tree.Digi_ScifiHits):
            if hasattr(hit, "isValid") and not hit.isValid():
                continue
            det_id = hit.GetDetectorID()
            self.scifi_mod.GetSiPMPosition(det_id, self._vec_a, self._vec_b)
            a = (self._vec_a.X(), self._vec_a.Y(), self._vec_a.Z())
            b = (self._vec_b.X(), self._vec_b.Y(), self._vec_b.Z())
            vert = bool(hit.isVertical())
            station = det_id // 1000000
            other_view.setdefault((station, vert), []).append(a[0] if vert else a[1])
            t = float(hit.GetTime()) * tdc
            hits.append((i_hit, station, vert, a, b, t))
        tc = {}
        for i_hit, station, vert, a, b, t in hits:
            length = math.dist(a, b)
            # vertical fibre (measures x) runs along y, SiPM at b; horizontal (measures y) along x, SiPM at a
            coords = other_view.get((station, not vert))
            if vert:
                pos = float(np.median(coords)) if coords else 0.5 * (a[1] + b[1])
                d = abs(b[1] - pos)
            else:
                pos = float(np.median(coords)) if coords else 0.5 * (a[0] + b[0])
                d = abs(a[0] - pos)
            d = min(d, length)
            tc[i_hit] = t - d / v - 0.5 * (a[2] + b[2]) / C_LIGHT_CM_NS
        return tc

    @staticmethod
    def _event_t0(times: List[float], window: float = 2.0) -> Optional[float]:
        """Reference time of the prompt part of the event: median of the densest `window`-ns cluster of
        flight-corrected hit times (all subsystems). Forward-going prompt particles (shower core, muons)
        share one corrected time; this does not rely on a muon reaching the DS."""
        ts = sorted(t for t in times if math.isfinite(t))
        if not ts:
            return None
        best_lo, best_n, lo = 0, 0, 0
        for hi in range(len(ts)):
            while ts[hi] - ts[lo] > window:
                lo += 1
            if hi - lo + 1 > best_n:
                best_lo, best_n = lo, hi - lo + 1
        return float(np.median(ts[best_lo:best_lo + best_n]))

    def _mufi_hit_times(self, tree, is_data: bool) -> Dict[int, float]:
        """Flight-corrected MuFilter hit times t - z/c [ns], keyed by Digi_MuFilterHits index.

        Bar time: two-ended bars (veto, US, DS horizontal) use the mean of the two end means minus half the
        bar's light travel time, which does not depend on where the particle crossed. Single-ended DS
        vertical bars subtract the travel time from the y position estimated from the DS horizontal hits
        of the same station (all DS horizontal hits, else the bar centre, as fallback). Data times are in
        TDC clock cycles (6.25 ns).
        """
        if not hasattr(tree, "Digi_MuFilterHits"):
            return {}
        tdc = 6.25 if is_data else 1.0
        bars = []  # (index, system, plane, vertical, a, b, side times)
        for i_hit, hit in enumerate(tree.Digi_MuFilterHits):
            if hasattr(hit, "isValid") and not hit.isValid():
                continue
            times = {int(ch): float(t) * tdc for ch, t in hit.GetAllTimes()}
            if not times:
                continue
            det_id = hit.GetDetectorID()
            self.mufilter_mod.GetPosition(det_id, self._vec_a, self._vec_b)
            a = (self._vec_a.X(), self._vec_a.Y(), self._vec_a.Z())
            b = (self._vec_b.X(), self._vec_b.Y(), self._vec_b.Z())
            n_sipm = hit.GetnSiPMs()
            left = [t for ch, t in times.items() if ch < n_sipm]
            right = [t for ch, t in times.items() if ch >= n_sipm]
            bars.append((i_hit, hit.GetSystem(), (det_id % 10000) // 1000, bool(hit.isVertical()),
                         a, b, hit.GetnSides(), left, right))

        # y estimate per DS station for single-ended (vertical) bars
        ds_h_y: Dict[int, List[float]] = {}
        for _, sys_id, plane, vert, a, b, *_ in bars:
            if sys_id == 3 and not vert:
                ds_h_y.setdefault(plane, []).append(0.5 * (a[1] + b[1]))
        all_h_y = [y for ys in ds_h_y.values() for y in ys]

        tc: Dict[int, Tuple[int, float]] = {}
        for i_hit, sys_id, plane, vert, a, b, n_sides, left, right in bars:
            v = self.prop_speed["ds"] if sys_id == 3 else self.prop_speed["vus"]
            length = math.dist(a, b)
            if n_sides > 1 and left and right:
                t = 0.5 * (sum(left) / len(left) + sum(right) / len(right)) - 0.5 * length / v
            else:
                side = left or right
                t_side = sum(side) / len(side)
                if n_sides == 1 and vert:
                    ys = ds_h_y.get(plane) or all_h_y
                    y_est = float(np.median(ys)) if ys else 0.5 * (a[1] + b[1])
                    end = a if left else b
                    d = min(max(abs(end[1] - y_est), 0.0), length)
                else:
                    d = 0.5 * length
                t = t_side - d / v
            z = 0.5 * (a[2] + b[2])
            tc[i_hit] = (sys_id, t - z / C_LIGHT_CM_NS)

        return {i: t for i, (_, t) in tc.items()}

    def _draw_time_legend(self, pad, all_hits: bool = False):
        """Color bar for the flight-corrected veto / DS hit time, below the SciFi density and US QDC legend."""
        pad.cd()
        objs = []
        pad_leg = ROOT.TPad(f"tlegend_{pad.GetName()}", "time legend", 0.36, 0.10, 0.84, 0.23)
        pad_leg.SetBorderSize(0)
        pad_leg.SetFillStyle(4000)
        pad_leg.Draw()
        pad_leg.cd()
        x0, x1, y0, y1 = 0.04, 0.96, 0.42, 0.62
        n_seg = 120
        for k in range(n_seg):
            box = ROOT.TBox(x0 + (x1 - x0) * k / n_seg, y0, x0 + (x1 - x0) * (k + 1) / n_seg, y1)
            box.SetFillColor(time_cmap_color((k + 0.5) / n_seg))
            box.SetLineWidth(0)
            box.Draw()
            objs.append(box)
        txt = ROOT.TLatex()
        txt.SetTextFont(42)
        txt.SetTextSize(0.20)
        txt.SetTextAlign(23)
        n = len(TIME_CMAP_STOPS) - 1
        for k, (t, _) in enumerate(TIME_CMAP_STOPS):
            x = x0 + (x1 - x0) * k / n
            label = f"{t:+.0f}" if t else "0"
            if k == 0:
                label = f"#leq{t:.0f}"
            elif k == n:
                label = f"#geq{t:.0f}"
            txt.DrawLatex(x, y0 - 0.04, label)
        txt.SetTextAlign(21)
        what = "SciFi / veto / US / DS" if all_hits else "Veto / DS"
        txt.DrawLatex(0.5 * (x0 + x1), y1 + 0.08,
                      f"{what} hit time  #Deltat = t #minus z/c #minus t_{{0}}  [ns]   (t_{{0}}: prompt hit cluster)")
        objs.extend([pad_leg, txt])
        pad.cd()
        return objs

    def draw_event(
        self,
        tree,
        event_idx: int = 0,
        canvas_name: str = "simpleDisplay",
        canvas_title: str = "2d event display",
        run_number: Optional[int] = None,
        event_number: Optional[int] = None,
        show_mc_truth: bool = False,
        draw_reco_tracks: bool = False,
        truth_tree: Optional[Any] = None,
    ) -> ROOT.TCanvas:
        """
        Builds the 2D event display TCanvas mimicking EventDisplay_Task simpleDisplay.
        """
        tree.GetEntry(event_idx)
        if show_mc_truth:
            truth = self._extract_truth(tree, truth_tree=truth_tree)
            tracks = self._find_truth_tracks(tree, truth, truth_tree=truth_tree)
        else:
            truth = None
            tracks = None

        if run_number is not None:
            run_id = run_number
        elif hasattr(tree, "EventHeader"):
            try:
                run_id = tree.EventHeader.GetRunId()
            except Exception:
                run_id = 0
        else:
            run_id = 0

        if event_number is not None:
            ev_id = event_number
        elif hasattr(tree, "EventHeader"):
            try:
                if hasattr(tree.EventHeader, "GetEventNumber"):
                    ev_id = tree.EventHeader.GetEventNumber()
                elif hasattr(tree.EventHeader, "GetMCEntryNumber"):
                    ev_id = tree.EventHeader.GetMCEntryNumber()
                else:
                    ev_id = event_idx
            except Exception:
                ev_id = event_idx
        else:
            ev_id = event_idx

        # Canvas matching 2dEventDisplay.py nx=1200, ny=1016
        canvas = ROOT.TCanvas(canvas_name, canvas_title, 1200, 1016)
        canvas.Divide(1, 2)

        palette = ROOT.TColor.GetPalette()
        n_pal = len(palette)

        # Pad 1: XZ Projection
        pad_xz = canvas.cd(1)
        pad_xz.SetMargin(0.08, 0.03, 0.08, 0.05)
        hist_xz = ROOT.TH2F(
            f"xz_{event_idx}",
            "; z [cm]; x [cm]",
            500, self.z_min, self.z_max, 100, self.x_min, self.x_max,
        )
        hist_xz.SetDirectory(ROOT.nullptr)
        hist_xz.SetStats(0)
        hist_xz.GetXaxis().SetTitleSize(0.04)
        hist_xz.GetYaxis().SetTitleSize(0.04)
        hist_xz.Draw("axis")

        # Pad 2: YZ Projection
        pad_yz = canvas.cd(2)
        pad_yz.SetMargin(0.08, 0.03, 0.08, 0.05)
        hist_yz = ROOT.TH2F(
            f"yz_{event_idx}",
            "; z [cm]; y [cm]",
            500, self.z_min, self.z_max, 100, self.y_min, self.y_max,
        )
        hist_yz.SetDirectory(ROOT.nullptr)
        hist_yz.SetStats(0)
        hist_yz.GetXaxis().SetTitleSize(0.04)
        hist_yz.GetYaxis().SetTitleSize(0.04)
        hist_yz.Draw("axis")

        # 1. Draw baseline detectors (original outlines & colors)
        self._draw_detectors(pad_xz, pad_yz)

        # Flight-corrected hit times relative to the prompt hit cluster (t0); SciFi is colored by them in "time" mode
        event_hit_dt: Dict[int, float] = {}
        scifi_dt: Dict[int, float] = {}
        if self.mufi_color_mode in ("split", "time"):
            is_data = not hasattr(tree, "MCTrack")
            mufi_tc = self._mufi_hit_times(tree, is_data)
            scifi_tc = self._scifi_hit_times(tree, is_data)
            t0 = self._event_t0(list(mufi_tc.values()) + list(scifi_tc.values()))
            if t0 is not None:
                event_hit_dt = {k: v - t0 for k, v in mufi_tc.items()}
                scifi_dt = {k: v - t0 for k, v in scifi_tc.items()}

        # 2. Extract SciFi hits and compute hit densities
        scifi_pts_x = []
        scifi_pts_y = []
        scifi_t_x = []
        scifi_t_y = []
        if hasattr(tree, "Digi_ScifiHits"):
            for i_hit, hit in enumerate(tree.Digi_ScifiHits):
                if hasattr(hit, "isValid") and not hit.isValid():
                    continue
                det_id = hit.GetDetectorID()
                self.scifi_mod.GetSiPMPosition(det_id, self._vec_a, self._vec_b)
                if hit.isVertical():
                    scifi_pts_x.append((self._vec_a.Z(), self._vec_a.X()))
                    scifi_t_x.append(scifi_dt.get(i_hit))
                else:
                    scifi_pts_y.append((self._vec_a.Z(), self._vec_a.Y()))
                    scifi_t_y.append(scifi_dt.get(i_hit))

        # Draw SciFi Hits with hit density color coding
        scifi_markers = []
        for pts, pts_dt, target_pad in [(scifi_pts_x, scifi_t_x, pad_xz), (scifi_pts_y, scifi_t_y, pad_yz)]:
            if not pts:
                continue
            target_pad.cd()
            if self.mufi_color_mode == "time":
                # latest hits drawn last (on top); hits without a time in grey
                order = sorted(range(len(pts)), key=lambda k: -1e9 if pts_dt[k] is None else pts_dt[k])
                for k in order:
                    z, coord = pts[k]
                    el = ROOT.TEllipse(z, coord, 1.5, 1.5)
                    el.SetFillStyle(1001)
                    el.SetFillColor(time_color(pts_dt[k]) if pts_dt[k] is not None else ROOT.kGray + 1)
                    el.SetLineWidth(0)
                    el.Draw("same")
                    scifi_markers.append(el)
            elif self.color_by_qdc_and_density:
                densities = np.clip(get_scifi_hit_density(pts), 0, self.max_density)
                # Sort indices so highest density points are drawn last (on top)
                sorted_indices = np.argsort(densities)
                for idx in sorted_indices:
                    z, coord = pts[idx]
                    dens = densities[idx]
                    c_idx = int(float(dens) / self.max_density * (n_pal - 1))
                    col = palette[c_idx]
                    el = ROOT.TEllipse(z, coord, 1.5, 1.5)
                    el.SetFillStyle(1001)
                    el.SetFillColor(col)
                    el.SetLineWidth(0)
                    el.Draw("same")
                    scifi_markers.append(el)
            else:
                g = ROOT.TGraph()
                g.SetMarkerStyle(20)
                g.SetMarkerSize(1.5)
                g.SetMarkerColor(ROOT.kBlue + 2)
                for i, (z, coord) in enumerate(pts):
                    g.SetPoint(i, z, coord)
                g.Draw("P same")
                scifi_markers.append(g)

        # 3. MuFilter Fired Bars: QDC color coding or solid fill (matching 2dEventDisplay.py)
        nav = ROOT.gGeoManager.GetCurrentNavigator()
        filled_bars = []
        min_sipm_mult = 1
        hit_dt = event_hit_dt
        if hasattr(tree, "Digi_MuFilterHits"):
            for i_hit, hit in enumerate(tree.Digi_MuFilterHits):
                if hasattr(hit, "isValid") and not hit.isValid():
                    continue
                det_id = hit.GetDetectorID()
                sys_id = hit.GetSystem()

                # Veto and US require minimum sipm multiplicity (default 1)
                sipm_mult = len(hit.GetAllSignals(False, False))
                if sipm_mult < min_sipm_mult and (sys_id == 1 or sys_id == 2):
                    continue

                self.mufilter_mod.GetPosition(det_id, self._vec_a, self._vec_b)
                cur_path = nav.GetPath()

                # Calculate total QDC for this hit: channels with qdc >= 0
                this_qdc = 0.0
                ns = max(1, hit.GetnSides())
                for side in range(ns):
                    for m in range(hit.GetnSiPMs()):
                        q = hit.GetSignal(m + side * hit.GetnSiPMs())
                        if q >= 0:
                            this_qdc += q

                if self.mufi_color_mode == "time" or (self.mufi_color_mode == "split" and sys_id in (1, 3)):
                    # veto and DS: flight-corrected hit time
                    dt = hit_dt.get(i_hit)
                    bar_color = time_color(dt) if dt is not None else ROOT.kGray + 1
                elif self.mufi_color_mode in ("split", "qdc") and self.color_by_qdc_and_density:
                    # US (and all MuFilter in "qdc" mode): QDC scale
                    qdc_capped = min(this_qdc, self.max_qdc)
                    qdc_col_idx = int(qdc_capped / self.max_qdc * (n_pal - 1))
                    bar_color = palette[qdc_col_idx]
                else:
                    bar_color = ROOT.kRed + 1 if sys_id == 1 else ROOT.kBlack

                bar_thick = 5 if sys_id == 3 else 3

                # Color ONLY the specific fired bar in its measured projection
                for p, target_pad in [("X", pad_xz), ("Y", pad_yz)]:
                    if cur_path in self.detector_polylines[p]:
                        orig_poly = self.detector_polylines[p][cur_path]
                        fpoly = ROOT.TPolyLine(orig_poly)
                        fpoly.SetFillStyle(1001)
                        fpoly.SetFillColor(bar_color)
                        fpoly.SetLineColor(bar_color)
                        fpoly.SetLineWidth(bar_thick)
                        target_pad.cd()
                        fpoly.Draw("f same")
                        fpoly.Draw("same")
                        filled_bars.append(fpoly)


        # 4. Draw MC Truth Tracks (Matching original simpleTracking color scheme)
        track_objs = []
        if show_mc_truth and tracks is not None:
            # Primary Muon 1: Solid Blue (kBlue), line width 2
            if tracks.get("mu1") is not None and len(tracks["mu1"]) > 1:
                mu1_line_xz = ROOT.TPolyLine()
                mu1_line_yz = ROOT.TPolyLine()
                for idx, pt in enumerate(tracks["mu1"]):
                    mu1_line_xz.SetPoint(idx, pt[2], pt[0])
                    mu1_line_yz.SetPoint(idx, pt[2], pt[1])

                for line in [mu1_line_xz, mu1_line_yz]:
                    line.SetLineColor(ROOT.kBlue)
                    line.SetLineWidth(2)
                    line.SetLineStyle(1)

                pad_xz.cd()
                mu1_line_xz.Draw("same")
                pad_yz.cd()
                mu1_line_yz.Draw("same")
                track_objs.extend([mu1_line_xz, mu1_line_yz])

            # Charm Hadron Flight: Green dashed line (kGreen+2), line width 3
            if tracks.get("charm") is not None and len(tracks["charm"]) > 1:
                charm_line_xz = ROOT.TPolyLine()
                charm_line_yz = ROOT.TPolyLine()
                for idx, pt in enumerate(tracks["charm"]):
                    charm_line_xz.SetPoint(idx, pt[2], pt[0])
                    charm_line_yz.SetPoint(idx, pt[2], pt[1])

                for line in [charm_line_xz, charm_line_yz]:
                    line.SetLineColor(ROOT.kGreen + 2)
                    line.SetLineWidth(3)
                    line.SetLineStyle(2)

                pad_xz.cd()
                charm_line_xz.Draw("same")
                pad_yz.cd()
                charm_line_yz.Draw("same")
                track_objs.extend([charm_line_xz, charm_line_yz])

            # Intermediate particles in decay chain to mu2:
            intermediate_decay_vertices = []
            for item in tracks.get("intermediate_chain", []):
                pts = item["pts"]
                if len(pts) >= 2 and (pts[0] != pts[-1]):
                    pdg = item["pdg"]
                    _, _, line_style, line_color = get_particle_style(pdg)

                    inter_line_xz = ROOT.TPolyLine()
                    inter_line_yz = ROOT.TPolyLine()
                    for idx_pt, pt in enumerate(pts):
                        inter_line_xz.SetPoint(idx_pt, pt[2], pt[0])
                        inter_line_yz.SetPoint(idx_pt, pt[2], pt[1])

                    for line in [inter_line_xz, inter_line_yz]:
                        line.SetLineColor(line_color)
                        line.SetLineWidth(2)
                        line.SetLineStyle(line_style)

                    pad_xz.cd()
                    inter_line_xz.Draw("same")
                    pad_yz.cd()
                    inter_line_yz.Draw("same")
                    track_objs.extend([inter_line_xz, inter_line_yz])
                    intermediate_decay_vertices.append(pts[-1])

            # Secondary Decay Muon 2: Solid Red (kRed), line width 2
            if tracks.get("mu2") is not None and len(tracks["mu2"]) > 1:
                mu2_line_xz = ROOT.TPolyLine()
                mu2_line_yz = ROOT.TPolyLine()
                for idx, pt in enumerate(tracks["mu2"]):
                    mu2_line_xz.SetPoint(idx, pt[2], pt[0])
                    mu2_line_yz.SetPoint(idx, pt[2], pt[1])

                for line in [mu2_line_xz, mu2_line_yz]:
                    line.SetLineColor(ROOT.kRed)
                    line.SetLineWidth(2)
                    line.SetLineStyle(1)

                pad_xz.cd()
                mu2_line_xz.Draw("same")
                pad_yz.cd()
                mu2_line_yz.Draw("same")
                track_objs.extend([mu2_line_xz, mu2_line_yz])

            # Non-charm muons in the DS (purple) and hadrons crossing the whole DS (brown)
            for key, color, style in (("ds_muons", DS_MUON_COLOR, 1), ("ds_hadrons", DS_HADRON_COLOR, 7)):
                for item in tracks.get(key, []):
                    pts = item["pts"]
                    if len(pts) < 2:
                        continue
                    l_xz = ROOT.TPolyLine()
                    l_yz = ROOT.TPolyLine()
                    for idx_pt, pt in enumerate(pts):
                        l_xz.SetPoint(idx_pt, pt[2], pt[0])
                        l_yz.SetPoint(idx_pt, pt[2], pt[1])
                    for line in (l_xz, l_yz):
                        line.SetLineColor(color)
                        line.SetLineWidth(2)
                        line.SetLineStyle(style)
                    pad_xz.cd()
                    l_xz.Draw("same")
                    pad_yz.cd()
                    l_yz.Draw("same")
                    track_objs.extend([l_xz, l_yz])

            # Interaction Vertex & Charm Decay Vertex Markers
            vtx = tracks.get("vtx", (0.0, 0.0, -9999.0))
            if vtx[2] > -9000.0:
                m_vtx_xz = ROOT.TMarker(vtx[2], vtx[0], 29)
                m_vtx_yz = ROOT.TMarker(vtx[2], vtx[1], 29)
                for m in [m_vtx_xz, m_vtx_yz]:
                    m.SetMarkerColor(ROOT.kMagenta + 2)
                    m.SetMarkerSize(2.2)
                pad_xz.cd()
                m_vtx_xz.Draw("same")
                pad_yz.cd()
                m_vtx_yz.Draw("same")
                track_objs.extend([m_vtx_xz, m_vtx_yz])

            if tracks.get("charm_decay") is not None:
                cdec = tracks["charm_decay"]
                m_dec_xz = ROOT.TMarker(cdec[2], cdec[0], 34)
                m_dec_yz = ROOT.TMarker(cdec[2], cdec[1], 34)
                for m in [m_dec_xz, m_dec_yz]:
                    m.SetMarkerColor(ROOT.kOrange + 2)
                    m.SetMarkerSize(2.0)
                pad_xz.cd()
                m_dec_xz.Draw("same")
                pad_yz.cd()
                m_dec_yz.Draw("same")
                track_objs.extend([m_dec_xz, m_dec_yz])

            # Intermediate Decay Vertex Markers (where intermediate particle decayed)
            cdec_pt = tracks.get("charm_decay")
            for dec_pt in intermediate_decay_vertices:
                if cdec_pt is None or ((dec_pt[0] - cdec_pt[0])**2 + (dec_pt[1] - cdec_pt[1])**2 + (dec_pt[2] - cdec_pt[2])**2) > 0.01:
                    m_idec_xz = ROOT.TMarker(dec_pt[2], dec_pt[0], 34)
                    m_idec_yz = ROOT.TMarker(dec_pt[2], dec_pt[1], 34)
                    for m in [m_idec_xz, m_idec_yz]:
                        m.SetMarkerColor(ROOT.kOrange + 7)
                        m.SetMarkerSize(1.6)
                    pad_xz.cd()
                    m_idec_xz.Draw("same")
                    pad_yz.cd()
                    m_idec_yz.Draw("same")
                    track_objs.extend([m_idec_xz, m_idec_yz])

            # Track endpoint markers
            if tracks.get("mu1") is not None and len(tracks["mu1"]) > 1:
                end_pt = tracks["mu1"][-1]
                m_end_xz = ROOT.TMarker(end_pt[2], end_pt[0], 20)
                m_end_yz = ROOT.TMarker(end_pt[2], end_pt[1], 20)
                for m in [m_end_xz, m_end_yz]:
                    m.SetMarkerColor(ROOT.kBlue)
                    m.SetMarkerSize(1.0)
                pad_xz.cd()
                m_end_xz.Draw("same")
                pad_yz.cd()
                m_end_yz.Draw("same")
                track_objs.extend([m_end_xz, m_end_yz])

            if tracks.get("mu2") is not None and len(tracks["mu2"]) > 1:
                end_pt = tracks["mu2"][-1]
                m_end_xz = ROOT.TMarker(end_pt[2], end_pt[0], 20)
                m_end_yz = ROOT.TMarker(end_pt[2], end_pt[1], 20)
                for m in [m_end_xz, m_end_yz]:
                    m.SetMarkerColor(ROOT.kRed)
                    m.SetMarkerSize(1.0)
                pad_xz.cd()
                m_end_xz.Draw("same")
                pad_yz.cd()
                m_end_yz.Draw("same")
                track_objs.extend([m_end_xz, m_end_yz])

        # 4b. Draw Reconstructed Tracks (Reco_MuonTracks)
        reco_track_objs = []
        if draw_reco_tracks and hasattr(tree, "Reco_MuonTracks") and tree.Reco_MuonTracks is not None:
            n_reco_tracks = 0
            try:
                n_reco_tracks = tree.Reco_MuonTracks.GetEntries()
            except Exception:
                n_reco_tracks = len(tree.Reco_MuonTracks) if hasattr(tree.Reco_MuonTracks, "__len__") else 0

            for i_trk in range(n_reco_tracks):
                aTrack = tree.Reco_MuonTracks[i_trk]
                if not aTrack:
                    continue

                # Check fit status
                if hasattr(aTrack, "getTrackFlag") and not aTrack.getTrackFlag():
                    continue
                elif hasattr(aTrack, "getFitStatus") and not aTrack.getFitStatus().isFitConverged():
                    continue

                # Determine track type and color matching 2dEventDisplay.py
                tr_type = 0
                if hasattr(aTrack, "getTrackType"):
                    tr_type = aTrack.getTrackType()
                if tr_type == 0 and hasattr(aTrack, "GetUniqueID"):
                    tr_type = aTrack.GetUniqueID()

                # Reconstructed tracks: DS tracks are colored Gray (ROOT.kGray + 2)
                if tr_type == 1:
                    track_color = ROOT.kBlue + 2     # SciFi track
                elif tr_type == 3:
                    track_color = ROOT.kBlack        # Kalman DS track
                elif tr_type == 11:
                    track_color = ROOT.kAzure - 2    # HT SciFi track
                elif tr_type == 13:
                    track_color = ROOT.kGray + 2     # HT DS track
                elif tr_type == 15:
                    track_color = ROOT.kOrange + 7   # HT cross-system track
                else:
                    track_color = ROOT.kGray + 2     # Default to gray for DS tracks

                # Extract track points
                pts = []
                if hasattr(aTrack, "getTrackPoints"):
                    try:
                        raw_pts = aTrack.getTrackPoints()
                        for pt in raw_pts:
                            pts.append((float(pt.X()), float(pt.Y()), float(pt.Z())))
                    except Exception:
                        pass
                elif hasattr(aTrack, "getNumPointsWithMeasurement"):
                    try:
                        for idx_pt in range(aTrack.getNumPointsWithMeasurement()):
                            st = aTrack.getFittedState(idx_pt)
                            p = st.getPos()
                            pts.append((float(p.X()), float(p.Y()), float(p.Z())))
                    except Exception:
                        pass

                # Fallback to start / stop if no intermediate points
                if not pts and hasattr(aTrack, "getStart") and hasattr(aTrack, "getStop"):
                    try:
                        st = aTrack.getStart()
                        sp = aTrack.getStop()
                        pts = [
                            (float(st.X()), float(st.Y()), float(st.Z())),
                            (float(sp.X()), float(sp.Y()), float(sp.Z())),
                        ]
                    except Exception:
                        pass

                # Extrapolate upstream (z_min) and downstream (z_max) matching 2dEventDisplay.py
                pt_up = None
                pt_down = None
                if hasattr(aTrack, "getPointAtZ"):
                    try:
                        p_u = aTrack.getPointAtZ(self.z_min)
                        p_d = aTrack.getPointAtZ(self.z_max)
                        pt_up = (float(p_u.X()), float(p_u.Y()), self.z_min)
                        pt_down = (float(p_d.X()), float(p_d.Y()), self.z_max)
                    except Exception:
                        pass
                elif hasattr(aTrack, "getFittedState"):
                    try:
                        mom = aTrack.getFittedState().getMom()
                        pos = aTrack.getFittedState().getPos()
                        if abs(mom.Z()) > 1e-4:
                            lam_u = (self.z_min - pos.Z()) / mom.Z()
                            pt_up = (float(pos.X() + lam_u * mom.X()), float(pos.Y() + lam_u * mom.Y()), self.z_min)
                            lam_d = (self.z_max - pos.Z()) / mom.Z()
                            pt_down = (float(pos.X() + lam_d * mom.X()), float(pos.Y() + lam_d * mom.Y()), self.z_max)
                    except Exception:
                        pass

                all_pts = []
                if pt_up:
                    all_pts.append(pt_up)
                all_pts.extend(pts)
                if pt_down:
                    all_pts.append(pt_down)
                all_pts.sort(key=lambda p: p[2])

                if len(all_pts) >= 2:
                    line_xz = ROOT.TPolyLine()
                    line_yz = ROOT.TPolyLine()
                    for idx, pt in enumerate(all_pts):
                        line_xz.SetPoint(idx, pt[2], pt[0])
                        line_yz.SetPoint(idx, pt[2], pt[1])

                    for l in [line_xz, line_yz]:
                        l.SetLineColor(track_color)
                        l.SetLineWidth(2)
                        l.SetLineStyle(1)

                    pad_xz.cd()
                    line_xz.Draw("same")
                    pad_yz.cd()
                    line_yz.Draw("same")
                    reco_track_objs.extend([line_xz, line_yz])

        # 5. Draw Official SND@LHC Logo and Run/Event info subpads
        logo_objs_1 = self._draw_logo_and_info(pad_xz, 1, run_id, ev_id)
        logo_objs_2 = self._draw_logo_and_info(pad_yz, 2, run_id, ev_id)

        # 6. Draw Density and QDC Color Scale Legend (Bottom of XZ pad matching 2dEventDisplay.py)
        legend_objs_1 = []
        legend_objs_2 = []
        if self.color_by_qdc_and_density and self.mufi_color_mode in ("split", "qdc", "none"):
            legend_objs_1 = self._draw_density_and_qdc_legend(pad_xz, show_qdc=self.mufi_color_mode != "none")
        if self.mufi_color_mode in ("split", "time"):
            # below the detector in the y-z view, where the x-z density / QDC legend does not reach
            legend_objs_2 = self._draw_time_legend(pad_yz, all_hits=self.mufi_color_mode == "time")

        pave_info = None
        leg = None
        truth_leg_markers = []
        if show_mc_truth and truth is not None and tracks is not None:
            # 7. Physics Truth Kinematic Summary Table (XZ Upper Left Area)
            pad_xz.cd()
            pave_info = ROOT.TPaveText(0.10, 0.70, 0.52, 0.92, "NDC")
            pave_info.SetBorderSize(1)
            pave_info.SetFillColor(ROOT.kWhite)
            pave_info.SetTextAlign(12)
            pave_info.SetTextFont(42)
            pave_info.SetTextSize(0.028)

            # Dynamic topology classification
            has_cand = truth.get("has_candidate", False) or (truth["charm_pdg"] != 0 and truth["mu2_p"] > 0)
            has_charm = truth.get("has_charm", False) or truth["charm_pdg"] != 0
            is_numu = truth.get("is_numu_cc", False) or (truth.get("is_cc", False) and truth["mu1_p"] > 0)
            is_anti_numu = truth.get("is_anti_numu_cc", False)
            nu_prefix = "#bar{#nu}_{#mu}" if is_anti_numu else "#nu_{#mu}"

            if truth.get("is_particle_gun"):
                topo_tag = "Particle Gun (#mu^{+}#mu^{-})"
            elif truth.get("is_muon_sim"):
                mu_name = "#mu^{-}" if truth.get("nu_pdg") == 13 else "#mu^{+}"
                topo_tag = f"Muon Background ({mu_name})"
            elif not truth.get("is_neutrino", True) and truth.get("nu_pdg", 0) != 0:
                p_name = PDG_NAMES.get(truth.get("nu_pdg", 0), f"PDG {truth.get('nu_pdg', 0)}")
                topo_tag = f"Incoming {p_name}"
            elif has_cand:
                topo_tag = f"{nu_prefix} CC Dimuon + Charm"
            elif has_charm:
                topo_tag = f"{nu_prefix} CC + Charm Hadron"
            elif is_numu or is_anti_numu:
                topo_tag = f"{nu_prefix} CC Interaction"
            elif truth.get("is_cc", False):
                topo_tag = "#nu CC Interaction"
            else:
                topo_tag = "Neutral Current (NC) Interaction"

            vtx = tracks.get("vtx", (0.0, 0.0, -9999.0))
            pave_info.AddText(f"#bf{{SND@LHC Simulation}}  {topo_tag}")

            if truth.get("is_particle_gun"):
                pave_info.AddText(f"Origin Vertex: ({vtx[0]:.1f}, {vtx[1]:.1f}, {vtx[2]:.1f}) cm  |  #theta_{{12}} = {truth.get('dimuon_opening_angle_mrad', 0.0):.1f} mrad")
                pave_info.AddText(f"#mu_{{1}} (Track 0, Blue): p = {truth['mu1_p']:.1f} GeV/c")
                pave_info.AddText(f"#mu_{{2}} (Track 1, Red): p = {truth['mu2_p']:.1f} GeV/c  |  M_{{#mu#mu}} = {truth['dimuon_mass']:.2f} GeV/c^{{2}}")
            elif not truth.get("is_neutrino", True) and truth.get("nu_pdg", 0) != 0:
                mu_name = "#mu" if truth.get("is_muon_sim") else PDG_NAMES.get(truth.get("nu_pdg", 0), "Particle")
                pave_info.AddText(f"p_{{{mu_name}}} = {truth['nu_e']:.1f} GeV/c  |  Entry: ({vtx[0]:.1f}, {vtx[1]:.1f}, {vtx[2]:.1f}) cm")
                if truth["mu1_p"] > 0:
                    pave_info.AddText(f"#mu_{{1}}: p = {truth['mu1_p']:.1f} GeV/c")
                if truth["mu2_p"] > 0:
                    pave_info.AddText(f"#mu_{{2}}: p = {truth['mu2_p']:.1f} GeV/c  |  M_{{#mu#mu}} = {truth['dimuon_mass']:.2f} GeV/c^{{2}}")
            else:
                pave_info.AddText(f"E_{{#nu}} = {truth['nu_e']:.1f} GeV  |  Vertex: ({vtx[0]:.1f}, {vtx[1]:.1f}, {vtx[2]:.1f}) cm")

                if truth["mu1_p"] > 0:
                    pave_info.AddText(f"#mu_{{1}} (Primary Lepton): p = {truth['mu1_p']:.1f} GeV/c")
                else:
                    pave_info.AddText("Outgoing Lepton: None (NC / Hadron Shower)")

                if truth["charm_pdg"] != 0:
                    charm_name = PDG_NAMES.get(truth["charm_pdg"], f"PDG {truth['charm_pdg']}")
                    pave_info.AddText(f"Charm Hadron: #bf{{{charm_name}}}  |  Flight L_{{3D}} = {truth['decay_length_3d']:.2f} cm")

                if truth["mu2_p"] > 0:
                    inter_chain = tracks.get("intermediate_chain", [])
                    if inter_chain:
                        parent_pdg = inter_chain[-1]["pdg"]
                        _, parent_name, _, _ = get_particle_style(parent_pdg)
                        pave_info.AddText(f"#mu_{{2}} (via {parent_name}): p = {truth['mu2_p']:.1f} GeV/c  |  M_{{#mu#mu}} = {truth['dimuon_mass']:.2f} GeV/c^{{2}}")
                    else:
                        pave_info.AddText(f"#mu_{{2}} (Charm Decay): p = {truth['mu2_p']:.1f} GeV/c  |  M_{{#mu#mu}} = {truth['dimuon_mass']:.2f} GeV/c^{{2}}")


            pave_info.Draw("same")

            # Track & Topology Legend (XZ Upper Right Area)
            seen_species_legend = set()
            intermediate_leg_lines = []
            for item in tracks.get("intermediate_chain", []):
                pts = item["pts"]
                if len(pts) >= 2 and (pts[0] != pts[-1]):
                    pdg = item["pdg"]
                    species_key, display_name, line_style, line_color = get_particle_style(pdg)
                    if species_key not in seen_species_legend:
                        d_inter = ROOT.TLine()
                        d_inter.SetLineColor(line_color)
                        d_inter.SetLineWidth(2)
                        d_inter.SetLineStyle(line_style)
                        intermediate_leg_lines.append((d_inter, f"{display_name} (Intermediate)"))
                        seen_species_legend.add(species_key)
                        truth_leg_markers.append(d_inter)

            has_idec = False
            cdec_pt = tracks.get("charm_decay")
            for dec_pt in intermediate_decay_vertices:
                if cdec_pt is None or ((dec_pt[0] - cdec_pt[0])**2 + (dec_pt[1] - cdec_pt[1])**2 + (dec_pt[2] - cdec_pt[2])**2) > 0.01:
                    has_idec = True
                    break

            total_leg_entries = (
                (1 if tracks.get("mu1") is not None and len(tracks["mu1"]) > 1 else 0)
                + (1 if tracks.get("charm") is not None and len(tracks["charm"]) > 1 else 0)
                + len(intermediate_leg_lines)
                + (1 if tracks.get("mu2") is not None and len(tracks["mu2"]) > 1 else 0)
                + (1 if tracks.get("ds_muons") else 0)
                + (1 if tracks.get("ds_hadrons") else 0)
                + (1 if vtx[2] > -9000.0 else 0)
                + (1 if tracks.get("charm_decay") is not None else 0)
                + (1 if has_idec else 0)
                + (1 if reco_track_objs else 0)
            )
            entry_height = 0.029
            y_top = 0.92
            y_bottom = max(0.48, y_top - total_leg_entries * entry_height)

            leg = ROOT.TLegend(0.66, y_bottom, 0.96, y_top)
            leg.SetBorderSize(1)
            leg.SetFillColor(ROOT.kWhite)
            leg.SetTextFont(42)
            leg.SetTextSize(0.026)

            d_mu1 = ROOT.TLine()
            d_mu1.SetLineColor(ROOT.kBlue)
            d_mu1.SetLineWidth(2)

            d_charm = ROOT.TLine()
            d_charm.SetLineColor(ROOT.kGreen + 2)
            d_charm.SetLineWidth(3)
            d_charm.SetLineStyle(2)

            d_mu2 = ROOT.TLine()
            d_mu2.SetLineColor(ROOT.kRed)
            d_mu2.SetLineWidth(2)

            d_vtx = ROOT.TMarker(0, 0, 29)
            d_vtx.SetMarkerColor(ROOT.kMagenta + 2)
            d_vtx.SetMarkerSize(1.6)

            d_dec = ROOT.TMarker(0, 0, 34)
            d_dec.SetMarkerColor(ROOT.kOrange + 2)
            d_dec.SetMarkerSize(1.4)

            d_idec = ROOT.TMarker(0, 0, 34)
            d_idec.SetMarkerColor(ROOT.kOrange + 7)
            d_idec.SetMarkerSize(1.3)

            if tracks.get("mu1") is not None and len(tracks["mu1"]) > 1:
                leg.AddEntry(d_mu1, "#mu_{1} (Prompt Muon)", "l")
            if tracks.get("charm") is not None and len(tracks["charm"]) > 1:
                leg.AddEntry(d_charm, "Charm Hadron Flight", "l")
            for d_inter, leg_label in intermediate_leg_lines:
                leg.AddEntry(d_inter, leg_label, "l")
            if tracks.get("mu2") is not None and len(tracks["mu2"]) > 1:
                leg.AddEntry(d_mu2, "#mu_{2} (Secondary Muon)", "l")
            d_dsmu = ROOT.TLine()
            d_dsmu.SetLineColor(DS_MUON_COLOR)
            d_dsmu.SetLineWidth(2)
            d_dshad = ROOT.TLine()
            d_dshad.SetLineColor(DS_HADRON_COLOR)
            d_dshad.SetLineWidth(2)
            d_dshad.SetLineStyle(7)
            truth_leg_markers.extend([d_dsmu, d_dshad])
            if tracks.get("ds_muons"):
                leg.AddEntry(d_dsmu, f"Non-charm #mu in DS ({len(tracks['ds_muons'])})", "l")
            if tracks.get("ds_hadrons"):
                names = sorted({get_particle_style(it["pdg"])[1] for it in tracks["ds_hadrons"]})
                leg.AddEntry(d_dshad, f"{', '.join(names)} crossing full DS ({len(tracks['ds_hadrons'])})", "l")
            if vtx[2] > -9000.0:
                leg.AddEntry(d_vtx, "Primary Interaction Vertex", "p")
            if tracks.get("charm_decay") is not None:
                leg.AddEntry(d_dec, "Charm Decay Vertex", "p")
            if has_idec:
                leg.AddEntry(d_idec, "Intermediate Decay Vertex", "p")
            if reco_track_objs:
                d_reco = ROOT.TLine()
                d_reco.SetLineColor(ROOT.kGray + 2)
                d_reco.SetLineWidth(2)
                leg.AddEntry(d_reco, "Reconstructed Track", "l")
                truth_leg_markers.append(d_reco)
            leg.Draw("same")
            truth_leg_markers.extend([d_mu1, d_charm, d_mu2, d_vtx, d_dec, d_idec])

        # Standalone Reconstructed Tracks Legend in Real Data mode
        if draw_reco_tracks and reco_track_objs and not show_mc_truth:
            pad_xz.cd()
            reco_leg = ROOT.TLegend(0.68, 0.78, 0.96, 0.92)
            reco_leg.SetBorderSize(1)
            reco_leg.SetFillColor(ROOT.kWhite)
            reco_leg.SetTextFont(42)
            reco_leg.SetTextSize(0.027)
            d_reco_leg = ROOT.TLine()
            d_reco_leg.SetLineColor(ROOT.kGray + 2)
            d_reco_leg.SetLineWidth(2)
            reco_leg.AddEntry(d_reco_leg, f"Reco Tracks ({len(reco_track_objs)//2})", "l")
            reco_leg.Draw("same")
            reco_track_objs.extend([reco_leg, d_reco_leg])

        # Keep Python object references alive on canvas to prevent GC
        canvas._keep_alive = [hist_xz, hist_yz]
        if pave_info is not None:
            canvas._keep_alive.append(pave_info)
        if leg is not None:
            canvas._keep_alive.append(leg)
        canvas._keep_alive.extend(truth_leg_markers)
        canvas._keep_alive.extend(scifi_markers)
        canvas._keep_alive.extend(filled_bars)
        canvas._keep_alive.extend(track_objs)
        canvas._keep_alive.extend(reco_track_objs)
        canvas._keep_alive.extend(logo_objs_1)
        canvas._keep_alive.extend(logo_objs_2)
        canvas._keep_alive.extend(legend_objs_1)
        canvas._keep_alive.extend(legend_objs_2)

        # Keep DefinedColors(1) so ROOT streaming captures custom colors
        ROOT.TColor.DefinedColors(1)

        canvas.Update()
        return canvas

    def save_to_root(
        self,
        tfile: ROOT.TFile,
        tree,
        event_idx: int = 0,
        name: str = None,
        subdir: str = "eventdisplay",
        show_mc_truth: bool = False,
        draw_reco_tracks: bool = False,
    ):
        """
        Generates and saves the TCanvas into the given ROOT TFile under subdir.
        """
        if name is None:
            name = f"event_{event_idx}"

        cur_dir = tfile.GetDirectory(subdir)
        if not cur_dir:
            cur_dir = tfile.mkdir(subdir)
        cur_dir.cd()

        canvas = self.draw_event(
            tree,
            event_idx,
            canvas_name=name,
            canvas_title=f"Event {event_idx}",
            show_mc_truth=show_mc_truth,
            draw_reco_tracks=draw_reco_tracks,
        )
        ROOT.TColor.DefinedColors(1)
        canvas.Write(name)
        return canvas

    def save_to_image(
        self,
        tree,
        event_idx: int = 0,
        output_path: str = "event_display.png",
        show_mc_truth: bool = False,
        draw_reco_tracks: bool = False,
    ):
        """
        Renders the event display and saves it to an image (PNG, PDF, SVG).
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        canvas = self.draw_event(
            tree,
            event_idx,
            show_mc_truth=show_mc_truth,
            draw_reco_tracks=draw_reco_tracks,
        )
        canvas.Print(output_path)
        return output_path
