"""
MuFilter Minimum Photoelectron & Optical Transport Calculation
-------------------------------------------------------------
Functions and encapsulation class to evaluate optical transmission factors,
digitized photoelectron yields, TOFPET2C front-end ASIC discriminator triggers,
and effective bar turn-on thresholds for SND@LHC MuFilter and Veto bars:

- get_fcone: Fraction of light entering the acceptance cone (gel vs dry air-gap)
- get_Satt: Distance-dependent light attenuation with optional mirror reflection
- get_ffresnel: Fresnel transmission coefficient at SiPM optical interface
- get_farea: Geometric area coverage fraction (SiPM area / Bar end-cap area)
- get_sipm_pe: Photoelectrons from a single MCPoint in a single SiPM
- group_mcpoints_by_bar: Digitization clustering matching official DigiTaskSND
- get_sipm_pes: Returns an array of photoelectrons for each SiPM on a bar
- SiPM (sipm.py): the SiPM (area, PDE, gain, crosstalk, C_T, tau_rec); MinPE(sipm=...)
- TOFPET (tofpet.py): the TOFPET2c front end (input stage, discriminators, trigger logic, QDC); MinPE(tofpet=...)
- tofpet2_lsb_mv: datasheet DAC step size (mV / DAC count), kept for compatibility (tofpet.datasheet_step_mv)
- eval_sipm_triggers: Evaluates T1/T2 discriminator crossings & hit qualification
- get_lowest_trigger_threshold: Determines the minimum energy and p.e. to trigger a bar
"""

from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

try:                                    # imported as scripts.qdc_calib.min_pe
    from .tofpet import TOFPET, datasheet_step_mv
    from .sipm import SiPM
except ImportError:                     # imported as min_pe with scripts/qdc_calib on sys.path
    from tofpet import TOFPET, datasheet_step_mv
    from sipm import SiPM

# Parameter sources: Eljen EJ-200 Scintillator Datasheet
RISE_TIME_NS: float = 0.9
DECAY_TIME_NS: float = 2.1
LIGHT_YIELD: float = 10000.0

# Parameter sources: HCAL_calibration.pdf Section 2.1
PROP_SPEED_CM_NS: float = 13.9              # legacy single speed for all bars (MinPE(light_speed=13.9) reproduces it)
# Effective light propagation speed per subsystem (1 Veto, 2 US, 3 DS) [cm/ns], default of MinPE(light_speed=None):
# the light-weighted MEAN arrival delay of a light path of length s is s / v (arrival_model "single": every photon;
# "transport": the direction spread keeps its shape, its mean is set to s / v at every s).
LIGHT_SPEED_CM_NS: Dict[int, float] = {1: 13.7, 2: 14.75, 3: 14.75}
ATTENUATION_COEFF: float = 0.00426          # legacy single-exponential S_att (attenuation_model="legacy")
MIRROR_REFLECTIVITY: float = 0.88           # bottom mirror of Veto plane 2 (aluminized Mylar); legacy model: all mirrors

# Light transport (attenuation_model="transport", default). Far-field fit of TI18 2022 muon data (run 5408, d >= 20 cm
# from the SiPM) with lambda_EJ200 fixed and no near-SiPM component: scripts/light_att/satt_twostep.py (step 1),
# notebooks/pars/reflectivity_mylar.ipynb. The extra light within ~10 cm of the read-out end (<= 1 % of the light of a
# bar, end-class dependent) is deliberately not modelled.
# Light guided by total internal reflection in a bar of section w x t, going a distance d along the axis in
# direction u = (u_a, u_w, u_t), travels d/u_a in the bulk and makes d (|u_w|/w + |u_t|/t)/u_a wall reflections:
#     T(d; u) = exp(-d / (u_a lambda)) * R_wall^(d (|u_w|/w + |u_t|/t) / u_a)
#     S_att(d) = < T(d; u; lambda_EJ200) >  over the accepted directions
# normalised to S_att(0) = 1 (the accepted fraction itself is f_cone). Accepted: u_a > 0.776 (air gap),
# u_a > 0.451 (gel). A gel end whose far end is an air gap also collects the light that the far end reflects
# by total internal reflection (0.451 < u_a < 0.776), over 2L - d. A single-ended bar adds R_end * S_att(2L - d).
LAMBDA_EJ200_CM: float = 380.0              # Eljen EJ-200 datasheet, bulk light attenuation length
# The R_wall values are effective (degenerate with lambda; air- and gel-coupled ends prefer different values; bars differ
# by about +- 0.001): they reproduce the measured light against distance to about +- 2 %, not a surface property.
R_WALL_US: float = 0.99533                  # +- 0.00009 (stat), fitted with R_far = 0.0885 (satt_global.py); refit with 0.091 pending
R_WALL_DS: float = 0.99879                  # +- 0.00003 (stat), fitted with R_far = 0.0885 (satt_global.py); refit with 0.091 pending
R_WALL_VETO: float = 0.99533                # same 6x1 cm US section
R_END_DS: float = 0.670                     # +- 0.010 (stat), bottom Mylar of DS vertical bars (satt_global.py)
GEL_CONTACT_FRACTION: float = 0.06          # 1sigma 0.04-0.08: effective optical contact of gel ends (reflectivity_mylar.ipynb sec. 6)
N_SCINT: float = 1.58
N_GEL: float = 1.41

# Physics justification: Collective pulse peak factor accounting for convolution of
# 0.9 ns rise + 2.1 ns decay scintillation emission with TOFPET2 front-end TIA pulse response
PEAK_PULSE_FACTOR: float = 0.4530


def katz_penfold_r_prac_mm(e_mev: Union[float, np.ndarray], rho: float = 1.023) -> Union[float, np.ndarray]:
    """
    Continuous practical path length R_prac in mm from Katz-Penfold empirical relation:
    R_prac [g/cm^2] = 0.412 * E_e^(1.265 - 0.0954 * ln(E_e))
    """
    is_scalar = np.isscalar(e_mev) or isinstance(e_mev, (float, int))
    e = np.maximum(np.asarray(e_mev, dtype=np.float64), 1e-4)
    n = 1.265 - 0.0954 * np.log(e)
    r_g = 0.412 * (e ** n)
    r_mm = (r_g / rho) * 10.0
    return float(r_mm) if is_scalar else r_mm


# Physics justification: Timescale of intrinsic scintillation pulse (0.9 ns rise + 2.1 ns decay convolved with TIA front-end)
TAU_PULSE_NS: float = 2.8

# Physics justification: Optical acceptance cone fractions from Snell's law and total internal reflection
# Dry air-gap coupling (n_scint=1.58, n_air=1.0):
F_CONE_AIR: float = 0.1129
# Gel coupling for short bars (Veto 0&1, 42 cm): direct critical angle cone:
F_CONE_GEL_SHORT: float = 0.2744
# Gel coupling for long bars (US, 82.5 cm): side-wall-TIR-guided cone (u_a > 0.451 and |u_w|, |u_t| < 0.774):
F_CONE_GEL_LONG: float = 0.2318
F_CONE_GEL: float = 0.2318

# Physics justification: Fresnel transmission across the bar end face (plastic n = 1.58 -> air 1.00 / gel 1.41).
# Unpolarised Fresnel T = 1 - (R_s + R_p)/2, averaged over the acceptance cone (u_a uniform for isotropic emission) and
# weighted by the transport survival exp(-k d) at mid-bar: air cone (u_a > 0.774) 0.893 (plain average 0.891);
# gel long-bar cone (u_a > 0.451, |u_w|, |u_t| < 0.774) 0.980 (plain 0.977). Varies < 0.6 % along the bar.
# Bar face only: the air -> SiPM window loss is left in the PDE convention (option A).
# Derivation: https://claude.ai/artifact/P9nqiE2E6ag8FrnXf7mk8u
F_FRESNEL_GEL: float = 0.980
F_FRESNEL_AIR: float = 0.893
# Far-end Fresnel echo on air-coupled far ends: the same R(u_a), but weighted by the light that returns over 2L - d,
# <T R exp(-k(2L-d))> / <T exp(-k(2L-d))> = 0.089-0.094 (US/DS). Not 1 - F_FRESNEL_AIR (= 0.107).
R_FAR_AIR: float = 0.091

# SiPM parameters: class SiPM in sipm.py, one instance per MinPE (MinPE.sipm). Hamamatsu S14160-6050HS, 2000 pF.
# MinPE default for TI18: SiPM.ti18_2022() (measured Vover 1.65 V: gain 1.53e6, crosstalk 3 %, PDE 37.5 %); for the
# H8 testbeam 2023 SiPM.tb_2023() (Vover 1.68 V from the muon signal against TI18, tofpet.ipynb sec. 7c).
# The module constants below are the datasheet point (= the values before the SiPM class), kept unchanged for the scripts
# that import them (k-factor generation); MinPE itself uses self.sipm.
_DEFAULT_SIPM: SiPM = SiPM.s14160_6050hs()
SIPM_AREA: float = _DEFAULT_SIPM.area_cm2
SIPM_PDE: float = _DEFAULT_SIPM.pde
SIPM_GAIN: float = _DEFAULT_SIPM.gain
SIPM_CROSSTALK: float = _DEFAULT_SIPM.crosstalk
DEFAULT_I_1PE_UA: float = 5.0               # legacy pulse model only (electronics_model=False): assumed 1-p.e. peak [uA]

# SiPM + TOFPET2 input-stage response h(t) to one fired cell (electronics_model=True):
#   h(t) = (e^{-t/tau_rec} - e^{-t/tau_in}) / (tau_rec - tau_in)            (unit area)
#   tau_in  = R_in * C_T : input-node pole, TOFPET.r_in_ohm (26 ohm at the default fe_ib1 = 59) x SiPM.c_t_pf
#             (2000 pF for S14160-6050HS) = 52 ns (40-64 ns for R_in = 20-32 ohm).
#   tau_rec = R_q (C_d + C_q) : cell recovery. Not in the datasheet; fixed from the single-p.e. amplitude
#             measured with TOFPET2 and the same 50 um cell type (S13361-3050, C_T = 320 pF, 3.5 V
#             overvoltage): 27 mV at G_T = 3000 Ohm = 9.0 uA (TOFPET2 characterization paper, sec. 3.1),
#             Q = e * 1.7e6 * 3.5/3 = 0.318 pC  ->  tau_rec = 21 ns with tau_in = 6.4 ns.
# Single-p.e. peak current, S14160-6050HS datasheet gain at tau_in = 52 ns (incl. 2.1 ns scintillation, 7 % crosstalk): see
# MinPE._effective_1pe_current_ua.
C_SIPM_PF: float = _DEFAULT_SIPM.c_t_pf
TAU_REC_NS: float = _DEFAULT_SIPM.tau_rec_ns

# QDC count -> photoelectron conversion (MIP calibration, generate_*reduction_factors.py):
#   Q_IN [pC] = QDC * QDC_LSB_PC / G_Q   (PETsys TOFPET 2C datasheet rev 18: p. 5 spec table,
#             3.6 pC binning "for GQ1 * GQ2 = 1.0"; p. 19 eq. 2-4, Q_IN = (q_fine - ...) / G_Q).
#   sndsw ConvRawData.comb_calibration stores the pedestal-subtracted q_fine with GQDC = 1.0,
#   i.e. it does not divide by G_Q. MuFilter DAQ channels.csv: g_q = 2_50 at TI18 (all daq-configurations
#   2022-2024), g_q = 3_65 in the October H8 testbeam (TB_october_H8 channels.csv); H8 2023 not found.
#   Q_1pe [pC] = e * M / (1 - p_ct): mean charge per primary photoelectron including the
#   crosstalk cascade, consistent with a PDE that excludes crosstalk.
E_CHARGE_C: float = 1.602176634e-19
QDC_LSB_PC: float = 3.60
DEFAULT_G_Q: float = 3.65
Q_1PE_PC: float = _DEFAULT_SIPM.q_1pe_pc


def qdc_to_pe(g_q: float = DEFAULT_G_Q) -> float:
    """Photoelectrons per (pedestal-subtracted) QDC count at integrator gain g_q (scale only, see QDC_ZERO_OFFSET_PC)."""
    return (QDC_LSB_PC / g_q) / Q_1PE_PC


# QDC zero offset: a recorded QDC of 0 still carries charge, Q_true = QDC + q_off.
# Source: time walk of the US large SiPMs against the DS track time (TI18 run 6640, fit_tw_cscint.py), fitted with
# leading-edge crossings of the light-transport + SiPM/TOFPET2 pulse model (tw_threshold_model.py): without an offset
# the walk shape is off by 0.15-0.3 ns rms; with it, 0.01 ns. At the crossing with the DAQ chain (30/10 settings),
# q_off = 3.4 (gel ends) - 4.1 (air ends) QDC at g_q = 2.50, tau_in = 10-13 ns; degenerate with the pulse time constant tau_in
# (3.1-6.0 QDC for tau_in = 50-1 ns). Consistent with the data: the lowest recorded QDC (0.01 % quantile) is -2.3,
# vs Q_thr - q_off = -2.2 to -2.8 expected. Stored as charge at the ASIC input, assuming the offset is a charge
# offset (i.e. scales with g_q in QDC counts); not measured for the testbeam gains. Tension: photostatistics of
# neighbouring SiPMs (analyze_threshold_edges.py) allow at most 0.7 (2022) - 1.9 (2023) QDC. Not used in the
# reduction factors yet.
QDC_ZERO_OFFSET_PC: float = 3.7 * QDC_LSB_PC / 2.50          # 3.7 QDC counts at g_q = 2.50 -> 5.33 pC


def qdc_zero_offset(g_q: float = DEFAULT_G_Q, offset_pc: float = QDC_ZERO_OFFSET_PC) -> float:
    """QDC zero offset in QDC counts at integrator gain g_q."""
    return offset_pc * g_q / QDC_LSB_PC


def qdc_to_charge_pe(qdc: Union[float, np.ndarray], g_q: float = DEFAULT_G_Q,
                     offset_pc: float = QDC_ZERO_OFFSET_PC) -> Union[float, np.ndarray]:
    """Charge in p.e. of a recorded QDC value, including the zero offset: (QDC + q_off) x p.e. per QDC."""
    return (np.asarray(qdc, dtype=np.float64) + qdc_zero_offset(g_q, offset_pc)) * qdc_to_pe(g_q)


# TOFPET2 QDC integrator saturation ceiling measured in-situ in TI18 US (run 5408).
TOFPET_QDC_SAT_QDC: float = 185.0


def apply_tofpet_qdc_response(
    qdc_lin: Union[float, np.ndarray],
    q_sat: Optional[float] = TOFPET_QDC_SAT_QDC,
    q_floor: Optional[float] = -0.5,
) -> Union[float, np.ndarray]:
    """Apply TOFPET2 QDC threshold floor and high-QDC integrator saturation to linear QDC."""
    q = np.asarray(qdc_lin, dtype=np.float64)
    if q_floor is not None:
        q = np.maximum(q, float(q_floor))
    if q_sat is not None and q_sat > 0:
        qs = float(q_sat)
        q = np.where(q > 0.0, qs * (1.0 - np.exp(-q / qs)), q)
    return float(q) if np.ndim(qdc_lin) == 0 else q


def invert_tofpet_qdc_saturation(
    qdc_rec: Union[float, np.ndarray],
    q_sat: Optional[float] = TOFPET_QDC_SAT_QDC,
) -> Union[float, np.ndarray]:
    """Linear QDC of a recorded QDC value: inverse of the ceiling of apply_tofpet_qdc_response,
    q_lin = -q_sat ln(1 - q / q_sat) for q > 0 (q >= q_sat is clipped to 0.999 q_sat); q <= 0 unchanged."""
    q = np.asarray(qdc_rec, dtype=np.float64)
    if q_sat is not None and q_sat > 0:
        qs = float(q_sat)
        qc = np.clip(q, None, 0.999 * qs)
        q = np.where(q > 0.0, -qs * np.log1p(-qc / qs), q)
    return float(q) if np.ndim(qdc_rec) == 0 else q


def charge_pe_to_qdc(n_pe: Union[float, np.ndarray], g_q: float = DEFAULT_G_Q,
                     offset_pc: float = QDC_ZERO_OFFSET_PC) -> Union[float, np.ndarray]:
    """Recorded QDC of a charge of n_pe p.e.: n_pe / (p.e. per QDC) - q_off. Small charges give negative QDC."""
    return np.asarray(n_pe, dtype=np.float64) / qdc_to_pe(g_q) - qdc_zero_offset(g_q, offset_pc)

# Parameter source: Legacy pure Birks' quenching parameter for PVT (Chou 1952, Craun & Smith 1970);
# kept for quenching_model="legacy" and external scripts that import KB_BIRKS.
KB_BIRKS: float = 0.0126

# Parameter source: Birks-Onsager quenching model for EJ-200 (Lega et al., NIM A 1079 (2025) 170612, Eq. 1-2, Fig. 4):
#   L_B(dE/dx) = eta_H + (1 - eta_H) / (1 + B * (1 - eta_H) * dE/dx)
#   L_O(dE/dx) = 1 - eta_eh * exp(-(dE/dx) / (dE/dx)_0)
# Normalized to MIP (dE/dx = 2.0 MeV/cm) so LIGHT_YIELD = 10000 ph/MeV remains the MIP scintillation yield.
BIRKS_ONSAGER_INV_B_MEV_CM: float = 12.0   # 1/B = 12.0 +- 1.3 MeV/cm
BIRKS_ONSAGER_B_CM_MEV: float = 1.0 / BIRKS_ONSAGER_INV_B_MEV_CM
BIRKS_ONSAGER_ETA_H: float = 0.0           # consistent with zero, fixed at 0
BIRKS_ONSAGER_ETA_EH: float = 0.853        # 0.853 +- 0.014
BIRKS_ONSAGER_DEDX0_MEV_CM: float = 134.0  # 134 +- 6 MeV/cm
BIRKS_ONSAGER_MIP_DEDX_MEV_CM: float = 2.0


def _birks_raw(
    dedx: Union[float, np.ndarray],
    b_cm_mev: float = BIRKS_ONSAGER_B_CM_MEV,
    eta_h: float = BIRKS_ONSAGER_ETA_H,
) -> Union[float, np.ndarray]:
    """Unnormalized Birks luminous efficiency L_B (Lega et al. 2025, Eq. 1)."""
    is_scalar = np.isscalar(dedx) or isinstance(dedx, (float, int))
    d = np.maximum(np.asarray(dedx, dtype=np.float64), 0.0)
    val = eta_h + (1.0 - eta_h) / (1.0 + b_cm_mev * (1.0 - eta_h) * d)
    return float(val) if is_scalar else val


def _onsager_raw(
    dedx: Union[float, np.ndarray],
    eta_eh: float = BIRKS_ONSAGER_ETA_EH,
    dedx0_mev_cm: float = BIRKS_ONSAGER_DEDX0_MEV_CM,
) -> Union[float, np.ndarray]:
    """Unnormalized Onsager luminous efficiency L_O (Lega et al. 2025, Eq. 2)."""
    is_scalar = np.isscalar(dedx) or isinstance(dedx, (float, int))
    d = np.maximum(np.asarray(dedx, dtype=np.float64), 0.0)
    val = 1.0 - eta_eh * np.exp(-d / dedx0_mev_cm)
    return float(val) if is_scalar else val


BIRKS_MIP_NORM: float = float(_birks_raw(BIRKS_ONSAGER_MIP_DEDX_MEV_CM))
ONSAGER_MIP_NORM: float = float(_onsager_raw(BIRKS_ONSAGER_MIP_DEDX_MEV_CM))
BIRKS_ONSAGER_MIP_NORM: float = BIRKS_MIP_NORM * ONSAGER_MIP_NORM


def birks_factor(
    dedx_mev_cm: Union[float, np.ndarray],
    normalize_to_mip: bool = True,
) -> Union[float, np.ndarray]:
    """
    EJ-200 Birks quenching factor L_B (Lega et al., NIM A 1079 (2025) 170612, Eq. 1).
    By default normalized to MIP (dE/dx = 2.0 MeV/cm) so factor(2.0) == 1.0.
    """
    raw = _birks_raw(dedx_mev_cm)
    if not normalize_to_mip:
        return raw
    return float(raw / BIRKS_MIP_NORM) if np.isscalar(raw) else raw / BIRKS_MIP_NORM


def onsager_factor(
    dedx_mev_cm: Union[float, np.ndarray],
    normalize_to_mip: bool = True,
) -> Union[float, np.ndarray]:
    """
    EJ-200 Onsager quenching factor L_O (Lega et al., NIM A 1079 (2025) 170612, Eq. 2).
    By default normalized to MIP (dE/dx = 2.0 MeV/cm) so factor(2.0) == 1.0.
    """
    raw = _onsager_raw(dedx_mev_cm)
    if not normalize_to_mip:
        return raw
    return float(raw / ONSAGER_MIP_NORM) if np.isscalar(raw) else raw / ONSAGER_MIP_NORM


def birks_onsager_factor(
    dedx_mev_cm: Union[float, np.ndarray],
    normalize_to_mip: bool = True,
) -> Union[float, np.ndarray]:
    """
    Combined EJ-200 Birks-Onsager quenching factor L_B * L_O (Lega et al., NIM A 1079 (2025) 170612).
    By default normalized to MIP (dE/dx = 2.0 MeV/cm) so factor(2.0) == 1.0.
    """
    return birks_factor(dedx_mev_cm, normalize_to_mip=normalize_to_mip) * onsager_factor(
        dedx_mev_cm, normalize_to_mip=normalize_to_mip
    )

# Parameter source: PDG rest masses [GeV/c^2] for kinetic energy reconstruction from momentum
PDG_MASS_GEV: Dict[int, float] = {
    11: 0.000510999,
    13: 0.105658,
    211: 0.139570,
    321: 0.493677,
    2212: 0.938272,
    2112: 0.939565,
}

# Nominal (no geometry interface) left end of horizontal US/DS bars in x [cm]
NOMINAL_X_LEFT_US_DS: float = 3.53
NOMINAL_X_LEFT_VETO: float = 4.5

_NOMINAL_GEOMETRY_WARNED: bool = False

# TOFPET2 front-end parameters (thresholds, DAC steps, gains, trigger logic, QDC gain and offset): class TOFPET in
# tofpet.py, one instance per MinPE (MinPE.tofpet). Default TOFPET.ti18_2022(), or TOFPET.testbeam_h8() for the testbeam.

# Parameter source: SND@LHC Technical Proposal Detector Geometry
# Optional surface layer (off by default; MinPE(surface_layer=(delta_mm, g0))): light from energy deposited close to
# the long faces of a bar is collected with a reduced efficiency
#     g(depth) = 1 - (1 - g0) exp(-depth / delta),   depth = distance below the nearest long face (width or thickness)
# normalised so that a perpendicular MIP crossing the thickness is unchanged (the k-factors are fitted to MIPs).
# The depth profile of a MuFilterPoint is rebuilt from its midpoint and entry momentum (MuFilter::ProcessHits stores
# the mean of the entry and exit positions): see MinPE.point_depths_mm. Exploratory: notebooks/mufi_model_diagnostics.ipynb.
SURFACE_N_SAMPLES: int = 16
SURFACE_DEPTH_EDGES_MM: np.ndarray = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0 + 1e-6])


def surface_factor(depth_mm: Union[float, np.ndarray], delta_mm: float, g0: float) -> Union[float, np.ndarray]:
    """Relative light collection g(depth) = 1 - (1 - g0) exp(-depth / delta) of the surface-layer model."""
    if delta_mm <= 0.0:
        return np.ones_like(np.asarray(depth_mm, dtype=np.float64))
    return 1.0 - (1.0 - g0) * np.exp(-np.asarray(depth_mm, dtype=np.float64) / delta_mm)


def surface_factor_bin_mean(lo_mm: np.ndarray, hi_mm: np.ndarray, delta_mm: float, g0: float) -> np.ndarray:
    """Mean of g over depth bins [lo, hi) (uniform within the bin)."""
    lo, hi = np.asarray(lo_mm, float), np.asarray(hi_mm, float)
    if delta_mm <= 0.0:
        return np.ones_like(lo)
    return 1.0 - (1.0 - g0) * delta_mm * (np.exp(-lo / delta_mm) - np.exp(-hi / delta_mm)) / (hi - lo)


def surface_factor_mip(thickness_mm: float, delta_mm: float, g0: float) -> float:
    """Mean g for a perpendicular MIP crossing a bar of the given thickness (uniform deposit in depth 0 .. t/2)."""
    return float(surface_factor_bin_mean(np.array([0.0]), np.array([thickness_mm / 2.0]), delta_mm, g0)[0])


BAR_DIMS: Dict[str, Tuple[float, float, float]] = {
    "veto_hor": (42.0, 6.0, 1.0),
    "veto_ver": (46.0, 6.0, 1.0),
    "us_hor": (82.525, 6.0, 1.0),
    "ds_hor": (82.525, 1.0, 1.0),
    "ds_ver": (63.525, 1.0, 1.0),
}


_CUT_AIR: float = math.sqrt(1.0 - (1.0 / N_SCINT) ** 2)          # 0.776
_CUT_GEL: float = math.sqrt(1.0 - (N_GEL / N_SCINT) ** 2)          # 0.451
_TRANSPORT_D_GRID: np.ndarray = np.arange(0.0, 200.25, 0.25)
_TRANSPORT_DIRS: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
_TRANSPORT_CACHE: Dict[Tuple[float, ...], Tuple[np.ndarray, float]] = {}


def _guided_directions(n: int = 100_000, seed: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Isotropic directions trapped by total internal reflection on the side walls (|u_w|, |u_t| < 0.776), u_a > 0."""
    global _TRANSPORT_DIRS
    if _TRANSPORT_DIRS is None:
        rng = np.random.default_rng(seed)
        u = rng.normal(size=(int(n * 2.2), 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        uw, ut, ua = np.abs(u[:, 0]), np.abs(u[:, 1]), u[:, 2]
        m = (uw < _CUT_AIR) & (ut < _CUT_AIR) & (ua > 0)
        _TRANSPORT_DIRS = (uw[m][:n], ut[m][:n], ua[m][:n])
    return _TRANSPORT_DIRS


N_GROUP_PVT: float = 1.70                    # group index of PVT near 425 nm: a light pulse travels at c / n_g
ARRIVAL_N_SUB: int = 8                       # equal-light sub-components per light path (arrival_model="transport")
_ARRIVAL_CACHE: Dict[Tuple[float, ...], np.ndarray] = {}


def _arrival_inverse_speeds(w: float, t: float, r_wall: float, lo: float, hi: float) -> np.ndarray:
    """
    Arrival-time spread of the transported light (arrival_model="transport"). For each distance on
    _TRANSPORT_D_GRID: ARRIVAL_N_SUB inverse speeds [ns/cm] along the bar, the light-weighted means of
    1 / (u_a c / n_g) in equal-light quantiles of the accepted directions (lo < u_a <= hi), each direction
    weighted with T(d; u) as in _transport_table. Specular reflections keep u_a, so a photon with direction
    u_a covers the distance d in d n_g / (u_a c).
    """
    key = (w, t, r_wall, lo, hi)
    if key not in _ARRIVAL_CACHE:
        uw, ut, ua = _guided_directions()
        m = (ua > lo) & (ua <= hi)
        uw, ut, ua = uw[m], ut[m], ua[m]
        inv = N_GROUP_PVT / (29.9792458 * ua)
        o = np.argsort(inv)
        inv, uw, ut, ua = inv[o], uw[o], ut[o], ua[o]
        wall = (uw / w + ut / t) / ua * -math.log(r_wall)
        sec = 1.0 / ua
        out = np.empty((_TRANSPORT_D_GRID.size, ARRIVAL_N_SUB))
        edges = np.linspace(0.0, 1.0, ARRIVAL_N_SUB + 1)
        for i, d in enumerate(_TRANSPORT_D_GRID):
            wt = np.exp(-d * (sec / LAMBDA_EJ200_CM + wall))
            cw = np.cumsum(wt) / wt.sum()
            j = np.searchsorted(cw, edges[1:-1])
            for k, (a, b) in enumerate(zip(np.r_[0, j], np.r_[j, inv.size])):
                b = max(b, a + 1)
                out[i, k] = np.average(inv[a:b], weights=wt[a:b])
        _ARRIVAL_CACHE[key] = out
    return _ARRIVAL_CACHE[key]


def _transport_table(w: float, t: float, r_wall: float, lo: float, hi: float) -> Tuple[np.ndarray, float]:
    """
    S(d) on _TRANSPORT_D_GRID for directions lo < u_a <= hi, normalised to S(0) = 1, and the fraction of the
    guided directions in that class: <T(d; u; lambda_EJ200)>.
    """
    key = (w, t, r_wall, lo, hi)
    if key not in _TRANSPORT_CACHE:
        uw, ut, ua = _guided_directions()
        m = (ua > lo) & (ua <= hi)
        sec = 1.0 / ua[m]
        wall = -(uw[m] / w + ut[m] / t) / ua[m] * math.log(r_wall)
        tab = np.empty_like(_TRANSPORT_D_GRID)
        for i0 in range(0, _TRANSPORT_D_GRID.size, 50):
            dg = _TRANSPORT_D_GRID[i0:i0 + 50, None]
            tab[i0:i0 + 50] = np.exp(-dg * (sec / LAMBDA_EJ200_CM + wall)).mean(axis=1)
        _TRANSPORT_CACHE[key] = (tab, float(m.mean()))
    return _TRANSPORT_CACHE[key]


def _interp_table(table: Tuple[np.ndarray, float], d: float) -> float:
    return float(np.interp(d, _TRANSPORT_D_GRID, table[0]))


def tofpet2_lsb_mv(lsb_reg: int, branch: str = "t1") -> float:
    """Datasheet DAC step size (mV / DAC count); see tofpet.datasheet_step_mv. The model uses TOFPET.step_mv."""
    return datasheet_step_mv(lsb_reg, branch)


def _pulse_kernel(
    dt: np.ndarray,
    decay_ns: float = DECAY_TIME_NS,
    rise_ns: float = 0.0,
) -> np.ndarray:
    """Normalized causal pulse waveform peaking at 1.0 for dt >= 0."""
    out = np.zeros_like(dt, dtype=np.float64)
    mask = dt >= 0.0
    if not np.any(mask):
        return out
    t = dt[mask]
    if rise_ns <= 0.0:
        out[mask] = np.exp(-t / decay_ns)
    else:
        if abs(decay_ns - rise_ns) < 1e-6:
            rise_ns = decay_ns * 0.999
        raw = np.exp(-t / decay_ns) - np.exp(-t / rise_ns)
        t_peak = math.log(decay_ns / rise_ns) / (1.0 / rise_ns - 1.0 / decay_ns)
        peak_val = max(math.exp(-t_peak / decay_ns) - math.exp(-t_peak / rise_ns), 1e-12)
        out[mask] = np.clip(raw / peak_val, 0.0, None)
    return out


def read_bar_ends(geofile: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    End points of every Veto / US / DS bar in a geofile: (did[n], A[n,3], B[n,3]) in cm, from
    MuFilter::GetPosition (A = end of SiPM side 0: left / top, B = the other end). Bars that the geometry
    does not hold come back as zeros or invalid paths and are skipped here; MinPE.set_bar_ends also drops
    any whose length disagrees with the nominal bar length (e.g. Veto plane 2 in the 2022 geometry).
    """
    import ROOT
    ROOT.gROOT.SetBatch(True)
    import SndlhcGeo
    old_level = ROOT.gErrorIgnoreLevel
    ROOT.gErrorIgnoreLevel = ROOT.kFatal          # "Path ... not valid" for bars absent in this geometry
    try:
        geo = SndlhcGeo.GeoInterface(geofile)
        mufi = geo.modules["MuFilter"]
        a_v, b_v = ROOT.TVector3(), ROOT.TVector3()
        dids, pa, pb = [], [], []
        layout = [(1, p, range(7)) for p in range(2)] + [(1, 2, range(8))] + \
                 [(2, p, range(10)) for p in range(5)] + [(3, p, range(120)) for p in range(4)]
        for sub, plane, bars in layout:
            for bar in bars:
                did = sub * 10000 + plane * 1000 + bar
                if sub == 3 and plane == 3 and bar < 60:
                    continue                      # DS plane 4 has vertical bars only
                try:
                    mufi.GetPosition(did, a_v, b_v)
                except Exception:
                    continue
                a = (a_v.X(), a_v.Y(), a_v.Z()); b = (b_v.X(), b_v.Y(), b_v.Z())
                if not np.all(np.isfinite(a + b)) or a == b:
                    continue
                dids.append(did); pa.append(a); pb.append(b)
    finally:
        ROOT.gErrorIgnoreLevel = old_level
    return np.array(dids, dtype=int), np.array(pa, dtype=float), np.array(pb, dtype=float)


class MinPE:
    """
    MuFilter Optical Transmission and Minimum Photoelectron Model.

    Encapsulates geometry resolution, silicone gel coupling mapping,
    optical attenuation, and MCPoint-to-hit digitization clustering.
    """

    def __init__(
        self,
        geo_interface: Optional[Any] = None,
        year: int = 2024,
        is_testbeam: bool = False,
        include_rise_time: bool = True,
        electronics_model: bool = True,
        include_birks: bool = True,
        quenching_model: str = "birks_onsager",
        include_dispersion: bool = True,
        global_reduction_factor: float = 1.0,
        channel_thresholds_csv: Optional[str] = None,
        peak_method: str = "exact",
        attenuation_model: str = "transport",
        gel_contact_fraction: float = GEL_CONTACT_FRACTION,
        tau_in_ns: Optional[float] = None,
        surface_layer: Optional[Tuple[float, float]] = None,
        bar_positions_npz: Optional[str] = None,
        geofile: Optional[str] = None,
        arrival_model: str = "single",
        tofpet: Optional[TOFPET] = None,
        sipm: Optional[SiPM] = None,
        frontend: Optional[str] = "auto",
        threshold_noise: bool = True,
        light_speed: Optional[Union[float, Dict[int, float]]] = None,
        trigger_waveform: str = "analytic",
        k_factors_csv: Optional[str] = None,
        qdc_saturation: bool = True,
        include_onsager: bool = True,
        include_fresnel: bool = True,
        include_mirror: bool = True,
    ) -> None:
        """
        Initialize with optional SndlhcGeo interface or ROOT MuFilter detector.
        If None, uses nominal geometry coordinate transformations.
        `year` parameter sets configuration: Veto plane 2 (third veto plane) is only active for year >= 2024.
        `is_testbeam`: If True, uses CERN SPS H8 2023 testbeam geometry, gel mapping, and reduction factors.
        `include_rise_time`: If True, accounts for EJ-200 scintillation rise time (0.9 ns) pulse attenuation (PEAK_PULSE_FACTOR = 0.4530).
        `include_birks`: If True, applies scintillation quenching (see `quenching_model`).
        `quenching_model`: "birks_onsager" (default; EJ-200 Birks-Onsager model from Lega et al., NIM A 1079 (2025) 170612,
            normalized to MIP dE/dx = 2.0 MeV/cm) or "legacy" (pure Birks' law 1 / (1 + KB_BIRKS * dE/dx)).
        `include_dispersion`: If True, accounts for photon arrival time dispersion along the bar degrading peak current.
        `electronics_model`: If True (default), the current pulse of one p.e. is the scintillation emission convolved
            with the SiPM + TOFPET2 input-stage response (tau_in = R_IN * C_SIPM, tau_rec; see constants), and the
            single-p.e. peak current follows from Q_1PE_PC. If False, the legacy model: pulse = scintillation
            emission only, i_1pe = DEFAULT_I_1PE_UA scaled by PEAK_PULSE_FACTOR.
        `global_reduction_factor`: Optional global scaling factor (e.g. for radiative shower calibration).
        `channel_thresholds_csv`: Optional per-channel hit thresholds in p.e. measured from data
            (e.g. config/sipm_thresholds_testbeam.csv from fit_tb_channel_thresholds.py). Used by
            get_channel_threshold_pe(); channels not listed fall back to get_sipm_threshold_pe().
        `peak_method`: "exact" (peak of the summed pulse waveform, default) or "formula" (legacy
            Gaussian f_disp) for the peak degradation from photon arrival-time spread.
        `tau_in_ns`: input time constant of the SiPM + TOFPET2 input stage for electronics_model=True
            (default tofpet.tau_in_ns(sipm.c_t_pf) = R_in x C_T).
        `tofpet`: TOFPET2c front end (tofpet.TOFPET): thresholds, DAC steps, transimpedance, trigger logic, QDC gain
            and zero offset. Default TOFPET.ti18_2022() (measured DAC steps, E required), or TOFPET.testbeam_h8() if
            is_testbeam. TOFPET.legacy(testbeam=is_testbeam) reproduces the model before the TOFPET class.
        `sipm`: SiPM of the large channels (sipm.SiPM): area, PDE, gain, crosstalk, C_T, tau_rec. Default
            SiPM.ti18_2022() (measured operating point), or SiPM.tb_2023() if is_testbeam (tofpet.ipynb sec. 7c). SiPM.legacy() with
            TOFPET.legacy() reproduces the model before these classes.
        `frontend`: per-channel front end of the US large SiPMs from the DAQ calibration (frontend_channels.py):
            a DAQ configuration name (e.g. "conf_221026_", read from data/calibration/frontend/<conf>_frontend.json;
            "tb2023": H8 testbeam 2023 placeholder with TI18 median steps and per-plane QDC zero, tb_frontend_channels.py),
            a path to such a json, None (one median front end for all channels), or "auto" (default; see below).
            Per channel: thresholds, DAC step sizes (current per step), discriminator noise and, if given, the QDC zero (q_off_pc); other channels use self.tofpet. "auto":
            conf_221026_ for TI18 with year == 2022, tb2023 for the testbeam, else None.
        `threshold_noise`: discriminator noise in the hit decision (default True). eval_sipm_triggers adds one
            Gaussian input-current sample per channel, common to T1 / T2 / E (their noise widths correlate at 0.97);
            channel_fires uses a threshold width = noise of the binding discriminator in p.e.
        `attenuation_model`: "transport" (default; TIR light guide with R_WALL_*, R_END_DS, LAMBDA_EJ200_CM,
            see the constants) or "legacy" (exp(-ATTENUATION_COEFF d), mirror MIRROR_REFLECTIVITY).
        `gel_contact_fraction`: Effective optical contact fraction f of gel-coupled ends (default 0.06 from
            reflectivity_mylar.ipynb sec. 6; 1.0 = full gel contact, 0.0 = air gap). Applied consistently across
            get_fcone, light_paths/get_Satt, and get_ffresnel.
        `surface_layer`: optional (delta_mm, g0): reduced light collection for energy deposited within ~delta of the
            long faces of the bar, g(depth) = 1 - (1 - g0) exp(-depth/delta), normalised to a perpendicular MIP
            (f_surf, see get_fsurf). Off (None) by default. Exploratory, not part of the calibrated model.
        `arrival_model`: photon arrival times (light_arrivals; used by f_peak, the trigger waveform and the
            discriminator crossing times): "single" (default; every photon of a light path arrives after
            path / v, v = light_speed_cm_ns) or "transport" (each path split into ARRIVAL_N_SUB equal-light parts with
            the arrival-time spread of the directions accepted by the transport model, rescaled so that their mean
            delay is path / v; the TI18 c_scint(Q) trend, notebooks/mufi_timing_validation.ipynb, comes from this
            spread). Changes timing; the peak changes by < 0.2 % because tau_rec = 21 ns dominates the pulse.
        `light_speed`: effective (mean) light propagation speed [cm/ns]: None (default, LIGHT_SPEED_CM_NS: Veto 13.7,
            US and DS 14.75), one number for all subsystems (13.9 = the model before this option), or {subsystem: v}.
        `k_factors_csv`: per-channel k (detector_id, sipm_number, k) to load instead of the default
            config/sipm_photoelectron_reduction_factors[_testbeam].csv (e.g. the _v2 files of the current model).
        `trigger_waveform`: eval_sipm_triggers waveform: "analytic" (default; the light_arrivals components convolved
            analytically with the one-p.e. pulse, photocurrent / threshold_crossings, the same light model as f_peak)
            or "grid" (the earlier separate waveform on a time grid; needed for sample_photons).
        `include_onsager`: with include_birks and quenching_model "birks_onsager", False drops the Onsager term (f_onsager = 1)
            and keeps the Birks term: isolates the Onsager contribution (ablation studies).
        `include_fresnel`: False sets the Fresnel transmission at the SiPM interface to 1 and drops the far-end Fresnel
            reflection (R_FAR_AIR) of two-ended bars (ablation studies).
        `include_mirror`: False drops the end mirror (aluminised Mylar) of single-ended bars, DS verticals and Veto
            plane 2 (R_END_DS / MIRROR_REFLECTIVITY) from the light paths (ablation studies).
        `qdc_saturation`: TOFPET2 QDC integrator ceiling (default True; q_sat = TOFPET_QDC_SAT_QDC, measured in TI18):
            applied forward in get_sipm_qdc (apply_tofpet_qdc_response, no floor) and inverted in qdc_to_npe
            (invert_tofpet_qdc_saturation), so the k-factors derived from data QDC contain the optics only.
        `bar_positions_npz`: optional bar end points (dump_mufi_bar_positions.py) for the exact local frame of each
            bar (centre, axis, tilt) used by the surface layer; without it the nominal axis-aligned box.
        `geofile`: geometry file of the simulation (geofile_full.*.root). The end points of every bar are read
            from it once (read_bar_ends) and used for the distance of each MC point to the SiPMs and for the bar
            frames. Without it (and without geo_interface / bar_positions_npz) nominal positions are used, which
            are right to a few mm for US / DS but about 11 cm off for the Veto.
        """
        self._geo = geo_interface
        self._mufi = None
        self.year = int(year)
        self.is_testbeam = bool(is_testbeam)
        self.include_rise_time = bool(include_rise_time)
        self.electronics_model = bool(electronics_model)
        self._kernel_cache: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
        self.include_birks = bool(include_birks)
        if quenching_model not in ("birks_onsager", "legacy"):
            raise ValueError(f"quenching_model must be 'birks_onsager' or 'legacy', got {quenching_model!r}")
        self.quenching_model = quenching_model
        self.include_dispersion = bool(include_dispersion)
        self.qdc_saturation = bool(qdc_saturation)
        self.include_onsager = bool(include_onsager)
        self.include_fresnel = bool(include_fresnel)
        self.include_mirror = bool(include_mirror)
        self.global_reduction_factor = float(global_reduction_factor)
        if peak_method not in ("exact", "formula"):
            raise ValueError(f"peak_method must be 'exact' or 'formula', got {peak_method!r}")
        self.peak_method = peak_method
        if attenuation_model not in ("transport", "legacy"):
            raise ValueError(f"attenuation_model must be 'transport' or 'legacy', got {attenuation_model!r}")
        self.attenuation_model = attenuation_model
        self.gel_contact_fraction = float(gel_contact_fraction)
        if not (0.0 <= self.gel_contact_fraction <= 1.0):
            raise ValueError(f"gel_contact_fraction must be in [0, 1], got {gel_contact_fraction!r}")
        if arrival_model not in ("single", "transport"):
            raise ValueError(f"arrival_model must be 'single' or 'transport', got {arrival_model!r}")
        self.arrival_model = arrival_model
        if light_speed is None:
            light_speed = LIGHT_SPEED_CM_NS
        self.light_speed: Dict[int, float] = ({int(k): float(v) for k, v in light_speed.items()}
                                              if isinstance(light_speed, dict) else {k: float(light_speed) for k in (1, 2, 3)})
        if trigger_waveform not in ("analytic", "grid"):
            raise ValueError(f"trigger_waveform must be 'analytic' or 'grid', got {trigger_waveform!r}")
        self.trigger_waveform = trigger_waveform
        if tofpet is None:
            tofpet = TOFPET.testbeam_h8() if self.is_testbeam else TOFPET.ti18_2022()
        if not isinstance(tofpet, TOFPET):
            raise TypeError(f"tofpet must be a tofpet.TOFPET, got {type(tofpet).__name__}")
        self.tofpet: TOFPET = tofpet
        if sipm is None:
            sipm = SiPM.tb_2023() if self.is_testbeam else SiPM.ti18_2022()
        if not isinstance(sipm, SiPM):
            raise TypeError(f"sipm must be a sipm.SiPM, got {type(sipm).__name__}")
        self.sipm: SiPM = sipm
        self.threshold_noise = bool(threshold_noise)
        self._frontend: Dict[Tuple[int, int], Dict[str, float]] = {}
        self._frontend_tp: Dict[Tuple[int, int], TOFPET] = {}
        self.frontend_conf: Optional[str] = None
        if frontend == "auto":
            frontend = "tb2023" if self.is_testbeam else ("conf_221026_" if self.year == 2022 else None)
        if frontend:
            self.load_frontend(frontend)
        self.tau_in_ns = float(tau_in_ns) if tau_in_ns is not None else self.tofpet.tau_in_ns(self.sipm.c_t_pf)
        self._k_factors: Dict[Tuple[int, int], float] = {}
        self.surface_layer: Optional[Tuple[float, float]] = (
            (float(surface_layer[0]), float(surface_layer[1])) if surface_layer is not None else None)
        self._bar_frames: Dict[int, Tuple[np.ndarray, ...]] = {}
        self._bar_ends: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if bar_positions_npz:
            self.load_bar_positions(bar_positions_npz)
        if geofile:
            self.set_bar_ends(*read_bar_ends(geofile))
        if self._geo is not None:
            if hasattr(self._geo, "modules") and "MuFilter" in self._geo.modules:
                self._mufi = self._geo.modules["MuFilter"]
            elif hasattr(self._geo, "GetPosition"):
                self._mufi = self._geo

        tb_csv = "config/sipm_photoelectron_reduction_factors_testbeam.csv"
        nom_csv = "config/sipm_photoelectron_reduction_factors.csv"
        csv_to_load = k_factors_csv or (tb_csv if self.is_testbeam else nom_csv)
        self.k_factors_csv = csv_to_load
        self.load_reduction_factors(csv_to_load)
        self._channel_thr_pe: Dict[Tuple[int, int], float] = {}
        self._channel_thr_sigma_pe: Dict[Tuple[int, int], float] = {}
        if channel_thresholds_csv:
            self.load_channel_thresholds(channel_thresholds_csv)

    def load_channel_thresholds(self, csv_path: str) -> None:
        """Load per-channel hit thresholds [p.e.] (columns detector_id, sipm_number, ..., thr_pe[, sigma_thr_pe])."""
        if not os.path.isabs(csv_path) and not os.path.exists(csv_path):
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            csv_path = os.path.join(base, csv_path)
        with open(csv_path, "r") as f:
            header = f.readline().strip().split(",")
            i_thr = header.index("thr_pe")
            i_sig = header.index("sigma_thr_pe") if "sigma_thr_pe" in header else None
            for line in f:
                parts = line.strip().split(",")
                if len(parts) > i_thr:
                    key = (int(parts[0]), int(parts[1]))
                    self._channel_thr_pe[key] = float(parts[i_thr])
                    if i_sig is not None:
                        self._channel_thr_sigma_pe[key] = float(parts[i_sig])

    def get_channel_threshold_pe(self, det_id: int, sipm_num: int) -> float:
        """Hit threshold [p.e.] of one channel: from channel_thresholds_csv if loaded for it, else from the front end
        of the channel (per-channel front end if loaded, else the median one)."""
        thr = self._channel_thr_pe.get((int(det_id), int(sipm_num)))
        return float(thr) if thr is not None else self.get_sipm_threshold_pe(det_id=det_id, sipm_num=sipm_num)

    def get_channel_threshold_sigma_pe(self, det_id: int, sipm_num: int) -> float:
        """Gaussian width [p.e.] of the effective threshold: from channel_thresholds_csv if loaded for it, else the
        discriminator noise of the binding discriminator if threshold_noise (0 = sharp threshold)."""
        key = (int(det_id), int(sipm_num))
        if key in self._channel_thr_sigma_pe:
            return float(self._channel_thr_sigma_pe[key])
        if key in self._channel_thr_pe or not self.threshold_noise:
            return 0.0
        return self.get_threshold_noise_pe(det_id=det_id, sipm_num=sipm_num)

    def channel_fires(self, det_id: int, sipm_num: int, peak_pe: float, rng: np.random.Generator) -> bool:
        """Hit decision on the peak: sharp threshold, or efficiency Phi((peak - thr) / sigma_thr)."""
        thr = self.get_channel_threshold_pe(det_id, sipm_num)
        sig = self.get_channel_threshold_sigma_pe(det_id, sipm_num)
        if sig <= 0.0:
            return bool(peak_pe >= thr)
        return bool(rng.random() < 0.5 * math.erfc(-(peak_pe - thr) / (sig * math.sqrt(2.0))))

    @staticmethod
    def sample_observed_pes(pes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Photon-counting fluctuation: observed p.e. ~ Poisson(expected p.e.) per channel."""
        return rng.poisson(np.clip(np.asarray(pes, dtype=np.float64), 0.0, None)).astype(np.float64)

    def is_small_sipm(self, det_id: int, sipm_num: Union[int, str]) -> bool:
        """
        Check if SiPM is a small 1x1 mm^2 SiPM on Upstream bars.
        Channels with (sipm_num % 8) in {2, 5} on subsystem 2 are small SiPMs.
        These are uncalibrated and must never be used for triggering or hit qualification.
        """
        subsystem, _, _ = self.decode_detector_id(det_id)
        if subsystem != 2:
            return False
        return (int(sipm_num) % 8) in (2, 5)

    def load_reduction_factors(self, csv_path: str = "config/sipm_photoelectron_reduction_factors.csv") -> None:
        """Load channel-by-channel semi-empirical photoelectron scale factor k (k >= 0, unclamped)."""
        if not os.path.isabs(csv_path) and not os.path.exists(csv_path):
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            alt_path = os.path.join(base, csv_path)
            if os.path.exists(alt_path):
                csv_path = alt_path

        if os.path.exists(csv_path):
            with open(csv_path, "r") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 3 and parts[0] != "detector_id":
                        try:
                            did, sipm_num, k = int(parts[0]), int(parts[1]), float(parts[2])
                            self._k_factors[(did, sipm_num)] = k
                        except ValueError:
                            continue

    def mip_expected_pe(self, det_id: int, sipm_num: int, e_mip_mev: float, n_pos: int = 40) -> float:
        """
        Expected primary p.e. at one SiPM (k = 1) for a perpendicular MIP depositing e_mip_mev, averaged uniformly over
        the crossing position along the bar: the factors of get_sipm_pe (light yield, f_cone, f_fresnel, f_area,
        self.sipm.pde) with all light paths of light_paths (charge: direct + reflected). Quenching: 1, the MIP
        normalisation of the Birks-Onsager model (muon points get dE/dx = 2 MeV/cm, factor 1; legacy model: Birks).
        The model side of the k-factors: k = qdc_to_npe(QDC_MIP) / mip_expected_pe.
        """
        pt = {"detID": int(det_id), "x": 0.0, "y": 0.0, "z": 0.0}
        length = self.get_bar_length(det_id)
        ds = (np.arange(n_pos) + 0.5) / n_pos * length
        s_att = float(np.mean([sum(a for a, _ in self.light_paths(det_id, sipm_num, d)) for d in ds]))
        quench = 1.0 / (1.0 + KB_BIRKS * 2.0) if (self.include_birks and self.quenching_model == "legacy") else 1.0
        return float(LIGHT_YIELD * e_mip_mev * quench * self.get_fcone(pt, sipm_num) * s_att * self.get_ffresnel(pt, sipm_num)
                     * self.get_farea(pt, sipm_num) * self.sipm.pde)

    def qdc_to_npe(self, qdc: Union[float, np.ndarray], det_id: Optional[int] = None,
                   sipm_num: Optional[int] = None) -> Union[float, np.ndarray]:
        """Primary p.e. of a recorded QDC value with this channel's front end (per-channel q_off if loaded):
        (QDC_lin + q_off) x p.e. per QDC (self.sipm, front-end g_q), QDC_lin = the recorded QDC with the integrator
        ceiling inverted if qdc_saturation (invert_tofpet_qdc_saturation). The data side of the k-factors."""
        tp = self.channel_tofpet(None, det_id, sipm_num)
        q = np.asarray(qdc, dtype=np.float64)
        if self.qdc_saturation:
            q = invert_tofpet_qdc_saturation(q)
        return (q + tp.q_off_qdc) * self.sipm.pe_per_qdc(tp.pc_per_qdc)

    def get_reduction_factor(self, det_id: int, sipm_num: Union[int, str]) -> float:
        """Return reduction parameter k for (det_id, sipm_num), scaled by global_reduction_factor. Small SiPMs return 0.0."""
        if self.is_small_sipm(det_id, sipm_num):
            return 0.0
        glob = getattr(self, "global_reduction_factor", 1.0)
        try:
            s_idx = int(sipm_num)
            return float(self._k_factors.get((det_id, s_idx), 1.0) * glob)
        except ValueError:
            return float(glob)

    def is_valid_det_id(self, det_id: int) -> bool:
        """
        Check if detector ID is valid for current year configuration.
        Veto plane 2 (3rd plane, det_id 12000-12006) is only present for year >= 2024.
        """
        subsystem, plane, _ = self.decode_detector_id(det_id)
        if subsystem == 1 and plane >= 2 and self.year < 2024:
            return False
        return True

    def _extract_point_info(self, point: Any) -> Tuple[int, float, float, float, float, float]:
        """
        Extract detID, (x, y, z) [cm], time [ns], and energy loss [MeV] from a point.

        Units of the energy loss:
        - ROOT MuFilterPoint: always GeV (VMC units) -> converted to MeV.
        - dict: MeV under "eloss_mev" / "eloss" / "eLoss" / "energy_loss";
          GeV under "eloss_gev" (converted to MeV).
        - tuple/list (detID, x, y, z, t, eloss, ...): MeV.
        """
        if hasattr(point, "GetDetectorID"):
            det_id = int(point.GetDetectorID())
            x = float(point.GetX())
            y = float(point.GetY())
            z = float(point.GetZ())
            time_ns = float(point.GetTime()) if hasattr(point, "GetTime") else 0.0
            eloss_gev = float(point.GetEnergyLoss()) if hasattr(point, "GetEnergyLoss") else 0.0
            return det_id, x, y, z, time_ns, eloss_gev * 1000.0
        elif isinstance(point, dict):
            det_id = int(point.get("detID", point.get("detector_id", 0)))
            x = float(point.get("x", 0.0))
            y = float(point.get("y", 0.0))
            z = float(point.get("z", 0.0))
            time_ns = float(point.get("time", point.get("t", 0.0)))
            if "eloss_gev" in point:
                eloss_mev = float(point["eloss_gev"]) * 1000.0
            else:
                eloss_mev = float(
                    point.get("eloss_mev", point.get("eloss", point.get("eLoss", point.get("energy_loss", 1.0))))
                )
            return det_id, x, y, z, time_ns, eloss_mev
        elif isinstance(point, (tuple, list)):
            det_id = int(point[0])
            x = float(point[1])
            y = float(point[2])
            z = float(point[3])
            time_ns = float(point[4]) if len(point) > 4 else 0.0
            eloss_mev = float(point[5]) if len(point) > 5 else 1.0
            return det_id, x, y, z, time_ns, eloss_mev
        raise ValueError(f"Cannot extract MuFilterPoint info from: {type(point)}")

    def _extract_point_pdg(self, point: Any) -> Optional[int]:
        """
        Return the signed PDG code of the point, or None if unavailable.
        ROOT MuFilterPoint exposes PdgCode(); GetPdgCode() is accepted for other point classes.
        """
        for accessor in ("PdgCode", "GetPdgCode"):
            fn = getattr(point, accessor, None)
            if callable(fn):
                try:
                    return int(fn())
                except Exception:
                    pass
        if isinstance(point, dict):
            for k in ("pdg", "pdgCode", "pdg_code"):
                if k in point and point[k] is not None:
                    return int(point[k])
        return None

    def _extract_point_e_kin_true(self, point: Any) -> Optional[float]:
        """
        Kinetic energy [MeV] of the track at volume entry from its momentum and PDG mass,
        or an explicit dict entry ("e_kin", "e_mev", "e_kin_mev", "kinetic_energy").
        Returns None when it cannot be determined.
        """
        if isinstance(point, dict):
            for k in ("e_kin", "e_mev", "e_kin_mev", "kinetic_energy"):
                if k in point:
                    return float(point[k])
        pdg = self._extract_point_pdg(point)
        mass_gev = PDG_MASS_GEV.get(abs(pdg)) if pdg is not None else None
        if mass_gev is None:
            return None
        px, py, pz = self._extract_point_momentum(point)
        p_tot = math.sqrt(px * px + py * py + pz * pz)
        if p_tot <= 0.0:
            return None
        return float((math.sqrt(p_tot * p_tot + mass_gev * mass_gev) - mass_gev) * 1000.0)

    def _extract_point_momentum(self, point: Any) -> Tuple[float, float, float]:
        """Extract 3D momentum (px, py, pz) in GeV/c if available, else (0.0, 0.0, 0.0)."""
        if hasattr(point, "GetPx") and hasattr(point, "GetPy") and hasattr(point, "GetPz"):
            try:
                return float(point.GetPx()), float(point.GetPy()), float(point.GetPz())
            except Exception:
                pass
        elif isinstance(point, dict):
            if "px" in point and "py" in point and "pz" in point:
                return float(point["px"]), float(point["py"]), float(point["pz"])
        elif isinstance(point, (tuple, list)) and len(point) >= 9:
            return float(point[6]), float(point[7]), float(point[8])
        return (0.0, 0.0, 0.0)

    def decode_detector_id(self, det_id: int) -> Tuple[int, int, int]:
        """
        Decode detector ID into (subsystem, plane, bar).
        Subsystems: 1=Veto, 2=Upstream (US), 3=Downstream (DS).
        """
        subsystem = det_id // 10000
        plane = (det_id // 1000) % 10
        bar = det_id % 1000
        return subsystem, plane, bar

    def is_vertical(self, det_id: int) -> bool:
        """Return True if the bar is oriented vertically."""
        subsystem, plane, bar = self.decode_detector_id(det_id)
        if subsystem == 3 and bar >= 60:
            return True
        if subsystem == 1 and plane >= 2:
            return True
        return False

    def n_sides(self, det_id: int) -> int:
        """Return number of readout sides (1 for vertical single-ended, 2 for double-ended)."""
        if self.is_vertical(det_id):
            return 1
        return 2

    def get_num_sipms(self, det_id: int) -> int:
        """
        Return the total number of SiPMs instrumenting this bar:
        - Veto Horizontal (planes 0, 1): 8 Left + 8 Right = 16 SiPMs
        - Veto Vertical (plane 2): 8 Top = 8 SiPMs
        - Upstream (US) Horizontal (stations 0..4): 8 Left + 8 Right = 16 SiPMs
        - Downstream (DS) Horizontal: 1 Left + 1 Right = 2 SiPMs
        - Downstream (DS) Vertical: 1 Top = 1 SiPM
        """
        subsystem, plane, bar = self.decode_detector_id(det_id)
        if subsystem == 1:
            return 8 if plane >= 2 else 16
        elif subsystem == 2:
            return 16
        elif subsystem == 3:
            return 1 if bar >= 60 else 2
        return 16

    def decode_sipm_side(self, det_id: int, sipm_num: Union[int, str]) -> str:
        """Determine readout side ('left', 'right', or 'top') from det_id and sipm_num."""
        if isinstance(sipm_num, str):
            s = sipm_num.strip().lower()
            if s in ("l", "left"):
                return "left"
            if s in ("r", "right"):
                return "right"
            if s in ("t", "top"):
                return "top"
            try:
                sipm_num = int(sipm_num)
            except ValueError:
                raise ValueError(f"Unrecognized sipm_num side string: {sipm_num}")

        subsystem, _, _ = self.decode_detector_id(det_id)

        if self.is_vertical(det_id):
            return "top"

        if subsystem == 1 and sipm_num >= 16:
            if sipm_num < 224:
                rel_plane = sipm_num % 112
                return "left" if rel_plane < 56 else "right"

        if subsystem == 2 and sipm_num >= 224:
            rel_us = (sipm_num - 224) % 160
            return "left" if rel_us < 80 else "right"

        if subsystem == 2 and sipm_num >= 16 and sipm_num < 800:
            rel_st = sipm_num % 160
            return "left" if rel_st < 80 else "right"

        if subsystem == 3:
            return "left" if sipm_num == 0 else "right"

        return "left" if sipm_num < 8 else "right"

    def has_gel(self, det_id: int, sipm_num: Union[int, str]) -> bool:
        """
        Determine whether the specified SiPM channel has optical silicone gel coupling:
        - Veto: Planes 0 & 1 have Wacker silicone gel (True); Plane 2 (post-2024, 3rd plane)
          is wrapped in aluminized Mylar with dry air interface (False).
        - Upstream (US), TI18 (is_testbeam=False):
            * Station 0: Right (True), Left (False)
            * Station 1: Left (True), Right (False)
            * Station 2: Right (True), Left (False)
            * Station 3: Left (True), Right (False)
            * Station 4: Left (True), Right (False)
        - Upstream (US), 2023 H8 testbeam (is_testbeam=True): gel on the Left in stations 0, 1, 4 and on the Right
          in stations 2, 3.
        - Downstream (DS): All bars have dry air-gap coupling (always False).
        """
        subsystem, plane, _ = self.decode_detector_id(det_id)

        if subsystem == 1:
            return False if plane >= 2 else True

        if subsystem == 3:
            return False

        if subsystem == 2:
            side = self.decode_sipm_side(det_id, sipm_num)
            station = plane
            if getattr(self, "is_testbeam", False):
                # Parameter source: 2023 H8 testbeam installation record (handwritten gel-side map, Dec 2026):
                # gel on the left in US0, US1, US4 and on the right in US2, US3. (Before: alternating L, R, L, R, L
                # from HCAL_calibration.pdf Section 2.1, which had US1 and US2 swapped.)
                if station in (0, 1, 4):
                    return side == "left"
                else:
                    return side == "right"
            else:
                # Parameter source: TI18 SND@LHC installed orientation
                if station == 0:
                    return side == "right"
                elif station == 1:
                    return side == "left"
                elif station == 2:
                    return side == "right"
                elif station == 3:
                    return side == "left"
                elif station == 4:
                    return side == "left"
                else:
                    return side == "left"

        return False

    def get_bar_dimensions(self, det_id: int) -> Tuple[float, float, float]:
        """Return nominal (length, width, thickness) in cm for the bar containing det_id."""
        subsystem, plane, bar = self.decode_detector_id(det_id)
        if subsystem == 1:
            return BAR_DIMS["veto_ver"] if plane >= 2 else BAR_DIMS["veto_hor"]
        elif subsystem == 2:
            return BAR_DIMS["us_hor"]
        elif subsystem == 3:
            return BAR_DIMS["ds_ver"] if bar >= 60 else BAR_DIMS["ds_hor"]
        return (82.525, 6.0, 1.0)

    def get_bar_length(self, det_id: int) -> float:
        """Return bar length L [cm]."""
        return self.get_bar_dimensions(det_id)[0]

    def get_bar_end_area(self, det_id: int) -> float:
        """Return end-cap cross-sectional area [cm^2] (Width * Thickness)."""
        dims = self.get_bar_dimensions(det_id)
        return dims[1] * dims[2]

    def _warn_nominal_geometry(self) -> None:
        """Warn once per process that hard-coded nominal bar positions are being used."""
        global _NOMINAL_GEOMETRY_WARNED
        if _NOMINAL_GEOMETRY_WARNED:
            return
        _NOMINAL_GEOMETRY_WARNED = True
        warnings.warn(
            "MinPE: no SndlhcGeo/MuFilter geometry interface available; using hard-coded nominal "
            "bar positions (US/DS x_left = 3.53 cm, vertical y_top = 70.98 / 46.0 cm, "
            "US yc = 12.04 (TI18) / 17.004 (testbeam) + 6.01*bar cm). SiPM distances are "
            "approximate. Pass geo_interface=... for exact positions.",
            stacklevel=3,
        )

    def get_bar_box(self, det_id: int) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """
        Return (bar_center, bar_half_dims) in cm for the bar containing det_id.

        Uses exact MuFilter detector positions when a geo interface is available;
        falls back to nominal geometry offsets otherwise.

        Returns
        -------
        bar_center : (xc, yc, zc) [cm]
        bar_half_dims : (dx, dy, dz) [cm]  — full half-widths (length/2, width/2, thickness/2)
        """
        if not hasattr(self, "_bar_geo_cache"):
            self._bar_geo_cache: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}

        if det_id in self._bar_geo_cache:
            return self._bar_geo_cache[det_id]

        subsystem, plane, bar = self.decode_detector_id(det_id)
        dims = self.get_bar_dimensions(det_id)   # (length, width, thickness)
        half_dims = (dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0)

        xc, yc, zc = 0.0, 0.0, 0.0
        have_geo = False
        if det_id in self._bar_ends:
            xc, yc, zc = (float(v) for v in 0.5 * (self._bar_ends[det_id][0] + self._bar_ends[det_id][1]))
            have_geo = True
        elif self._mufi is not None:
            try:
                import ROOT
                vl, vr = ROOT.TVector3(), ROOT.TVector3()
                self._mufi.GetPosition(det_id, vl, vr)
                xc = 0.5 * (vl.X() + vr.X())
                yc = 0.5 * (vl.Y() + vr.Y())
                zc = 0.5 * (vl.Z() + vr.Z())
                have_geo = True
            except Exception:
                pass
        if not have_geo:
            self._warn_nominal_geometry()
            # Nominal offsets; x centre consistent with get_distance_to_sipm's x_left
            if subsystem == 2:
                yc = (17.004 if self.is_testbeam else 12.04) + 6.01 * bar
                xc = NOMINAL_X_LEFT_US_DS - half_dims[0]
                zc = 377.220 + plane * 7.5
            elif subsystem == 3:
                xc = 0.0
                yc = 0.0
                zc = 450.0 + plane * 10.0

        bar_center = (xc, yc, zc)
        self._bar_geo_cache[det_id] = (bar_center, half_dims)
        return bar_center, half_dims

    # ------------------------------------------------------------------ surface layer (exploratory)
    def load_bar_positions(self, npz_path: str) -> None:
        """Bar end points A, B from a dump_mufi_bar_positions.py npz (see set_bar_ends)."""
        d = np.load(npz_path)
        self.set_bar_ends(d["did"], d["A"], d["B"])

    def set_bar_ends(self, dids: np.ndarray, a_pts: np.ndarray, b_pts: np.ndarray, tol_cm: float = 1.0) -> int:
        """
        Use measured bar end points (A = SiPM side 0 end, B = other end, cm) for the SiPM distances, the bar
        boxes and the local frames. A bar whose A-B length differs from the nominal length by more than tol_cm
        is skipped (the geometry does not hold it). Returns the number of bars taken.
        """
        n = 0
        for did, a, b in zip(dids, a_pts, b_pts):
            did = int(did); a = np.asarray(a, float); b = np.asarray(b, float)
            if not self.is_valid_det_id(did) or abs(float(np.linalg.norm(b - a)) - self.get_bar_length(did)) > tol_cm:
                continue
            self._bar_ends[did] = (a, b)
            self._bar_frames[did] = self._make_frame(did, a, b)
            if hasattr(self, "_bar_geo_cache"):
                self._bar_geo_cache.pop(did, None)
            n += 1
        return n

    def _make_frame(self, det_id: int, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, ...]:
        """(centre, axis, width direction, thickness direction, half length, half width, half thickness) [cm]."""
        _, width, thick = self.get_bar_dimensions(det_id)
        axis = (b - a) / np.linalg.norm(b - a)
        t_dir = np.array([0.0, 0.0, 1.0]) - axis[2] * axis           # thickness: along z, orthogonal to the axis
        t_dir /= np.linalg.norm(t_dir)
        w_dir = np.cross(axis, t_dir)
        return (0.5 * (a + b), axis, w_dir, t_dir, 0.5 * float(np.linalg.norm(b - a)), 0.5 * width, 0.5 * thick)

    def _bar_frame(self, det_id: int) -> Tuple[np.ndarray, ...]:
        if det_id not in self._bar_frames:
            (xc, yc, zc), (hl, _, _) = self.get_bar_box(det_id)
            c = np.array([xc, yc, zc])
            ax = np.array([0.0, 1.0, 0.0]) if self.is_vertical(det_id) else np.array([1.0, 0.0, 0.0])
            self._bar_frames[det_id] = self._make_frame(det_id, c - hl * ax, c + hl * ax)
        return self._bar_frames[det_id]

    def point_depths_mm(self, point: Any, n: int = SURFACE_N_SAMPLES) -> np.ndarray:
        """
        Depths [mm] below the nearest long face of the bar (width or thickness direction) of n points evenly spaced
        along the reconstructed segment of one MuFilterPoint.

        The point stores the midpoint m of its segment in the bar and the momentum at entry (direction u). The segment
        is taken as m +- b u with b = min(distance from m to the bar surface backwards, ... forwards, R/2), where R is
        the practical range for e+- (Katz-Penfold) and unlimited for other charged particles; neutral or unknown
        particles are point-like at m. For a track entering from outside this reaches back to the entry face.
        """
        det_id, x, y, z, _, _ = self._extract_point_info(point)
        c, ax, wd, td, hl, hw, ht = self._bar_frame(det_id)
        r = np.array([x, y, z]) - c
        loc = np.array([r @ ax, r @ wd, r @ td])
        half = np.array([hl, hw, ht])
        loc = np.clip(loc, -half, half)
        px, py, pz = self._extract_point_momentum(point)
        pv = np.array([px, py, pz])
        pn = float(np.linalg.norm(pv))
        pdg = self._extract_point_pdg(point)
        b = 0.0
        if pn > 0.0 and pdg is not None and abs(pdg) in PDG_MASS_GEV and abs(pdg) not in (22, 111, 2112, 130, 310, 12, 14, 16):
            u = np.array([pv @ ax, pv @ wd, pv @ td]) / pn
            def dist(dirv):
                with np.errstate(divide="ignore", invalid="ignore"):
                    tt = np.where(dirv > 0, (half - loc) / dirv, np.where(dirv < 0, (-half - loc) / dirv, np.inf))
                return float(np.min(tt))
            b = min(dist(-u), dist(u))
            if abs(pdg) == 11:
                e_kin = self._extract_point_e_kin_true(point)
                if e_kin is not None:
                    b = min(b, 0.05 * float(katz_penfold_r_prac_mm(e_kin)))   # R/2 in cm
            s = -b + (np.arange(n) + 0.5) * (2.0 * b / n) if b > 0.0 else np.zeros(1)   # midpoints of n equal sub-segments
            pts = loc[None, :] + s[:, None] * u[None, :]
        else:
            pts = loc[None, :]
        depth_cm = np.minimum(hw - np.abs(pts[:, 1]), ht - np.abs(pts[:, 2]))
        return np.clip(depth_cm, 0.0, None) * 10.0

    def get_fsurf(self, point: Any) -> float:
        """Surface-layer light factor of one point, relative to a perpendicular MIP (1 if surface_layer is None)."""
        if self.surface_layer is None:
            return 1.0
        delta, g0 = self.surface_layer
        det_id = self._extract_point_info(point)[0]
        ref = surface_factor_mip(10.0 * self.get_bar_dimensions(det_id)[2], delta, g0)
        return float(np.mean(surface_factor(self.point_depths_mm(point), delta, g0)) / ref)

    def get_distance_to_sipm(self, point: Any, sipm_num: Union[int, str]) -> float:
        """
        Calculate distance d [cm] from the MCPoint to the readout SiPM.
        If SndlhcGeo interface is active, uses exact detector node master positions;
        otherwise evaluates along the bar axis using nominal length and geometry.
        """
        det_id, x, y, z, _, eloss_mev = self._extract_point_info(point)
        side = self.decode_sipm_side(det_id, sipm_num)
        length = self.get_bar_length(det_id)

        ends = self._bar_ends.get(det_id)
        if ends is not None:
            a, b = ends
            near, far = (a, b) if side in ("left", "top") else (b, a)
            axis = far - near
            l_geo = float(np.linalg.norm(axis))
            d = float(np.dot(np.array([x, y, z]) - near, axis / l_geo))
            return max(0.0, min(length, d))

        if self._mufi is not None:
            try:
                import ROOT
                v_l = ROOT.TVector3()
                v_r = ROOT.TVector3()
                self._mufi.GetPosition(det_id, v_l, v_r)
                impact = ROOT.TVector3(x, y, z)
                if side in ("left", "top"):
                    return float((v_l - impact).Mag())
                else:
                    return float((v_r - impact).Mag())
            except Exception:
                pass

        self._warn_nominal_geometry()
        is_vert = self.is_vertical(det_id)
        if is_vert:
            subsystem, plane, _ = self.decode_detector_id(det_id)
            if subsystem == 1 and plane >= 2:
                y_top = 46.0
                d = max(0.0, min(length, y_top - y))
                return float(d)
            else:
                y_top = 70.98
                d = max(0.0, min(length, y_top - y))
                return float(d)
        else:
            subsystem, _, _ = self.decode_detector_id(det_id)
            x_left = NOMINAL_X_LEFT_US_DS if subsystem in (2, 3) else NOMINAL_X_LEFT_VETO
            x_right = x_left - length
            if side == "left":
                d = max(0.0, min(length, x_left - x))
            else:
                d = max(0.0, min(length, x - x_right))
            return float(d)

    def get_fcone(self, point: Any, sipm_num: Union[int, str]) -> float:
        """
        Acceptance cone fraction towards readout face:
        - Dry air interface (DS, US air-side, Veto plane 2): F_CONE_AIR = 0.1129
        - Gel ends: (1 - f) * F_CONE_AIR + f * F_CONE_GEL_LONG, with f = self.gel_contact_fraction
          (default 0.06 -> 0.1166). Legacy attenuation_model uses F_CONE_GEL_SHORT for Veto.
        """
        det_id, _, _, _, _, _ = self._extract_point_info(point)
        if not self.has_gel(det_id, sipm_num):
            return F_CONE_AIR
        subsystem, _, _ = self.decode_detector_id(det_id)
        f_gel = F_CONE_GEL_SHORT if (self.attenuation_model == "legacy" and subsystem == 1) else F_CONE_GEL_LONG
        f = getattr(self, "gel_contact_fraction", GEL_CONTACT_FRACTION)
        return float((1.0 - f) * F_CONE_AIR + f * f_gel)

    def light_speed_cm_ns(self, det_id: int) -> float:
        """Effective (mean) light propagation speed [cm/ns] in this bar's subsystem (see `light_speed`)."""
        return self.light_speed.get(self.decode_detector_id(det_id)[0], PROP_SPEED_CM_NS)

    def get_fdisp(
        self,
        points: Any,
        sipm_num: Union[int, str] = 0,
        det_id: Optional[int] = None,
    ) -> float:
        """
        Temporal dispersion degradation factor for multi-point cluster:
        f_disp = 1 / sqrt(1 + (sigma_t / tau_pulse)^2)
        where sigma_t is the energy-weighted photon arrival time spread at the SiPM.
        """
        if not getattr(self, "include_dispersion", True):
            return 1.0

        pts_list = [points] if hasattr(points, "GetDetectorID") or isinstance(points, dict) else list(points)
        if not pts_list:
            return 1.0

        arr_times = []
        weights = []
        for p in pts_list:
            _, _, _, _, t_pt, eloss = self._extract_point_info(p)
            if eloss <= 0.0:
                continue
            d = self.get_distance_to_sipm(p, sipm_num)
            arr_times.append(t_pt + d / self.light_speed_cm_ns(self._extract_point_info(p)[0]))
            f_b = (
                self.get_fbirks(p, eloss_mev=eloss) * self.get_fonsager(p, eloss_mev=eloss)
                if getattr(self, "include_birks", True)
                else 1.0
            )
            w_light = eloss * f_b * self.light_paths(self._extract_point_info(p)[0], sipm_num, d)[0][0] * self.get_fcone(p, sipm_num)
            weights.append(max(0.0, w_light))

        if len(weights) <= 1:
            return 1.0

        w = np.array(weights, dtype=np.float64)
        t = np.array(arr_times, dtype=np.float64)
        w_sum = np.sum(w)
        if w_sum <= 0.0:
            return 1.0

        t_mean = np.sum(w * t) / w_sum
        var_t = np.sum(w * (t - t_mean) ** 2) / w_sum
        sigma_t = math.sqrt(max(0.0, var_t))

        return float(1.0 / math.sqrt(1.0 + (sigma_t / TAU_PULSE_NS) ** 2))

    # ------------------------------------------------------------------ light transport
    def _transport_params(self, det_id: int) -> Tuple[float, float, float]:
        """(width, thickness, R_wall) of the bar section for the transport model."""
        _, w, t = self.get_bar_dimensions(det_id)
        subsystem, plane, _ = self.decode_detector_id(det_id)
        if subsystem == 3:
            return float(w), float(t), R_WALL_DS
        if subsystem == 1 and plane < 2:
            return float(w), float(t), R_WALL_VETO
        return float(w), float(t), R_WALL_US

    def _far_end_has_gel(self, det_id: int, sipm_num: Union[int, str]) -> bool:
        if self.n_sides(det_id) == 1:
            return False
        n = self.get_num_sipms(det_id)
        side = self.decode_sipm_side(det_id, sipm_num)
        other = (8 if n == 16 else 1) if side in ("left", "top") else 0
        return self.has_gel(det_id, other)

    def light_paths(self, det_id: int, sipm_num: Union[int, str], d: float) -> List[Tuple[float, float]]:
        """
        Light reaching the SiPM from a point at distance d from it, as (relative intensity, path along the bar [cm]):
        the direct light (intensity S_att(d), path d) and, where present, a reflected component (path 2L - d):
        the mirror of single-ended vertical bars, or on a gel end the light totally reflected by the far air-gap end.
        Intensities are relative to the direct light at d = 0 (f_cone).
        """
        d = max(0.0, float(d))
        if self.attenuation_model == "legacy":
            out = [(math.exp(-ATTENUATION_COEFF * d), d)]
            if self.n_sides(det_id) == 1 and getattr(self, "include_mirror", True):
                d_r = 2.0 * self.get_bar_length(det_id) - d
                out.append((MIRROR_REFLECTIVITY * math.exp(-ATTENUATION_COEFF * d_r), d_r))
            return out
        w, t, r_wall = self._transport_params(det_id)
        gel = self.has_gel(det_id, sipm_num)
        f = getattr(self, "gel_contact_fraction", GEL_CONTACT_FRACTION) if gel else 0.0
        air_tab = _transport_table(w, t, r_wall, _CUT_AIR, 1.0)
        gel_tab = _transport_table(w, t, r_wall, _CUT_GEL, 1.0) if f > 0.0 else None

        def _direct_s(dist: float) -> float:
            if f <= 0.0:
                return _interp_table(air_tab, dist)
            if f >= 1.0:
                return _interp_table(gel_tab, dist)
            w_air = (1.0 - f) * F_CONE_AIR
            w_gel = f * F_CONE_GEL_LONG
            return (w_air * _interp_table(air_tab, dist) + w_gel * _interp_table(gel_tab, dist)) / (w_air + w_gel)

        out = [(_direct_s(d), d)]
        length = self.get_bar_length(det_id)
        d_r = 2.0 * length - d
        if self.n_sides(det_id) == 1:
            if getattr(self, "include_mirror", True):
                subsystem, _, _ = self.decode_detector_id(det_id)
                r_end = R_END_DS if subsystem == 3 else MIRROR_REFLECTIVITY
                out.append((r_end * _direct_s(d_r), d_r))
        elif not getattr(self, "include_fresnel", True):
            pass                                   # no far-end Fresnel reflection
        elif not self._far_end_has_gel(det_id, sipm_num):
            # Decoupled far-end Fresnel reflection (R_FAR_AIR = 9.1 %) for air-cone light on air-coupled far ends
            w_air = (1.0 - f) * F_CONE_AIR
            w_gel = f * F_CONE_GEL_LONG
            f_cone_eff = w_air + w_gel
            out.append((R_FAR_AIR * (w_air / f_cone_eff) * _interp_table(air_tab, d_r), d_r))
            if f > 0.0:
                band = _transport_table(w, t, r_wall, _CUT_GEL, _CUT_AIR)
                band_weight = (w_gel / f_cone_eff) * (band[1] / gel_tab[1])
                out.append((_interp_table(band, d_r) * band_weight, d_r))
        return out

    def get_Satt(
        self,
        point: Any,
        sipm_num: Union[int, str],
        include_mirror_in_trigger: bool = False,
    ) -> float:
        """
        Light attenuation factor relative to d = 0 (see light_paths and the transport constants).
        Direct light only by default; with include_mirror_in_trigger=True also the reflected component
        (mirror of single-ended vertical bars, or far-end reflected light at a gel end).
        Legacy model: exp(-0.00426 d) [+ 0.88 exp(-0.00426 (2L - d))].
        """
        det_id, _, _, _, _, _ = self._extract_point_info(point)
        d = self.get_distance_to_sipm(point, sipm_num)
        paths = self.light_paths(det_id, sipm_num, d)
        if include_mirror_in_trigger:
            return float(sum(a for a, _ in paths))
        return float(paths[0][0])

    def get_ffresnel(self, point: Any, sipm_num: Union[int, str]) -> float:
        """Fresnel transmission: F_FRESNEL_AIR for air gaps, (1 - f) * F_FRESNEL_AIR + f * F_FRESNEL_GEL for gel ends."""
        if not getattr(self, "include_fresnel", True):
            return 1.0
        det_id, _, _, _, _, _ = self._extract_point_info(point)
        if not self.has_gel(det_id, sipm_num):
            return F_FRESNEL_AIR
        f = getattr(self, "gel_contact_fraction", GEL_CONTACT_FRACTION)
        return float((1.0 - f) * F_FRESNEL_AIR + f * F_FRESNEL_GEL)

    def _estimate_point_dedx_mev_cm(self, point: Any, eloss_mev: Optional[float] = None) -> Optional[float]:
        """
        Estimate linear ionization density dE/dx [MeV/cm] for a point's energy deposit:
        - Relativistic MIPs (muons, pions, kaons): dedx ~ 2.0 MeV/cm
        - Electrons / Photons and Protons / Neutron recoils: dedx = ΔE / dx with dx from
          _estimate_birks_dx_cm (range of the entry kinetic energy, limited by the chord
          through the bar thickness)
        - Heavy nuclear recoils (Carbon-12, Alphas): extreme dedx > 1000 MeV/cm

        Note: MuFilterPoint stores neither the in-bar path length nor per-step deposits
        (MuFilter::ProcessHits sums Edep over the crossing; fLength is the track length at
        entry), so dE/dx can only be estimated here. Exact quenching requires applying
        quenching per Geant4 step in MuFilter::ProcessHits.
        """
        de = eloss_mev
        if de is None:
            _, _, _, _, _, de = self._extract_point_info(point)
        if de <= 0.0:
            return None

        pdg = self._extract_point_pdg(point)
        abs_pdg = abs(pdg) if pdg is not None else 0

        if abs_pdg in (13, 211, 321):
            return 2.0
        if abs_pdg >= 1000000000:
            dx = max(0.0002, 0.0005 * (de ** 0.5))
            return float(de / dx)
        return float(de / self._estimate_birks_dx_cm(point, abs_pdg, de))

    def _proton_csda_substeps_dedx(self, point: Any, de: float, n_sub: int = 8) -> Optional[np.ndarray]:
        """Sub-step dE/dx [MeV/cm] along proton CSDA range R(E) = 0.0022 * E^1.75 to capture Bragg peaks."""
        e_kin = self._extract_point_e_kin_true(point)
        if e_kin is None or e_kin <= 0.0:
            return None
        e_end = max(0.0, e_kin - de)
        # Midpoint kinetic energies of n_sub equal-dE slices in [e_end, e_kin]
        e_mid = np.linspace(e_end, e_kin, n_sub + 1)
        e_mid = 0.5 * (e_mid[:-1] + e_mid[1:])
        e_mid = np.maximum(e_mid, 0.05)  # floor at 50 keV
        dedx = 1.0 / (0.0022 * 1.75 * (e_mid ** 0.75))
        return np.maximum(dedx, 2.0)

    def get_fbirks(self, point: Any, eloss_mev: Optional[float] = None) -> float:
        """
        Birks quenching factor L_B for a point's energy deposit.

        - quenching_model="birks_onsager" (default): EJ-200 Birks term L_B from Lega et al.,
          NIM A 1079 (2025) 170612, normalized to MIP (dE/dx = 2.0 MeV/cm). Zeroes pure-NIEL
          neutron recoils (|pdg| == 2112) and uses CSDA sub-stepping for protons (|pdg| == 2212).
        - quenching_model="legacy": pure Birks' law 1 / (1 + KB_BIRKS * dE/dx) with KB_BIRKS = 0.0126 cm/MeV.
        """
        if not getattr(self, "include_birks", True):
            return 1.0
        de = eloss_mev
        if de is None:
            _, _, _, _, _, de = self._extract_point_info(point)
        if de <= 0.0:
            return 1.0
        pdg = self._extract_point_pdg(point)
        abs_pdg = abs(pdg) if pdg is not None else 0
        if getattr(self, "quenching_model", "birks_onsager") != "legacy":
            if abs_pdg == 2112:
                return 0.0
            if abs_pdg == 2212:
                sub = self._proton_csda_substeps_dedx(point, de)
                if sub is not None:
                    return float(np.mean(birks_factor(sub)))
        dedx = self._estimate_point_dedx_mev_cm(point, eloss_mev=de)
        if dedx is None:
            return 1.0
        if getattr(self, "quenching_model", "birks_onsager") == "legacy":
            return float(1.0 / (1.0 + KB_BIRKS * dedx))
        return float(birks_factor(dedx))

    def get_fonsager(self, point: Any, eloss_mev: Optional[float] = None) -> float:
        """
        Onsager quenching factor L_O for a point's energy deposit.

        - quenching_model="birks_onsager" (default): EJ-200 Onsager term L_O from Lega et al.,
          NIM A 1079 (2025) 170612, normalized to MIP (dE/dx = 2.0 MeV/cm).
        - quenching_model="legacy": returns 1.0.
        """
        if not getattr(self, "include_birks", True) or not getattr(self, "include_onsager", True):
            return 1.0
        if getattr(self, "quenching_model", "birks_onsager") == "legacy":
            return 1.0
        de = eloss_mev
        if de is None:
            _, _, _, _, _, de = self._extract_point_info(point)
        if de <= 0.0:
            return 1.0
        pdg = self._extract_point_pdg(point)
        abs_pdg = abs(pdg) if pdg is not None else 0
        if abs_pdg == 2112:
            return 1.0
        if abs_pdg == 2212:
            sub = self._proton_csda_substeps_dedx(point, de)
            if sub is not None:
                return float(np.mean(onsager_factor(sub)))
        dedx = self._estimate_point_dedx_mev_cm(point, eloss_mev=de)
        if dedx is None:
            return 1.0
        return float(onsager_factor(dedx))

    def _estimate_birks_dx_cm(self, point: Any, abs_pdg: int, de: float) -> float:
        """
        Estimated path length [cm] over which the point's energy deposit ΔE was released.

        With a known entry kinetic energy (e± or protons with momentum, or an explicit
        dict "e_kin"): dx = min(range(E_kin), chord), where chord is the path through the
        bar thickness (along z) in the direction of the entry momentum, i.e. the particle
        either stops inside the bar or crosses it. Without it, falls back to the range of
        a particle whose kinetic energy equals ΔE (only valid for fully contained tracks).
        """
        is_hadron = abs_pdg in (2212, 2112)
        dx_min = 0.0005 if is_hadron else 0.005

        e_kin = self._extract_point_e_kin_true(point) if abs_pdg in (11, 2212) else None
        if e_kin is None or e_kin <= 0.0:
            if is_hadron:
                r_legacy = 0.0022 * (de ** 1.75) if de < 15.0 else 0.25
            else:
                r_legacy = 0.412 * (de ** 1.2) if de < 1.5 else 1.0
            return max(dx_min, min(1.0, r_legacy))

        if abs_pdg == 11:
            range_cm = float(katz_penfold_r_prac_mm(e_kin)) / 10.0
        else:
            range_cm = 0.0022 * (e_kin ** 1.75)

        det_id = self._extract_point_info(point)[0]
        length, _, thickness = self.get_bar_dimensions(det_id)
        px, py, pz = self._extract_point_momentum(point)
        p_tot = math.sqrt(px * px + py * py + pz * pz)
        if p_tot > 0.0:
            u_z = abs(pz) / p_tot
            chord_cm = thickness / u_z if u_z > thickness / length else length
        else:
            chord_cm = thickness

        return max(dx_min, min(range_cm, chord_cm))

    def get_farea(self, point: Any, sipm_num: Union[int, str]) -> float:
        """Fraction of bar-end area covered by sensitive SiPM area (0.36 cm^2 for large SiPM, 0.0 for small SiPM)."""
        det_id, _, _, _, _, _ = self._extract_point_info(point)
        if self.is_small_sipm(det_id, sipm_num):
            return 0.0
        end_area = self.get_bar_end_area(det_id)
        return float(self.sipm.area_cm2 / end_area)

    def get_sipm_pe(
        self,
        point: Any,
        sipm_num: Union[int, str],
        include_mirror_in_trigger: bool = False,
        eloss_mev: Optional[float] = None,
    ) -> float:
        """
        Calculate number of photoelectrons produced by a single MCPoint in a single SiPM:
        N_pe = 10000 * ΔE [MeV] * f_birks * f_onsager * f_cone * S_att * f_fresnel * f_area * PDE (0.50)  [* f_surf if the
        optional surface layer is enabled].
        Returns 0.0 for small SiPMs.
        """
        det_id, _, _, _, _, pt_eloss = self._extract_point_info(point)
        if self.is_small_sipm(det_id, sipm_num):
            return 0.0
        de = eloss_mev if eloss_mev is not None else pt_eloss

        f_birks = self.get_fbirks(point, eloss_mev=de)
        f_onsager = self.get_fonsager(point, eloss_mev=de)
        f_cone = self.get_fcone(point, sipm_num)
        s_att = self.get_Satt(point, sipm_num, include_mirror_in_trigger=include_mirror_in_trigger)
        f_fresnel = self.get_ffresnel(point, sipm_num)
        f_area = self.get_farea(point, sipm_num)

        n_pe = LIGHT_YIELD * de * f_birks * f_onsager * f_cone * s_att * f_fresnel * f_area * self.sipm.pde
        if getattr(self, "surface_layer", None) is not None:
            n_pe *= self.get_fsurf(point)
        if hasattr(self, "_k_factors") and self._k_factors:
            k_val = self.get_reduction_factor(det_id, sipm_num)
            n_pe *= k_val
        return float(n_pe)

    def group_mcpoints_by_bar(
        self,
        mcpoints: Any,
        time_window: Optional[float] = None,
    ) -> Dict[int, List[List[Any]]]:
        """Group MCPoints by bar (detID) matching DigiTaskSND::digitizeMuFilter."""
        bar_points: Dict[int, List[Any]] = {}

        n_pts = len(mcpoints) if hasattr(mcpoints, "__len__") else (
            mcpoints.GetEntries() if hasattr(mcpoints, "GetEntries") else 0
        )
        iterator = mcpoints if not hasattr(mcpoints, "GetEntries") else [mcpoints.At(i) for i in range(n_pts)]

        for p in iterator:
            if not p:
                continue
            det_id, _, _, _, _, _ = self._extract_point_info(p)
            if det_id not in bar_points:
                bar_points[det_id] = []
            bar_points[det_id].append(p)

        clustered: Dict[int, List[List[Any]]] = {}
        for det_id, pts in bar_points.items():
            if time_window is None:
                clustered[det_id] = [pts]
            else:
                pts_sorted = sorted(pts, key=lambda p: self._extract_point_info(p)[4])
                clusters = []
                curr_cluster = [pts_sorted[0]]
                for p in pts_sorted[1:]:
                    prev_t = self._extract_point_info(curr_cluster[-1])[4]
                    curr_t = self._extract_point_info(p)[4]
                    if (curr_t - prev_t) <= time_window:
                        curr_cluster.append(p)
                    else:
                        clusters.append(curr_cluster)
                        curr_cluster = [p]
                if curr_cluster:
                    clusters.append(curr_cluster)
                clustered[det_id] = clusters

        return clustered

    def light_arrivals(
        self,
        points: Any,
        sipm_num: int,
        det_id: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Photoelectron arrival-time distribution at one SiPM, as components (n_pe [p.e.], arrival time [ns]): the
        output of the light transport, input to photocurrent / get_fpeak_exact / threshold_crossings.

        Per MCPoint and light path of light_paths (direct; mirror of single-ended bars; far-end reflection at a gel
        end): N_pe of get_sipm_pe (incl. attenuation and this SiPM's k) x the path's relative intensity, arriving at
        t_point + path / v (v = light_speed_cm_ns). arrival_model "transport": each path split into ARRIVAL_N_SUB
        equal-light parts at the inverse speeds of the transport directions (_arrival_inverse_speeds; the reflected
        band of a gel end in its own, steeper class), scaled so that the direct class has mean delay path / v.
        The scintillation emission time is not included here: it is part of the one-p.e. pulse.
        """
        pts_list = [points] if hasattr(points, "GetDetectorID") or isinstance(points, dict) else list(points)
        if det_id is None:
            if not pts_list:
                return np.zeros(0), np.zeros(0)
            det_id = self._extract_point_info(pts_list[0])[0]
        v = self.light_speed_cm_ns(det_id)
        spread = self.arrival_model == "transport" and self.attenuation_model == "transport"
        if spread:
            w, t, r_wall = self._transport_params(det_id)
            gel = self.has_gel(det_id, sipm_num)
            direct_lo = _CUT_GEL if (gel and self.gel_contact_fraction >= 0.5) else _CUT_AIR
            inv_dir = _arrival_inverse_speeds(w, t, r_wall, direct_lo, 1.0)
            inv_band = (_arrival_inverse_speeds(w, t, r_wall, _CUT_GEL, _CUT_AIR)
                        if (gel and self.n_sides(det_id) == 2) else None)
            step = float(_TRANSPORT_D_GRID[1] - _TRANSPORT_D_GRID[0])
        n_pe: List[float] = []
        t_arr: List[float] = []
        for p in pts_list:
            _, _, _, _, t_pt, eloss = self._extract_point_info(p)
            if eloss <= 0.0:
                continue
            pe_dir = self.get_sipm_pe(p, sipm_num=sipm_num, include_mirror_in_trigger=False)
            if pe_dir <= 0.0:
                continue
            d = self.get_distance_to_sipm(p, sipm_num)
            paths = self.light_paths(det_id, sipm_num, d)
            for k_path, (amp, path) in enumerate(paths):
                n_k = pe_dir * amp / paths[0][0]
                if not spread:
                    n_pe.append(n_k)
                    t_arr.append(t_pt + path / v)
                    continue
                i = min(int(round(path / step)), _TRANSPORT_D_GRID.size - 1)
                inv = inv_band[i] if (k_path > 0 and inv_band is not None) else inv_dir[i]
                inv = inv / (v * float(inv_dir[i].mean()))
                n_pe.extend([n_k / ARRIVAL_N_SUB] * ARRIVAL_N_SUB)
                t_arr.extend((t_pt + path * inv).tolist())
        return np.asarray(n_pe, dtype=np.float64), np.asarray(t_arr, dtype=np.float64)

    def _light_components(self, pts_list: List[Any], sipm_num: int, det_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Former name of light_arrivals (kept for scripts that call it)."""
        return self.light_arrivals(pts_list, sipm_num, det_id)

    def pulse_kernel_terms(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        One-p.e. current pulse as a sum of exponentials: K(t) = sum_m c_m exp(-t / tau_m), t >= 0,
        normalized to unit area. Returns (c, tau [ns], peak value of K [1/ns]).

        emission(t) = (e^{-t/tau_d} - e^{-t/tau_r}) / (tau_d - tau_r)   (scintillation, tau_r = 0 -> e^{-t/tau_d}/tau_d)
        h(t)        = (e^{-t/tau_rec} - e^{-t/tau_in}) / (tau_rec - tau_in)  (electronics_model only)
        K = emission (x) h, using  e^{-t/a} (x) e^{-t/b} = a b / (a - b) (e^{-t/a} - e^{-t/b}).
        """
        if self._kernel_cache is not None:
            return self._kernel_cache
        tau_d = DECAY_TIME_NS
        tau_r = RISE_TIME_NS if getattr(self, "include_rise_time", True) else 0.0
        if tau_r > 0.0:
            em = [(1.0 / (tau_d - tau_r), tau_d), (-1.0 / (tau_d - tau_r), tau_r)]
        else:
            em = [(1.0 / tau_d, tau_d)]
        if getattr(self, "electronics_model", True):
            t_in = self.tau_in_ns
            t_rec = self.sipm.tau_rec_ns
            if abs(t_in - t_rec) < 1e-6:
                t_rec *= 1.001
            hh = [(1.0 / (t_rec - t_in), t_rec), (-1.0 / (t_rec - t_in), t_in)]
            terms: Dict[float, float] = {}
            for ca, a in em:
                for cb, b in hh:
                    if abs(a - b) < 1e-9:
                        b *= 1.0001
                    f = ca * cb * a * b / (a - b)
                    terms[a] = terms.get(a, 0.0) + f
                    terms[b] = terms.get(b, 0.0) - f
            taus = np.array(sorted(terms), dtype=np.float64)
            c = np.array([terms[t] for t in taus], dtype=np.float64)
        else:
            c = np.array([x[0] for x in em], dtype=np.float64)
            taus = np.array([x[1] for x in em], dtype=np.float64)
        tg = np.concatenate([np.linspace(0.0, 5.0, 2001), np.linspace(5.0, 10.0 * taus.max(), 20001)])
        k = (c[None, :] * np.exp(-tg[:, None] / taus[None, :])).sum(1)
        i = int(np.argmax(k))
        lo, hi = tg[max(i - 1, 0)], tg[min(i + 1, tg.size - 1)]
        for _ in range(60):  # golden-section refinement of the single-pulse peak
            m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
            k1 = float((c * np.exp(-m1 / taus)).sum())
            k2 = float((c * np.exp(-m2 / taus)).sum())
            if k1 < k2:
                lo = m1
            else:
                hi = m2
        peak = float((c * np.exp(-0.5 * (lo + hi) / taus)).sum())
        self._kernel_cache = (c, taus, peak)
        self._kernel_tpeak = 0.5 * (lo + hi)
        return self._kernel_cache

    def kernel_peak_time_ns(self) -> float:
        """Time of the peak of the one-p.e. pulse after the p.e. arrival [ns]."""
        self.pulse_kernel_terms()
        return float(self._kernel_tpeak)

    def unit_peak_kernel(self, dt: np.ndarray) -> np.ndarray:
        """One-p.e. pulse shape normalized to peak 1 (0 for dt < 0)."""
        c, taus, peak = self.pulse_kernel_terms()
        dt = np.asarray(dt, dtype=np.float64)
        out = np.zeros_like(dt)
        m = dt >= 0.0
        out[m] = (c[None, :] * np.exp(-dt[m][:, None] / taus[None, :])).sum(1) / peak
        return out

    def get_fpeak_exact(self, n_pe: np.ndarray, t_arr: np.ndarray) -> float:
        """
        Peak degradation factor from the summed pulse waveform, computed without a global time grid:

            I(t)   = sum_i n_i * K(t - t_i),   K = one-p.e. pulse (pulse_kernel_terms), K(t) = sum_m c_m e^{-t/tau_m}
            f_peak = max_t I(t) / (peak of K * sum_i n_i)

        f_peak = 1 when all light arrives at once. Bucket sweep: with arrivals sorted, keep one amplitude
        per time constant, A_m <- A_m * exp(-dt / tau_m) + n_k at each arrival. Between arrivals k and
        k+1, I(t_k + s) = sum_m c_m A_m e^{-s/tau_m}. With two time constants (legacy emission-only pulse)
        the single stationary point is solved in closed form; in general (4 time constants with the
        electronics model) each gap is scanned on 48 geometric points and the best bracket refined by
        golden section (relative accuracy < 1e-6).
        """
        n_pe = np.asarray(n_pe, dtype=np.float64)
        t_arr = np.asarray(t_arr, dtype=np.float64)
        tot = float(np.sum(n_pe))
        if n_pe.size <= 1 or tot <= 0.0:
            return 1.0
        c, taus, k_peak = self.pulse_kernel_terms()
        order = np.argsort(t_arr, kind="stable")
        n_s = n_pe[order]
        t_s = t_arr[order]
        n = n_s.size
        # amplitudes just after each arrival: A[k, m]
        amp = np.empty((n, taus.size))
        cur = np.zeros(taus.size)
        for k in range(n):
            if k:
                cur *= np.exp(-(t_s[k] - t_s[k - 1]) / taus)
            cur += n_s[k]
            amp[k] = cur
        gaps = np.append(np.diff(t_s), np.inf)
        s_max = np.minimum(gaps, 12.0 * taus.max())
        coef = amp * c[None, :]                                      # (n, M)

        def wave(k_idx: np.ndarray, s: np.ndarray) -> np.ndarray:
            return (coef[k_idx][..., :] * np.exp(-s[..., None] / taus)).sum(-1)

        u = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 47)])      # fractions of each gap
        s_grid = s_max[:, None] * u[None, :]                         # (n, 48)
        vals = (coef[:, None, :] * np.exp(-s_grid[..., None] / taus)).sum(-1)
        flat = int(np.argmax(vals))
        k_best, j_best = divmod(flat, u.size)
        best = float(vals[k_best, j_best])
        # refine around the best grid point (and the runner-up gap, in case of near ties)
        cands = {k_best}
        second = np.argsort(vals.max(1))[-2] if n > 1 else k_best
        cands.add(int(second))
        for kb in cands:
            jb = int(np.argmax(vals[kb]))
            lo = s_grid[kb, max(jb - 1, 0)]
            hi = s_grid[kb, min(jb + 1, u.size - 1)]
            ki = np.array([kb])
            for _ in range(50):
                m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
                if wave(ki, np.array([m1]))[0] < wave(ki, np.array([m2]))[0]:
                    lo = m1
                else:
                    hi = m2
            best = max(best, float(wave(ki, np.array([0.5 * (lo + hi)]))[0]))
        return float(min(best / k_peak / tot, 1.0))

    def _sweep(self, n_pe: np.ndarray, t_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Arrivals sorted in time and the kernel-term amplitudes just after each: (t_sorted, A[k, m]) with
        I(t) = sum_m c_m A[k, m] exp(-(t - t_k) / tau_m) for t_k <= t < t_{k+1}."""
        _, taus, _ = self.pulse_kernel_terms()
        o = np.argsort(t_arr, kind="stable")
        t_s, n_s = np.asarray(t_arr, np.float64)[o], np.asarray(n_pe, np.float64)[o]
        amp = np.empty((t_s.size, taus.size)); cur = np.zeros(taus.size)
        for k in range(t_s.size):
            if k:
                cur = cur * np.exp(-(t_s[k] - t_s[k - 1]) / taus)
            cur = cur + n_s[k]
            amp[k] = cur
        return t_s, amp

    @staticmethod
    def _sweep_eval(t_s: np.ndarray, amp: np.ndarray, c: np.ndarray, taus: np.ndarray, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, np.float64))
        k = np.searchsorted(t_s, t, side="right") - 1
        out = np.zeros(t.size)
        m = k >= 0
        dt = (t[m] - t_s[k[m]])[:, None]
        out[m] = (c[None, :] * amp[k[m]] * np.exp(-dt / taus[None, :])).sum(1)
        return out

    def photocurrent(self, n_pe: np.ndarray, t_arr: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        SiPM current at times t from the light_arrivals components, convolved analytically with the one-p.e. pulse
        (pulse_kernel_terms: scintillation emission (x) SiPM + input stage):
            I(t) = sum_i n_i K(t - t_i) / K_peak     [p.e. peak-equivalents; x _effective_1pe_current_ua() -> uA]
        One p.e. alone peaks at 1; all light at one time peaks at sum n_i.
        """
        n_pe = np.asarray(n_pe, np.float64)
        if n_pe.size == 0:
            return np.zeros(np.atleast_1d(t).size)
        c, taus, k_peak = self.pulse_kernel_terms()
        t_s, amp = self._sweep(n_pe, t_arr)
        return self._sweep_eval(t_s, amp, c, taus, t) / k_peak

    def threshold_crossings(self, n_pe: np.ndarray, t_arr: np.ndarray, levels: Dict[str, float],
                            step_ns: float = 0.02) -> Dict[str, float]:
        """
        First time [ns] at which photocurrent(t) reaches each level [p.e. peak-equivalents] (NaN if never), i.e. the
        discriminator crossing with time walk. Scan on step_ns up to the last arrival + kernel peak time (the sum
        decreases after it), then bisection (< 1 ps).
        """
        return self._first_crossings(self._wave_scan(n_pe, t_arr, step_ns), levels)

    def _wave_scan(self, n_pe: np.ndarray, t_arr: np.ndarray, step_ns: float = 0.02) -> Optional[Tuple[np.ndarray, ...]]:
        """photocurrent on a step_ns scan from the first arrival to the last + kernel peak time (None without light)."""
        n_pe = np.asarray(n_pe, np.float64)
        if n_pe.size == 0 or n_pe.sum() <= 0.0:
            return None
        c, taus, k_peak = self.pulse_kernel_terms()
        t_s, amp = self._sweep(n_pe, t_arr)
        tq = np.arange(t_s[0], t_s[-1] + self.kernel_peak_time_ns() + 2.0 * step_ns, step_ns)
        return t_s, amp, tq, self._sweep_eval(t_s, amp, c, taus, tq) / k_peak

    def _first_crossings(self, scan: Optional[Tuple[np.ndarray, ...]], levels: Dict[str, float]) -> Dict[str, float]:
        out = {b: float("nan") for b in levels}
        if scan is None:
            return out
        c, taus, k_peak = self.pulse_kernel_terms()
        t_s, amp, tq, iq = scan
        for b, lev in levels.items():
            above = np.flatnonzero(iq >= lev)
            if above.size == 0:
                continue
            j = int(above[0])
            if j == 0:
                out[b] = float(tq[0]); continue
            lo, hi = tq[j - 1], tq[j]
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                if self._sweep_eval(t_s, amp, c, taus, np.array([mid]))[0] / k_peak >= lev:
                    hi = mid
                else:
                    lo = mid
            out[b] = float(hi)
        return out

    def get_sipm_charge_and_peak(
        self,
        points: Any,
        det_id: Optional[int] = None,
        include_mirror_in_trigger: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Per-SiPM (charge, peak) in p.e. for one bar, summed over the given MCPoints.

          charge_pe[ch] : total p.e. = what the QDC integrates. No dependence on arrival times.
          peak_pe[ch]   : single-pulse-equivalent peak = charge_pe * f_peak(side), the quantity the
                          discriminator compares with get_sipm_threshold_pe().

        f_peak per bar end (all SiPMs of one end share the light arrival pattern; only k differs):
          peak_method "exact"   : get_fpeak_exact on the light components (default)
          peak_method "formula" : legacy Gaussian approximation get_fdisp (1/sqrt(1+(sigma_t/tau)^2))
          include_dispersion=False -> f_peak = 1.
        Mirror light on single-ended vertical bars is always part of the charge; with "exact" it
        also enters the peak at its (later) arrival time. `include_mirror_in_trigger` only matters
        for "formula" (legacy behaviour: mirror light added to the prompt peak).
        """
        if hasattr(points, "GetDetectorID") or isinstance(points, dict):
            pts_list = [points]
        elif hasattr(points, "__iter__"):
            pts_list = list(points)
        else:
            pts_list = [points]
        if det_id is None:
            if not pts_list:
                return np.zeros(0), np.zeros(0)
            det_id, _, _, _, _, _ = self._extract_point_info(pts_list[0])

        n_sipms = self.get_num_sipms(det_id)
        charge = np.zeros(n_sipms, dtype=np.float64)
        peak = np.zeros(n_sipms, dtype=np.float64)
        if not pts_list:
            return charge, peak

        sides: Dict[str, int] = {}
        for s_idx in range(n_sipms):
            if self.is_small_sipm(det_id, s_idx):
                continue
            sides.setdefault(self.decode_sipm_side(det_id, s_idx), s_idx)

        method = getattr(self, "peak_method", "exact")
        base: Dict[str, float] = {}
        fpk: Dict[str, float] = {}
        for side, rep in sides.items():
            rep_k = self.get_reduction_factor(det_id, rep)
            inv_k = (1.0 / rep_k) if rep_k > 0.0 else 1.0
            n_pe, t_arr = self.light_arrivals(pts_list, rep, det_id)
            base[side] = float(np.sum(n_pe)) * inv_k
            if not getattr(self, "include_dispersion", True):
                fpk[side] = 1.0
            elif method == "formula":
                fpk[side] = self.get_fdisp(pts_list, sipm_num=rep, det_id=det_id)
            else:
                fpk[side] = self.get_fpeak_exact(n_pe, t_arr)
            if method == "formula":
                # legacy: charge without mirror unless requested (matches the old get_sipm_pes)
                base[side] = sum(self.get_sipm_pe(p, sipm_num=rep, include_mirror_in_trigger=include_mirror_in_trigger)
                                 for p in pts_list) * inv_k

        for s_idx in range(n_sipms):
            if self.is_small_sipm(det_id, s_idx):
                continue
            side = self.decode_sipm_side(det_id, s_idx)
            charge[s_idx] = base[side] * self.get_reduction_factor(det_id, s_idx)
            peak[s_idx] = charge[s_idx] * fpk[side]
        return charge, peak

    def get_sipm_qdc(
        self,
        points: Any,
        det_id: Optional[int] = None,
        g_q: Optional[float] = None,
        offset_pc: Optional[float] = None,
    ) -> np.ndarray:
        """
        Simulated recorded QDC per SiPM: integrated charge (get_sipm_charge_and_peak, p.e.) converted with the front
        end, i.e. including the QDC zero offset, so charges below the offset give negative QDC as in data; then, if
        qdc_saturation, the integrator ceiling (apply_tofpet_qdc_response, no floor). g_q and offset_pc default to
        the front end's (self.tofpet.g_q, self.tofpet.q_off_pc). Whether a channel is recorded is decided separately.
        """
        fe = self.tofpet.replace(**({"g_q": float(g_q)} if g_q is not None else {}),
                                 **({"q_off_pc": float(offset_pc)} if offset_pc is not None else {}))
        charge = self.get_sipm_charge_and_peak(points, det_id=det_id)[0]
        q_pc = np.asarray(charge, dtype=np.float64) * self.sipm.q_1pe_pc
        qdc = fe.charge_pc_to_qdc(q_pc)
        if self.qdc_saturation:
            qdc = apply_tofpet_qdc_response(qdc, q_floor=None)
        return qdc

    def pe_per_qdc(self) -> float:
        """Primary p.e. per QDC count of this SiPM and front end (scale only; the zero offset is tofpet.q_off_qdc)."""
        return self.sipm.pe_per_qdc(self.tofpet.pc_per_qdc)

    def get_sipm_pes(
        self,
        points: Any,
        include_mirror_in_trigger: bool = False,
        det_id: Optional[int] = None,
    ) -> np.ndarray:
        """
        Peak-equivalent photoelectrons per SiPM (trigger quantity, compare with the threshold).
        For the integrated charge (QDC) use get_sipm_charge_and_peak()[0].
        """
        return self.get_sipm_charge_and_peak(points, det_id=det_id,
                                             include_mirror_in_trigger=include_mirror_in_trigger)[1]

    def eval_sipm_triggers(
        self,
        points: Any,
        sipm_configs: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        det_id: Optional[int] = None,
        include_mirror: bool = True,
        decay_ns: float = DECAY_TIME_NS,
        rise_ns: float = 0.0,
        prop_speed_cm_ns: Optional[float] = None,
        dt_step_ns: float = 0.1,
        window_before_ns: float = 2.0,
        window_after_ns: float = 25.0,
        sample_photons: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Evaluate the T1, T2 and E discriminator crossings for every large SiPM channel on a bar
        using MCPoint positions, propagation time, optional bottom-mirror reflection,
        and the scintillation decay time (2.1 ns). The E branch is assumed to see the same pulse shape.

        `sipm_configs` can be None, a single dict applied to all channels on the bar,
        or a list of per-channel dicts (length == n_sipms) overriding the front end (self.tofpet) with keys
        thr_t1, thr_t2, thr_e, lsb_thr_t1, lsb_thr_t2, lsb_thr_e, g_t, g_e, trig_t, trig_q, trig_e
        (DAQ configuration names, see TOFPET.for_channel), and optionally
          - i_1pe_ua (float)                  <- peak current of one p.e. [uA] (legacy pulse model only)
        Per-channel front end (thresholds, DAC steps, noise) if loaded (see `frontend`). With threshold_noise, each
        channel gets one Gaussian noise sample (rng) common to its discriminators.
        hit_qualified: all discriminators required by trig_t / trig_q / trig_e fired.
        p_hit: probability of a valid hit for this peak current (channel_fire_probability; 0/1 without noise).
        t_t1_ns / t_t2_ns / t_e_ns: discriminator crossing times [ns, MC time frame] incl. time walk (NaN if not fired).

        Waveform (self.trigger_waveform): "analytic" uses light_arrivals + photocurrent (decay_ns, rise_ns,
        prop_speed_cm_ns, dt_step_ns and the windows are not used; the pulse is pulse_kernel_terms); "grid" the
        earlier grid waveform (prop_speed_cm_ns None -> light_speed_cm_ns; sample_photons only here).
        """
        if hasattr(points, "GetDetectorID") or isinstance(points, dict):
            pts_list = [points]
        elif hasattr(points, "__iter__"):
            pts_list = list(points)
        else:
            pts_list = [points]

        if det_id is None and pts_list:
            det_id, _, _, _, _, _ = self._extract_point_info(pts_list[0])
        if det_id is None:
            raise ValueError("det_id must be provided when points is empty.")

        n_sipms = self.get_num_sipms(det_id)

        if sipm_configs is None:
            cfg_list = [{} for _ in range(n_sipms)]
        elif isinstance(sipm_configs, dict):
            cfg_list = [sipm_configs for _ in range(n_sipms)]
        else:
            cfg_list = list(sipm_configs)
            if len(cfg_list) != n_sipms:
                raise ValueError(
                    f"Expected {n_sipms} sipm_configs for det_id={det_id}, got {len(cfg_list)}"
                )

        t1_fired = np.zeros(n_sipms, dtype=bool)
        t2_fired = np.zeros(n_sipms, dtype=bool)
        e_fired = np.zeros(n_sipms, dtype=bool)
        hit_qualified = np.zeros(n_sipms, dtype=bool)
        peak_current_ua = np.zeros(n_sipms, dtype=np.float64)
        p_hit = np.zeros(n_sipms, dtype=np.float64)

        t_cross = {b: np.full(n_sipms, np.nan) for b in ("t1", "t2", "e")}

        def _result() -> Dict[str, np.ndarray]:
            return {"t1_fired": t1_fired, "t2_fired": t2_fired, "e_fired": e_fired, "hit_qualified": hit_qualified,
                    "peak_current_ua": peak_current_ua, "p_hit": p_hit,
                    "t_t1_ns": t_cross["t1"], "t_t2_ns": t_cross["t2"], "t_e_ns": t_cross["e"]}

        if not pts_list:
            return _result()
        if rng is None:
            rng = np.random.default_rng()

        if self.trigger_waveform == "analytic":
            if sample_photons:
                raise ValueError("sample_photons needs trigger_waveform='grid'")
            light: Dict[str, Tuple[Any, ...]] = {}
            for ch in range(n_sipms):
                if self.is_small_sipm(det_id, ch):
                    continue
                side = self.decode_sipm_side(det_id, ch)
                if side not in light:       # first large SiPM of the side; light per unit k (all SiPMs of a side share it)
                    n_pe, t_arr = self.light_arrivals(pts_list, ch, det_id)
                    k_rep = self.get_reduction_factor(det_id, ch)
                    n_pe = n_pe / k_rep if k_rep > 0.0 else n_pe
                    tot = float(n_pe.sum())
                    if not self.include_dispersion and tot > 0.0:   # f_peak = 1: all light at its mean arrival time
                        n_pe, t_arr = np.array([tot]), np.array([float(np.average(t_arr, weights=n_pe))])
                    fpk = self.get_fpeak_exact(n_pe, t_arr) if tot > 0.0 else 1.0
                    light[side] = (n_pe, t_arr, tot, fpk, self._wave_scan(n_pe, t_arr))
                n_pe, t_arr, tot, fpk, scan = light[side]
                tp = self.channel_tofpet(cfg_list[ch] or None, det_id, ch)
                scale = self._effective_1pe_current_ua(cfg_list[ch]) * self.get_reduction_factor(det_id, ch)
                i_peak = scale * tot * fpk
                peak_current_ua[ch] = i_peak
                z = float(rng.standard_normal()) if self.threshold_noise else 0.0
                thr = {b: tp.threshold_ua(b) - z * tp.noise_ua(b) for b in ("t1", "t2", "e")}
                fired = {b: i_peak >= thr[b] for b in thr}
                t1_fired[ch], t2_fired[ch], e_fired[ch] = fired["t1"], fired["t2"], fired["e"]
                hit_qualified[ch] = all(fired[b] for b in tp.required_branches())
                p_hit[ch] = self.channel_fire_probability(i_peak, cfg_list[ch] or None, det_id, ch)
                lev = {b: thr[b] / scale for b in thr if fired[b] and scale > 0.0}
                if lev:
                    for b, tv in self._first_crossings(scan, lev).items():
                        # a level within rounding of the peak: crossing at the latest possible peak time
                        t_cross[b][ch] = tv if np.isfinite(tv) else float(t_arr.max() + self.kernel_peak_time_ns())
            return _result()

        use_mirror = bool(include_mirror and self.is_vertical(det_id) and self.n_sides(det_id) == 1)
        bar_len = self.get_bar_length(det_id)
        v_light = float(prop_speed_cm_ns) if prop_speed_cm_ns else self.light_speed_cm_ns(det_id)

        arr_times = []
        for p in pts_list:
            _, _, _, _, t_pt, _ = self._extract_point_info(p)
            d0 = self.get_distance_to_sipm(p, 0)
            arr_times.append(t_pt + d0 / v_light)
            if use_mirror:
                arr_times.append(t_pt + (2.0 * bar_len - d0) / v_light)
            elif not self.is_vertical(det_id):        # light reflected by the far end (gel-end band, transport model)
                arr_times.append(t_pt + (bar_len + max(d0, bar_len - d0)) / v_light)

        t_grid = np.arange(
            min(arr_times) - window_before_ns,
            max(arr_times) + (max(window_after_ns, 4.0 * self.tau_in_ns)
                              if getattr(self, "electronics_model", True) else window_after_ns) + dt_step_ns,
            dt_step_ns,
            dtype=np.float64,
        )

        side_waves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        unique_sides = set(self.decode_sipm_side(det_id, ch) for ch in range(n_sipms))

        for side in unique_sides:
            ref_ch = 0 if side in ("left", "top") else (8 if n_sipms == 16 else 1)
            i_eff_1pe = self._effective_1pe_current_ua(cfg_list[ref_ch])

            # Pulses as (start time [ns], amplitude [p.e.]); summed on the grid below.
            pulses: List[Tuple[float, float]] = []

            def add_pulse(t0: float, pe: float) -> None:
                if sample_photons:
                    n_ph = int(rng.poisson(pe))
                    if n_ph > 0:
                        for dt_e in rng.exponential(decay_ns, size=n_ph):
                            pulses.append((t0 + float(dt_e), 1.0))
                else:
                    pulses.append((t0, pe))

            for p in pts_list:
                _, _, _, _, t_pt, pt_eloss = self._extract_point_info(p)
                d = self.get_distance_to_sipm(p, ref_ch)
                f_birks = self.get_fbirks(p, eloss_mev=pt_eloss) if getattr(self, "include_birks", True) else 1.0
                f_onsager = self.get_fonsager(p, eloss_mev=pt_eloss) if getattr(self, "include_birks", True) else 1.0
                base_pe = (
                    LIGHT_YIELD
                    * pt_eloss
                    * f_birks
                    * f_onsager
                    * self.get_fcone(p, ref_ch)
                    * self.get_ffresnel(p, ref_ch)
                    * self.get_farea(p, ref_ch)
                    * self.sipm.pde
                )

                for k_path, (amp, path) in enumerate(self.light_paths(det_id, ref_ch, d)):
                    if k_path == 0 or use_mirror or not self.is_vertical(det_id):
                        add_pulse(t_pt + path / v_light, base_pe * amp)

            # Include every pulse start time in the grid: with zero rise time the summed
            # waveform peaks exactly at one of them, which a fixed-step grid would miss
            # (up to exp(-dt_step/decay) ~ 5% low for 0.1 ns / 2.1 ns).
            side_grid = np.union1d(t_grid, np.array([t0 for t0, _ in pulses], dtype=np.float64))
            i_wave = np.zeros_like(side_grid)
            for t0, pe in pulses:
                if getattr(self, "electronics_model", True):
                    i_wave += i_eff_1pe * pe * self.unit_peak_kernel(side_grid - t0)
                else:
                    i_wave += i_eff_1pe * pe * _pulse_kernel(side_grid - t0, decay_ns=decay_ns, rise_ns=rise_ns)

            side_waves[side] = (side_grid, i_wave)

        for ch in range(n_sipms):
            if self.is_small_sipm(det_id, ch):
                t1_fired[ch] = False
                t2_fired[ch] = False
                hit_qualified[ch] = False
                peak_current_ua[ch] = 0.0
                continue

            tp = self.channel_tofpet(cfg_list[ch] or None, det_id, ch)

            ch_side = self.decode_sipm_side(det_id, ch)
            side_t, i_wave = side_waves[ch_side]
            k_val = self.get_reduction_factor(det_id, ch)
            i_peak = float(np.max(i_wave) * k_val) if len(i_wave) > 0 else 0.0
            peak_current_ua[ch] = i_peak

            # discriminator noise: one input-current offset per channel, common to T1 / T2 / E (in units of each
            # discriminator's own noise width, which differ through the DAC steps)
            z = float(rng.standard_normal()) if self.threshold_noise else 0.0
            fired = {b: i_peak + z * tp.noise_ua(b) >= tp.threshold_ua(b) for b in ("t1", "t2", "e")}
            t1_fired[ch], t2_fired[ch], e_fired[ch] = fired["t1"], fired["t2"], fired["e"]
            hit_qualified[ch] = all(fired[b] for b in tp.required_branches())
            p_hit[ch] = self.channel_fire_probability(i_peak, cfg_list[ch] or None, det_id, ch)
            for b in ("t1", "t2", "e"):
                if fired[b]:
                    t_cross[b][ch] = float(side_t[np.argmax(i_wave * k_val >= tp.threshold_ua(b) - z * tp.noise_ua(b))])

        return _result()

    FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "data", "calibration", "frontend")
    _FRONTEND_KEYS = ("thr_t1", "thr_t2", "thr_e", "step_t1_mv", "step_t2_mv", "step_e_mv",
                      "noise_t1_steps", "noise_t2_steps", "noise_e_steps", "q_off_pc")

    def load_frontend(self, conf_or_path: str) -> None:
        """Per-channel front end (thresholds, DAC steps, noise) from a frontend_channels.py json (see __init__)."""
        path = conf_or_path
        if not path.endswith(".json"):
            path = os.path.join(self.FRONTEND_DIR, f"{conf_or_path.rstrip('_')}_frontend.json")
        with open(path, "r") as fh:
            d = json.load(fh)
        self._frontend.clear(); self._frontend_tp.clear()
        for c in d["US"].values():
            vals = {k: c[k] for k in self._FRONTEND_KEYS if c.get(k) is not None}
            self._frontend[(int(c["det_id"]), int(c["sipm"]))] = vals
        self.frontend_conf = d.get("method", {}).get("conf", os.path.basename(path))

    def channel_tofpet(self, sipm_config: Optional[Dict[str, Any]] = None, det_id: Optional[int] = None,
                       sipm_num: Optional[int] = None) -> TOFPET:
        """The front end of one channel: self.tofpet, with the per-channel front end (if loaded, for det_id / sipm_num)
        and then the DAQ settings in sipm_config applied."""
        tp = self.tofpet
        if det_id is not None and sipm_num is not None and self._frontend:
            key = (int(det_id), int(sipm_num))
            tp = self._frontend_tp.get(key)
            if tp is None:
                v = self._frontend.get(key)
                if v is None:
                    tp = self.tofpet
                else:
                    kw = {k: (int(round(x)) if k.startswith("thr_") else float(x)) for k, x in v.items()}
                    tp = self.tofpet.replace(**kw)
                self._frontend_tp[key] = tp
        return tp.for_channel(sipm_config) if sipm_config else tp

    def _sipm_threshold_currents(self, sipm_config: Optional[Dict[str, Any]] = None, det_id: Optional[int] = None,
                                 sipm_num: Optional[int] = None) -> Dict[str, Any]:
        """
        Discriminator threshold currents [uA] for one SiPM channel: i_t1_ua, i_t2_ua, i_e_ua, and i_req_ua, the peak
        current a valid hit needs under trig_t / trig_q / trig_e (the rule eval_sipm_triggers applies), plus the
        binding discriminator. See TOFPET.threshold_currents_ua.
        """
        return self.channel_tofpet(sipm_config, det_id, sipm_num).threshold_currents_ua()

    def channel_fire_probability(self, peak_ua: float, sipm_config: Optional[Dict[str, Any]] = None,
                                 det_id: Optional[int] = None, sipm_num: Optional[int] = None) -> float:
        """Probability that a pulse of this peak input current [uA] gives a valid hit, with the discriminator noise
        as one Gaussian input-current offset common to the required discriminators:
        P = 1 - Phi(max_b (thr_b - peak) / sigma_b). Sharp threshold if threshold_noise is off."""
        tp = self.channel_tofpet(sipm_config, det_id, sipm_num)
        req = tp.required_branches()
        if not req:
            return 1.0
        if not self.threshold_noise:
            return float(all(peak_ua >= tp.threshold_ua(b) for b in req))
        z = max((tp.threshold_ua(b) - peak_ua) / max(tp.noise_ua(b), 1e-12) for b in req)
        return float(0.5 * math.erfc(z / math.sqrt(2.0)))

    def _effective_1pe_current_ua(self, sipm_config: Optional[Dict[str, Any]] = None) -> float:
        """
        Peak current [uA] of one (primary) p.e. at the discriminator input.

        electronics_model: sipm.q_1pe_pc (charge per primary p.e. incl. crosstalk) x peak of the unit-area
        pulse (scintillation (x) SiPM/input stage), unless the config gives i_1pe_ua explicitly.
        Legacy: i_1pe_ua (default DEFAULT_I_1PE_UA) x PEAK_PULSE_FACTOR if include_rise_time.
        """
        cfg = sipm_config or {}
        if getattr(self, "electronics_model", True) and "i_1pe_ua" not in cfg:
            _, _, k_peak = self.pulse_kernel_terms()
            return float(self.sipm.q_1pe_pc * k_peak * 1e3)      # pC/ns = mA -> uA
        i_1pe = float(cfg.get("i_1pe_ua", DEFAULT_I_1PE_UA))
        return i_1pe * PEAK_PULSE_FACTOR if getattr(self, "include_rise_time", True) else i_1pe

    def get_sipm_threshold_pe(
        self,
        sipm_config: Optional[Dict[str, Any]] = None,
        det_id: Optional[int] = None,
        sipm_num: Optional[int] = None,
    ) -> float:
        """
        Calculate the equivalent single-SiPM instantaneous threshold in photoelectrons
        from the DAQ configuration:
        N_pe^th = i_req / i_1pe_eff, with i_req the current required by trig_t / trig_q
        (max(i_th_t1, i_th_t2) for the default t1_and_t2 / t2 configuration). With det_id / sipm_num: that channel's
        front end (per-channel, if loaded).
        """
        i_req = self._sipm_threshold_currents(sipm_config, det_id, sipm_num)["i_req_ua"]
        return float(i_req / self._effective_1pe_current_ua(sipm_config))

    def get_threshold_noise_pe(self, sipm_config: Optional[Dict[str, Any]] = None, branch: Optional[str] = None,
                               det_id: Optional[int] = None, sipm_num: Optional[int] = None) -> float:
        """
        Discriminator noise [p.e., rms] of the binding discriminator (or `branch`), from the baseline scans
        (TOFPET.noise_*_steps; per channel if the front end is loaded). Used as the threshold width by channel_fires
        and eval_sipm_triggers when threshold_noise is on.
        """
        tp = self.channel_tofpet(sipm_config, det_id, sipm_num)
        b = branch or tp.threshold_currents_ua()["binding"]
        if b == "none":
            return 0.0
        return float(tp.noise_ua(b) / self._effective_1pe_current_ua(sipm_config))

    def simulate_sipm_qdc(
        self,
        points: Any,
        det_id: int,
        sipm_ch: int,
        q_off: Optional[float] = None,
        ped_shift: float = 0.0,
        pe_per_qdc: Optional[float] = None,
        p_ct: Optional[float] = None,
        sigma_elec: float = 0.53,
        sigma_ped_shower: float = 1.53,
        sigma_walk_qdc: float = 1.53,
        q_max_ch: float = 160.0,
        q_bar_pos: Optional[float] = None,
        q_bar_max: Optional[float] = None,
        beta_lam: float = 0.65,
        lam_rel: float = 1.0,
        sat_p_single: float = 4.0,
        sipm_config: Optional[Dict[str, Any]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> SiPMQDCResult:
        """Explicit end-to-end SiPM pipeline from MuFilterPoint[] to reconstructed QDC and T1/T2/E crossings.

        Returns a `SiPMQDCResult` containing:
          - expected linear photoelectrons (`mu_pe`), arrival-time peak factor (`f_peak`), and peak current (`i_peak_ua`)
          - T1, T2, and E thresholds in uA, photoelectrons, and reconstructed QDC (`q_thr_rec_t1/t2/e`)
          - smeared linear charge (`q_pos`), post-saturation charge (`q_sat`), and reconstructed QDC (`q_rec`)
          - explicit crossing flags for each trigger branch (`t1_fired`, `t2_fired`, `e_fired`, `hit_qualified`).
        """
        if hasattr(points, "GetDetectorID") or isinstance(points, dict):
            pts_list = [points]
        elif hasattr(points, "__iter__"):
            pts_list = list(points)
        else:
            pts_list = [points]
        if rng is None:
            rng = np.random.default_rng()

        tp = self.channel_tofpet(sipm_config or None, det_id, sipm_ch)
        p_ct_eff = float(self.sipm.p_ct if p_ct is None else p_ct)
        q_off_eff = float(tp.q_off_qdc() if q_off is None else q_off)
        ppq_eff = float((tp.pc_per_qdc() / (self.sipm.gain * 1.602176634e-7)) if pe_per_qdc is None else pe_per_qdc)
        i_1pe_eff = float(self._effective_1pe_current_ua(sipm_config or {}))

        thr_ua = {b: float(tp.threshold_ua(b)) for b in ("t1", "t2", "e")}
        noise_ua = {b: float(tp.noise_ua(b)) for b in ("t1", "t2", "e")}

        if pts_list:
            n_pe_arr, t_arr = self.light_arrivals(pts_list, sipm_ch, det_id)
            mu_pe = float(n_pe_arr.sum())
            f_peak = float(self.get_fpeak_exact(n_pe_arr, t_arr)) if mu_pe > 0.0 else 1.0
        else:
            mu_pe, f_peak = 0.0, 1.0

        thr_pe, q_thr_rec = compute_branch_thresholds_qdc(
            thr_ua=thr_ua,
            i_1pe_eff_ua=i_1pe_eff,
            f_peak=f_peak,
            p_ct=p_ct_eff,
            pe_per_qdc=ppq_eff,
            q_off=q_off_eff,
            ped_shift=ped_shift,
        )

        # Smeared positive linear charge -> saturation -> reconstructed QDC
        q_pos = smear_sipm_photostatistics(mu_pe, p_ct_eff, ppq_eff, sigma_elec, rng)
        q_sat = apply_sipm_saturation(
            q_pos=q_pos,
            q_max_ch=q_max_ch,
            q_bar_pos=q_bar_pos,
            q_bar_max=q_bar_max,
            beta_lam=beta_lam,
            lam_rel=lam_rel,
            sat_p_single=sat_p_single,
        )
        q_rec = float(q_sat - q_off_eff + ped_shift + rng.normal(0.0, sigma_ped_shower))

        # Trigger peak current from smeared pre-saturation charge, checked explicitly against T1, T2, and E
        q_to_ua = (ppq_eff / (1.0 + p_ct_eff)) * i_1pe_eff * f_peak
        i_peak_ua = float(q_pos * q_to_ua)
        walk_ua = {b: float(sigma_walk_qdc * q_to_ua) for b in ("t1", "t2", "e")}
        fired, qualified = evaluate_branch_crossings(
            i_peak_ua=i_peak_ua,
            thr_ua=thr_ua,
            noise_ua=noise_ua,
            required_branches=tp.required_branches(),
            rng=rng,
            threshold_noise=self.threshold_noise,
            sigma_walk_ua=walk_ua if sigma_walk_qdc > 0.0 else None,
        )

        return SiPMQDCResult(
            det_id=int(det_id),
            sipm_ch=int(sipm_ch),
            mu_pe=mu_pe,
            f_peak=f_peak,
            i_peak_ua=i_peak_ua,
            pe_per_qdc=ppq_eff,
            q_off=q_off_eff,
            ped_shift=float(ped_shift),
            q_pos=q_pos,
            q_sat=q_sat,
            q_rec=q_rec,
            thr_ua_t1=thr_ua["t1"],
            thr_ua_t2=thr_ua["t2"],
            thr_ua_e=thr_ua["e"],
            thr_pe_t1=thr_pe["t1"],
            thr_pe_t2=thr_pe["t2"],
            thr_pe_e=thr_pe["e"],
            q_thr_rec_t1=q_thr_rec["t1"],
            q_thr_rec_t2=q_thr_rec["t2"],
            q_thr_rec_e=q_thr_rec["e"],
            t1_fired=fired["t1"],
            t2_fired=fired["t2"],
            e_fired=fired["e"],
            hit_qualified=qualified,
        )

    def get_lowest_trigger_threshold(
        self,
        points: Any,
        sipm_configs: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        det_id: Optional[int] = None,
        include_mirror: bool = True,
    ) -> Dict[str, Any]:
        """
        Determine the lowest photoelectron and energy deposit threshold required
        for the given MCPoint spatial configuration to trigger the bar (hit_qualified=True
        on at least one SiPM).

        Returns:
            Dict containing:
              - 'min_pe_threshold': Minimum photoelectrons required on the triggering SiPM
              - 'min_eloss_mev': Minimum total energy deposit [MeV] across points to trigger
              - 'triggering_channel': Channel index of the most sensitive SiPM
              - 'triggering_side': Readout side ('left', 'right', or 'top')
              - 'sipm_thresholds_pe': Array of p.e. thresholds for each SiPM
              - 'current_pes': Actual photoelectrons per SiPM from the input points
              - 'current_hit_qualified': Whether input points qualify a hit as-is
        """
        eval_res = self.eval_sipm_triggers(
            points,
            sipm_configs=sipm_configs,
            det_id=det_id,
            include_mirror=include_mirror,
        )

        pts_list = [points] if hasattr(points, "GetDetectorID") or isinstance(points, dict) else list(points)
        if det_id is None and pts_list:
            det_id, _, _, _, _, _ = self._extract_point_info(pts_list[0])
        if det_id is None:
            raise ValueError("det_id required")

        n_sipms = self.get_num_sipms(det_id)
        current_pes = self.get_sipm_pes(
            pts_list, include_mirror_in_trigger=include_mirror, det_id=det_id
        )

        cfg_list = (
            [sipm_configs for _ in range(n_sipms)] if isinstance(sipm_configs, dict)
            else (list(sipm_configs) if sipm_configs is not None else [{} for _ in range(n_sipms)])
        )

        sipm_th_pe = np.array([self.get_sipm_threshold_pe(cfg) for cfg in cfg_list], dtype=np.float64)
        i_req_ua = np.array([self._sipm_threshold_currents(cfg)["i_req_ua"] for cfg in cfg_list], dtype=np.float64)
        peak_ua = np.asarray(eval_res["peak_current_ua"], dtype=np.float64)

        sub, pl, bar = self.decode_detector_id(det_id)
        if getattr(self, "is_testbeam", False):
            if sub == 3 and pl > 0:
                return {
                    "min_pe_threshold": np.inf,
                    "min_eloss_mev": np.inf,
                    "triggering_channel": -1,
                    "triggering_side": "none",
                    "sipm_thresholds_pe": np.full(n_sipms, np.inf),
                    "current_pes": np.zeros(n_sipms),
                    "current_hit_qualified": False,
                }

        # Scale factors from the same waveform peak currents that decide hit_qualified, so that
        # min_scale <= 1 <=> current_hit_qualified (up to the linear-in-ΔE approximation).
        valid_mask = (peak_ua > 0.0) & ~np.array([self.is_small_sipm(det_id, ch) for ch in range(n_sipms)])
        if getattr(self, "is_testbeam", False) and sub == 3 and pl == 0 and bar >= 60:
            if len(valid_mask) > 1:
                valid_mask[1] = False

        scale_factors = np.full(n_sipms, np.inf)
        scale_factors[valid_mask] = i_req_ua[valid_mask] / peak_ua[valid_mask]

        best_ch = int(np.argmin(scale_factors))
        min_scale = float(scale_factors[best_ch])

        total_input_eloss = sum(self._extract_point_info(p)[5] for p in pts_list)
        min_eloss = total_input_eloss * min_scale
        min_pe = float(sipm_th_pe[best_ch])
        best_side = self.decode_sipm_side(det_id, best_ch)

        return {
            "min_pe_threshold": min_pe,
            "min_eloss_mev": min_eloss,
            "triggering_channel": best_ch,
            "triggering_side": best_side,
            "sipm_thresholds_pe": sipm_th_pe,
            "current_pes": current_pes,
            "current_hit_qualified": bool(np.any(eval_res["hit_qualified"])),
            "sipm_hit_qualified": eval_res["hit_qualified"],
            "peak_current_ua": eval_res["peak_current_ua"],
        }


_DEFAULT_CALCULATOR = MinPE()


def is_small_sipm(det_id: int, sipm_num: Union[int, str]) -> bool:
    return _DEFAULT_CALCULATOR.is_small_sipm(det_id, sipm_num)


def get_fcone(point: Any, sipm_num: Union[int, str]) -> float:
    return _DEFAULT_CALCULATOR.get_fcone(point, sipm_num)


def get_Satt(
    point: Any,
    sipm_num: Union[int, str],
    include_mirror_in_trigger: bool = False,
) -> float:
    return _DEFAULT_CALCULATOR.get_Satt(
        point, sipm_num, include_mirror_in_trigger=include_mirror_in_trigger
    )


def get_ffresnel(point: Any, sipm_num: Union[int, str]) -> float:
    return _DEFAULT_CALCULATOR.get_ffresnel(point, sipm_num)


def get_farea(point: Any, sipm_num: Union[int, str]) -> float:
    return _DEFAULT_CALCULATOR.get_farea(point, sipm_num)


def get_sipm_pe(
    point: Any,
    sipm_num: Union[int, str],
    include_mirror_in_trigger: bool = False,
    eloss_mev: Optional[float] = None,
) -> float:
    return _DEFAULT_CALCULATOR.get_sipm_pe(
        point, sipm_num, include_mirror_in_trigger=include_mirror_in_trigger, eloss_mev=eloss_mev
    )


def group_mcpoints_by_bar(
    mcpoints: Any,
    time_window: Optional[float] = None,
) -> Dict[int, List[List[Any]]]:
    return _DEFAULT_CALCULATOR.group_mcpoints_by_bar(mcpoints, time_window=time_window)


def get_sipm_pes(
    points: Any,
    include_mirror_in_trigger: bool = False,
    det_id: Optional[int] = None,
) -> np.ndarray:
    return _DEFAULT_CALCULATOR.get_sipm_pes(
        points, include_mirror_in_trigger=include_mirror_in_trigger, det_id=det_id
    )


get_sipm_pe_array = get_sipm_pes


def eval_sipm_triggers(
    points: Any,
    sipm_configs: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    det_id: Optional[int] = None,
    include_mirror: bool = True,
    decay_ns: float = DECAY_TIME_NS,
    rise_ns: float = 0.0,
    prop_speed_cm_ns: Optional[float] = None,
    dt_step_ns: float = 0.1,
    window_before_ns: float = 2.0,
    window_after_ns: float = 25.0,
    sample_photons: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Module-level wrapper for MinPE.eval_sipm_triggers."""
    return _DEFAULT_CALCULATOR.eval_sipm_triggers(
        points,
        sipm_configs=sipm_configs,
        det_id=det_id,
        include_mirror=include_mirror,
        decay_ns=decay_ns,
        rise_ns=rise_ns,
        prop_speed_cm_ns=prop_speed_cm_ns,
        dt_step_ns=dt_step_ns,
        window_before_ns=window_before_ns,
        window_after_ns=window_after_ns,
        sample_photons=sample_photons,
        rng=rng,
    )


def get_lowest_trigger_threshold(
    points: Any,
    sipm_configs: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    det_id: Optional[int] = None,
    include_mirror: bool = True,
) -> Dict[str, Any]:
    """Module-level wrapper for MinPE.get_lowest_trigger_threshold."""
    return _DEFAULT_CALCULATOR.get_lowest_trigger_threshold(
        points,
        sipm_configs=sipm_configs,
        det_id=det_id,
        include_mirror=include_mirror,
    )


@dataclass(frozen=True)
class SiPMQDCResult:
    """Explicit result for one SiPM channel from MC points to reconstructed QDC and T1/T2/E crossings."""

    det_id: int
    sipm_ch: int
    # Linear expectation and charge scale
    mu_pe: float
    f_peak: float
    i_peak_ua: float
    pe_per_qdc: float
    q_off: float
    ped_shift: float
    # Pre-saturation / post-saturation / reconstructed QDC
    q_pos: float
    q_sat: float
    q_rec: float
    # Thresholds for all three TOFPET2c branches in uA, p.e., and reconstructed QDC
    thr_ua_t1: float
    thr_ua_t2: float
    thr_ua_e: float
    thr_pe_t1: float
    thr_pe_t2: float
    thr_pe_e: float
    q_thr_rec_t1: float
    q_thr_rec_t2: float
    q_thr_rec_e: float
    # Explicit crossing decisions for each of T1, T2, and E + qualification
    t1_fired: bool
    t2_fired: bool
    e_fired: bool
    hit_qualified: bool


def smear_sipm_photostatistics(
    mu_pe: float,
    p_ct: float,
    pe_per_qdc: float,
    sigma_elec: float,
    rng: np.random.Generator,
) -> float:
    """Poisson primary p.e. + binomial optical crosstalk + quiet electronics noise -> positive linear QDC."""
    n_pe = int(rng.poisson(max(float(mu_pe), 0.0)))
    n_ct = int(rng.binomial(n_pe, float(p_ct)))
    q_lin = (n_pe + n_ct) / float(pe_per_qdc) + float(rng.normal(0.0, float(sigma_elec)))
    return float(max(q_lin, 0.0))


def apply_sipm_saturation(
    q_pos: float,
    q_max_ch: float,
    q_bar_pos: Optional[float] = None,
    q_bar_max: Optional[float] = None,
    beta_lam: float = 0.65,
    lam_rel: float = 1.0,
    sat_p_single: float = 4.0,
) -> float:
    """Multi-SiPM lambda-saturation when bar sums are given; single-SiPM soft clip otherwise."""
    q_max = max(float(q_max_ch), 1.0)
    if q_bar_pos is not None and q_bar_max is not None and q_bar_pos > 0.0:
        qb = float(q_bar_pos)
        qbm = max(float(q_bar_max), 1.0)
        fb = min(qb / qbm, 1.0)
        lam = float(beta_lam) * float(lam_rel) * (float(q_pos) / max(qb, 1e-6)) * (qbm / q_max)
        return float((1.0 - (1.0 - fb) ** lam) * q_max)
    p = float(sat_p_single)
    return float(q_pos / (1.0 + (q_pos / q_max) ** p) ** (1.0 / p))


def compute_branch_thresholds_qdc(
    thr_ua: Dict[str, float],
    i_1pe_eff_ua: float,
    f_peak: float,
    p_ct: float,
    pe_per_qdc: float,
    q_off: float,
    ped_shift: float = 0.0,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Convert T1/T2/E discriminator current thresholds [uA] into p.e. and reconstructed QDC thresholds."""
    denom = max(float(i_1pe_eff_ua) * float(f_peak), 1e-12)
    thr_pe: Dict[str, float] = {}
    q_thr_rec: Dict[str, float] = {}
    for b in ("t1", "t2", "e"):
        n_pe_b = float(thr_ua[b]) / denom
        thr_pe[b] = n_pe_b
        q_thr_rec[b] = n_pe_b * (1.0 + float(p_ct)) / float(pe_per_qdc) - float(q_off) + float(ped_shift)
    return thr_pe, q_thr_rec


def evaluate_branch_crossings(
    i_peak_ua: float,
    thr_ua: Dict[str, float],
    noise_ua: Dict[str, float],
    required_branches: Tuple[str, ...],
    rng: Optional[np.random.Generator] = None,
    threshold_noise: bool = True,
    sigma_walk_ua: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, bool], bool]:
    """Evaluate T1, T2, and E discriminator crossings using one common noise draw plus optional walk."""
    if rng is None:
        rng = np.random.default_rng()
    z = float(rng.standard_normal()) if threshold_noise else 0.0
    fired: Dict[str, bool] = {}
    for b in ("t1", "t2", "e"):
        sig_b = float(noise_ua.get(b, 0.0))
        if sigma_walk_ua is not None:
            sig_b = float(np.hypot(sig_b, float(sigma_walk_ua.get(b, 0.0))))
        fired[b] = bool(float(i_peak_ua) >= (float(thr_ua[b]) - z * sig_b))
    qualified = all(fired[b] for b in required_branches)
    return fired, qualified


if __name__ == "__main__":
    print("Running min_pe.py self-test with TOFPET2 trigger evaluation...")

    print(_DEFAULT_CALCULATOR.sipm.summary())
    print(_DEFAULT_CALCULATOR.tofpet.summary())

    pt_us1 = {"detID": 21000, "x": -30.0, "y": 10.0, "z": 400.0, "time": 10.0, "eloss": 1.70}
    trig_res = eval_sipm_triggers(pt_us1)
    print(f"\nUS1 Bar 21000 Trigger Result (1.70 MeV MIP):")
    print(f"  T1 Fired (16 SiPMs)     : {trig_res['t1_fired']}")
    print(f"  T2 Fired (16 SiPMs)     : {trig_res['t2_fired']}")
    print(f"  E Fired (16 SiPMs)      : {trig_res['e_fired']}")
    print(f"  Hit Qualified (16 SiPMs): {trig_res['hit_qualified']}")
    print(f"  Peak Current Left (Gel) : {trig_res['peak_current_ua'][0]:.2f} uA")
    print(f"  Peak Current Right (Air): {trig_res['peak_current_ua'][8]:.2f} uA")

    thresh_info = get_lowest_trigger_threshold(pt_us1)
    print(f"\nLowest Turn-On Threshold for US1 Bar 21000:")
    print(f"  Threshold on Triggering SiPM : {thresh_info['min_pe_threshold']:.2f} p.e.")
    print(f"  Triggering Channel / Side    : SiPM {thresh_info['triggering_channel']} ({thresh_info['triggering_side']})")
    print(f"  Minimum Turn-On Energy       : {thresh_info['min_eloss_mev']:.3f} MeV ({thresh_info['min_eloss_mev']*1e3:.1f} keV)")

    print("\nSelf-test finished successfully.")
