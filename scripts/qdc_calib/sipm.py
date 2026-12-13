"""
SiPM model for the MuFilter digitisation (used by min_pe.MinPE)
----------------------------------------------------------------
One object holds what the SiPM contributes to the light detection and to the current pulse at the TOFPET2 input:

- light detection:   active area, photon detection efficiency (PDE)
- charge:            gain (charge of one fired cell), optical crosstalk (mean charge per primary p.e. = e M / (1 - p_ct))
- pulse:             terminal capacitance C_T (tau_in = R_in x C_T with TOFPET.r_in_ohm), cell recovery time tau_rec
- noise:             dark count rate, breakdown voltage and its temperature coefficient (bookkeeping, not used by MinPE)

Presets:
    SiPM.ti18_2022()       MuFilter large SiPM as operated in TI18 2022 (default in MinPE): S14160-6050HS at the overvoltage
                           measured in notebooks/pars/tofpet.ipynb sec. 5b, Vover = 1.65 V (gain 1.53e6, crosstalk 3 %)
    SiPM.s14160_6050hs_at(v)  S14160-6050HS at overvoltage v, from the datasheet curves (p. 3)
    SiPM.s14160_6050hs()   S14160-6050HS datasheet table values at the recommended Vover = 2.7 V: 6 x 6 mm2, 50 um cells
    SiPM.s14160_3050hs()   Hamamatsu S14160-3050HS: 3 x 3 mm2, 500 pF (candidate for the small SiPMs; type to be confirmed)
    SiPM.s13360_3050pe()   Hamamatsu S13360-3050PE: 3 x 3 mm2, 320 pF (small SiPM type stated earlier; to be confirmed)
    SiPM.s13360_6050()     Hamamatsu S13360-6050 (not used in the MuFilter; kept for comparisons)
    SiPM.legacy()          = s14160_6050hs() (the values MinPE used before this class)

Sources: Hamamatsu S14160/S14161 series datasheet KAPD1064E (sipm/s14160_s14161_series_kapd1064e.pdf), electrical and
optical characteristics at Ta = 25 C and Vover = 2.7 V; S13360 series KAPD1052E for the S13360 presets.
tau_rec: see min_pe.py (fixed from the single-p.e. amplitude measured with TOFPET2 on S13361-3050, 50 um cells).

Operating point (notebooks/pars/tofpet.ipynb sec. 5b): the datasheet Vop is per device ("refer to the data attached for
each product"), and the TI18 bias is not in the DAQ configuration. The TI18 2022 data fix it: the three DAC-step routes
need Vover 1.48 / 1.62 / 1.94 V (T1 / T2 / E) and the muon p.e. per QDC (4.9-6.0) 1.57-1.90 V; overlap about 1.6-1.7 V.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

E_CHARGE_C: float = 1.602176634e-19


# ------------------------------------------------------------------ S14160-6050HS operating point against overvoltage
# Fits to the datasheet plot "Overvoltage vs. gain, crosstalk probability, photon detection efficiency (typical example)"
# (KAPD1064E p. 3, Ta = 25 C), digitised from the image: rms residuals 0.005e6 (gain), 0.05 % (crosstalk), 0.09 % (PDE).
#   gain        linear:            0.9436e6 x (Vover - 0.043 V)                 curve drawn for 1.6-4.5 V
#   crosstalk   linear:            5.19 %/V x (Vover - 1.090 V)                 curve drawn for 1.6-3.75 V
#   PDE (450 nm) saturating:       57.2 % x (1 - exp(-(Vover - 0.692 V) / 0.924 V))   curve drawn for 1.7-3.2 V
# At 2.7 V the curves give 2.51e6, 8.4 % and 50.7 %; the datasheet table gives 2.5e6, 7 % and 50 %. Outside the drawn
# ranges the forms are extrapolations (the saturating PDE form is the usual avalanche-probability shape).
S14160_VOVER_RANGE = {"gain": (1.6, 4.5), "crosstalk": (1.6, 3.75), "pde": (1.7, 3.2)}


def s14160_gain(v_over):
    return 0.9436e6 * (np.asarray(v_over, float) - 0.043)


def s14160_crosstalk(v_over):
    return np.clip(0.0519 * (np.asarray(v_over, float) - 1.090), 0.0, None)


def s14160_pde(v_over):
    return np.clip(0.572 * (1.0 - np.exp(-(np.asarray(v_over, float) - 0.692) / 0.924)), 0.0, None)


@dataclass(frozen=True)
class SiPM:
    """SiPM parameters (immutable; use .replace() for variants)."""

    model: str = "S14160-6050HS"
    # --- geometry and light detection --------------------------------------------------------------------------------
    area_cm2: float = 0.36          # 6.0 x 6.0 mm2 photosensitive area (14331 cells, fill factor 74 %)
    pitch_um: float = 50.0          # cell pitch
    pde: float = 0.50               # photon detection efficiency at the peak wavelength (450 nm), excl. crosstalk and
                                    # afterpulses, at Vover = 2.7 V
    # --- charge ------------------------------------------------------------------------------------------------------
    gain: float = 2.5e6             # charge of one fired cell / e, at Vover = 2.7 V
    crosstalk: float = 0.07         # optical crosstalk probability at Vover = 2.7 V
    # --- pulse -------------------------------------------------------------------------------------------------------
    c_t_pf: float = 2000.0          # terminal capacitance [pF]
    tau_rec_ns: float = 21.0        # cell recovery time R_q (C_d + C_q) [ns]; not in the datasheet (see module docstring)
    # --- operating point and noise (bookkeeping) ---------------------------------------------------------------------
    v_over: float = 2.7             # recommended overvoltage [V] (TI18 bias not in the DAQ configuration)
    v_br: float = 38.0              # breakdown voltage [V], typical
    dvbr_dt_mv_per_c: float = 34.0  # temperature coefficient of the recommended operating voltage [mV / C]
    dark_current_ua: float = 2.5    # dark current, typical at 25 C (max 7.5 uA)
    dark_current_max_ua: float = 7.5
    dark_rate_cps: float = 2.5e-6 / (E_CHARGE_C * 2.5e6 / 0.93)      # = I_D / Q_1pe ~ 5.8 Mcps (derived, typical); the
                                    # DAQ dark-count scans imply 0.4-1.2 Mcps (notebooks/pars/tofpet.ipynb, sec. 4d)
    dark_rate_max_cps: float = 7.5e-6 / (E_CHARGE_C * 2.5e6 / 0.93)

    # ---------------------------------------------------------------------------------------------- presets
    @classmethod
    def s14160_6050hs(cls, **kw: Any) -> "SiPM":
        """S14160-6050HS, datasheet table values at the recommended Vover = 2.7 V."""
        return cls(**kw)

    @classmethod
    def s14160_6050hs_at(cls, v_over: float, **kw: Any) -> "SiPM":
        """S14160-6050HS at overvoltage v_over [V]: gain, crosstalk and PDE from the datasheet curves (s14160_gain,
        s14160_crosstalk, s14160_pde above). Other parameters (area, C_T, tau_rec) do not depend on Vover."""
        v = float(v_over)
        base = dict(model=f"S14160-6050HS at Vover {v:.2f} V", v_over=v, gain=float(s14160_gain(v)),
                    crosstalk=float(s14160_crosstalk(v)), pde=float(s14160_pde(v)),
                    dark_current_ua=float("nan"), dark_current_max_ua=float("nan"), dark_rate_cps=float("nan"),
                    dark_rate_max_cps=float("nan"))
        base.update(kw)
        return cls(**base)

    @classmethod
    def ti18_2022(cls, **kw: Any) -> "SiPM":
        """MuFilter large SiPM as operated in TI18 2022: Vover = 1.65 V (tofpet.ipynb sec. 5b). Dark rate: the DAQ
        dark-count scans give 0.3-1.0 Mcps (tofpet.ipynb sec. 4d)."""
        base = dict(model="S14160-6050HS, TI18 2022 (Vover 1.65 V)", dark_rate_cps=1.0e6)
        base.update(kw)
        return cls.s14160_6050hs_at(1.65, **base)

    @classmethod
    def tb_2023(cls, **kw: Any) -> "SiPM":
        """MuFilter large SiPM in the H8 testbeam 2023: Vover = 1.68 V (1.63-1.71), from the muon signal in true charge
        against TI18 (tofpet.ipynb sec. 7c); the TI18 operating point within its range. Dark rate as TI18 (no scans)."""
        base = dict(model="S14160-6050HS, H8 testbeam 2023 (Vover 1.68 V)", dark_rate_cps=1.0e6)
        base.update(kw)
        return cls.s14160_6050hs_at(1.68, **base)

    @classmethod
    def s14160_3050hs(cls, **kw: Any) -> "SiPM":
        """S14160-3050HS: 3 x 3 mm2, same cells, 500 pF, dark current 0.6 (max 1.8) uA."""
        base = dict(model="S14160-3050HS", area_cm2=0.09, c_t_pf=500.0, dark_current_ua=0.6, dark_current_max_ua=1.8,
                    dark_rate_cps=0.6e-6 / (E_CHARGE_C * 2.5e6 / 0.93), dark_rate_max_cps=1.8e-6 / (E_CHARGE_C * 2.5e6 / 0.93))
        base.update(kw)
        return cls(**base)

    @classmethod
    def s13360_6050(cls, **kw: Any) -> "SiPM":
        """S13360-6050 (KAPD1052E, Vover = 3 V): not used in the MuFilter."""
        nan = float("nan")
        base = dict(model="S13360-6050", pde=0.40, gain=1.7e6, crosstalk=0.03, c_t_pf=1280.0, v_over=3.0, v_br=53.0,
                    dvbr_dt_mv_per_c=54.0, dark_current_ua=nan, dark_current_max_ua=nan, dark_rate_cps=2.0e6, dark_rate_max_cps=6.0e6)
        base.update(kw)
        return cls(**base)

    @classmethod
    def s13360_3050pe(cls, **kw: Any) -> "SiPM":
        """S13360-3050PE (KAPD1052E): 3 x 3 mm2, 320 pF, dark rate 0.5 (max 1.5) Mcps."""
        base = dict(model="S13360-3050PE", area_cm2=0.09, c_t_pf=320.0, dark_rate_cps=0.5e6, dark_rate_max_cps=1.5e6)
        base.update(kw)
        return cls.s13360_6050(**base)

    @classmethod
    def legacy(cls, **kw: Any) -> "SiPM":
        """Values MinPE used before this class: the S14160-6050HS datasheet values (identical to the default)."""
        return cls.s14160_6050hs(**kw)

    def replace(self, **kw: Any) -> "SiPM":
        return dataclasses.replace(self, **kw)

    def at_vover(self, v_over: float) -> "SiPM":
        """Same SiPM at another overvoltage: gain, crosstalk and PDE follow the S14160 datasheet curves; area, C_T and
        tau_rec are kept. Only defined for the S14160 series."""
        if not self.model.startswith("S14160"):
            raise ValueError(f"no overvoltage curves for {self.model}")
        v = float(v_over)
        return self.replace(v_over=v, gain=float(s14160_gain(v)), crosstalk=float(s14160_crosstalk(v)),
                            pde=float(s14160_pde(v)), model=f"{self.model.split(',')[0].split(' at ')[0]} at Vover {v:.2f} V")

    # ---------------------------------------------------------------------------------------------- derived
    @property
    def q_cell_pc(self) -> float:
        """Charge of one fired cell [pC] (= one dark count without crosstalk)."""
        return E_CHARGE_C * self.gain * 1e12

    @property
    def q_1pe_pc(self) -> float:
        """Mean charge per primary photoelectron [pC], including the crosstalk cascade: e M / (1 - p_ct)."""
        return self.q_cell_pc / (1.0 - self.crosstalk)

    def pe_per_qdc(self, pc_per_qdc: float) -> float:
        """Primary p.e. per QDC count for a QDC binning of pc_per_qdc [pC] (TOFPET.pc_per_qdc)."""
        return pc_per_qdc / self.q_1pe_pc

    def summary(self) -> str:
        return (f"SiPM {self.model}: area {self.area_cm2 * 100:.0f} mm2, PDE {self.pde:.0%}, gain {self.gain:.2g}, "
                f"crosstalk {self.crosstalk:.0%}, C_T {self.c_t_pf:g} pF, tau_rec {self.tau_rec_ns:g} ns; "
                f"Q_cell {self.q_cell_pc:.3f} pC, Q_1pe {self.q_1pe_pc:.3f} pC; dark rate {self.dark_rate_cps / 1e6:.1f} Mcps; "
                f"Vover {self.v_over:.2f} V")


if __name__ == "__main__":
    for s in (SiPM.ti18_2022(), SiPM.tb_2023(), SiPM.s14160_6050hs(), SiPM.s14160_6050hs_at(2.7), SiPM.s14160_3050hs(), SiPM.s13360_3050pe(), SiPM.s13360_6050()):
        print(s.summary())
