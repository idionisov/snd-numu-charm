"""
TOFPET2c front-end model for the MuFilter digitisation (used by min_pe.MinPE)
------------------------------------------------------------------------------
One object holds everything the TOFPET2 ASIC contributes to the hit decision and the QDC value:

- input stage:        R_in (sets tau_in = R_in x C_T together with the SiPM terminal capacitance)
- transimpedance:     G_T (timing branch: discriminators T1, T2), G_E (energy branch: discriminator E)
- discriminators:     thresholds [DAC steps above the stored baseline], DAC step sizes [mV/step], noise [DAC steps]
- trigger logic:      trig_t / trig_q / trig_e (which discriminators a valid hit needs)
- QDC:                integrator gain g_q, QDC binning, zero offset q_off

Default values (TOFPET.ti18_2022): TI18 2022 DAQ configuration conf_221026_ (US boards) and the measurements of
notebooks/pars/tofpet.ipynb and notebooks/pars/tau_in_and_offset.ipynb. Sources per parameter: data/parameters.csv.

Thresholds are compared with the peak current of the pulse at the ASIC input:  I_thr = steps x step [mV] / G [ohm].
The measured step sizes are in mV at the documented transimpedance; only their ratio, the current per step, enters.
They are route A of notebooks/pars/tofpet.ipynb: the thresholds measured in charge on TI18 muons (time walk, T1 -> T2 lag,
efficiency edge), converted with the pulse model at tau_in = 52 ns (R_in 26 ohm x S14160-6050HS 2000 pF). They do not
depend on the SiPM gain, so MinPE reproduces the measured thresholds in QDC for any SiPM gain, but they scale with the
pulse peak, i.e. with tau_in (x1.3 at 40 ns, x0.82 at 64 ns): keep them consistent with MinPE.tau_in_ns.
They apply to the DAC registers they were measured at (disc_lsb 59 / 50 / 50); otherwise the datasheet curve is used.

Presets:
    TOFPET.ti18_2022()     measured DAC steps, thresholds 30 / 10 / 15, E required (default for TI18)
    TOFPET.testbeam_h8()   H8 testbeam 2023: g_q = 2.5, thresholds 30 / 15 / 15 (run list; T1 assumed), QDC zero 8.1 QDC
                           (time-walk shift against TI18, tofpet.ipynb sec. 7b); data/parameters.csv column value_tb2023
    TOFPET.legacy()        the MinPE behaviour before this class: datasheet DAC steps, 20 / 20 (TI18) or 30 / 30
                           (testbeam), E not required, R_in = 25 ohm, q_off = 3.7 QDC at g_q = 2.50
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

BRANCHES: Tuple[str, ...] = ("t1", "t2", "e")
# DAC registers (disc_lsb) at which the measured step sizes apply (conf_221026_, all US front ends)
MEASURED_LSB: Dict[str, int] = {"t1": 59, "t2": 50, "e": 50}


def datasheet_step_mv(lsb_reg: int, branch: str = "t1") -> float:
    """
    DAC step [mV] of a discriminator threshold against its disc_lsb register, read off the typical curves of the
    PETsys TOFPET 2C datasheet rev 18 (Figs. 9-10). Lower register value -> coarser step.
    Not supported by the TI18 data at SND's registers (notebooks/pars/tofpet.ipynb): T1 is ~2x, T2 ~1.4x, E ~12x smaller.
    """
    branch = branch.lower()
    if branch in ("t1", "t2"):
        regs = np.array([48, 50, 55, 57, 60, 62], dtype=float)
        mvs = np.array([9.2, 8.5, 6.61, 5.81, 3.23, 1.13], dtype=float)
    elif branch == "e":
        regs = np.array([40, 50, 53, 55, 57, 60], dtype=float)
        mvs = np.array([12.5, 9.5, 8.39, 7.58, 6.29, 3.23], dtype=float)
    else:
        raise ValueError(f"Unknown branch {branch!r}. Expected 't1', 't2' or 'e'.")
    return float(np.interp(lsb_reg, regs, mvs))


# trigger_T / trigger_Q / trigger_E settings (channels.csv) -> discriminators they need (datasheet rev 18, sec. 9.6,
# Table 21). A hit is valid only if trigger_T, trigger_Q and trigger_E all fire, so it needs the union.
_TRIG_NEEDS: Dict[str, Tuple[str, ...]] = {
    "t1_and_t2": ("t1", "t2"), "t1_or_t2": ("t1",), "t1": ("t1",), "t2": ("t2",), "e": ("e",), "not_e": ("e",),
    "t1_and_e": ("t1", "e"), "t2_and_e": ("t2", "e"), "none": (),
}
# keys accepted as per-channel overrides (DAQ configuration column names)
_OVERRIDE_KEYS = ("thr_t1", "thr_t2", "thr_e", "lsb_thr_t1", "lsb_thr_t2", "lsb_thr_e", "g_t", "g_e", "g_q",
                  "trig_t", "trig_q", "trig_e")


@dataclass(frozen=True)
class TOFPET:
    """TOFPET2c front-end parameters of one channel (immutable; use .replace() or .for_channel() for variants)."""

    # --- input stage ---------------------------------------------------------------------------------------------
    r_in_ohm: float = 26.0          # input impedance at fe_ib1 = 59 (ASIC default, not set by the SND DAQ); datasheet
                                    # rev 18 Fig. 8: 23 / 26 / 32 ohm at fe_ib1 = 58 / 59 / 60 (Table 2: 20 ohm typ.)
    # --- transimpedance gains ------------------------------------------------------------------------------------
    g_t: float = 3000.0             # [ohm] timing branch (T1, T2); channels.csv g_t, datasheet Table 15
    g_e: float = 300.0              # [ohm] energy branch (E); channels.csv g_e, datasheet Table 16
    # --- discriminator thresholds [DAC steps above the stored baseline] (thresholds.csv) ---------------------------
    thr_t1: int = 30
    thr_t2: int = 10
    thr_e: int = 15
    # --- DAC step registers (board.toml lsb_thr_*) ----------------------------------------------------------------
    lsb_thr_t1: int = 59
    lsb_thr_t2: int = 50
    lsb_thr_e: int = 50
    # --- DAC step sizes [mV/step] at the registers above; None -> datasheet curve ---------------------------------
    # Route A at tau_in = 52 ns (thresholds in charge: T1 0.72 QDC (time walk), T2 1.04 QDC (T1 -> T2 lag), E 2.41 QDC
    # (efficiency edge + q_off), zero at the stored baseline). T1: air / gel ends 1.08 / 1.06; T2: fit from 1.5 / 2.5 QDC
    # 4.65 / 4.31 (the lag model fits poorly, and the model-free T2/T1 step ratio is 3.0-3.3 instead of 4.2); E +- 8 %.
    # The dark-count scans (route B) agree only for an effective SiPM gain ~1e6-1.8e6 instead of the datasheet 2.5e6.
    step_t1_mv: Optional[float] = 1.07
    step_t2_mv: Optional[float] = 4.5
    step_e_mv: Optional[float] = 0.72
    # --- discriminator noise [DAC steps, rms] (baseline scans thr_bl_cal, median of the US large SiPMs) -------------
    # ~0.7-0.8 p.e. on all three; set per front-end board (0.45-2 p.e.), the same factor on T1, T2 and E.
    noise_t1_steps: float = 3.6
    noise_t2_steps: float = 1.2
    noise_e_steps: float = 0.8
    # --- trigger logic (channels.csv): time stamp T1 AND T2, integration started by T2, hit validated by E ----------
    trig_t: str = "t1_and_t2"
    trig_q: str = "t2"
    trig_e: str = "not_e"
    do_t1_delay_ns: float = 6.0     # T1 delayed before the AND with T2 (channels.csv do_t1_delay)
    # --- QDC -------------------------------------------------------------------------------------------------------
    g_q: float = 2.50               # integrator gain (channels.csv g_q = 2_50 at TI18 2022-2024)
    qdc_lsb_pc: float = 3.60        # pC per QDC count at G_Q = 1 (datasheet rev 18 spec table, eq. 2-4)
    q_off_pc: float = 3.93 * 3.60 / 2.50   # QDC zero offset as input charge [pC]: 3.93 QDC at g_q = 2.50, median of
                                    # run 5408 (pedestal measured with a 6 ns longer window, qdc_window_offset.py)
    qdc_intg_t: int = 25            # integration window register (qdc_range.csv, US median; 21-32)

    # ---------------------------------------------------------------------------------------------- presets
    @classmethod
    def ti18_2022(cls, **kw: Any) -> "TOFPET":
        """TI18 2022 settings (conf_221026_) with the measured DAC steps and noise (default)."""
        return cls(**kw)

    @classmethod
    def testbeam_h8(cls, **kw: Any) -> "TOFPET":
        """H8 testbeam 2023 (runs 100648-100679): same ASICs, registers (59 / 50 / 50) and measured DAC steps as TI18.
        Settings from the run list (convertedData/commissioning/testbeam_June2023_H8/README/RUNLIST_dataSheet_20230817.pdf):
        'gain 2.5' from run 100530; 'all US new settings: t2=E=15(large) and t2=E=8(small)' from run 100605. T1 is not
        documented: 30 assumed (the testbeam time walk has the TI18 shape). QDC zero 8.1 QDC at g_q = 2.5: TI18's 3.93 +
        the 4.2 QDC shift of the testbeam time walk against TI18 (tofpet.ipynb sec. 7b; per US plane 5.7-9.7 QDC, in
        data/calibration/frontend/tb2023_frontend.json). Large SiPMs; the small ones ran at t2 = E = 8."""
        base = dict(g_q=2.5, thr_t1=30, thr_t2=15, thr_e=15, q_off_pc=8.1 * 3.60 / 2.5)
        base.update(kw)
        return cls(**base)

    @classmethod
    def legacy(cls, testbeam: bool = False, **kw: Any) -> "TOFPET":
        """The front end as modelled before this class (reproduces old MinPE results)."""
        base = dict(r_in_ohm=25.0, thr_t1=30 if testbeam else 20, thr_t2=30 if testbeam else 20,
                    step_t1_mv=None, step_t2_mv=None, step_e_mv=None, trig_e="none",
                    g_q=3.65 if testbeam else 2.50, q_off_pc=3.7 * 3.60 / 2.50)
        base.update(kw)
        return cls(**base)

    # ---------------------------------------------------------------------------------------------- variants
    def replace(self, **kw: Any) -> "TOFPET":
        return dataclasses.replace(self, **kw)

    def for_channel(self, config: Optional[Mapping[str, Any]] = None) -> "TOFPET":
        """This front end with per-channel DAQ settings (keys as in thresholds.csv / channels.csv / board.toml:
        thr_t1, thr_t2, thr_e, lsb_thr_*, g_t, g_e, g_q, trig_t, trig_q, trig_e). Unknown keys are ignored."""
        if not config:
            return self
        kw: Dict[str, Any] = {}
        for k in _OVERRIDE_KEYS:
            if k in config and config[k] is not None:
                v = config[k]
                if k == "g_q" and isinstance(v, str):          # channels.csv style "2_50"
                    v = float(v.replace("_", "."))
                kw[k] = v if k.startswith("trig") else (int(v) if k.startswith(("thr", "lsb")) else float(v))
        return self.replace(**kw) if kw else self

    # ---------------------------------------------------------------------------------------------- discriminators
    def threshold_steps(self, branch: str) -> int:
        return int(getattr(self, f"thr_{branch.lower()}"))

    def gain_ohm(self, branch: str) -> float:
        return self.g_e if branch.lower() == "e" else self.g_t

    def step_is_measured(self, branch: str) -> bool:
        b = branch.lower()
        return getattr(self, f"step_{b}_mv") is not None and int(getattr(self, f"lsb_thr_{b}")) == MEASURED_LSB[b]

    def step_mv(self, branch: str) -> float:
        """DAC step [mV]: the measured value at its register, else the datasheet curve at the configured register."""
        b = branch.lower()
        if self.step_is_measured(b):
            return float(getattr(self, f"step_{b}_mv"))
        return datasheet_step_mv(int(getattr(self, f"lsb_thr_{b}")), b)

    def step_ua(self, branch: str) -> float:
        """Input current per DAC step [uA] = step [mV] / G [ohm]."""
        return self.step_mv(branch) / self.gain_ohm(branch) * 1e3

    def threshold_ua(self, branch: str) -> float:
        """Threshold as peak input current [uA]."""
        return self.threshold_steps(branch) * self.step_ua(branch)

    def noise_ua(self, branch: str) -> float:
        """Discriminator noise as input current [uA, rms]."""
        return float(getattr(self, f"noise_{branch.lower()}_steps")) * self.step_ua(branch)

    def required_branches(self) -> Tuple[str, ...]:
        """Discriminators a valid hit needs under trig_t / trig_q / trig_e."""
        need = set()
        for name, val in (("trig_t", self.trig_t), ("trig_q", self.trig_q), ("trig_e", self.trig_e)):
            if val not in _TRIG_NEEDS:
                raise ValueError(f"{name} = {val!r} not supported; expected one of {sorted(_TRIG_NEEDS)}")
            need.update(_TRIG_NEEDS[val])
        return tuple(b for b in BRANCHES if b in need)

    def threshold_currents_ua(self) -> Dict[str, Any]:
        """i_t1_ua, i_t2_ua, i_e_ua, i_req_ua (peak current a valid hit needs = max over the required discriminators;
        the pulse shape is assumed the same on both branches) and the binding discriminator."""
        cur = {b: self.threshold_ua(b) for b in BRANCHES}
        req = self.required_branches()
        binding = max(req, key=lambda b: cur[b]) if req else "none"
        return {"i_t1_ua": cur["t1"], "i_t2_ua": cur["t2"], "i_e_ua": cur["e"],
                "i_req_ua": cur[binding] if req else 0.0, "binding": binding}

    def fires(self, peak_ua: float) -> Dict[str, bool]:
        """Which discriminators a pulse of this peak input current [uA] fires (sharp thresholds), and hit validity."""
        f = {b: bool(peak_ua >= self.threshold_ua(b)) for b in BRANCHES}
        f["valid"] = all(f[b] for b in self.required_branches())
        return f

    # ---------------------------------------------------------------------------------------------- input stage, QDC
    def tau_in_ns(self, c_t_pf: float) -> float:
        """Input-node time constant R_in x C_T [ns] for a SiPM of terminal capacitance c_t_pf [pF]."""
        return self.r_in_ohm * c_t_pf * 1e-3

    @property
    def pc_per_qdc(self) -> float:
        """Input charge per QDC count [pC] at this g_q."""
        return self.qdc_lsb_pc / self.g_q

    @property
    def q_off_qdc(self) -> float:
        """QDC zero offset in QDC counts at this g_q (Q_true = QDC + q_off)."""
        return self.q_off_pc / self.pc_per_qdc

    def charge_pc_to_qdc(self, q_pc: Any) -> Any:
        """Recorded QDC of an input charge [pC] (small charges give negative QDC, as in data)."""
        return np.asarray(q_pc, dtype=np.float64) / self.pc_per_qdc - self.q_off_qdc

    def qdc_to_charge_pc(self, qdc: Any) -> Any:
        return (np.asarray(qdc, dtype=np.float64) + self.q_off_qdc) * self.pc_per_qdc

    # ---------------------------------------------------------------------------------------------- report
    def summary(self) -> str:
        cur = self.threshold_currents_ua()
        lines = [f"TOFPET2c: R_in {self.r_in_ohm:g} ohm, G_T {self.g_t:g} ohm, G_E {self.g_e:g} ohm, g_q {self.g_q:g}, "
                 f"q_off {self.q_off_qdc:.2f} QDC; trig_t {self.trig_t}, trig_q {self.trig_q}, trig_e {self.trig_e}"]
        for b in BRANCHES:
            src = "measured" if self.step_is_measured(b) else "datasheet"
            lines.append(f"  {b.upper():2s}: {self.threshold_steps(b):2d} steps x {self.step_mv(b):.2f} mV ({src}, lsb "
                         f"{getattr(self, f'lsb_thr_{b}')}) = {self.threshold_ua(b):6.2f} uA; noise {self.noise_ua(b):.2f} uA"
                         + ("  <- binding" if cur["binding"] == b else ""))
        return "\n".join(lines)


if __name__ == "__main__":
    for name, t in (("TI18 2022 (default)", TOFPET.ti18_2022()), ("testbeam H8", TOFPET.testbeam_h8()),
                    ("legacy", TOFPET.legacy())):
        print(f"{name}:\n{t.summary()}\n")
