#!/usr/bin/env python3
"""
tune_dimuon_hough.py
--------------------
Hough parameter tuning and grid-search optimizer for SND@LHC Downstream Dimuon Tracking.

Optimizes tracking configuration based on the user-defined sensitivity figure of merit:
    Score = (1 - FPR) * (TPR)^2

Evaluates 4 cross-dataset benchmark combinations:
  1. Genie Signal (TPR) vs. Genie Background (FPR)
  2. Genie Signal (TPR) vs. pmu2022 Background (FPR)
  3. Particle Gun (TPR) vs. Genie Background (FPR)
  4. Particle Gun (TPR) vs. pmu2022 Background (FPR)

Features:
- Enforces strict in-space fiducial mask: |theta| <= 175 mrad and target window at z=352 cm.
- Grid search over Hough space binning factors:
    - linearSlopeIntercept: [0.75, 1.00, 1.30, 1.60, 1.80, 2.00, 2.25, 2.50, 2.60, 2.70, 2.75, 2.80, 2.90, 3.00, 3.50, 4.00]
    - normal:               [0.50, 0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25, 1.50]
- Grid search over hit tolerances: [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0] cm.
- Grid search over Gaussian smoothing: (sigma, truncate) in [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0)], plus no-smoothing.
- Multiprocessed parallel evaluation across available CPU cores.
"""

from __future__ import annotations

import os
import sys

# Prevent OpenMP / BLAS thread contention when running parallel workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import pickle
import argparse
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import scipy.ndimage


# ---------------------------------------------------------------------------
# 0. Asimov Significance Metric
# ---------------------------------------------------------------------------

def compute_asimov_z(s: float, b: float) -> float:
    """Compute the Asimov discovery significance Z = sqrt(2 * [(s + b)*ln(1 + s/b) - s])."""
    if s <= 0.0 or b <= 0.0:
        return 0.0
    val = 2.0 * ((s + b) * np.log(1.0 + s / b) - s)
    return float(np.sqrt(max(0.0, val)))


# ---------------------------------------------------------------------------
# 1. Standalone Hough Implementation (Matches SndlhcMuonReco.py)
# ---------------------------------------------------------------------------

def hit_finder(slope: float, intercept: float, box_centers: np.ndarray, box_ds: np.ndarray, tol: float = 0.0) -> np.ndarray:
    """Find hits intersecting or within tolerance of a 2D line (x = slope*z + intercept)."""
    if len(box_centers) == 0:
        return np.array([], dtype=int)
    z = box_centers[:, :, 0]
    coord = box_centers[:, :, 1]
    d_z = box_ds[:, :, 0]
    d_coord = box_ds[:, :, 1]

    line_coord = slope * z + intercept
    center_in_box = np.abs(coord - line_coord) <= (d_coord / 2.0 + tol)

    z1 = z - d_z / 2.0
    z2 = z + d_z / 2.0
    line1 = slope * z1 + intercept
    line2 = slope * z2 + intercept
    clips_corner = ((line1 - coord) * (line2 - coord) <= 0)

    hit_mask = np.logical_or(center_in_box, clips_corner).flatten()
    return np.where(hit_mask)[0]


def num_planes_hit(systems: np.ndarray, detector_ids: np.ndarray) -> int:
    """Count unique fired planes in DS."""
    if len(systems) == 0:
        return 0
    planes = set()
    for sys_id, det_id in zip(systems, detector_ids):
        if sys_id == 3:  # Downstream
            plane = (det_id % 10000) // 1000
            planes.add(plane)
    return len(planes)


class StandaloneHough:
    def __init__(
        self,
        n_yH: int,
        yH_range: Tuple[float, float],
        n_xH: int,
        xH_range: Tuple[float, float],
        z_offset: float,
        h_format: str,
        det_zlen: float,
        smooth_full: bool = True,
        sigma: float = 1.0,
        truncate: float = 2.0,
        n_quantile: float = 0.5,
        res: float = 5.0,
        target_window: Optional[Tuple[float, float]] = None,
        max_angle: Optional[float] = None,
        z_target: float = 352.0,
    ):
        self.n_yH = n_yH
        self.n_xH = n_xH
        self.yH_range = yH_range
        self.xH_range = xH_range
        self.z_offset = z_offset
        self.h_format = h_format
        self.det_zlen = det_zlen
        self.smooth_full = smooth_full
        self.sigma = sigma
        self.truncate = truncate
        self.n_quantile = n_quantile
        self.res = res
        self.target_window = target_window
        self.max_angle = max_angle
        self.z_target = z_target

        self.yH_bins = np.linspace(yH_range[0], yH_range[1], n_yH)
        self.xH_bins = np.linspace(xH_range[0], xH_range[1], n_xH)
        self.cos_thetas = np.cos(self.xH_bins)
        self.sin_thetas = np.sin(self.xH_bins)
        self.xH_i = np.arange(n_xH)

        # Precompute 2D boolean mask for dedicated fiducial search space
        self.fiducial_mask = None
        if target_window is not None and max_angle is not None:
            dz_target = z_target - z_offset
            if h_format == 'linearSlopeIntercept':
                M, B = np.meshgrid(self.xH_bins, self.yH_bins)
                pos_at_tgt = B + M * dz_target
                angle_ok = np.abs(M) <= max_angle
                tgt_ok = (pos_at_tgt >= target_window[0]) & (pos_at_tgt <= target_window[1])
                self.fiducial_mask = angle_ok & tgt_ok
            elif h_format == 'normal':
                Thetas, R = np.meshgrid(self.xH_bins, self.yH_bins)
                tan_theta = np.tan(Thetas)
                valid_tan = np.abs(tan_theta) > 1e-5
                slope = np.zeros_like(tan_theta)
                slope[valid_tan] = -1.0 / tan_theta[valid_tan]
                sin_theta = np.sin(Thetas)
                valid_sin = np.abs(sin_theta) > 1e-5
                b_ds = np.zeros_like(R)
                b_ds[valid_sin] = R[valid_sin] / sin_theta[valid_sin]
                pos_at_tgt = b_ds + slope * dz_target
                angle_ok = (np.abs(slope) <= max_angle) & valid_tan
                tgt_ok = (pos_at_tgt >= target_window[0]) & (pos_at_tgt <= target_window[1])
                self.fiducial_mask = angle_ok & tgt_ok & valid_sin

    def fit(self, hit_collection: np.ndarray, hit_d: np.ndarray, n_random: int = 0) -> Tuple[float, float]:
        if len(hit_collection) == 0:
            return (-999.0, -999.0)

        if n_random > 0:
            rnd = (np.random.uniform(size=(n_random, len(hit_collection), 2)) - 0.5) * hit_d[None, :, :]
            pts_to_use = (hit_collection[None, :, :] + rnd).reshape(-1, 2)
        else:
            pts_to_use = hit_collection

        shifted_z = pts_to_use[:, 0] - self.z_offset
        y_vals = pts_to_use[:, 1]

        if self.h_format == 'normal':
            hit_yH = shifted_z[:, None] * self.cos_thetas[None, :] + y_vals[:, None] * self.sin_thetas[None, :]
            valid = (hit_yH >= self.yH_range[0]) & (hit_yH <= self.yH_range[1])
            if not np.any(valid):
                return (-999.0, -999.0)
            idx_y = np.floor((hit_yH - self.yH_range[0]) / (self.yH_range[1] - self.yH_range[0]) * self.n_yH).astype(int)
            idx_y = np.clip(idx_y, 0, self.n_yH - 1)
            col_idx = np.broadcast_to(self.xH_i, hit_yH.shape)
            lin_idx = idx_y[valid] * self.n_xH + col_idx[valid]
            accumulator = np.bincount(lin_idx, minlength=self.n_yH * self.n_xH).reshape((self.n_yH, self.n_xH)).astype(np.float32)
        elif self.h_format == 'linearSlopeIntercept':
            # Vectorized accumulator calculation
            hit_yH = y_vals[:, None] - shifted_z[:, None] * self.xH_bins[None, :]
            valid = (hit_yH >= self.yH_range[0]) & (hit_yH <= self.yH_range[1])
            if not np.any(valid):
                return (-999.0, -999.0)
            idx_y = np.floor((hit_yH - self.yH_range[0]) / (self.yH_range[1] - self.yH_range[0]) * self.n_yH).astype(int)
            idx_y = np.clip(idx_y, 0, self.n_yH - 1)
            col_idx = np.broadcast_to(self.xH_i, hit_yH.shape)
            lin_idx = idx_y[valid] * self.n_xH + col_idx[valid]
            accumulator = np.bincount(lin_idx, minlength=self.n_yH * self.n_xH).reshape((self.n_yH, self.n_xH)).astype(np.float32)
        else:
            raise ValueError(f"Unknown Hough format: {self.h_format}")

        # Restrict accumulator search space strictly to fiducial constraints
        if self.fiducial_mask is not None:
            accumulator[~self.fiducial_mask] = 0.0

        if self.smooth_full:
            accumulator = scipy.ndimage.gaussian_filter(accumulator, self.sigma, truncate=self.truncate)
            if self.fiducial_mask is not None:
                accumulator[~self.fiducial_mask] = 0.0

        max_val = np.amax(accumulator)
        if max_val == 0:
            return (-999.0, -999.0)

        if self.smooth_full:
            i_max = np.unravel_index(accumulator.argmax(), accumulator.shape)
        else:
            maxima = np.argwhere(accumulator == max_val)
            if len(maxima) == 1:
                i_max = maxima[0]
            elif len(maxima) > 1 and abs(min(m[1] for m in maxima) - max(m[1] for m in maxima)) < self.res:
                i_max = maxima[0]
            else:
                slopes = np.array([m[1] for m in maxima])
                q_val = np.quantile(slopes, self.n_quantile)
                within = sum(1 for m in maxima if abs(m[1] - q_val) < self.res)
                if within / len(maxima) > self.n_quantile:
                    i_max = min(maxima, key=lambda m: abs(m[1] - q_val))
                else:
                    return (-999.0, -999.0)

        found_yH = self.yH_bins[int(i_max[0])]
        found_xH = self.xH_bins[int(i_max[1])]

        if self.h_format == 'normal':
            tan_x = np.tan(found_xH)
            if abs(tan_x) < 1e-5:
                return (-999.0, -999.0)
            slope = -1.0 / tan_x
            intercept_shift = found_yH / np.sin(found_xH)
            intercept = (tan_x * intercept_shift + self.z_offset) / tan_x
        elif self.h_format == 'linearSlopeIntercept':
            slope = found_xH
            intercept = found_yH - slope * self.z_offset

        return (float(slope), float(intercept))

    def find_peaks(
        self,
        hit_collection: np.ndarray,
        footprint_size: int = 5,
        min_votes: float = 0.5,
        max_peaks: int = 20,
    ) -> List[Dict[str, Any]]:
        """Extract local maxima (peaks) from accumulator satisfying fiducial and angle cuts."""
        if len(hit_collection) == 0:
            return []

        shifted_z = hit_collection[:, 0] - self.z_offset
        y_vals = hit_collection[:, 1]

        # Restrict accumulator computation & 2D filtering strictly to the fiducial bounding box (+ filter padding)
        if not hasattr(self, "_fp_cache") or self._fp_cache_sig != footprint_size:
            if self.fiducial_mask is not None and np.any(self.fiducial_mask):
                rs, cs = np.where(self.fiducial_mask)
                pad = (int(np.ceil(self.truncate * self.sigma)) + 3) if self.smooth_full else 3
                r0 = max(0, int(rs.min()) - pad)
                r1 = min(self.n_yH, int(rs.max()) + 1 + pad)
                c0 = max(0, int(cs.min()) - pad)
                c1 = min(self.n_xH, int(cs.max()) + 1 + pad)
            else:
                r0, r1, c0, c1 = 0, self.n_yH, 0, self.n_xH
            ny_sub = r1 - r0
            nx_sub = c1 - c0
            self._fp_cache_sig = footprint_size
            self._fp_cache = (
                r0, r1, c0, c1, ny_sub, nx_sub,
                np.arange(nx_sub),
                self.fiducial_mask[r0:r1, c0:c1] if self.fiducial_mask is not None else None,
                np.ones((footprint_size, footprint_size), dtype=bool),
            )
        r0, r1, c0, c1, ny_sub, nx_sub, col_ar, mask_sub, footprint = self._fp_cache

        if self.h_format == 'normal':
            hit_yH = shifted_z[:, None] * self.cos_thetas[None, c0:c1] + y_vals[:, None] * self.sin_thetas[None, c0:c1]
        elif self.h_format == 'linearSlopeIntercept':
            hit_yH = y_vals[:, None] - shifted_z[:, None] * self.xH_bins[None, c0:c1]
        else:
            raise ValueError(f"Unknown Hough format: {self.h_format}")

        valid = (hit_yH >= self.yH_range[0]) & (hit_yH <= self.yH_range[1])
        if not np.any(valid):
            return []
        idx_y = np.floor((hit_yH - self.yH_range[0]) / (self.yH_range[1] - self.yH_range[0]) * self.n_yH).astype(int)
        idx_y = np.clip(idx_y, 0, self.n_yH - 1)
        in_box = valid & (idx_y >= r0) & (idx_y < r1)
        if not np.any(in_box):
            return []
        col_idx = np.broadcast_to(col_ar, hit_yH.shape)
        lin_idx = (idx_y[in_box] - r0) * nx_sub + col_idx[in_box]
        accumulator = np.bincount(lin_idx, minlength=ny_sub * nx_sub).reshape((ny_sub, nx_sub)).astype(np.float32)

        if mask_sub is not None:
            accumulator[~mask_sub] = 0.0

        if self.smooth_full:
            accumulator = scipy.ndimage.gaussian_filter(accumulator, self.sigma, truncate=self.truncate)
            if mask_sub is not None:
                accumulator[~mask_sub] = 0.0

        if np.amax(accumulator) < min_votes:
            return []

        local_max = (accumulator == scipy.ndimage.maximum_filter(accumulator, footprint=footprint)) & (accumulator >= min_votes)
        peak_coords = np.argwhere(local_max)

        peaks = []
        for rr, cc in peak_coords:
            r = int(rr) + r0
            c = int(cc) + c0
            votes = float(accumulator[rr, cc])
            found_yH = self.yH_bins[r]
            found_xH = self.xH_bins[c]

            if self.h_format == 'normal':
                tan_x = np.tan(found_xH)
                if abs(tan_x) < 1e-5:
                    continue
                slope = -1.0 / tan_x
                intercept_shift = found_yH / np.sin(found_xH)
                intercept = (tan_x * intercept_shift + self.z_offset) / tan_x
            elif self.h_format == 'linearSlopeIntercept':
                slope = found_xH
                intercept = found_yH - slope * self.z_offset

            peaks.append({
                "slope": float(slope),
                "intercept": float(intercept),
                "votes": votes,
                "bin": (r, c),
            })

        peaks.sort(key=lambda p: -p["votes"])
        return peaks[:max_peaks]


def run_reco_pairwise_event(
    event_data: Dict[str, Any],
    params: Dict[str, Any],
    h_zy: Optional[StandaloneHough] = None,
    h_zx: Optional[StandaloneHough] = None,
    return_details: bool = False,
):
    """Reconstruct pairs of tracks jointly using pre-filtered peak candidates within allowed opening angle."""
    min_planes_hit = 3
    tol = params["tolerance"]
    max_angle = params.get("max_angle", 0.175)
    max_opening_angle = params.get("max_opening_angle", 0.200)  # default 200 mrad
    min_opening_angle = params.get("min_opening_angle", 0.002)  # 2 mrad min separation
    min_unique_planes = params.get("min_unique_planes", 1)      # required unshared fired planes
    delta_zCross_max = params.get("delta_zCross_max", 100.0)
    zCross_min = params.get("zCross_min", 200.0)
    zCross_max = params.get("zCross_max", 490.0)
    delta_zDS3_max = params.get("delta_zDS3_max", 30.0)
    z_ds3 = params.get("z_ds3", 543.0)

    pos = event_data["pos"]
    d = event_data["d"]
    vert = event_data["vert"]
    system = event_data["system"]
    det_id = event_data["det_id"]

    triplet_h = (~vert) & (system == 3)
    triplet_v = vert & (system == 3)

    if num_planes_hit(system[triplet_h], det_id[triplet_h]) < min_planes_hit or \
       num_planes_hit(system[triplet_v], det_id[triplet_v]) < min_planes_hit:
        return ([], {}) if return_details else []

    zy_pts = np.column_stack([pos[2, triplet_h], pos[1, triplet_h]])
    zx_pts = np.column_stack([pos[2, triplet_v], pos[0, triplet_v]])

    # 1. Extract candidate peaks from accumulator
    peaks_x = h_zx.find_peaks(zx_pts, footprint_size=5, min_votes=0.5, max_peaks=15)
    peaks_y = h_zy.find_peaks(zy_pts, footprint_size=5, min_votes=0.5, max_peaks=15)

    if len(peaks_x) < 2 or len(peaks_y) < 2:
        return ([], {}) if return_details else []

    # 2. Form valid 2D pairs in XZ
    z_v = pos[2, vert]
    x_v = pos[0, vert]
    dz_v = d[2, vert]
    dx_v = d[0, vert]
    half_dx_v = dx_v * 0.5
    z1_v = z_v - dz_v * 0.5
    z2_v = z_v + dz_v * 0.5
    det_id_v = det_id[vert]
    sys_v = system[vert]
    ds_mask_v = (sys_v == 3)
    ds_planes_v = (det_id_v % 10000) // 1000

    cands_x = []
    for p in peaks_x:
        if abs(p["slope"]) > max_angle:
            continue
        slope, intercept = p["slope"], p["intercept"]
        dist = np.abs(x_v - (slope * z_v + intercept))
        line1 = slope * z1_v + intercept
        line2 = slope * z2_v + intercept
        clips = ((line1 - x_v) * (line2 - x_v) <= 0)
        hits = np.where((dist <= (half_dx_v + tol)) | clips)[0]
        planes = set(ds_planes_v[hits][ds_mask_v[hits]])
        if len(planes) < min_planes_hit:
            continue
        p_dids = det_id_v[hits]
        cands_x.append({
            "peak": p,
            "hits": hits,
            "planes": planes,
            "det_ids": set(p_dids),
            "ds_det_ids": set(p_dids[ds_mask_v[hits]]),
        })

    if len(cands_x) < 2:
        return ([], {}) if return_details else []

    # 3. Extract candidate lines in YZ
    horiz = ~vert
    z_h = pos[2, horiz]
    y_h = pos[1, horiz]
    dz_h = d[2, horiz]
    dy_h = d[1, horiz]
    half_dy_h = dy_h * 0.5
    z1_h = z_h - dz_h * 0.5
    z2_h = z_h + dz_h * 0.5
    det_id_h = det_id[horiz]
    sys_h = system[horiz]
    ds_mask_h = (sys_h == 3)
    ds_planes_h = (det_id_h % 10000) // 1000

    cands_y = []
    for p in peaks_y:
        if abs(p["slope"]) > max_angle:
            continue
        slope, intercept = p["slope"], p["intercept"]
        dist = np.abs(y_h - (slope * z_h + intercept))
        line1 = slope * z1_h + intercept
        line2 = slope * z2_h + intercept
        clips = ((line1 - y_h) * (line2 - y_h) <= 0)
        hits = np.where((dist <= (half_dy_h + tol)) | clips)[0]
        planes = set(ds_planes_h[hits][ds_mask_h[hits]])
        if len(planes) < min_planes_hit:
            continue
        p_dids = det_id_h[hits]
        cands_y.append({
            "peak": p,
            "hits": hits,
            "planes": planes,
            "det_ids": set(p_dids),
            "ds_det_ids": set(p_dids[ds_mask_h[hits]]),
        })

    if len(cands_y) < 2:
        return ([], {}) if return_details else []

    # 4. Simultaneous 8D candidate search
    candidates_8d = []
    for ix in range(len(cands_x)):
        c_x1 = cands_x[ix]
        p_x1 = c_x1["peak"]
        for jx in range(ix + 1, len(cands_x)):
            c_x2 = cands_x[jx]
            p_x2 = c_x2["peak"]
            d_angle_x = abs(p_x1["slope"] - p_x2["slope"])
            if not (min_opening_angle <= d_angle_x <= max_opening_angle):
                continue
            shared_x = c_x1["det_ids"] & c_x2["det_ids"]
            unq1_x = c_x1["ds_det_ids"] - shared_x
            unq2_x = c_x2["ds_det_ids"] - shared_x
            if len({(did % 10000) // 1000 for did in unq1_x}) < min_unique_planes or \
               len({(did % 10000) // 1000 for did in unq2_x}) < min_unique_planes:
                continue

            denom_x = p_x1["slope"] - p_x2["slope"]
            z_cross_xz = -(p_x1["intercept"] - p_x2["intercept"]) / denom_x if abs(denom_x) > 1e-6 else -999.0
            if not (zCross_min <= z_cross_xz <= zCross_max):
                continue
            x1_ds3 = p_x1["slope"] * z_ds3 + p_x1["intercept"]
            x2_ds3 = p_x2["slope"] * z_ds3 + p_x2["intercept"]
            if abs(x1_ds3 - x2_ds3) > delta_zDS3_max:
                continue
            score_x = p_x1["votes"] + p_x2["votes"] - 0.5 * len(shared_x)

            for iy in range(len(cands_y)):
                c_y1 = cands_y[iy]
                p_y1 = c_y1["peak"]
                for jy in range(iy + 1, len(cands_y)):
                    c_y2 = cands_y[jy]
                    p_y2 = c_y2["peak"]
                    d_angle_y = abs(p_y1["slope"] - p_y2["slope"])
                    if not (min_opening_angle <= d_angle_y <= max_opening_angle):
                        continue
                    shared_y = c_y1["det_ids"] & c_y2["det_ids"]
                    unq1_y = c_y1["ds_det_ids"] - shared_y
                    unq2_y = c_y2["ds_det_ids"] - shared_y
                    if len({(did % 10000) // 1000 for did in unq1_y}) < min_unique_planes or \
                       len({(did % 10000) // 1000 for did in unq2_y}) < min_unique_planes:
                        continue

                    denom_y = p_y1["slope"] - p_y2["slope"]
                    z_cross_yz = -(p_y1["intercept"] - p_y2["intercept"]) / denom_y if abs(denom_y) > 1e-6 else -999.0
                    if not (zCross_min <= z_cross_yz <= zCross_max):
                        continue
                    y1_ds3 = p_y1["slope"] * z_ds3 + p_y1["intercept"]
                    y2_ds3 = p_y2["slope"] * z_ds3 + p_y2["intercept"]
                    if abs(y1_ds3 - y2_ds3) > delta_zDS3_max:
                        continue

                    delta_z_cross = abs(z_cross_xz - z_cross_yz)
                    if delta_z_cross > delta_zCross_max:
                        continue

                    overlap_p0 = len(c_x1["planes"] & c_y1["planes"]) + len(c_x2["planes"] & c_y2["planes"])
                    overlap_p1 = len(c_x1["planes"] & c_y2["planes"]) + len(c_x2["planes"] & c_y1["planes"])
                    vdiff_p0 = abs(p_x1["votes"] - p_y1["votes"]) + abs(p_x2["votes"] - p_y2["votes"])
                    vdiff_p1 = abs(p_x1["votes"] - p_y2["votes"]) + abs(p_x2["votes"] - p_y1["votes"])

                    perm = 0 if (overlap_p0 > overlap_p1 or (overlap_p0 == overlap_p1 and vdiff_p0 <= vdiff_p1)) else 1
                    match_bonus = (overlap_p0 - 0.1 * vdiff_p0) if perm == 0 else (overlap_p1 - 0.1 * vdiff_p1)
                    score_y = p_y1["votes"] + p_y2["votes"] - 0.5 * len(shared_y)
                    score_8d = score_x + score_y + match_bonus

                    candidates_8d.append({
                        "score_8d": score_8d,
                        "c_x1": c_x1, "c_x2": c_x2,
                        "c_y1": c_y1, "c_y2": c_y2,
                        "perm": perm,
                    })

    if not candidates_8d:
        return ([], {}) if return_details else []

    candidates_8d.sort(key=lambda c: -c["score_8d"])
    best = candidates_8d[0]
    bx1, bx2 = best["c_x1"], best["c_x2"]
    by1, by2 = (best["c_y1"], best["c_y2"]) if best["perm"] == 0 else (best["c_y2"], best["c_y1"])

    track1 = {
        "tx": bx1["peak"]["slope"],
        "ty": by1["peak"]["slope"],
        "bx": bx1["peak"]["intercept"],
        "by": by1["peak"]["intercept"],
        "n_hits_h": len(by1["hits"]),
        "n_hits_v": len(bx1["hits"]),
    }
    track2 = {
        "tx": bx2["peak"]["slope"],
        "ty": by2["peak"]["slope"],
        "bx": bx2["peak"]["intercept"],
        "by": by2["peak"]["intercept"],
        "n_hits_h": len(by2["hits"]),
        "n_hits_v": len(bx2["hits"]),
    }
    if not return_details:
        return [track1, track2]

    denom_x = bx1["peak"]["slope"] - bx2["peak"]["slope"]
    zx = -(bx1["peak"]["intercept"] - bx2["peak"]["intercept"]) / denom_x if abs(denom_x) > 1e-6 else float("nan")
    denom_y = by1["peak"]["slope"] - by2["peak"]["slope"]
    zy = -(by1["peak"]["intercept"] - by2["peak"]["intercept"]) / denom_y if abs(denom_y) > 1e-6 else float("nan")
    details = {
        "z_cross_xz": zx,
        "z_cross_yz": zy,
        "delta_z_cross": abs(zx - zy) if (np.isfinite(zx) and np.isfinite(zy)) else float("nan"),
        "score_8d": best["score_8d"],
        "bx1": bx1,
        "bx2": bx2,
        "by1": by1,
        "by2": by2,
    }
    return ([track1, track2], details)


def run_reco_for_event(
    event_data: Dict[str, Any],
    params: Dict[str, Any],
    h_zy: Optional[StandaloneHough] = None,
    h_zx: Optional[StandaloneHough] = None,
) -> List[Dict[str, float]]:
    """Reconstruct tracks for an event strictly within fiducial SciFi/Target acceptance."""
    if params.get("use_pairwise", False):
        return run_reco_pairwise_event(event_data, params, h_zy, h_zx)

    max_reco_muons = 2
    min_planes_hit = 3
    max_angle = params.get("max_angle", 0.175)  # 175 mrad (SciFi angular acceptance)
    tol = params["tolerance"]
    z_target = params.get("z_target", 352.0)
    tgt_xz = params.get("target_window_xz", (-50.0, -3.0))
    tgt_yz = params.get("target_window_yz", (5.0, 60.0))

    pos = np.copy(event_data["pos"])
    d = np.copy(event_data["d"])
    vert = np.copy(event_data["vert"])
    system = np.copy(event_data["system"])
    det_id = np.copy(event_data["det_id"])

    z_offset = event_data["z_offset"]
    det_zlen = event_data["det_zlen"]

    if h_zy is None:
        h_zy = StandaloneHough(
            n_yH=params["n_yH"],
            yH_range=params["yH_range_yz"],
            n_xH=params["n_xH"],
            xH_range=params["xH_range_yz"],
            z_offset=z_offset,
            h_format=params["h_format"],
            det_zlen=det_zlen,
            smooth_full=params["smooth_full"],
            sigma=params["sigma"],
            truncate=params["truncate"],
            n_quantile=0.5,
            res=5.0,
            target_window=tgt_yz,
            max_angle=max_angle,
            z_target=z_target,
        )

    if h_zx is None:
        h_zx = StandaloneHough(
            n_yH=params["n_yH"],
            yH_range=params["yH_range_xz"],
            n_xH=params["n_xH"],
            xH_range=params["xH_range_xz"],
            z_offset=z_offset,
            h_format=params["h_format"],
            det_zlen=det_zlen,
            smooth_full=params["smooth_full"],
            sigma=params["sigma"],
            truncate=params["truncate"],
            n_quantile=0.5,
            res=5.0,
            target_window=tgt_xz,
            max_angle=max_angle,
            z_target=z_target,
        )

    reconstructed_tracks = []

    for _ in range(max_reco_muons):
        if len(system) == 0:
            break

        triplet_h = (~vert) & (system == 3)
        triplet_v = vert & (system == 3)

        n_pl_zy = num_planes_hit(system[triplet_h], det_id[triplet_h])
        n_pl_zx = num_planes_hit(system[triplet_v], det_id[triplet_v])
        if n_pl_zy < min_planes_hit or n_pl_zx < min_planes_hit:
            break

        zy_pts = np.column_stack([pos[2, triplet_h], pos[1, triplet_h]])
        d_zy = np.column_stack([d[2, triplet_h], d[1, triplet_h]])
        zx_pts = np.column_stack([pos[2, triplet_v], pos[0, triplet_v]])
        d_zx = np.column_stack([d[2, triplet_v], d[0, triplet_v]])

        slope_zy, b_zy = h_zy.fit(zy_pts, d_zy, n_random=params.get("n_random", 0))
        slope_zx, b_zx = h_zx.fit(zx_pts, d_zx, n_random=params.get("n_random", 0))

        if slope_zy == -999.0 or slope_zx == -999.0:
            break
        # Fixed 250 mrad angular acceptance cut
        if abs(slope_zy) > max_angle or abs(slope_zx) > max_angle:
            break

        # Associate hits
        box_c_zy = np.column_stack([pos[2, ~vert], pos[1, ~vert]])[:, np.newaxis, :]
        box_d_zy = np.column_stack([d[2, ~vert], d[1, ~vert]])[:, np.newaxis, :]
        hits_zy = hit_finder(slope_zy, b_zy, box_c_zy, box_d_zy, tol=tol)

        box_c_zx = np.column_stack([pos[2, vert], pos[0, vert]])[:, np.newaxis, :]
        box_d_zx = np.column_stack([d[2, vert], d[0, vert]])[:, np.newaxis, :]
        hits_zx = hit_finder(slope_zx, b_zx, box_c_zx, box_d_zx, tol=tol)

        # Confirm planes
        h_planes = num_planes_hit(system[~vert][hits_zy], det_id[~vert][hits_zy])
        v_planes = num_planes_hit(system[vert][hits_zx], det_id[vert][hits_zx])
        if h_planes < min_planes_hit or v_planes < min_planes_hit:
            break

        reconstructed_tracks.append({
            "tx": slope_zx,
            "ty": slope_zy,
            "bx": b_zx,
            "by": b_zy,
            "n_hits_h": len(hits_zy),
            "n_hits_v": len(hits_zx),
        })

        used_det_ids = set(det_id[vert][hits_zx]).union(det_id[~vert][hits_zy])
        mask_keep = ~np.isin(det_id, list(used_det_ids))
        if not np.any(mask_keep):
            break

        pos = pos[:, mask_keep]
        d = d[:, mask_keep]
        vert = vert[mask_keep]
        system = system[mask_keep]
        det_id = det_id[mask_keep]

    return reconstructed_tracks


# ---------------------------------------------------------------------------
# 2. Evaluation Worker Function
# ---------------------------------------------------------------------------

_worker_samples = None


def init_worker(samples: Dict[str, List[Dict[str, Any]]]):
    global _worker_samples
    _worker_samples = samples


def apply_ds_time_window(ev: Dict[str, Any], window: float, ref_rank: int = 1) -> Dict[str, Any]:
    """Drop DS hits arriving more than `window` ns after the reference time.

    The reference is the `ref_rank`-th earliest DS hit time of the event (1 = earliest; a higher rank
    protects against a single early stray hit). Hits without a time are kept. Events packed without
    hit times ("t" missing) are returned unchanged.
    """
    t = ev.get("t")
    if t is None or window is None or window <= 0:
        return ev
    tv = np.sort(t[np.isfinite(t)])
    if tv.size == 0:
        return ev
    t_ref = tv[min(max(int(ref_rank), 1), tv.size) - 1]
    keep = ~(t > t_ref + window)  # NaN times compare False, so they are kept
    if keep.all():
        return ev
    out = dict(ev)
    out["pos"], out["d"] = ev["pos"][:, keep], ev["d"][:, keep]
    for k in ("vert", "system", "det_id", "t"):
        out[k] = ev[k][keep]
    return out


def evaluate_multi_tol_sample(
    events: List[Dict[str, Any]],
    base_params: Dict[str, Any],
    tolerances: List[float],
    h_zy: StandaloneHough,
    h_zx: StandaloneHough,
) -> Dict[float, int]:
    """Count dimuon candidate reconstructions across multiple tolerances in a single event pass."""
    min_planes_hit = 3
    max_angle = base_params.get("max_angle", 0.175)
    max_opening_angle = base_params.get("max_opening_angle", 0.200)
    min_opening_angle = base_params.get("min_opening_angle", 0.002)
    min_unique_planes = base_params.get("min_unique_planes", 1)
    delta_zCross_max = base_params.get("delta_zCross_max", 100.0)
    zCross_min = base_params.get("zCross_min", 200.0)
    zCross_max = base_params.get("zCross_max", 490.0)
    delta_zDS3_max = base_params.get("delta_zDS3_max", 30.0)
    z_ds3 = base_params.get("z_ds3", 543.0)

    ds_time_window = base_params.get("ds_time_window", 0.0)
    ds_time_ref_rank = base_params.get("ds_time_ref_rank", 1)

    counts = {t: 0 for t in tolerances}

    for ev in events:
        if not ev.get("has_min_planes", True):
            continue
        # optional time-window cleaning of the DS hits before the Hough search;
        # the plane-count requirement below is re-checked on the cleaned hits
        ev = apply_ds_time_window(ev, ds_time_window, ds_time_ref_rank)

        pos = ev["pos"]
        d = ev["d"]
        vert = ev["vert"]
        system = ev["system"]
        det_id = ev["det_id"]

        triplet_h = (~vert) & (system == 3)
        triplet_v = vert & (system == 3)

        if num_planes_hit(system[triplet_h], det_id[triplet_h]) < min_planes_hit or \
           num_planes_hit(system[triplet_v], det_id[triplet_v]) < min_planes_hit:
            continue

        zy_pts = np.column_stack([pos[2, triplet_h], pos[1, triplet_h]])
        zx_pts = np.column_stack([pos[2, triplet_v], pos[0, triplet_v]])

        peaks_x = h_zx.find_peaks(zx_pts, footprint_size=5, min_votes=0.5, max_peaks=15)
        peaks_y = h_zy.find_peaks(zy_pts, footprint_size=5, min_votes=0.5, max_peaks=15)

        if len(peaks_x) < 2 or len(peaks_y) < 2:
            continue

        # Vert (XZ)
        z_v = pos[2, vert]
        x_v = pos[0, vert]
        dz_v = d[2, vert]
        dx_v = d[0, vert]
        half_dx_v = dx_v * 0.5
        z1_v = z_v - dz_v * 0.5
        z2_v = z_v + dz_v * 0.5
        det_id_v = det_id[vert]
        sys_v = system[vert]
        ds_mask_v = (sys_v == 3)
        ds_planes_v = (det_id_v % 10000) // 1000

        geom_x = []
        for p in peaks_x:
            if abs(p["slope"]) > max_angle:
                continue
            slope, intercept = p["slope"], p["intercept"]
            dist = np.abs(x_v - (slope * z_v + intercept))
            line1 = slope * z1_v + intercept
            line2 = slope * z2_v + intercept
            clips = ((line1 - x_v) * (line2 - x_v) <= 0)
            geom_x.append((p, dist, clips))

        # Horiz (YZ)
        horiz = ~vert
        z_h = pos[2, horiz]
        y_h = pos[1, horiz]
        dz_h = d[2, horiz]
        dy_h = d[1, horiz]
        half_dy_h = dy_h * 0.5
        z1_h = z_h - dz_h * 0.5
        z2_h = z_h + dz_h * 0.5
        det_id_h = det_id[horiz]
        sys_h = system[horiz]
        ds_mask_h = (sys_h == 3)
        ds_planes_h = (det_id_h % 10000) // 1000

        geom_y = []
        for p in peaks_y:
            if abs(p["slope"]) > max_angle:
                continue
            slope, intercept = p["slope"], p["intercept"]
            dist = np.abs(y_h - (slope * z_h + intercept))
            line1 = slope * z1_h + intercept
            line2 = slope * z2_h + intercept
            clips = ((line1 - y_h) * (line2 - y_h) <= 0)
            geom_y.append((p, dist, clips))

        for tol in tolerances:
            # Check X candidates
            cands_x = []
            for p, dist, clips in geom_x:
                hits = np.where((dist <= (half_dx_v + tol)) | clips)[0]
                planes = set(ds_planes_v[hits][ds_mask_v[hits]])
                if len(planes) >= min_planes_hit:
                    p_dids = det_id_v[hits]
                    cands_x.append((p, set(p_dids), set(p_dids[ds_mask_v[hits]])))

            if len(cands_x) < 2:
                continue

            # Check Y candidates
            cands_y = []
            for p, dist, clips in geom_y:
                hits = np.where((dist <= (half_dy_h + tol)) | clips)[0]
                planes = set(ds_planes_h[hits][ds_mask_h[hits]])
                if len(planes) >= min_planes_hit:
                    p_dids = det_id_h[hits]
                    cands_y.append((p, set(p_dids), set(p_dids[ds_mask_h[hits]])))

            if len(cands_y) < 2:
                continue

            # Decoupled X and Y pair validation before checking delta_zCross
            valid_zx = []
            for i in range(len(cands_x)):
                p1_x, d1_x, ds1_x = cands_x[i]
                for j in range(i + 1, len(cands_x)):
                    p2_x, d2_x, ds2_x = cands_x[j]
                    d_angle_x = abs(p1_x["slope"] - p2_x["slope"])
                    if not (min_opening_angle <= d_angle_x <= max_opening_angle):
                        continue
                    shared_x = d1_x & d2_x
                    unq1_x = ds1_x - shared_x
                    unq2_x = ds2_x - shared_x
                    if len({(did % 10000) // 1000 for did in unq1_x}) < min_unique_planes or \
                       len({(did % 10000) // 1000 for did in unq2_x}) < min_unique_planes:
                        continue

                    denom_x = p1_x["slope"] - p2_x["slope"]
                    z_cross_xz = -(p1_x["intercept"] - p2_x["intercept"]) / denom_x if abs(denom_x) > 1e-6 else -999.0
                    if not (zCross_min <= z_cross_xz <= zCross_max):
                        continue
                    x1_ds3 = p1_x["slope"] * z_ds3 + p1_x["intercept"]
                    x2_ds3 = p2_x["slope"] * z_ds3 + p2_x["intercept"]
                    if abs(x1_ds3 - x2_ds3) > delta_zDS3_max:
                        continue
                    valid_zx.append(z_cross_xz)

            if not valid_zx:
                continue

            valid_8d = False
            for iy in range(len(cands_y)):
                p1_y, d1_y, ds1_y = cands_y[iy]
                for jy in range(iy + 1, len(cands_y)):
                    p2_y, d2_y, ds2_y = cands_y[jy]
                    d_angle_y = abs(p1_y["slope"] - p2_y["slope"])
                    if not (min_opening_angle <= d_angle_y <= max_opening_angle):
                        continue
                    shared_y = d1_y & d2_y
                    unq1_y = ds1_y - shared_y
                    unq2_y = ds2_y - shared_y
                    if len({(did % 10000) // 1000 for did in unq1_y}) < min_unique_planes or \
                       len({(did % 10000) // 1000 for did in unq2_y}) < min_unique_planes:
                        continue

                    denom_y = p1_y["slope"] - p2_y["slope"]
                    z_cross_yz = -(p1_y["intercept"] - p2_y["intercept"]) / denom_y if abs(denom_y) > 1e-6 else -999.0
                    if not (zCross_min <= z_cross_yz <= zCross_max):
                        continue
                    y1_ds3 = p1_y["slope"] * z_ds3 + p1_y["intercept"]
                    y2_ds3 = p2_y["slope"] * z_ds3 + p2_y["intercept"]
                    if abs(y1_ds3 - y2_ds3) > delta_zDS3_max:
                        continue

                    if any(abs(zx - z_cross_yz) <= delta_zCross_max for zx in valid_zx):
                        valid_8d = True
                        break
                if valid_8d:
                    break

            if valid_8d:
                counts[tol] += 1

    return counts


def build_hough_pair(params: Dict[str, Any]) -> Tuple["StandaloneHough", "StandaloneHough"]:
    """Build the (ZY, ZX) Hough spaces for a tuning configuration."""
    tgt_xz = params.get("target_window_xz", (-50.0, -3.0))
    tgt_yz = params.get("target_window_yz", (5.0, 60.0))
    common = dict(
        z_offset=430.0,
        h_format=params["h_format"],
        det_zlen=80.0,
        smooth_full=params["smooth_full"],
        sigma=params["sigma"],
        truncate=params["truncate"],
        n_quantile=0.5,
        res=5.0,
        max_angle=params.get("max_angle", 0.175),
        z_target=params.get("z_target", 352.0),
    )
    h_zy = StandaloneHough(
        n_yH=params["n_yH"], yH_range=params["yH_range_yz"],
        n_xH=params["n_xH"], xH_range=params["xH_range_yz"],
        target_window=tgt_yz, **common,
    )
    h_zx = StandaloneHough(
        n_yH=params["n_yH"], yH_range=params["yH_range_xz"],
        n_xH=params["n_xH"], xH_range=params["xH_range_xz"],
        target_window=tgt_xz, **common,
    )
    return h_zy, h_zx


def evaluate_grouped_config(params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Worker function to evaluate a base configuration across multiple tolerances in a single pass."""
    global _worker_samples
    samples = _worker_samples

    t0 = time.time()
    tolerances = params["tolerances"]
    h_zy, h_zx = build_hough_pair(params)

    genie_sig = samples.get("genie_sig", [])
    pgun_sig = samples.get("pgun_sig", [])
    genie_bkg = samples.get("genie_bkg", [])
    pmu_bkg = samples.get("pmu_bkg", [])

    c_gs = evaluate_multi_tol_sample(genie_sig, params, tolerances, h_zy, h_zx)
    c_pg = evaluate_multi_tol_sample(pgun_sig, params, tolerances, h_zy, h_zx)
    c_gb = evaluate_multi_tol_sample(genie_bkg, params, tolerances, h_zy, h_zx)
    c_pb = evaluate_multi_tol_sample(pmu_bkg, params, tolerances, h_zy, h_zx)

    elapsed = time.time() - t0
    base_p = {k: v for k, v in params.items() if k != "tolerances"}

    res_list = []
    for tol in tolerances:
        tpr_genie = (c_gs[tol] / len(genie_sig)) if len(genie_sig) > 0 else 0.0
        tpr_pgun = (c_pg[tol] / len(pgun_sig)) if len(pgun_sig) > 0 else 0.0
        fpr_genie = (c_gb[tol] / len(genie_bkg)) if len(genie_bkg) > 0 else 0.0
        fpr_pmu = (c_pb[tol] / len(pmu_bkg)) if len(pmu_bkg) > 0 else 0.0

        score_genie_genie = (1.0 - fpr_genie) * (tpr_genie ** 2)
        score_genie_pmu   = (1.0 - fpr_pmu)   * (tpr_genie ** 2)
        score_pgun_genie  = (1.0 - fpr_genie) * (tpr_pgun ** 2)
        score_pgun_pmu    = (1.0 - fpr_pmu)   * (tpr_pgun ** 2)
        score_mean = 0.25 * (score_genie_genie + score_genie_pmu + score_pgun_genie + score_pgun_pmu)

        s_g = float(c_gs[tol])
        s_pg = float(c_pg[tol])
        b_g = float(c_gb[tol])
        b_p = float(c_pb[tol])

        z_asimov_genie = compute_asimov_z(s_g, b_g)
        z_asimov_pmu   = compute_asimov_z(s_g, b_p)
        z_asimov_comb  = compute_asimov_z(s_g, b_g + b_p)

        cfg_p = dict(base_p)
        cfg_p["tolerance"] = tol
        res_list.append({
            "params": cfg_p,
            "s_genie": s_g,
            "s_pgun": s_pg,
            "b_genie": b_g,
            "b_pmu": b_p,
            "z_asimov_genie": z_asimov_genie,
            "z_asimov_pmu": z_asimov_pmu,
            "z_asimov_comb": z_asimov_comb,
            "tpr_genie": tpr_genie,
            "tpr_pgun": tpr_pgun,
            "fpr_genie": fpr_genie,
            "fpr_pmu": fpr_pmu,
            "score_genie_genie": score_genie_genie,
            "score_genie_pmu": score_genie_pmu,
            "score_pgun_genie": score_pgun_genie,
            "score_pgun_pmu": score_pgun_pmu,
            "score_mean": score_mean,
            "time_sec": elapsed / len(tolerances),
        })

    return res_list


def evaluate_config_on_samples(item: Any) -> Dict[str, Any]:
    """Worker function to evaluate a single configuration on all 4 datasets."""
    global _worker_samples
    if isinstance(item, tuple):
        params, samples = item
    else:
        params = item
        samples = _worker_samples

    t0 = time.time()

    tgt_xz = params.get("target_window_xz", (-50.0, -3.0))
    tgt_yz = params.get("target_window_yz", (5.0, 60.0))
    max_angle = params.get("max_angle", 0.175)
    z_target = params.get("z_target", 352.0)
    z_offset = 430.0
    det_zlen = 80.0

    h_zy = StandaloneHough(
        n_yH=params["n_yH"],
        yH_range=params["yH_range_yz"],
        n_xH=params["n_xH"],
        xH_range=params["xH_range_yz"],
        z_offset=z_offset,
        h_format=params["h_format"],
        det_zlen=det_zlen,
        smooth_full=params["smooth_full"],
        sigma=params["sigma"],
        truncate=params["truncate"],
        n_quantile=0.5,
        res=5.0,
        target_window=tgt_yz,
        max_angle=max_angle,
        z_target=z_target,
    )

    h_zx = StandaloneHough(
        n_yH=params["n_yH"],
        yH_range=params["yH_range_xz"],
        n_xH=params["n_xH"],
        xH_range=params["xH_range_xz"],
        z_offset=z_offset,
        h_format=params["h_format"],
        det_zlen=det_zlen,
        smooth_full=params["smooth_full"],
        sigma=params["sigma"],
        truncate=params["truncate"],
        n_quantile=0.5,
        res=5.0,
        target_window=tgt_xz,
        max_angle=max_angle,
        z_target=z_target,
    )

    # 1. Evaluate Genie Signal (TPR)
    genie_sig = samples.get("genie_sig", [])
    n_2trk_gs = sum(1 for ev in genie_sig if ev.get("has_min_planes", True) and len(run_reco_for_event(ev, params, h_zy, h_zx)) == 2)
    tpr_genie = (n_2trk_gs / len(genie_sig)) if len(genie_sig) > 0 else 0.0

    # 2. Evaluate Particle Gun Signal (TPR)
    pgun_sig = samples.get("pgun_sig", [])
    n_2trk_pg = sum(1 for ev in pgun_sig if ev.get("has_min_planes", True) and len(run_reco_for_event(ev, params, h_zy, h_zx)) == 2)
    tpr_pgun = (n_2trk_pg / len(pgun_sig)) if len(pgun_sig) > 0 else 0.0

    # 3. Evaluate Genie Background (FPR)
    genie_bkg = samples.get("genie_bkg", [])
    n_2trk_gb = sum(1 for ev in genie_bkg if ev.get("has_min_planes", True) and len(run_reco_for_event(ev, params, h_zy, h_zx)) == 2)
    fpr_genie = (n_2trk_gb / len(genie_bkg)) if len(genie_bkg) > 0 else 0.0

    # 4. Evaluate pmu2022 Background (FPR)
    pmu_bkg = samples.get("pmu_bkg", [])
    n_2trk_pb = sum(1 for ev in pmu_bkg if ev.get("has_min_planes", True) and len(run_reco_for_event(ev, params, h_zy, h_zx)) == 2)
    fpr_pmu = (n_2trk_pb / len(pmu_bkg)) if len(pmu_bkg) > 0 else 0.0

    # Compute Figure of Merit: Score = (1 - FPR) * (TPR)^2
    score_genie_genie = (1.0 - fpr_genie) * (tpr_genie ** 2)
    score_genie_pmu   = (1.0 - fpr_pmu)   * (tpr_genie ** 2)
    score_pgun_genie  = (1.0 - fpr_genie) * (tpr_pgun ** 2)
    score_pgun_pmu    = (1.0 - fpr_pmu)   * (tpr_pgun ** 2)
    score_mean = 0.25 * (score_genie_genie + score_genie_pmu + score_pgun_genie + score_pgun_pmu)

    elapsed = time.time() - t0

    s_g = float(n_2trk_gs)
    s_pg = float(n_2trk_pg)
    b_g = float(n_2trk_gb)
    b_p = float(n_2trk_pb)

    z_asimov_genie = compute_asimov_z(s_g, b_g)
    z_asimov_pmu   = compute_asimov_z(s_g, b_p)
    z_asimov_comb  = compute_asimov_z(s_g, b_g + b_p)

    return {
        "params": params,
        "s_genie": s_g,
        "s_pgun": s_pg,
        "b_genie": b_g,
        "b_pmu": b_p,
        "z_asimov_genie": z_asimov_genie,
        "z_asimov_pmu": z_asimov_pmu,
        "z_asimov_comb": z_asimov_comb,
        "tpr_genie": tpr_genie,
        "tpr_pgun": tpr_pgun,
        "fpr_genie": fpr_genie,
        "fpr_pmu": fpr_pmu,
        "score_genie_genie": score_genie_genie,
        "score_genie_pmu": score_genie_pmu,
        "score_pgun_genie": score_pgun_genie,
        "score_pgun_pmu": score_pgun_pmu,
        "score_mean": score_mean,
        "time_sec": elapsed,
    }


evaluate_config = evaluate_config_on_samples


# ---------------------------------------------------------------------------
# 3. Parameter Grid Generation
# ---------------------------------------------------------------------------

def generate_parameter_grid(
    h_format: str = "linearSlopeIntercept",
    max_angles: Optional[List[float]] = None,
    max_opening_angles: Optional[List[float]] = None,
    use_pairwise: bool = False,
    sigmas: Optional[List[float]] = None,
    truncates: Optional[List[float]] = None,
    include_no_smooth: bool = True,
    z_plane: float = 352.0,
    target_window_xz: Tuple[float, float] = (-50.0, -3.0),
    target_window_yz: Tuple[float, float] = (5.0, 60.0),
    group_tolerances: bool = False,
    delta_zCross_max: Union[float, List[float], None] = None,
    zCross_min: float = 200.0,
    zCross_max: Union[float, List[float], None] = None,
    delta_zDS3_max: float = 30.0,
    z_ds3: float = 543.0,
) -> List[Dict[str, Any]]:
    """Build grid of parameter configurations with requested binning factors, max angles, and smoothing options."""
    tolerances = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0]
    if max_angles is None:
        max_angles = [0.170, 0.180, 0.190, 0.200, 0.220]
    if max_opening_angles is None:
        max_opening_angles = [0.170, 0.180, 0.190, 0.200, 0.220] if use_pairwise else [None]
    z_target = z_plane

    if delta_zCross_max is None:
        delta_zCross_list = [90.0, 100.0, 110.0, 150.0]
    elif isinstance(delta_zCross_max, (int, float)):
        delta_zCross_list = [float(delta_zCross_max)]
    else:
        delta_zCross_list = [float(x) for x in delta_zCross_max]

    if zCross_max is None:
        zCross_max_list = [425.0, 450.0, 475.0, 500.0]
    elif isinstance(zCross_max, (int, float)):
        zCross_max_list = [float(zCross_max)]
    else:
        zCross_max_list = [float(x) for x in zCross_max]

    # Requested Linear Slope-Intercept binning factors
    factors_linear = [0.75, 1.00, 1.30, 1.60, 1.80, 2.00, 2.25, 2.50, 2.60, 2.70, 2.75, 2.80, 2.90, 3.00, 3.50, 4.00, 4.50, 5.00, 5.50, 6.00, 6.50, 7.00, 7.50, 8.00]
    base_ny_linear, base_nx_linear = 122, 220

    # Requested Normal representation binning factors
    factors_normal = [0.50, 0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25, 1.50]
    base_ny_normal, base_nx_normal = 1000, 2500

    if sigmas is None:
        sigmas = [0.5, 1.0, 1.5, 2.0, 3.0]
    if truncates is None:
        truncates = [1.0, 2.0, 3.0, 4.0]

    smooth_configs = []
    for sig in sigmas:
        for trunc in truncates:
            smooth_configs.append((True, float(sig), float(trunc)))

    grid = []

    # 1. Linear Slope-Intercept Grid
    if h_format in ("linearSlopeIntercept", "all"):
        for max_ang in max_angles:
            for max_open in max_opening_angles:
                for dz_cross in delta_zCross_list:
                    for zc_max in zCross_max_list:
                        for f in factors_linear:
                            ny = int(round(base_ny_linear * f))
                            nx = int(round(base_nx_linear * f))
                            if group_tolerances:
                                for smth, sig, trunc in smooth_configs:
                                    grid.append({
                                        "h_format": "linearSlopeIntercept",
                                        "binning_factor": f,
                                        "tolerances": list(tolerances),
                                        "max_angle": float(max_ang),
                                        "max_opening_angle": float(max_open) if max_open is not None else None,
                                        "use_pairwise": use_pairwise,
                                        "z_target": z_target,
                                        "target_window_xz": target_window_xz,
                                        "target_window_yz": target_window_yz,
                                        "delta_zCross_max": dz_cross,
                                        "zCross_min": zCross_min,
                                        "zCross_max": zc_max,
                                        "delta_zDS3_max": delta_zDS3_max,
                                        "z_ds3": z_ds3,
                                        "n_yH": ny,
                                        "n_xH": nx,
                                        "yH_range_xz": (-105.0, 17.0),
                                        "yH_range_yz": (0.0, 122.0),
                                        "xH_range_xz": (-1.1, 1.1),
                                        "xH_range_yz": (-1.1, 1.1),
                                        "smooth_full": smth,
                                        "sigma": sig,
                                        "truncate": trunc,
                                        "n_random": 0,
                                    })
                                if include_no_smooth:
                                    grid.append({
                                        "h_format": "linearSlopeIntercept",
                                        "binning_factor": f,
                                        "tolerances": list(tolerances),
                                        "max_angle": float(max_ang),
                                        "max_opening_angle": float(max_open) if max_open is not None else None,
                                        "use_pairwise": use_pairwise,
                                        "z_target": z_target,
                                        "target_window_xz": target_window_xz,
                                        "target_window_yz": target_window_yz,
                                        "delta_zCross_max": dz_cross,
                                        "zCross_min": zCross_min,
                                        "zCross_max": zc_max,
                                        "delta_zDS3_max": delta_zDS3_max,
                                        "z_ds3": z_ds3,
                                        "n_yH": ny,
                                        "n_xH": nx,
                                        "yH_range_xz": (-105.0, 17.0),
                                        "yH_range_yz": (0.0, 122.0),
                                        "xH_range_xz": (-1.1, 1.1),
                                        "xH_range_yz": (-1.1, 1.1),
                                        "smooth_full": False,
                                        "sigma": 0.0,
                                        "truncate": 0.0,
                                        "n_random": 0,
                                    })
                            else:
                                for tol in tolerances:
                                    # Gaussian smoothing cases
                                    for smth, sig, trunc in smooth_configs:
                                        grid.append({
                                            "h_format": "linearSlopeIntercept",
                                            "binning_factor": f,
                                            "tolerance": tol,
                                            "max_angle": float(max_ang),
                                            "max_opening_angle": float(max_open) if max_open is not None else None,
                                            "use_pairwise": use_pairwise,
                                            "z_target": z_target,
                                            "target_window_xz": target_window_xz,
                                            "target_window_yz": target_window_yz,
                                            "delta_zCross_max": dz_cross,
                                            "zCross_min": zCross_min,
                                            "zCross_max": zc_max,
                                            "delta_zDS3_max": delta_zDS3_max,
                                            "z_ds3": z_ds3,
                                            "n_yH": ny,
                                            "n_xH": nx,
                                            "yH_range_xz": (-105.0, 17.0),
                                            "yH_range_yz": (0.0, 122.0),
                                            "xH_range_xz": (-1.1, 1.1),
                                            "xH_range_yz": (-1.1, 1.1),
                                            "smooth_full": smth,
                                            "sigma": sig,
                                            "truncate": trunc,
                                            "n_random": 0,
                                        })
                                    # No-smoothing case
                                    if include_no_smooth:
                                        grid.append({
                                            "h_format": "linearSlopeIntercept",
                                            "binning_factor": f,
                                            "tolerance": tol,
                                            "max_angle": float(max_ang),
                                            "max_opening_angle": float(max_open) if max_open is not None else None,
                                            "use_pairwise": use_pairwise,
                                            "z_target": z_target,
                                            "target_window_xz": target_window_xz,
                                            "target_window_yz": target_window_yz,
                                            "delta_zCross_max": dz_cross,
                                            "zCross_min": zCross_min,
                                            "zCross_max": zc_max,
                                            "delta_zDS3_max": delta_zDS3_max,
                                            "z_ds3": z_ds3,
                                            "n_yH": ny,
                                            "n_xH": nx,
                                            "yH_range_xz": (-105.0, 17.0),
                                            "yH_range_yz": (0.0, 122.0),
                                            "xH_range_xz": (-1.1, 1.1),
                                            "xH_range_yz": (-1.1, 1.1),
                                            "smooth_full": False,
                                            "sigma": 0.0,
                                            "truncate": 0.0,
                                            "n_random": 0,
                                        })

    # 2. Normal Representation Grid
    if h_format in ("normal", "all"):
        for max_ang in max_angles:
            for max_open in max_opening_angles:
                for dz_cross in delta_zCross_list:
                    for zc_max in zCross_max_list:
                        for f in factors_normal:
                            ny = int(round(base_ny_normal * f))
                            nx = int(round(base_nx_normal * f))
                            if group_tolerances:
                                for smth, sig, trunc in smooth_configs:
                                    grid.append({
                                        "h_format": "normal",
                                        "binning_factor": f,
                                        "tolerances": list(tolerances),
                                        "max_angle": float(max_ang),
                                        "max_opening_angle": float(max_open) if max_open is not None else None,
                                        "use_pairwise": use_pairwise,
                                        "z_target": z_target,
                                        "target_window_xz": target_window_xz,
                                        "target_window_yz": target_window_yz,
                                        "delta_zCross_max": dz_cross,
                                        "zCross_min": zCross_min,
                                        "zCross_max": zc_max,
                                        "delta_zDS3_max": delta_zDS3_max,
                                        "z_ds3": z_ds3,
                                        "n_yH": ny,
                                        "n_xH": nx,
                                        "yH_range_xz": (-80.0, 0.0),
                                        "yH_range_yz": (0.0, 80.0),
                                        "xH_range_xz": (-1.57, 1.57),
                                        "xH_range_yz": (-1.57, 1.57),
                                        "smooth_full": smth,
                                        "sigma": sig,
                                        "truncate": trunc,
                                        "n_random": 0,
                                    })
                                if include_no_smooth:
                                    grid.append({
                                        "h_format": "normal",
                                        "binning_factor": f,
                                        "tolerances": list(tolerances),
                                        "max_angle": float(max_ang),
                                        "max_opening_angle": float(max_open) if max_open is not None else None,
                                        "use_pairwise": use_pairwise,
                                        "z_target": z_target,
                                        "target_window_xz": target_window_xz,
                                        "target_window_yz": target_window_yz,
                                        "delta_zCross_max": dz_cross,
                                        "zCross_min": zCross_min,
                                        "zCross_max": zc_max,
                                        "delta_zDS3_max": delta_zDS3_max,
                                        "z_ds3": z_ds3,
                                        "n_yH": ny,
                                        "n_xH": nx,
                                        "yH_range_xz": (-80.0, 0.0),
                                        "yH_range_yz": (0.0, 80.0),
                                        "xH_range_xz": (-1.57, 1.57),
                                        "xH_range_yz": (-1.57, 1.57),
                                        "smooth_full": False,
                                        "sigma": 0.0,
                                        "truncate": 0.0,
                                        "n_random": 0,
                                    })
                            else:
                                for tol in tolerances:
                                    for smth, sig, trunc in smooth_configs:
                                        grid.append({
                                            "h_format": "normal",
                                            "binning_factor": f,
                                            "tolerance": tol,
                                            "max_angle": float(max_ang),
                                            "max_opening_angle": float(max_open) if max_open is not None else None,
                                            "use_pairwise": use_pairwise,
                                            "z_target": z_target,
                                            "target_window_xz": target_window_xz,
                                            "target_window_yz": target_window_yz,
                                            "delta_zCross_max": dz_cross,
                                            "zCross_min": zCross_min,
                                            "zCross_max": zc_max,
                                            "delta_zDS3_max": delta_zDS3_max,
                                            "z_ds3": z_ds3,
                                            "n_yH": ny,
                                            "n_xH": nx,
                                            "yH_range_xz": (-80.0, 0.0),
                                            "yH_range_yz": (0.0, 80.0),
                                            "xH_range_xz": (-1.57, 1.57),
                                            "xH_range_yz": (-1.57, 1.57),
                                            "smooth_full": smth,
                                            "sigma": sig,
                                            "truncate": trunc,
                                            "n_random": 0,
                                        })
                                    if include_no_smooth:
                                        grid.append({
                                            "h_format": "normal",
                                            "binning_factor": f,
                                            "tolerance": tol,
                                            "max_angle": float(max_ang),
                                            "max_opening_angle": float(max_open) if max_open is not None else None,
                                            "use_pairwise": use_pairwise,
                                            "z_target": z_target,
                                            "target_window_xz": target_window_xz,
                                            "target_window_yz": target_window_yz,
                                            "delta_zCross_max": dz_cross,
                                            "zCross_min": zCross_min,
                                            "zCross_max": zc_max,
                                            "delta_zDS3_max": delta_zDS3_max,
                                            "z_ds3": z_ds3,
                                            "n_yH": ny,
                                            "n_xH": nx,
                                            "yH_range_xz": (-80.0, 0.0),
                                            "yH_range_yz": (0.0, 80.0),
                                            "xH_range_xz": (-1.57, 1.57),
                                            "xH_range_yz": (-1.57, 1.57),
                                            "smooth_full": False,
                                            "sigma": 0.0,
                                            "truncate": 0.0,
                                            "n_random": 0,
                                        })

    return grid


# ---------------------------------------------------------------------------
# 3.5. Existing Results Cache / Deduplication Helper
# ---------------------------------------------------------------------------

def make_config_signature(p: Dict[str, Any], include_tolerance: bool = False) -> Tuple[Any, ...]:
    """Generate a canonical hashable signature for a configuration dictionary or CSV row."""
    def _round(val, decimals=4):
        if val is None:
            return None
        try:
            return round(float(val), decimals)
        except (ValueError, TypeError):
            return str(val)

    # Boolean for smoothing
    sf = p.get("smooth_full")
    if isinstance(sf, str):
        sf = sf.strip().lower() in ("true", "1", "yes")
    else:
        sf = bool(sf)

    sig = (
        str(p.get("format") or p.get("h_format")),
        _round(p.get("binning_factor"), 4),
        _round(p.get("max_angle"), 4),
        _round(p.get("max_opening_angle"), 4) if p.get("max_opening_angle") is not None and str(p.get("max_opening_angle")).lower() != "inf" else None,
        _round(p.get("delta_zCross_max"), 1),
        _round(p.get("zCross_min"), 1),
        _round(p.get("zCross_max"), 1),
        _round(p.get("delta_zDS3_max"), 1),
        _round(p.get("z_ds3"), 1),
        sf,
        _round(p.get("sigma"), 2) if sf else 0.0,
        _round(p.get("truncate"), 2) if sf else 0.0,
    )
    if include_tolerance:
        sig = sig + (_round(p.get("tolerance"), 2),)
    return sig


def load_existing_signatures(paths: List[str], group_tolerances: bool = True) -> set:
    """Read CSV/pickle file(s) or directories and extract sets of already-computed configuration signatures."""
    import glob
    import csv

    target_files = []
    for path in paths:
        if not path:
            continue
        if os.path.isdir(path):
            target_files.extend(glob.glob(os.path.join(path, "*.csv")))
            target_files.extend(glob.glob(os.path.join(path, "*.pkl")))
        elif os.path.isfile(path):
            target_files.append(path)
        else:
            # Maybe a wildcard pattern
            matches = glob.glob(path)
            if matches:
                target_files.extend(matches)

    target_files = sorted(list(set(target_files)))
    if not target_files:
        print(f"Notice: No existing files found for --skip-existing patterns: {paths}")
        return set()

    existing_sigs = set()
    total_records = 0

    for fpath in target_files:
        if os.path.getsize(fpath) == 0:
            continue
        if fpath.endswith(".csv"):
            try:
                with open(fpath, "r", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        total_records += 1
                        sig = make_config_signature(row, include_tolerance=(not group_tolerances))
                        existing_sigs.add(sig)
            except Exception as e:
                print(f"Warning: Failed to parse existing CSV {fpath}: {e}")
        elif fpath.endswith(".pkl"):
            try:
                with open(fpath, "rb") as f:
                    data = pickle.load(f)
                    if isinstance(data, list):
                        for item in data:
                            total_records += 1
                            p = item.get("params", item)
                            sig = make_config_signature(p, include_tolerance=(not group_tolerances))
                            existing_sigs.add(sig)
            except Exception as e:
                print(f"Warning: Failed to parse existing pickle {fpath}: {e}")

    print(f"Loaded {total_records} existing rows ({len(existing_sigs)} unique base signatures) from {len(target_files)} file(s) to skip.")
    return existing_sigs


# ---------------------------------------------------------------------------
# 4. Scoreboard and Reporting
# ---------------------------------------------------------------------------

def print_scoreboard(results: List[Dict[str, Any]], sort_key: str = "score_genie_genie", top_k: int = 25):
    header_titles = {
        "score_genie_genie": "GENIE Signal vs GENIE Bkg (FOM)",
        "score_genie_pmu":   "GENIE Signal vs pmu2022 Bkg (FOM)",
        "score_pgun_genie":  "Particle Gun vs GENIE Bkg (FOM)",
        "score_pgun_pmu":    "Particle Gun vs pmu2022 Bkg (FOM)",
        "score_mean":        "Composite Mean Score (FOM)",
        "z_asimov_genie":    "Asimov Z = sqrt(2*[(s+B)*ln(1+s/B) - s]) [Genie Sig vs Genie Bkg]",
        "z_asimov_pmu":      "Asimov Z [Genie Sig vs pmu2022 Bkg]",
        "z_asimov_comb":     "Asimov Z [Genie Sig vs Combined Bkg]",
    }
    title = header_titles.get(sort_key, sort_key)

    is_pairwise = results and results[0]["params"].get("use_pairwise", False)
    is_z_metric = sort_key.startswith("z_")

    print("\n" + "=" * 175)
    print(f" HOUGH PARAMETER OPTIMIZATION SCOREBOARD (Ranked by: {title})")
    if is_z_metric:
        print(f" Target Objective: Asimov Significance Z = sqrt(2*[(s+B)*ln(1+s/B) - s])   |   Fiducial: Target @ z=352 cm")
    else:
        print(f" Target Objective: Score = (1 - FPR) * (TPR)^2   |   Fiducial Acceptance: Target @ z=352 cm")
    print("=" * 175)

    if is_z_metric:
        print(f"{'Rank':<4} | {'Format':<14} | {'MaxAng':<6} | {'MaxOpen':<7} | {'Factor':<6} | {'Bins':<11} | {'Tol':<4} | {'Smth':<4} | {'Sig':<4} | {'Trn':<4} | "
              f"{'s(Gen)':<7} | {'B(Gen)':<7} | {'Z(Genie)':<9} | {'B(pmu)':<7} | {'Z(Comb)':<9} | {'TPR(Gen)':<8} | {'FPR(Gen)':<8}")
    elif is_pairwise:
        print(f"{'Rank':<4} | {'Format':<14} | {'MaxAng':<6} | {'MaxOpen':<7} | {'Factor':<6} | {'Bins':<11} | {'Tol':<4} | {'Smth':<4} | {'Sig':<4} | {'Trn':<4} | "
              f"{'TPR(Gen)':<8} | {'FPR(Gen)':<8} | {'Score(GG)':<9} | {'TPR(Pgun)':<9} | {'FPR(pmu)':<8} | {'Score(GP)':<9} | {'Score(PG)':<9} | {'Score(PP)':<9}")
    else:
        print(f"{'Rank':<4} | {'Format':<14} | {'MaxAng':<6} | {'Factor':<6} | {'Bins':<11} | {'Tol':<4} | {'Smth':<4} | {'Sig':<4} | {'Trn':<4} | "
              f"{'TPR(Gen)':<8} | {'FPR(Gen)':<8} | {'Score(GG)':<9} | {'TPR(Pgun)':<9} | {'FPR(pmu)':<8} | {'Score(GP)':<9} | {'Score(PG)':<9} | {'Score(PP)':<9}")
    print("-" * 175)

    for i, res in enumerate(results[:top_k]):
        p = res["params"]
        fmt_short = "Linear" if p["h_format"] == "linearSlopeIntercept" else "Normal"
        bins_str = f"{p['n_xH']}x{p['n_yH']}"
        smth = "Yes" if p["smooth_full"] else "No"
        sig_str = f"{p['sigma']:.1f}" if p["smooth_full"] else "-"
        trunc_str = f"{p['truncate']:.1f}" if p["smooth_full"] else "-"
        max_ang_str = f"{p.get('max_angle', 0.175):.3f}"
        max_open = p.get("max_opening_angle")
        max_open_str = f"{max_open:.3f}" if (max_open is not None and max_open < 900.0) else ("inf" if max_open is not None else "-")

        if is_z_metric:
            s_g_str = f"{int(res.get('s_genie', 0))}"
            b_g_str = f"{int(res.get('b_genie', 0))}"
            z_g_str = f"{res.get('z_asimov_genie', 0.0):.4f}"
            b_p_str = f"{int(res.get('b_pmu', 0))}"
            z_c_str = f"{res.get('z_asimov_comb', 0.0):.4f}"
            print(f"{i+1:<4} | {fmt_short:<14} | {max_ang_str:<6} | {max_open_str:<7} | {p['binning_factor']:<6.2f} | {bins_str:<11} | {p['tolerance']:<4.1f} | {smth:<4} | {sig_str:<4} | {trunc_str:<4} | "
                  f"{s_g_str:<7} | {b_g_str:<7} | {z_g_str:<9} | {b_p_str:<7} | {z_c_str:<9} | {res['tpr_genie']*100:<7.1f}% | {res['fpr_genie']*100:<7.1f}%")
        elif is_pairwise:
            print(f"{i+1:<4} | {fmt_short:<14} | {max_ang_str:<6} | {max_open_str:<7} | {p['binning_factor']:<6.2f} | {bins_str:<11} | {p['tolerance']:<4.1f} | {smth:<4} | {sig_str:<4} | {trunc_str:<4} | "
                  f"{res['tpr_genie']*100:<7.1f}% | {res['fpr_genie']*100:<7.1f}% | {res['score_genie_genie']:<9.4f} | "
                  f"{res['tpr_pgun']*100:<8.1f}% | {res['fpr_pmu']*100:<7.1f}% | {res['score_genie_pmu']:<9.4f} | "
                  f"{res['score_pgun_genie']:<9.4f} | {res['score_pgun_pmu']:<9.4f}")
        else:
            print(f"{i+1:<4} | {fmt_short:<14} | {max_ang_str:<6} | {p['binning_factor']:<6.2f} | {bins_str:<11} | {p['tolerance']:<4.1f} | {smth:<4} | {sig_str:<4} | {trunc_str:<4} | "
                  f"{res['tpr_genie']*100:<7.1f}% | {res['fpr_genie']*100:<7.1f}% | {res['score_genie_genie']:<9.4f} | "
                  f"{res['tpr_pgun']*100:<8.1f}% | {res['fpr_pmu']*100:<7.1f}% | {res['score_genie_pmu']:<9.4f} | "
                  f"{res['score_pgun_genie']:<9.4f} | {res['score_pgun_pmu']:<9.4f}")
    print("=" * 175 + "\n")


# ---------------------------------------------------------------------------
# 5. Plotting Response Curves & Surfaces
# ---------------------------------------------------------------------------

def plot_tuning_summary(results: List[Dict[str, Any]], output_plot_path: str = "pgun/plots/hough_fom_score_landscape.png"):
    """Plot Score, TPR, and FPR across binning factors and tolerances."""
    os.makedirs(os.path.dirname(os.path.abspath(output_plot_path)), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import ddfUtils.mpl_styling as dms
        has_dms = True
    except ImportError:
        has_dms = False

    best = results[0]
    bp = best["params"]
    fmt = bp["h_format"]

    # Filter results for best format, best smoothing, and best angle slice
    slice_res = [
        r for r in results
        if r["params"]["h_format"] == fmt
        and r["params"]["smooth_full"] == bp["smooth_full"]
        and r["params"]["sigma"] == bp["sigma"]
        and r["params"]["truncate"] == bp["truncate"]
        and r["params"].get("max_angle") == bp.get("max_angle")
        and r["params"].get("max_opening_angle") == bp.get("max_opening_angle")
    ]

    factors = sorted(list(set(r["params"]["binning_factor"] for r in slice_res)))
    tols = sorted(list(set(r["params"]["tolerance"] for r in slice_res)))

    mat_score_gg = np.full((len(tols), len(factors)), np.nan)
    mat_tpr_g = np.full((len(tols), len(factors)), np.nan)
    mat_fpr_g = np.full((len(tols), len(factors)), np.nan)
    mat_score_gp = np.full((len(tols), len(factors)), np.nan)

    for r in slice_res:
        i_t = tols.index(r["params"]["tolerance"])
        i_f = factors.index(r["params"]["binning_factor"])
        mat_score_gg[i_t, i_f] = r["score_genie_genie"]
        mat_tpr_g[i_t, i_f] = r["tpr_genie"] * 100.0
        mat_fpr_g[i_t, i_f] = r["fpr_genie"] * 100.0
        mat_score_gp[i_t, i_f] = r["score_genie_pmu"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    panels = [
        (axes[0, 0], mat_score_gg, "Score (Genie Sig vs Genie Bkg)", "Score = (1 - FPR) * TPR^2", "viridis"),
        (axes[0, 1], mat_tpr_g, "Genie Signal TPR [%]", "True Positive Rate [%]", "plasma"),
        (axes[1, 0], mat_fpr_g, "Genie Background FPR [%]", "False Positive Rate [%]", "inferno"),
        (axes[1, 1], mat_score_gp, "Score (Genie Sig vs pmu2022 Bkg)", "Score = (1 - FPR) * TPR^2", "viridis"),
    ]

    for ax, data, title, cb_lbl, cmap in panels:
        im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(factors)))
        ax.set_xticklabels([f"{x:.2f}" for x in factors], rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(tols)))
        ax.set_yticklabels([f"{y:.1f}" for y in tols])
        ax.set_xlabel("Hough Space Binning Factor", fontsize=11)
        ax.set_ylabel("Tolerance [cm]", fontsize=11)
        ax.set_title(title, fontsize=12, pad=8)

        # Mark optimum
        best_f_idx = factors.index(bp["binning_factor"])
        best_t_idx = tols.index(bp["tolerance"])
        ax.plot(best_f_idx, best_t_idx, marker="*", markersize=16, color="red", markeredgecolor="white", markeredgewidth=1.5, zorder=5)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cb_lbl, fontsize=10)

    if has_dms:
        dms.add_label(mainText="SND@LHC", extraText="Hough Optimization (FOM)", suppText=r"|\theta| \le 175 mrad, Target @ z=352", ax=axes[0, 0])

    plt.suptitle(f"Dimuon Hough Parameter Optimization Landscape ({fmt})\nObjective: Score = (1 - FPR) * TPR^2", fontsize=14, weight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(output_plot_path, dpi=200, bbox_inches="tight")
    pdf_path = output_plot_path.replace(".png", ".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"Saved response heatmaps to {output_plot_path} and {pdf_path}")


def export_results_to_csv(results: List[Dict[str, Any]], csv_path: str) -> None:
    """Export parameter grid results to a flat CSV table with parameters, base rates, and all four 2x2 scores."""
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    rows = []
    for r in results:
        p = r["params"]
        row = {
            # 1. Hough Configuration Parameters
            "format": p.get("h_format"),
            "max_angle": p.get("max_angle"),
            "max_opening_angle": p.get("max_opening_angle", np.inf),
            "binning_factor": p.get("binning_factor"),
            "n_xH": p.get("n_xH"),
            "n_yH": p.get("n_yH"),
            "tolerance": p.get("tolerance"),
            "smooth_full": p.get("smooth_full"),
            "sigma": p.get("sigma"),
            "truncate": p.get("truncate"),
            "delta_zCross_max": p.get("delta_zCross_max"),
            "zCross_min": p.get("zCross_min"),
            "zCross_max": p.get("zCross_max"),
            "delta_zDS3_max": p.get("delta_zDS3_max"),
            "z_ds3": p.get("z_ds3"),
            # 2. Asimov Discovery Significance & Event Counts
            "s_genie": r.get("s_genie"),
            "b_genie": r.get("b_genie"),
            "b_pmu": r.get("b_pmu"),
            "z_asimov_genie": r.get("z_asimov_genie"),
            "z_asimov_pmu": r.get("z_asimov_pmu"),
            "z_asimov_comb": r.get("z_asimov_comb"),
            # 3. Base Evaluation Rates (TPR on signals, FPR on backgrounds)
            "TPR_genie": r.get("tpr_genie"),
            "TPR_pgun": r.get("tpr_pgun"),
            "FPR_genie": r.get("fpr_genie"),
            "FPR_pmu": r.get("fpr_pmu"),
            # 4. Four 2x2 Evaluation Scores: (1 - FPR) * (TPR)^2
            "score_genie_genie": r.get("score_genie_genie"),  # Sig: Genie, Bkg: Genie
            "score_genie_pmu":   r.get("score_genie_pmu"),    # Sig: Genie, Bkg: pmu
            "score_pgun_genie":  r.get("score_pgun_genie"),   # Sig: PGun,  Bkg: Genie
            "score_pgun_pmu":    r.get("score_pgun_pmu"),     # Sig: PGun,  Bkg: pmu
            "score_mean":        r.get("score_mean"),         # Mean of 4 scores
        }
        rows.append(row)

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved tabular evaluation results to {csv_path}")


# ---------------------------------------------------------------------------
# 6. Main Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Multi-Sample Hough Parameter Optimizer with (1 - FPR) * (TPR)^2 Metric")
    parser.add_argument("--genie-sig-cache", default="pgun/tuning_cache_genie_341ev.pkl", help="Genie Direct Signal cache")
    parser.add_argument("--pgun-sig-cache", default="pgun/tuning_cache_500ev.pkl", help="Particle Gun Signal cache")
    parser.add_argument("--genie-bkg-cache", default="pgun/cache_genie_bkg_500ev.pkl", help="Genie Background cache")
    parser.add_argument("--pmu-bkg-cache", default="pgun/cache_pmu_bkg_500ev.pkl", help="pmu2022 Background cache")
    parser.add_argument("--sort-by", choices=["genie_genie", "genie_pmu", "pgun_genie", "pgun_pmu", "mean", "asimov_z", "z_genie", "z_pmu", "z_comb"], default="asimov_z",
                        help="Metric to rank scoreboard by (default: asimov_z)")
    parser.add_argument("--hf", "--h-format", "--hough-format", dest="hf",
                        choices=["linearSlopeIntercept", "normal", "all"],
                        default="linearSlopeIntercept",
                        help="Hough space format to search over (default: linearSlopeIntercept)")
    parser.add_argument("--max-angles", nargs="+", type=float, default=[0.180, 0.200, 0.220],
                        help="Maximum track angles (in rad) to include in grid search (default: 0.180 0.200 0.220)")
    parser.add_argument("--pairwise", action="store_true", default=False,
                        help="Enable joint pairwise candidate search instead of greedy single-track search")
    parser.add_argument("--max-opening-angles", nargs="+", type=float, default=[0.180, 0.200, 0.220],
                        help="Maximum track opening angle in projection (in rad) for pairwise search (default: 0.180 0.200 0.220)")
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 3.0],
                        help="Gaussian smoothing sigma values in units of bins (default: 0.5 1.0 1.5 2.0 3.0)")
    parser.add_argument("--truncates", "--truncs", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0],
                        help="Gaussian filter truncation factors in units of sigma (default: 1.0 2.0 3.0 4.0)")
    parser.add_argument("--no-smoothing", dest="include_no_smooth", action="store_false", default=True,
                        help="Exclude the unsmoothed (no-smoothing) configuration from grid search")
    parser.add_argument("--xml", default="config/TrackingParams.xml", help="Path to TrackingParams.xml")
    parser.add_argument("-w", "--workers", type=int, default=12, help="Number of parallel worker processes")
    parser.add_argument("--max-events", type=int, default=0, help="Cap number of events per dataset (0 = all cached events)")
    parser.add_argument("--output-pickle", default="pgun/plots/hough_fom_results.pkl", help="Output pickle path for results")
    parser.add_argument("--output-csv", default=None, help="Output CSV path for results (defaults to replacing .pkl with .csv)")
    parser.add_argument("--job-id", type=int, default=None, help="Job slice index (0 to n_jobs - 1)")
    parser.add_argument("--n-jobs", type=int, default=None, help="Total number of job slices for distributed execution")
    parser.add_argument("--delta-zCross-max", "--delta-zCross-maxes", dest="delta_zCross_maxes", nargs="+", type=float, default=None,
                        help="Max longitudinal vertex crossing difference (cm, default: 90 100 110 150)")
    parser.add_argument("--zCross-min", type=float, default=None, help="Min crossing z coordinate (cm)")
    parser.add_argument("--zCross-max", "--zCross-maxes", dest="zCross_maxes", nargs="+", type=float, default=None,
                        help="Max crossing z coordinate (cm, default: 425 450 475 500)")
    parser.add_argument("--delta-zDS3-max", type=float, default=None, help="Max transverse separation at DS3 (cm)")
    parser.add_argument("--z-ds3", type=float, default=None, help="Z position of DS3 plane (cm)")
    parser.add_argument("--skip-existing", nargs="+", default=None,
                        help="Path(s) to existing merged CSV/pkl file(s) or job output folder(s) to skip already computed configurations")
    parser.add_argument("--no-plots", action="store_true", default=False, help="Skip generating response surface plots (useful for batch jobs)")
    args = parser.parse_args()

    # Load plane crossing constraints from XML if available
    z_plane = 352.0
    target_window_xz = (-50.0, -3.0)
    target_window_yz = (5.0, 60.0)
    delta_zCross_max = [90.0, 100.0, 110.0, 150.0]
    zCross_min = 200.0
    zCross_max = [425.0, 450.0, 475.0, 500.0]
    delta_zDS3_max = 30.0
    z_ds3 = 543.0
    if os.path.isfile(args.xml):
        try:
            tree_xml = ET.parse(args.xml)
            for tc in tree_xml.getroot().findall("tracking_case"):
                if tc.attrib.get("name") == "dimuon_DS":
                    if tc.find("z_plane") is not None:
                        z_plane = float(tc.findtext("z_plane").strip())
                    elif tc.find("z_sf5") is not None:
                        z_plane = float(tc.findtext("z_sf5").strip())
                    if tc.find("x_area_min") is not None and tc.find("x_area_max") is not None:
                        target_window_xz = (float(tc.findtext("x_area_min").strip()), float(tc.findtext("x_area_max").strip()))
                    if tc.find("y_area_min") is not None and tc.find("y_area_max") is not None:
                        target_window_yz = (float(tc.findtext("y_area_min").strip()), float(tc.findtext("y_area_max").strip()))
                    if tc.find("zCross_min") is not None:
                        zCross_min = float(tc.findtext("zCross_min").strip())
                    if tc.find("delta_zDS3_max") is not None:
                        delta_zDS3_max = float(tc.findtext("delta_zDS3_max").strip())
                    if tc.find("z_ds3") is not None:
                        z_ds3 = float(tc.findtext("z_ds3").strip())
                    break
        except Exception as e:
            print(f"Warning: Could not parse crossing window from {args.xml}: {e}")

    # Override with CLI arguments if explicitly given
    if args.delta_zCross_maxes is not None: delta_zCross_max = args.delta_zCross_maxes
    if args.zCross_min is not None: zCross_min = args.zCross_min
    if args.zCross_maxes is not None: zCross_max = args.zCross_maxes
    if args.delta_zDS3_max is not None: delta_zDS3_max = args.delta_zDS3_max
    if args.z_ds3 is not None: z_ds3 = args.z_ds3

    # Load the 4 benchmark datasets
    samples = {}
    for name, cpath in [
        ("genie_sig", args.genie_sig_cache),
        ("pgun_sig",  args.pgun_sig_cache),
        ("genie_bkg", args.genie_bkg_cache),
        ("pmu_bkg",   args.pmu_bkg_cache),
    ]:
        if not os.path.isfile(cpath):
            print(f"ERROR: Required cache file '{cpath}' not found. Run extract_hough_caches.py first.")
            sys.exit(1)
        with open(cpath, "rb") as f:
            raw_data = pickle.load(f)
            if args.max_events and len(raw_data) > args.max_events:
                samples[name] = raw_data[:args.max_events]
            else:
                samples[name] = raw_data
        # Precompute min planes check for low-multiplicity early exit
        for ev in samples[name]:
            if "has_min_planes" not in ev:
                det_id = ev["det_id"]
                vert = ev["vert"]
                system = ev["system"]
                triplet_h = (~vert) & (system == 3)
                triplet_v = vert & (system == 3)
                n_pl_h = len(set((det_id[triplet_h] % 10000) // 1000))
                n_pl_v = len(set((det_id[triplet_v] % 10000) // 1000))
                ev["has_min_planes"] = (n_pl_h >= 3 and n_pl_v >= 3)
        print(f"Loaded {name:<10}: {len(samples[name])} events from {cpath}")

    # Build parameter grid
    grid = generate_parameter_grid(
        h_format=args.hf,
        max_angles=args.max_angles,
        max_opening_angles=args.max_opening_angles if args.pairwise else [None],
        use_pairwise=args.pairwise,
        sigmas=args.sigmas,
        truncates=args.truncates,
        include_no_smooth=args.include_no_smooth,
        z_plane=z_plane,
        target_window_xz=target_window_xz,
        target_window_yz=target_window_yz,
        group_tolerances=args.pairwise,
        delta_zCross_max=delta_zCross_max,
        zCross_min=zCross_min,
        zCross_max=zCross_max,
        delta_zDS3_max=delta_zDS3_max,
        z_ds3=z_ds3,
    )

    # Optional deduplication against previously executed configurations
    if args.skip_existing:
        existing_sigs = load_existing_signatures(args.skip_existing, group_tolerances=args.pairwise)
        if existing_sigs:
            initial_count = len(grid)
            grid = [c for c in grid if make_config_signature(c, include_tolerance=(not args.pairwise)) not in existing_sigs]
            skipped_count = initial_count - len(grid)
            print(f"Skipped {skipped_count} configurations already evaluated in existing cache. Remaining to evaluate: {len(grid)} base configs.")

    if args.job_id is not None and args.n_jobs is not None:
        total_in_grid = len(grid)
        grid = [c for idx, c in enumerate(grid) if idx % args.n_jobs == args.job_id]
        print(f"Batch Slice Mode: Job {args.job_id}/{args.n_jobs} evaluating {len(grid)} base configurations (out of {total_in_grid}).")
    n_smooth_combos = len(args.sigmas) * len(args.truncates) + (1 if args.include_no_smooth else 0)
    total_configs_display = len(grid) * 8 if args.pairwise else len(grid)
    print(f"\nGenerated parameter grid with {len(grid)} base configurations ({total_configs_display} total configs with tolerances, format: {args.hf}):")
    print(f"  - Method:                 {'Joint Pairwise Search (Tolerance-Grouped)' if args.pairwise else 'Greedy Sequential Search'}")
    if args.pairwise:
        print(f"  - Max opening angles:     {args.max_opening_angles} rad ({len(args.max_opening_angles)} values)")
        print(f"  - Crossing z window:      [{zCross_min:.1f}, {zCross_max if isinstance(zCross_max, (int, float)) else zCross_max}] cm")
        print(f"  - Max delta zCross (XZ-YZ): {delta_zCross_max if isinstance(delta_zCross_max, (int, float)) else delta_zCross_max} cm")
        print(f"  - Max track sep at DS3:   {delta_zDS3_max:.1f} cm (z_ds3 = {z_ds3:.1f} cm)")
    print(f"  - Max angle cuts:         {args.max_angles} rad ({len(args.max_angles)} values)")
    print(f"  - Smoothing configs:      {len(args.sigmas)} sigmas {args.sigmas} x {len(args.truncates)} truncates {args.truncates} + {'no-smooth' if args.include_no_smooth else 'none'} = {n_smooth_combos} combinations")
    if args.hf in ("linearSlopeIntercept", "all"):
        print(f"  - Linear Slope-Intercept: {len(args.max_angles)} angles x 16 binning factors x 8 tolerances x {n_smooth_combos} smooth configs = {len(args.max_angles) * 16 * 8 * n_smooth_combos} configs")
    if args.hf in ("normal", "all"):
        print(f"  - Normal representation:  {len(args.max_angles)} angles x 11 binning factors x 8 tolerances x {n_smooth_combos} smooth configs = {len(args.max_angles) * 11 * 8 * n_smooth_combos} configs")
    print(f"  - Working Area Window:    Plane z_plane={z_plane} cm, x in {target_window_xz}, y in {target_window_yz}")
    print(f"\nStarting parallel evaluation using {args.workers} worker processes...")

    t0 = time.time()
    if args.pairwise:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(samples,)) as ex:
            raw_results = list(ex.map(evaluate_grouped_config, grid))
        results = [r for group_res in raw_results for r in group_res]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(samples,)) as ex:
            results = list(ex.map(evaluate_config, grid))
    elapsed = time.time() - t0
    print(f"Evaluation complete in {elapsed:.1f} s ({elapsed/len(results)*1000:.1f} ms / config across all 4 samples, {len(results)} total configurations).")

    # Sort results
    sort_key_map = {
        "genie_genie": "score_genie_genie",
        "genie_pmu":   "score_genie_pmu",
        "pgun_genie":  "score_pgun_genie",
        "pgun_pmu":    "score_pgun_pmu",
        "mean":        "score_mean",
        "asimov_z":    "z_asimov_genie",
        "z_genie":     "z_asimov_genie",
        "z_pmu":       "z_asimov_pmu",
        "z_comb":      "z_asimov_comb",
    }
    target_metric = sort_key_map[args.sort_by]
    results.sort(key=lambda r: -r[target_metric])

    # Save CSV results
    csv_path = args.output_csv or os.path.splitext(args.output_pickle)[0] + ".csv"
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    export_results_to_csv(results, csv_path)

    # In batch slice mode, save results and exit
    if args.job_id is not None:
        if args.output_pickle and args.output_pickle != "pgun/plots/hough_fom_results.pkl":
            os.makedirs(os.path.dirname(os.path.abspath(args.output_pickle)), exist_ok=True)
            with open(args.output_pickle, "wb") as f:
                pickle.dump(results, f)
        print(f"Slice job {args.job_id} complete: saved {len(results)} rows to {csv_path}")
        return

    # Full run mode: Save full pickle
    os.makedirs(os.path.dirname(os.path.abspath(args.output_pickle)), exist_ok=True)
    with open(args.output_pickle, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved full evaluation results to {args.output_pickle}")

    # Print scoreboard
    print_scoreboard(results, sort_key=target_metric, top_k=25)

    # Plot response landscapes
    if not args.no_plots:
        plot_tuning_summary(results)

    best = results[0]
    bp = best["params"]
    print("=" * 70)
    print(" >>> OPTIMAL HOUGH CONFIGURATION <<<")
    print(f"  Format:          {bp['h_format']}")
    print(f"  Binning Factor:  {bp['binning_factor']}")
    print(f"  Accumulator Res: {bp['n_xH']} x {bp['n_yH']} bins")
    print(f"  Tolerance:       {bp['tolerance']} cm")
    print(f"  Smooth Full:     {bp['smooth_full']} (sigma={bp['sigma']}, truncate={bp['truncate']})")
    print(f"  Max Angle:       {bp['max_angle']} rad")
    if bp.get("max_opening_angle") is not None:
        open_str = f"{bp['max_opening_angle']} rad" if bp['max_opening_angle'] < 900.0 else "unconstrained (inf)"
        print(f"  Max Open Angle:  {open_str}")
    if bp.get("delta_zCross_max") is not None:
        print(f"  delta_zCross_max:{bp['delta_zCross_max']} cm")
    if bp.get("zCross_max") is not None:
        print(f"  zCross Range:    [{bp.get('zCross_min', 200.0)}, {bp['zCross_max']}] cm")
    if bp.get("delta_zDS3_max") is not None:
        print(f"  delta_zDS3_max:  {bp['delta_zDS3_max']} cm (at z={bp.get('z_ds3', 543.0)} cm)")
    print(f"  Target Window:   z={bp['z_target']} cm, x in {bp['target_window_xz']}, y in {bp['target_window_yz']}")
    print("-" * 70)
    print(f"  Signal s (Genie):       {int(best.get('s_genie', 0))}")
    print(f"  Background B (Genie):   {int(best.get('b_genie', 0))}")
    print(f"  Background B (pmu):     {int(best.get('b_pmu', 0))}")
    print(f"  Asimov Z (Genie vs G):  {best.get('z_asimov_genie', 0.0):.4f}")
    print(f"  Asimov Z (Genie vs C):  {best.get('z_asimov_comb', 0.0):.4f}")
    print(f"  Genie Signal TPR:       {best['tpr_genie']*100:.2f}%")
    print(f"  Genie Background FPR:   {best['fpr_genie']*100:.2f}% (Rejection: {(1-best['fpr_genie'])*100:.2f}%)")
    print(f"  Score (Genie vs Genie): {best['score_genie_genie']:.4f}")
    print(f"  Score (Genie vs pmu):   {best['score_genie_pmu']:.4f}")
    print(f"  Score (Pgun vs Genie):  {best['score_pgun_genie']:.4f}")
    print(f"  Score (Pgun vs pmu):    {best['score_pgun_pmu']:.4f}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
