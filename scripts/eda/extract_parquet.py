#!/usr/bin/env python3
"""
scripts/eda/extract_parquet.py
------------------------------
Extracts hit occupancy metrics, track isolation observables, and reconstructed
track line parameters from ROOT trees into a consolidated Apache Parquet dataset
for exploratory data analysis (EDA) and machine learning.

Output Columns:
  - Event metadata: partition, mc_entry (mctruth.entry), category, is_signal, mc_weight
  - With --minpe-us-qdc: US QDC columns from the MinPE model (compute_minpe_us_qdc.py), sndsw values as *_sndsw
  - Hit metrics (SciFi & MuFilter): all 32 occupancy/isolation variables
    (incl. SciFi hits within +/-2 cm and DS hits within +/-3 cm of a reconstructed track,
    and the summed QDC of each US plane, us_qdc_plane1..5, US1 = most upstream)
  - Track line parameters (Track 0 & Track 1): start/stop (x,y,z), slopes, angles, chi2/ndf
  - Relative track topology: opening angle
"""

from __future__ import annotations

import os
import sys
import glob
import math
import argparse
import multiprocessing as mp
import numpy as np
import pandas as pd
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.gErrorIgnoreLevel = ROOT.kError

# Add project root to sys.path
_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from snd import DataManager, load_trident_libraries

load_trident_libraries(_repo_root)


def declare_cpp_extract_helpers():
    """Declares C++ helpers for hit metrics and track parameters extraction."""
    ROOT.gInterpreter.Declare("""
#ifndef EXTRACT_PARQUET_HELPERS_H
#define EXTRACT_PARQUET_HELPERS_H

#include <TClonesArray.h>
#include <TVector3.h>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <cmath>
#include "Scifi.h"
#include "MuFilter.h"
#include "sndScifiHit.h"
#include "MuFilterHit.h"
#include "sndRecoTrack.h"

namespace EdaExtract {
    struct ChannelInfo {
        float z{0.0f};
        float pos{0.0f};
        float sipm{0.0f};   // coordinate along the fibre of its SiPM end (y for vertical, x for horizontal)
        bool is_vert{false};
        bool valid{false};
    };

    inline std::vector<ChannelInfo>& getScifiChannelVec() {
        static std::vector<ChannelInfo> vec;
        return vec;
    }

    inline void init_scifi_geometry() {
        Scifi* scifi = dynamic_cast<Scifi*>(gROOT->GetListOfGlobals()->FindObject("Scifi"));
        if (!scifi) return;
        auto& vec = getScifiChannelVec();
        if (vec.size() < 6000000) {
            vec.assign(6000000, ChannelInfo{});
        }
        TVector3 left, right;
        for (int s = 1; s <= 5; ++s) {
            for (int o = 0; o <= 1; ++o) {
                for (int m = 0; m <= 2; ++m) {
                    for (int sipm = 0; sipm <= 3; ++sipm) {
                        for (int ch = 0; ch < 128; ++ch) {
                            int detID = s * 1000000 + o * 100000 + m * 10000 + sipm * 1000 + ch;
                            scifi->GetSiPMPosition(detID, left, right);
                            ChannelInfo info;
                            info.z = 0.5f * (left.Z() + right.Z());
                            info.is_vert = (o == 1);
                            info.pos = info.is_vert ? 0.5f * (left.X() + right.X()) : 0.5f * (left.Y() + right.Y());
                            // SiPM end as in sndScifiHit: vertical fibres read at B, horizontal at A
                            info.sipm = info.is_vert ? right.Y() : left.X();
                            info.valid = true;
                            if (detID < (int)vec.size()) {
                                vec[detID] = info;
                            }
                        }
                    }
                }
            }
        }
    }

    struct DsBarInfo {
        float z{0.0f};
        float pos{0.0f};   // x for vertical bars, y for horizontal bars
        float end_a{0.0f}, end_b{0.0f};   // coordinate along the bar of the left/top (a) and right/bottom (b) ends
        bool valid{false};
    };

    // DS detector IDs are 30000 + plane*1000 + bar, so index by (detID - 30000)
    inline std::vector<DsBarInfo>& getDsBarVec() {
        static std::vector<DsBarInfo> vec(4000);
        return vec;
    }

    inline int init_ds_geometry() {
        MuFilter* mufi = dynamic_cast<MuFilter*>(gROOT->GetListOfGlobals()->FindObject("MuFilter"));
        if (!mufi) return 0;
        auto& vec = getDsBarVec();
        int n_ok = 0;
        TVector3 a, b;
        for (int plane = 0; plane < 4; ++plane) {
            for (int bar = 0; bar < 120; ++bar) {
                if (plane == 3 && bar < 60) continue;  // DS4 has only vertical bars
                int detID = 30000 + plane * 1000 + bar;
                mufi->GetPosition(detID, a, b);
                if (a.Mag2() == 0.0 && b.Mag2() == 0.0) continue;
                bool is_vert = (bar >= 60);
                DsBarInfo info;
                info.z = 0.5f * (a.Z() + b.Z());
                info.pos = is_vert ? 0.5f * (a.X() + b.X()) : 0.5f * (a.Y() + b.Y());
                info.end_a = is_vert ? a.Y() : a.X();
                info.end_b = is_vert ? b.Y() : b.X();
                info.valid = true;
                vec[detID - 30000] = info;
                ++n_ok;
            }
        }
        return n_ok;
    }

    // Timing of the track-proximity hits: a hit near a track is "in time" if its ToF-corrected time is within
    // +/- window of the track time (median ToF-corrected time of the track's own DS hits). Corrections use the
    // track position along the bar/fibre for the light propagation and z/c for the time of flight.
    struct TimeCfg {
        float v_ds{15.1f};     // cm/ns, MuFilter/DsPropSpeed
        float v_sf{15.0f};     // cm/ns, Scifi/signalSpeed
        float window{3.0f};    // ns
    };
    inline TimeCfg& timeCfg() { static TimeCfg cfg; return cfg; }
    constexpr float C_LIGHT = 29.9792458f;   // cm/ns

    inline void init_time_params(float window) {
        auto& cfg = timeCfg();
        cfg.window = window;
        MuFilter* mufi = dynamic_cast<MuFilter*>(gROOT->GetListOfGlobals()->FindObject("MuFilter"));
        Scifi* scifi = dynamic_cast<Scifi*>(gROOT->GetListOfGlobals()->FindObject("Scifi"));
        if (mufi) { float v = mufi->GetConfParF("MuFilter/DsPropSpeed"); if (v > 0) cfg.v_ds = v; }
        if (scifi) { float v = scifi->GetConfParF("Scifi/signalSpeed"); if (v > 0) cfg.v_sf = v; }
    }

    // ToF-corrected DS hit time with the impact point taken from the track (MC times are in ns)
    inline float ds_corr_time(MuFilterHit* h, const DsBarInfo& bar, const TVector3& p, bool is_vert) {
        const float v = timeCfg().v_ds;
        float along = is_vert ? p.Y() : p.X();
        int n_sipm = h->GetnSiPMs();
        double sum_a = 0, sum_b = 0; int n_a = 0, n_b = 0;
        for (const auto& kv : h->GetAllTimes()) {
            if (kv.first < n_sipm) { sum_a += kv.second; ++n_a; } else { sum_b += kv.second; ++n_b; }
        }
        double t = 0; int n = 0;
        if (n_a) { t += sum_a / n_a - std::abs(along - bar.end_a) / v; ++n; }
        if (n_b) { t += sum_b / n_b - std::abs(along - bar.end_b) / v; ++n; }
        if (!n) return std::nanf("");
        return static_cast<float>(t / n - bar.z / C_LIGHT);
    }

    inline float scifi_corr_time(sndScifiHit* h, const ChannelInfo& ch, const TVector3& p) {
        float along = ch.is_vert ? p.Y() : p.X();
        return h->GetTime(0) - std::abs(along - ch.sipm) / timeCfg().v_sf - ch.z / C_LIGHT;
    }

    inline std::set<int> ds_det_ids(sndRecoTrack* trk);
    inline std::vector<sndRecoTrack*> select_ds_tracks(const TClonesArray& recoTracks);

    struct ViewTrackTimes {
        std::vector<float> t_xz;   // median ToF-corrected time of vertical DS bars (XZ view)
        std::vector<float> t_yz;   // median ToF-corrected time of horizontal DS bars (YZ view)
        float ds_event_med = std::nanf("");
    };

    // Per track, strictly decoupled by XZ (vertical DS bars) vs YZ (horizontal DS bars)
    inline ViewTrackTimes track_times_view(const TClonesArray& mufiHits, const std::vector<sndRecoTrack*>& ds_trks);

    static constexpr int N_SCIFI_PROX_RADII = 7;
    static constexpr double SCIFI_PROX_RADII[N_SCIFI_PROX_RADII] = {1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0};

    struct HitMetrics {
        int n_scifi_hits;
        int n_ds_hits;
        int n_veto_hits;
        int us_n_hits;
        int n_ds_h_planes;
        int n_ds_v_planes;
        int ds_out_of_time_hits;
        int max_scifi_plane_hits;
        double us_total_qdc;
        int max_ds_plane_hits;
        int n_ds_h_hits;
        int n_ds_v_hits;
        double ds_min_max_ratio_all;
        double ds_min_max_ratio_h;
        double ds_min_max_ratio_v;
        double scifi_min_max_ratio_all;
        double scifi_min_max_ratio_h;
        double scifi_min_max_ratio_v;
        double us_qdc_min_max_ratio;
        double us_qdc_plane4_over_plane0;
        double us_qdc_plane1;   // summed QDC of all US hits per plane (US1 = most upstream)
        double us_qdc_plane2;
        double us_qdc_plane3;
        double us_qdc_plane4;
        double us_qdc_plane5;
        double us_qdc_frac_p1;
        double us_qdc_frac_p2;
        double us_qdc_frac_p3;
        double us_qdc_frac_p4;
        double us_qdc_frac_p5;
        // Exact sndSciFiTools::hitDensityPerStation (+/-1.0 cm neighbor count per station & projection)
        double scifi_dens_weight_sum;
        double scifi_dens_weight_sum_v;
        double scifi_dens_weight_sum_h;
        double scifi_dens_st1;
        double scifi_dens_st2;
        double scifi_dens_st3;
        double scifi_dens_st4;
        double scifi_dens_st5;
        double scifi_dens_mean;
        double scifi_dens_max_st_ratio;
        double scifi_dens_st5_over_st1;
        // Multi-radius track-proximity SciFi density & hit metrics
        double scifi_dens_pm[N_SCIFI_PROX_RADII];
        double scifi_dens_v_pm[N_SCIFI_PROX_RADII];
        double scifi_dens_h_pm[N_SCIFI_PROX_RADII];
        double scifi_dens_far[N_SCIFI_PROX_RADII];
        double scifi_dens_iso[N_SCIFI_PROX_RADII];
        double scifi_dens_intime_pm[N_SCIFI_PROX_RADII];
        int    n_scifi_all_hits_pm[N_SCIFI_PROX_RADII];
        int    n_scifi_v_hits_pm[N_SCIFI_PROX_RADII];
        int    n_scifi_h_hits_pm[N_SCIFI_PROX_RADII];
        double scifi_trk_iso_all_pm[N_SCIFI_PROX_RADII];
        // Backwards-compatible pm2cm hit-count columns
        int n_scifi_v_hits_pm2cm;
        int n_scifi_h_hits_pm2cm;
        int n_scifi_all_hits_pm2cm;
        int n_scifi_v_hits_pm2cm_intime, n_scifi_h_hits_pm2cm_intime, n_scifi_all_hits_pm2cm_intime;
        int n_scifi_v_hits_pm2cm_outtime, n_scifi_h_hits_pm2cm_outtime, n_scifi_all_hits_pm2cm_outtime;
        double scifi_trk_iso_all;
        double scifi_trk_iso_h;
        double scifi_trk_iso_v;
        // DS +/-3cm proximity
        int n_ds_v_hits_pm3cm;
        int n_ds_h_hits_pm3cm;
        int n_ds_all_hits_pm3cm;
        int n_ds_v_hits_pm3cm_intime, n_ds_h_hits_pm3cm_intime, n_ds_all_hits_pm3cm_intime;
        int n_ds_v_hits_pm3cm_outtime, n_ds_h_hits_pm3cm_outtime, n_ds_all_hits_pm3cm_outtime;
        double ds_trk_iso_all;
        double ds_trk_iso_h;
        double ds_trk_iso_v;
    };

    inline double safe_ratio(double min_val, double max_val) {
        if (max_val <= 0.0) return 0.0;
        double r = min_val / max_val;
        return (r >= 1.0) ? 0.999999 : ((r < 0.0) ? 0.0 : r);
    }

    inline HitMetrics compute_hit_metrics(const TClonesArray& scifiHits, const TClonesArray& mufiHits, const TClonesArray& recoTracks) {
        HitMetrics m{};

        const auto ds_trks = select_ds_tracks(recoTracks);
        const int n_trks = static_cast<int>(ds_trks.size());
        const auto& ch_vec = getScifiChannelVec();
        const float t_win = timeCfg().window;
        const ViewTrackTimes vt = track_times_view(mufiHits, ds_trks);
        // in time with track t in its matching 2D view (no track time: counted as in time)
        auto in_time = [&](int t, bool is_vert, float th) {
            float tv = is_vert ? vt.t_xz[t] : vt.t_yz[t];
            return std::isnan(tv) || std::isnan(th) || std::abs(th - tv) <= t_win;
        };

        struct SfHitInfo {
            int st;
            int o;
            bool is_vert;
            float pos;
            float z;
            double dens_w;
            float min_dist;
            float min_dist_intime;
        };

        int n_sf_h = 0;
        int n_sf_v = 0;
        int scifi_plane_hits[10] = {0};
        int scifi_h_hits[5] = {0};
        int scifi_v_hits[5] = {0};
        int n_sf = scifiHits.GetEntries();
        std::vector<SfHitInfo> sf_infos;
        sf_infos.reserve(n_sf);
        std::vector<int> grp[5][2];

        for (int i = 0; i < n_sf; ++i) {
            auto* h = static_cast<sndScifiHit*>(scifiHits.At(i));
            if (!h || !h->isValid()) continue;
            m.n_scifi_hits++;
            int st = h->GetStation();
            bool is_vert = h->isVertical();
            int o = is_vert ? 0 : 1;
            if (st >= 1 && st <= 5) {
                int p_idx = (st - 1) * 2 + o;
                scifi_plane_hits[p_idx]++;
                if (is_vert) {
                    scifi_v_hits[st - 1]++;
                } else {
                    scifi_h_hits[st - 1]++;
                }
            }
            if (is_vert) {
                n_sf_v++;
            } else {
                n_sf_h++;
            }

            int detID = h->GetDetectorID();
            if (detID >= 0 && detID < (int)ch_vec.size() && ch_vec[detID].valid) {
                const auto& ch = ch_vec[detID];
                SfHitInfo info{};
                info.st = st;
                info.o = o;
                info.is_vert = is_vert;
                info.pos = ch.pos;
                info.z = ch.z;
                info.dens_w = 0.0;
                info.min_dist = 1e9f;
                info.min_dist_intime = 1e9f;

                if (n_trks > 0) {
                    for (int t = 0; t < n_trks; ++t) {
                        auto* trk = ds_trks[t];
                        if (!trk) continue;
                        TVector3 trkPos = trk->getPointAtZ(ch.z);
                        float dist = is_vert ? std::abs(static_cast<float>(trkPos.X()) - ch.pos)
                                             : std::abs(static_cast<float>(trkPos.Y()) - ch.pos);
                        if (dist < info.min_dist) info.min_dist = dist;
                        if (dist < info.min_dist_intime && in_time(t, is_vert, scifi_corr_time(h, ch, trkPos))) {
                            info.min_dist_intime = dist;
                        }
                    }
                }
                int idx = static_cast<int>(sf_infos.size());
                sf_infos.push_back(info);
                if (st >= 1 && st <= 5) {
                    grp[st - 1][o].push_back(idx);
                }
            }
        }

        // Exact sndSciFiTools::hitWeightComputation per (station, orientation):
        // number of other valid hits in the same station & orientation within +/-1.0 cm
        double dens_st[5] = {0.0};
        for (int s = 0; s < 5; ++s) {
            for (int o = 0; o < 2; ++o) {
                auto& g = grp[s][o];
                const int N = static_cast<int>(g.size());
                if (N == 0) continue;
                std::sort(g.begin(), g.end(), [&](int a, int b) {
                    return sf_infos[a].pos < sf_infos[b].pos;
                });
                int left = 0, right = 0;
                for (int k = 0; k < N; ++k) {
                    const double x = sf_infos[g[k]].pos;
                    while (left < N && (x - sf_infos[g[left]].pos) > 1.0) left++;
                    while (right < N && (sf_infos[g[right]].pos - x) <= 1.0) right++;
                    const double w = static_cast<double>(right - left - 1);
                    sf_infos[g[k]].dens_w = w;
                    dens_st[s] += w;
                    m.scifi_dens_weight_sum += w;
                    if (o == 0) m.scifi_dens_weight_sum_v += w;
                    else        m.scifi_dens_weight_sum_h += w;
                }
            }
        }
        m.scifi_dens_st1 = dens_st[0];
        m.scifi_dens_st2 = dens_st[1];
        m.scifi_dens_st3 = dens_st[2];
        m.scifi_dens_st4 = dens_st[3];
        m.scifi_dens_st5 = dens_st[4];
        m.scifi_dens_mean = (m.n_scifi_hits > 0) ? (m.scifi_dens_weight_sum / m.n_scifi_hits) : 0.0;
        double dens_st_max = *std::max_element(dens_st, dens_st + 5);
        m.scifi_dens_max_st_ratio = (m.scifi_dens_weight_sum > 0.0) ? safe_ratio(dens_st_max, m.scifi_dens_weight_sum) : 0.0;
        m.scifi_dens_st5_over_st1 = (dens_st[0] > 0.0) ? (dens_st[4] / dens_st[0]) : 0.0;

        for (const auto& info : sf_infos) {
            for (int r = 0; r < N_SCIFI_PROX_RADII; ++r) {
                const float rad = static_cast<float>(SCIFI_PROX_RADII[r]);
                if (info.min_dist <= rad) {
                    m.scifi_dens_pm[r] += info.dens_w;
                    if (info.is_vert) m.scifi_dens_v_pm[r] += info.dens_w;
                    else              m.scifi_dens_h_pm[r] += info.dens_w;
                    m.n_scifi_all_hits_pm[r]++;
                    if (info.is_vert) m.n_scifi_v_hits_pm[r]++;
                    else              m.n_scifi_h_hits_pm[r]++;
                }
                if (info.min_dist_intime <= rad) {
                    m.scifi_dens_intime_pm[r] += info.dens_w;
                }
            }
            if (info.min_dist <= 2.0f) {
                bool in_window_time = (info.min_dist_intime <= 2.0f);
                int& n_all = in_window_time ? m.n_scifi_all_hits_pm2cm_intime : m.n_scifi_all_hits_pm2cm_outtime;
                int& n_vh  = in_window_time ? (info.is_vert ? m.n_scifi_v_hits_pm2cm_intime : m.n_scifi_h_hits_pm2cm_intime)
                                            : (info.is_vert ? m.n_scifi_v_hits_pm2cm_outtime : m.n_scifi_h_hits_pm2cm_outtime);
                n_all++;
                n_vh++;
            }
        }
        for (int r = 0; r < N_SCIFI_PROX_RADII; ++r) {
            m.scifi_dens_far[r] = m.scifi_dens_weight_sum - m.scifi_dens_pm[r];
            m.scifi_dens_iso[r] = (m.scifi_dens_weight_sum > 0.0) ? (m.scifi_dens_pm[r] / m.scifi_dens_weight_sum) : 0.0;
            m.scifi_trk_iso_all_pm[r] = (m.n_scifi_hits > 0) ? (static_cast<double>(m.n_scifi_all_hits_pm[r]) / m.n_scifi_hits) : 0.0;
        }
        m.n_scifi_v_hits_pm2cm = m.n_scifi_v_hits_pm[2];
        m.n_scifi_h_hits_pm2cm = m.n_scifi_h_hits_pm[2];
        m.n_scifi_all_hits_pm2cm = m.n_scifi_all_hits_pm[2];
        for (int p = 0; p < 10; ++p) {
            if (scifi_plane_hits[p] > m.max_scifi_plane_hits) {
                m.max_scifi_plane_hits = scifi_plane_hits[p];
            }
        }

        m.scifi_trk_iso_all = (m.n_scifi_hits > 0) ? (static_cast<double>(m.n_scifi_all_hits_pm2cm) / m.n_scifi_hits) : 0.0;
        m.scifi_trk_iso_h = (n_sf_h > 0) ? (static_cast<double>(m.n_scifi_h_hits_pm2cm) / n_sf_h) : 0.0;
        m.scifi_trk_iso_v = (n_sf_v > 0) ? (static_cast<double>(m.n_scifi_v_hits_pm2cm) / n_sf_v) : 0.0;

        int sf_all_min = scifi_plane_hits[0];
        int sf_all_max = scifi_plane_hits[0];
        for (int p = 1; p < 10; ++p) {
            if (scifi_plane_hits[p] < sf_all_min) sf_all_min = scifi_plane_hits[p];
            if (scifi_plane_hits[p] > sf_all_max) sf_all_max = scifi_plane_hits[p];
        }
        m.scifi_min_max_ratio_all = safe_ratio(sf_all_min, sf_all_max);

        int sf_h_min = scifi_h_hits[0];
        int sf_h_max = scifi_h_hits[0];
        for (int p = 1; p < 5; ++p) {
            if (scifi_h_hits[p] < sf_h_min) sf_h_min = scifi_h_hits[p];
            if (scifi_h_hits[p] > sf_h_max) sf_h_max = scifi_h_hits[p];
        }
        m.scifi_min_max_ratio_h = safe_ratio(sf_h_min, sf_h_max);

        int sf_v_min = scifi_v_hits[0];
        int sf_v_max = scifi_v_hits[0];
        for (int p = 1; p < 5; ++p) {
            if (scifi_v_hits[p] < sf_v_min) sf_v_min = scifi_v_hits[p];
            if (scifi_v_hits[p] > sf_v_max) sf_v_max = scifi_v_hits[p];
        }
        m.scifi_min_max_ratio_v = safe_ratio(sf_v_min, sf_v_max);

        double us_plane_qdc[5] = {0.0};
        int ds_plane_hits[7] = {0};
        int ds_h_hits[3] = {0};
        int ds_v_hits[4] = {0};
        unsigned ds_h_mask = 0, ds_v_mask = 0;
        const auto& ds_vec = getDsBarVec();

        int n_mf = mufiHits.GetEntries();
        for (int i = 0; i < n_mf; ++i) {
            auto* h = static_cast<MuFilterHit*>(mufiHits.At(i));
            if (!h || !h->isValid()) continue;
            int sys = h->GetSystem();
            int det_id = h->GetDetectorID();
            int plane_idx = (det_id % 10000) / 1000;
            bool is_vert = h->isVertical();
            int o_idx = is_vert ? 1 : 0;

            if (sys == 1) {
                m.n_veto_hits++;
            } else if (sys == 2) {
                m.us_n_hits++;
                auto sigs = h->GetAllSignals();
                for (const auto& kv : sigs) {
                    m.us_total_qdc += kv.second;
                    if (plane_idx >= 0 && plane_idx < 5) {
                        us_plane_qdc[plane_idx] += kv.second;
                    }
                }
            } else if (sys == 3) {
                m.n_ds_hits++;
                int ds_idx = det_id - 30000;
                // DS hit within +/-3 cm of any reconstructed 2D track view at the bar's z
                if (n_trks > 0 && ds_idx >= 0 && ds_idx < (int)ds_vec.size() && ds_vec[ds_idx].valid) {
                    const auto& bar = ds_vec[ds_idx];
                    bool near = false, near_time = false;
                    float best_dt_ref = 1e9f;
                    for (int t = 0; t < n_trks; ++t) {
                        auto* trk = ds_trks[t];
                        if (!trk) continue;
                        TVector3 trkPos = trk->getPointAtZ(bar.z);
                        float dist = is_vert ? std::abs(static_cast<float>(trkPos.X()) - bar.pos)
                                             : std::abs(static_cast<float>(trkPos.Y()) - bar.pos);
                        float th = ds_corr_time(h, bar, trkPos, is_vert);
                        if (!std::isnan(th) && !std::isnan(vt.ds_event_med)) {
                            float dt_ref = std::abs(th - vt.ds_event_med);
                            if (dt_ref < best_dt_ref) best_dt_ref = dt_ref;
                        }
                        if (dist <= 3.0f) {
                            near = true;
                            if (in_time(t, is_vert, th)) {
                                near_time = true;
                                break;
                            }
                        }
                    }
                    if (!near && !std::isnan(vt.ds_event_med) && best_dt_ref < 1e8f && best_dt_ref > 5.0f) {
                        m.ds_out_of_time_hits++;
                    } else if (near && !near_time) {
                        m.ds_out_of_time_hits++;
                    }
                    if (near) {
                        m.n_ds_all_hits_pm3cm++;
                        if (is_vert) m.n_ds_v_hits_pm3cm++; else m.n_ds_h_hits_pm3cm++;
                        if (near_time) {
                            m.n_ds_all_hits_pm3cm_intime++;
                            if (is_vert) m.n_ds_v_hits_pm3cm_intime++; else m.n_ds_h_hits_pm3cm_intime++;
                        } else {
                            m.n_ds_all_hits_pm3cm_outtime++;
                            if (is_vert) m.n_ds_v_hits_pm3cm_outtime++; else m.n_ds_h_hits_pm3cm_outtime++;
                        }
                    }
                }
                if (is_vert) {
                    m.n_ds_v_hits++;
                    if (plane_idx >= 0 && plane_idx < 4) {
                        ds_v_hits[plane_idx]++;
                        ds_v_mask |= (1u << plane_idx);
                    }
                } else {
                    m.n_ds_h_hits++;
                    if (plane_idx >= 0 && plane_idx < 3) {
                        ds_h_hits[plane_idx]++;
                        ds_h_mask |= (1u << plane_idx);
                    }
                }
                if (plane_idx >= 0 && plane_idx < 4) {
                    int global_ds_plane = (plane_idx < 3) ? (plane_idx * 2 + o_idx) : 6;
                    if (global_ds_plane >= 0 && global_ds_plane < 7) {
                        ds_plane_hits[global_ds_plane]++;
                    }
                }
            }
        }
        m.n_ds_h_planes = __builtin_popcount(ds_h_mask);
        m.n_ds_v_planes = __builtin_popcount(ds_v_mask);
        m.ds_trk_iso_all = (m.n_ds_hits > 0) ? (static_cast<double>(m.n_ds_all_hits_pm3cm) / m.n_ds_hits) : 0.0;
        m.ds_trk_iso_h = (m.n_ds_h_hits > 0) ? (static_cast<double>(m.n_ds_h_hits_pm3cm) / m.n_ds_h_hits) : 0.0;
        m.ds_trk_iso_v = (m.n_ds_v_hits > 0) ? (static_cast<double>(m.n_ds_v_hits_pm3cm) / m.n_ds_v_hits) : 0.0;
        for (int p = 0; p < 7; ++p) {
            if (ds_plane_hits[p] > m.max_ds_plane_hits) {
                m.max_ds_plane_hits = ds_plane_hits[p];
            }
        }

        int ds_all_min = ds_plane_hits[0];
        int ds_all_max = ds_plane_hits[0];
        for (int p = 1; p < 7; ++p) {
            if (ds_plane_hits[p] < ds_all_min) ds_all_min = ds_plane_hits[p];
            if (ds_plane_hits[p] > ds_all_max) ds_all_max = ds_plane_hits[p];
        }
        m.ds_min_max_ratio_all = safe_ratio(ds_all_min, ds_all_max);

        int ds_h_min = ds_h_hits[0];
        int ds_h_max = ds_h_hits[0];
        for (int p = 1; p < 3; ++p) {
            if (ds_h_hits[p] < ds_h_min) ds_h_min = ds_h_hits[p];
            if (ds_h_hits[p] > ds_h_max) ds_h_max = ds_h_hits[p];
        }
        m.ds_min_max_ratio_h = safe_ratio(ds_h_min, ds_h_max);

        int ds_v_min = ds_v_hits[0];
        int ds_v_max = ds_v_hits[0];
        for (int p = 1; p < 4; ++p) {
            if (ds_v_hits[p] < ds_v_min) ds_v_min = ds_v_hits[p];
            if (ds_v_hits[p] > ds_v_max) ds_v_max = ds_v_hits[p];
        }
        m.ds_min_max_ratio_v = safe_ratio(ds_v_min, ds_v_max);

        double qdc_min = us_plane_qdc[0];
        double qdc_max = us_plane_qdc[0];
        for (int p = 1; p < 5; ++p) {
            if (us_plane_qdc[p] < qdc_min) qdc_min = us_plane_qdc[p];
            if (us_plane_qdc[p] > qdc_max) qdc_max = us_plane_qdc[p];
        }
        m.us_qdc_min_max_ratio = safe_ratio(qdc_min, qdc_max);
        m.us_qdc_plane4_over_plane0 = (us_plane_qdc[0] > 0.0) ? (us_plane_qdc[4] / us_plane_qdc[0]) : 0.0;
        m.us_qdc_plane1 = us_plane_qdc[0];
        m.us_qdc_plane2 = us_plane_qdc[1];
        m.us_qdc_plane3 = us_plane_qdc[2];
        m.us_qdc_plane4 = us_plane_qdc[3];
        m.us_qdc_plane5 = us_plane_qdc[4];
        if (m.us_total_qdc > 0.0) {
            m.us_qdc_frac_p1 = us_plane_qdc[0] / m.us_total_qdc;
            m.us_qdc_frac_p2 = us_plane_qdc[1] / m.us_total_qdc;
            m.us_qdc_frac_p3 = us_plane_qdc[2] / m.us_total_qdc;
            m.us_qdc_frac_p4 = us_plane_qdc[3] / m.us_total_qdc;
            m.us_qdc_frac_p5 = us_plane_qdc[4] / m.us_total_qdc;
        }

        return m;
    }

    inline HitMetrics compute_hit_metrics(const TClonesArray& scifiHits, const TClonesArray& mufiHits) {
        TClonesArray emptyArr("sndRecoTrack", 0);
        return compute_hit_metrics(scifiHits, mufiHits, emptyArr);
    }

    struct TrackMetrics {
        int n_reco_tracks;
        // 2D XZ-plane track-pair metrics (decoupled from YZ; index-invariant)
        float trk_xz_opening_angle{0.0f};
        float trk_xz_abs_angle_min{0.0f}, trk_xz_abs_angle_max{0.0f};
        float trk_xz_z_cross{std::nanf("")};
        float trk_xz_sep_target{0.0f}, trk_xz_sep_ds0{0.0f}, trk_xz_sep_ds3{0.0f};
        int   trk_xz_ds_hits_min{0}, trk_xz_ds_hits_max{0}, trk_xz_ds_hits_diff{0};
        int   trk_xz_ds_planes_min{0}, trk_xz_ds_planes_max{0};
        float trk_xz_rms_min{0.0f}, trk_xz_rms_max{0.0f};
        float trk_xz_shared_ds_frac{0.0f};
        float ds_trk_dt_xz{std::nanf("")};
        // 2D YZ-plane track-pair metrics (decoupled from XZ; index-invariant)
        float trk_yz_opening_angle{0.0f};
        float trk_yz_abs_angle_min{0.0f}, trk_yz_abs_angle_max{0.0f};
        float trk_yz_z_cross{std::nanf("")};
        float trk_yz_sep_target{0.0f}, trk_yz_sep_ds0{0.0f}, trk_yz_sep_ds3{0.0f};
        int   trk_yz_ds_hits_min{0}, trk_yz_ds_hits_max{0}, trk_yz_ds_hits_diff{0};
        int   trk_yz_ds_planes_min{0}, trk_yz_ds_planes_max{0};
        float trk_yz_rms_min{0.0f}, trk_yz_rms_max{0.0f};
        float trk_yz_shared_ds_frac{0.0f};
        float ds_trk_dt_yz{std::nanf("")};
        // Cross-view pairing-invariant summaries
        float trk_z_cross_mean{std::nanf("")};
        float trk_delta_z_cross{std::nanf("")};
        float trk_opening_angle_2d_hypot{0.0f};
        float tracks_shared_ds_frac{0.0f};
        float ds_trk_dt_min{std::nanf("")}, ds_trk_dt_max{std::nanf("")};
        float trk_chi2_ndf_total{0.0f};
    };

    inline std::set<int> ds_det_ids(sndRecoTrack* trk) {
        std::set<int> ids;
        for (int d : trk->getRawMeasDetIDs())
            if (d / 10000 == 3) ids.insert(d);
        return ids;
    }

    inline std::vector<sndRecoTrack*> select_ds_tracks(const TClonesArray& recoTracks) {
        std::vector<sndRecoTrack*> out;
        int n = recoTracks.GetEntries();
        for (int i = 0; i < n; ++i) {
            auto* trk = static_cast<sndRecoTrack*>(recoTracks.At(i));
            if (trk && trk->getTrackType() == 13) out.push_back(trk);
        }
        if (out.empty()) {
            for (int i = 0; i < n; ++i) {
                auto* trk = static_cast<sndRecoTrack*>(recoTracks.At(i));
                if (trk) out.push_back(trk);
            }
        }
        return out;
    }

    inline float median_sorted_or_sort(std::vector<float>& ts) {
        if (ts.empty()) return std::nanf("");
        std::sort(ts.begin(), ts.end());
        size_t k = ts.size();
        return (k % 2) ? ts[k / 2] : 0.5f * (ts[k / 2 - 1] + ts[k / 2]);
    }

    inline ViewTrackTimes track_times_view(const TClonesArray& mufiHits, const std::vector<sndRecoTrack*>& ds_trks) {
        ViewTrackTimes vt;
        int n_trks = static_cast<int>(ds_trks.size());
        vt.t_xz.assign(n_trks, std::nanf(""));
        vt.t_yz.assign(n_trks, std::nanf(""));
        if (n_trks == 0) return vt;

        std::map<int, MuFilterHit*> by_id;
        for (int i = 0; i < mufiHits.GetEntries(); ++i) {
            auto* h = static_cast<MuFilterHit*>(mufiHits.At(i));
            if (h && h->isValid() && h->GetSystem() == 3) by_id[h->GetDetectorID()] = h;
        }
        const auto& ds_vec = getDsBarVec();
        std::vector<float> all_ts;
        for (int t = 0; t < n_trks; ++t) {
            auto* trk = ds_trks[t];
            if (!trk) continue;
            std::vector<float> ts_xz, ts_yz;
            for (int d : ds_det_ids(trk)) {
                auto it = by_id.find(d);
                int idx = d - 30000;
                if (it == by_id.end() || idx < 0 || idx >= (int)ds_vec.size() || !ds_vec[idx].valid) continue;
                const auto& bar = ds_vec[idx];
                bool is_v = (d % 1000) >= 60;
                float th = ds_corr_time(it->second, bar, trk->getPointAtZ(bar.z), is_v);
                if (std::isnan(th)) continue;
                if (is_v) ts_xz.push_back(th);
                else      ts_yz.push_back(th);
                all_ts.push_back(th);
            }
            vt.t_xz[t] = median_sorted_or_sort(ts_xz);
            vt.t_yz[t] = median_sorted_or_sort(ts_yz);
        }
        vt.ds_event_med = median_sorted_or_sort(all_ts);
        return vt;
    }

    inline int ds_n_planes(const std::set<int>& ids) {
        std::set<int> planes;   // station (0..3) x view (bar >= 60 is vertical)
        for (int d : ids) planes.insert(((d % 10000) / 1000) * 2 + ((d % 1000) >= 60 ? 1 : 0));
        return static_cast<int>(planes.size());
    }

    inline int ds_n_planes_view(const std::set<int>& ids, bool want_vert) {
        std::set<int> planes;
        for (int d : ids) {
            if (((d % 1000) >= 60) == want_vert) planes.insert((d % 10000) / 1000);
        }
        return static_cast<int>(planes.size());
    }

    inline float view_rms_cm(sndRecoTrack* trk, const std::set<int>& view_ids, bool is_vert) {
        if (!trk || view_ids.empty()) return 0.0f;
        const auto& ds_vec = getDsBarVec();
        double s2 = 0.0;
        int cnt = 0;
        for (int d : view_ids) {
            int idx = d - 30000;
            if (idx < 0 || idx >= (int)ds_vec.size() || !ds_vec[idx].valid) continue;
            const auto& bar = ds_vec[idx];
            TVector3 p = trk->getPointAtZ(bar.z);
            double res = is_vert ? (p.X() - bar.pos) : (p.Y() - bar.pos);
            s2 += res * res;
            cnt++;
        }
        return cnt > 0 ? static_cast<float>(std::sqrt(s2 / cnt)) : 0.0f;
    }

    inline TrackMetrics compute_track_metrics(const TClonesArray& mufiHits, const TClonesArray& recoTracks) {
        TrackMetrics tm{};
        const auto ds_trks = select_ds_tracks(recoTracks);
        int n = static_cast<int>(ds_trks.size());
        tm.n_reco_tracks = recoTracks.GetEntries();
        if (n < 2) return tm;

        auto* t0 = ds_trks[0];
        auto* t1 = ds_trks[1];
        if (!t0 || !t1) return tm;

        const ViewTrackTimes vt = track_times_view(mufiHits, ds_trks);

        TVector3 m0 = t0->getTrackMom(), m1 = t1->getTrackMom();
        double sx0 = (std::abs(m0.Z()) > 1e-6) ? (m0.X() / m0.Z()) : 0.0;
        double sy0 = (std::abs(m0.Z()) > 1e-6) ? (m0.Y() / m0.Z()) : 0.0;
        double sx1 = (std::abs(m1.Z()) > 1e-6) ? (m1.X() / m1.Z()) : 0.0;
        double sy1 = (std::abs(m1.Z()) > 1e-6) ? (m1.Y() / m1.Z()) : 0.0;

        float ax0 = t0->getAngleXZ(), ay0 = t0->getAngleYZ();
        float ax1 = t1->getAngleXZ(), ay1 = t1->getAngleYZ();
        tm.trk_xz_opening_angle = std::abs(ax0 - ax1);
        tm.trk_yz_opening_angle = std::abs(ay0 - ay1);
        tm.trk_xz_abs_angle_min = std::min(std::abs(ax0), std::abs(ax1));
        tm.trk_xz_abs_angle_max = std::max(std::abs(ax0), std::abs(ax1));
        tm.trk_yz_abs_angle_min = std::min(std::abs(ay0), std::abs(ay1));
        tm.trk_yz_abs_angle_max = std::max(std::abs(ay0), std::abs(ay1));
        tm.trk_opening_angle_2d_hypot = std::hypot(tm.trk_xz_opening_angle, tm.trk_yz_opening_angle);

        TVector3 p0_z0 = t0->getPointAtZ(0.0f), p1_z0 = t1->getPointAtZ(0.0f);
        TVector3 p0_tgt = t0->getPointAtZ(325.0f), p1_tgt = t1->getPointAtZ(325.0f);
        TVector3 p0_ds0 = t0->getPointAtZ(493.0f), p1_ds0 = t1->getPointAtZ(493.0f);
        TVector3 p0_ds3 = t0->getPointAtZ(543.0f), p1_ds3 = t1->getPointAtZ(543.0f);

        tm.trk_xz_sep_target = std::abs(p0_tgt.X() - p1_tgt.X());
        tm.trk_xz_sep_ds0    = std::abs(p0_ds0.X() - p1_ds0.X());
        tm.trk_xz_sep_ds3    = std::abs(p0_ds3.X() - p1_ds3.X());
        tm.trk_yz_sep_target = std::abs(p0_tgt.Y() - p1_tgt.Y());
        tm.trk_yz_sep_ds0    = std::abs(p0_ds0.Y() - p1_ds0.Y());
        tm.trk_yz_sep_ds3    = std::abs(p0_ds3.Y() - p1_ds3.Y());

        if (std::abs(sx1 - sx0) > 1e-6) {
            double zx = -(p1_z0.X() - p0_z0.X()) / (sx1 - sx0);
            tm.trk_xz_z_cross = static_cast<float>(std::max(-5000.0, std::min(5000.0, zx)));
        }
        if (std::abs(sy1 - sy0) > 1e-6) {
            double zy = -(p1_z0.Y() - p0_z0.Y()) / (sy1 - sy0);
            tm.trk_yz_z_cross = static_cast<float>(std::max(-5000.0, std::min(5000.0, zy)));
        }
        if (!std::isnan(tm.trk_xz_z_cross) && !std::isnan(tm.trk_yz_z_cross)) {
            tm.trk_z_cross_mean = 0.5f * (tm.trk_xz_z_cross + tm.trk_yz_z_cross);
            tm.trk_delta_z_cross = std::abs(tm.trk_xz_z_cross - tm.trk_yz_z_cross);
        }

        auto ds0 = ds_det_ids(t0), ds1 = ds_det_ids(t1);
        std::set<int> v0, v1, h0, h1;
        for (int d : ds0) { if ((d % 1000) >= 60) v0.insert(d); else h0.insert(d); }
        for (int d : ds1) { if ((d % 1000) >= 60) v1.insert(d); else h1.insert(d); }

        tm.trk_xz_ds_hits_min = static_cast<int>(std::min(v0.size(), v1.size()));
        tm.trk_xz_ds_hits_max = static_cast<int>(std::max(v0.size(), v1.size()));
        tm.trk_xz_ds_hits_diff = tm.trk_xz_ds_hits_max - tm.trk_xz_ds_hits_min;
        int vp0 = ds_n_planes_view(v0, true), vp1 = ds_n_planes_view(v1, true);
        tm.trk_xz_ds_planes_min = std::min(vp0, vp1);
        tm.trk_xz_ds_planes_max = std::max(vp0, vp1);
        float rx0 = view_rms_cm(t0, v0, true), rx1 = view_rms_cm(t1, v1, true);
        tm.trk_xz_rms_min = std::min(rx0, rx1);
        tm.trk_xz_rms_max = std::max(rx0, rx1);

        tm.trk_yz_ds_hits_min = static_cast<int>(std::min(h0.size(), h1.size()));
        tm.trk_yz_ds_hits_max = static_cast<int>(std::max(h0.size(), h1.size()));
        tm.trk_yz_ds_hits_diff = tm.trk_yz_ds_hits_max - tm.trk_yz_ds_hits_min;
        int hp0 = ds_n_planes_view(h0, false), hp1 = ds_n_planes_view(h1, false);
        tm.trk_yz_ds_planes_min = std::min(hp0, hp1);
        tm.trk_yz_ds_planes_max = std::max(hp0, hp1);
        float ry0 = view_rms_cm(t0, h0, false), ry1 = view_rms_cm(t1, h1, false);
        tm.trk_yz_rms_min = std::min(ry0, ry1);
        tm.trk_yz_rms_max = std::max(ry0, ry1);

        int shared_v = 0; for (int d : v0) shared_v += v1.count(d);
        int shared_h = 0; for (int d : h0) shared_h += h1.count(d);
        size_t union_v = v0.size() + v1.size() - shared_v;
        size_t union_h = h0.size() + h1.size() - shared_h;
        size_t union_all = union_v + union_h;
        tm.trk_xz_shared_ds_frac = union_v ? static_cast<float>(shared_v) / union_v : 0.0f;
        tm.trk_yz_shared_ds_frac = union_h ? static_cast<float>(shared_h) / union_h : 0.0f;
        tm.tracks_shared_ds_frac = union_all ? static_cast<float>(shared_v + shared_h) / union_all : 0.0f;

        if (!std::isnan(vt.t_xz[0]) && !std::isnan(vt.t_xz[1])) {
            tm.ds_trk_dt_xz = std::abs(vt.t_xz[0] - vt.t_xz[1]);
        }
        if (!std::isnan(vt.t_yz[0]) && !std::isnan(vt.t_yz[1])) {
            tm.ds_trk_dt_yz = std::abs(vt.t_yz[0] - vt.t_yz[1]);
        }
        if (!std::isnan(tm.ds_trk_dt_xz) && !std::isnan(tm.ds_trk_dt_yz)) {
            tm.ds_trk_dt_min = std::min(tm.ds_trk_dt_xz, tm.ds_trk_dt_yz);
            tm.ds_trk_dt_max = std::max(tm.ds_trk_dt_xz, tm.ds_trk_dt_yz);
        } else if (!std::isnan(tm.ds_trk_dt_xz)) {
            tm.ds_trk_dt_min = tm.ds_trk_dt_max = tm.ds_trk_dt_xz;
        } else if (!std::isnan(tm.ds_trk_dt_yz)) {
            tm.ds_trk_dt_min = tm.ds_trk_dt_max = tm.ds_trk_dt_yz;
        }

        int ndf_sum = t0->getNdf() + t1->getNdf();
        tm.trk_chi2_ndf_total = (t0->getChi2() + t1->getChi2()) / std::max(1, ndf_sum);

        return tm;
    }
}

#endif // EXTRACT_PARQUET_HELPERS_H
""")


US_QDC_COLUMNS = ["us_total_qdc", "us_qdc_plane1", "us_qdc_plane2", "us_qdc_plane3", "us_qdc_plane4",
                  "us_qdc_plane5", "us_qdc_min_max_ratio", "us_qdc_plane4_over_plane0",
                  "us_qdc_frac_p1", "us_qdc_frac_p2", "us_qdc_frac_p3", "us_qdc_frac_p4", "us_qdc_frac_p5"]
KEY_COLUMNS = ["partition", "mc_entry"]
SCIFI_PROX_RADII = [(0, "1cm"), (1, "1p5cm"), (2, "2cm"), (3, "2p5cm"), (4, "3cm"), (5, "4cm"), (6, "5cm")]


def declare_key_helpers():
    """C++ helper: partition number from the sample path (.../<partition>/<file>.root)."""
    ROOT.gInterpreter.Declare("""
#ifndef EXTRACT_PARQUET_KEYS_H
#define EXTRACT_PARQUET_KEYS_H
#include <ROOT/RDF/RSampleInfo.hxx>
#include <regex>
namespace EdaKeys {
    inline int partition_from_sample(const ROOT::RDF::RSampleInfo& id) {
        static const std::regex re("/([0-9]+)/[^/]+[.]root");
        std::smatch m;
        const std::string s = id.AsString();
        return std::regex_search(s, m, re) ? std::stoi(m[1].str()) : 0;
    }
}
#endif
""")


def define_keys(df):
    """Event keys for merging per-event side products: partition and mctruth.entry (entry in the source file)."""
    df = df.DefinePerSample("partition", "EdaKeys::partition_from_sample(rdfsampleinfo_)")
    if "mctruth.entry" in df.GetColumnNames():
        return df.Define("mc_entry", "static_cast<Long64_t>(mctruth.entry)")
    return df.Define("mc_entry", "static_cast<Long64_t>(rdfentry_)")


def merge_minpe_us_qdc(full_df: pd.DataFrame, path: str) -> pd.DataFrame:
    """Replace the US QDC columns by their MinPE values (compute_minpe_us_qdc.py); keep sndsw ones as *_sndsw."""
    mp = pd.read_parquet(path)
    planes = [f"us_qdc_plane{i}" for i in range(1, 6)]
    q = mp[planes].to_numpy()
    mp["us_qdc_min_max_ratio"] = np.where(q.max(1) > 0, q.min(1) / np.where(q.max(1) > 0, q.max(1), 1), 0.0).clip(0, 0.999999)
    mp["us_qdc_plane4_over_plane0"] = np.where(q[:, 0] > 0, q[:, 4] / np.where(q[:, 0] > 0, q[:, 0], 1), 0.0)
    tot = np.where(mp["us_total_qdc"].to_numpy() > 0, mp["us_total_qdc"].to_numpy(), 1.0)
    for i in range(5):
        mp[f"us_qdc_frac_p{i + 1}"] = np.where(mp["us_total_qdc"].to_numpy() > 0, q[:, i] / tot, 0.0)
    full_df = full_df.rename(columns={c: f"{c}_sndsw" for c in US_QDC_COLUMNS if c in full_df.columns})
    out = full_df.merge(mp[KEY_COLUMNS + US_QDC_COLUMNS], on=KEY_COLUMNS, how="left", validate="many_to_one")
    miss = out["us_total_qdc"].isna().sum()
    print(f"MinPE US QDC merged from {path}: {len(out) - miss}/{len(out)} events matched")
    if miss:
        print(f"WARNING: {miss} events without MinPE US QDC (left as NaN)")
    return out


def define_features(df):
    """Enriches RDataFrame with SciFi density, multi-radius proximity, and strictly 2D XZ/YZ track parameters."""
    cols = [str(c) for c in df.GetColumnNames()]
    has_reco = "Reco_MuonTracks" in cols

    if has_reco:
        df = df.Define("hit_metrics", "EdaExtract::compute_hit_metrics(Digi_ScifiHits, Digi_MuFilterHits, Reco_MuonTracks)")
        df = df.Define("trk_metrics", "EdaExtract::compute_track_metrics(Digi_MuFilterHits, Reco_MuonTracks)")
    else:
        df = df.Define("hit_metrics", "EdaExtract::compute_hit_metrics(Digi_ScifiHits, Digi_MuFilterHits)")
        df = df.Define("trk_metrics", "EdaExtract::compute_track_metrics(Digi_MuFilterHits, TClonesArray(\"sndRecoTrack\", 0))")

    df = (
        df
          # Hit & Occupancy Metrics
          .Define("n_scifi_hits", "hit_metrics.n_scifi_hits")
          .Define("n_ds_hits", "hit_metrics.n_ds_hits")
          .Define("n_veto_hits", "hit_metrics.n_veto_hits")
          .Define("us_n_hits", "hit_metrics.us_n_hits")
          .Define("n_ds_h_planes", "hit_metrics.n_ds_h_planes")
          .Define("n_ds_v_planes", "hit_metrics.n_ds_v_planes")
          .Define("ds_out_of_time_hits", "hit_metrics.ds_out_of_time_hits")
          .Define("max_scifi_plane_hits", "hit_metrics.max_scifi_plane_hits")
          .Define("us_total_qdc", "hit_metrics.us_total_qdc")
          .Define("max_ds_plane_hits", "hit_metrics.max_ds_plane_hits")
          .Define("n_ds_h_hits", "hit_metrics.n_ds_h_hits")
          .Define("n_ds_v_hits", "hit_metrics.n_ds_v_hits")
          .Define("ds_min_max_ratio_all", "hit_metrics.ds_min_max_ratio_all")
          .Define("ds_min_max_ratio_h", "hit_metrics.ds_min_max_ratio_h")
          .Define("ds_min_max_ratio_v", "hit_metrics.ds_min_max_ratio_v")
          .Define("scifi_min_max_ratio_all", "hit_metrics.scifi_min_max_ratio_all")
          .Define("scifi_min_max_ratio_h", "hit_metrics.scifi_min_max_ratio_h")
          .Define("scifi_min_max_ratio_v", "hit_metrics.scifi_min_max_ratio_v")
          .Define("us_qdc_min_max_ratio", "hit_metrics.us_qdc_min_max_ratio")
          .Define("us_qdc_plane4_over_plane0", "hit_metrics.us_qdc_plane4_over_plane0")
          .Define("us_qdc_plane1", "hit_metrics.us_qdc_plane1")
          .Define("us_qdc_plane2", "hit_metrics.us_qdc_plane2")
          .Define("us_qdc_plane3", "hit_metrics.us_qdc_plane3")
          .Define("us_qdc_plane4", "hit_metrics.us_qdc_plane4")
          .Define("us_qdc_plane5", "hit_metrics.us_qdc_plane5")
          .Define("us_qdc_frac_p1", "hit_metrics.us_qdc_frac_p1")
          .Define("us_qdc_frac_p2", "hit_metrics.us_qdc_frac_p2")
          .Define("us_qdc_frac_p3", "hit_metrics.us_qdc_frac_p3")
          .Define("us_qdc_frac_p4", "hit_metrics.us_qdc_frac_p4")
          .Define("us_qdc_frac_p5", "hit_metrics.us_qdc_frac_p5")
          # Global SciFi hit-density weight sums (+/-1.0 cm per station & orientation)
          .Define("scifi_dens_weight_sum", "hit_metrics.scifi_dens_weight_sum")
          .Define("scifi_dens_weight_sum_v", "hit_metrics.scifi_dens_weight_sum_v")
          .Define("scifi_dens_weight_sum_h", "hit_metrics.scifi_dens_weight_sum_h")
          .Define("scifi_dens_st1", "hit_metrics.scifi_dens_st1")
          .Define("scifi_dens_st2", "hit_metrics.scifi_dens_st2")
          .Define("scifi_dens_st3", "hit_metrics.scifi_dens_st3")
          .Define("scifi_dens_st4", "hit_metrics.scifi_dens_st4")
          .Define("scifi_dens_st5", "hit_metrics.scifi_dens_st5")
          .Define("scifi_dens_mean", "hit_metrics.scifi_dens_mean")
          .Define("scifi_dens_max_st_ratio", "hit_metrics.scifi_dens_max_st_ratio")
          .Define("scifi_dens_st5_over_st1", "hit_metrics.scifi_dens_st5_over_st1")
          # Backwards-compatible pm2cm SciFi isolation
          .Define("n_scifi_v_hits_pm2cm", "hit_metrics.n_scifi_v_hits_pm2cm")
          .Define("n_scifi_h_hits_pm2cm", "hit_metrics.n_scifi_h_hits_pm2cm")
          .Define("n_scifi_all_hits_pm2cm", "hit_metrics.n_scifi_all_hits_pm2cm")
          .Define("n_scifi_v_hits_pm2cm_intime", "hit_metrics.n_scifi_v_hits_pm2cm_intime")
          .Define("n_scifi_h_hits_pm2cm_intime", "hit_metrics.n_scifi_h_hits_pm2cm_intime")
          .Define("n_scifi_all_hits_pm2cm_intime", "hit_metrics.n_scifi_all_hits_pm2cm_intime")
          .Define("n_scifi_v_hits_pm2cm_outtime", "hit_metrics.n_scifi_v_hits_pm2cm_outtime")
          .Define("n_scifi_h_hits_pm2cm_outtime", "hit_metrics.n_scifi_h_hits_pm2cm_outtime")
          .Define("n_scifi_all_hits_pm2cm_outtime", "hit_metrics.n_scifi_all_hits_pm2cm_outtime")
          .Define("scifi_trk_iso_all", "hit_metrics.scifi_trk_iso_all")
          .Define("scifi_trk_iso_h", "hit_metrics.scifi_trk_iso_h")
          .Define("scifi_trk_iso_v", "hit_metrics.scifi_trk_iso_v")
          .Define("n_ds_v_hits_pm3cm", "hit_metrics.n_ds_v_hits_pm3cm")
          .Define("n_ds_h_hits_pm3cm", "hit_metrics.n_ds_h_hits_pm3cm")
          .Define("n_ds_all_hits_pm3cm", "hit_metrics.n_ds_all_hits_pm3cm")
          .Define("n_ds_v_hits_pm3cm_intime", "hit_metrics.n_ds_v_hits_pm3cm_intime")
          .Define("n_ds_h_hits_pm3cm_intime", "hit_metrics.n_ds_h_hits_pm3cm_intime")
          .Define("n_ds_all_hits_pm3cm_intime", "hit_metrics.n_ds_all_hits_pm3cm_intime")
          .Define("n_ds_v_hits_pm3cm_outtime", "hit_metrics.n_ds_v_hits_pm3cm_outtime")
          .Define("n_ds_h_hits_pm3cm_outtime", "hit_metrics.n_ds_h_hits_pm3cm_outtime")
          .Define("n_ds_all_hits_pm3cm_outtime", "hit_metrics.n_ds_all_hits_pm3cm_outtime")
          .Define("ds_trk_iso_all", "hit_metrics.ds_trk_iso_all")
          .Define("ds_trk_iso_h", "hit_metrics.ds_trk_iso_h")
          .Define("ds_trk_iso_v", "hit_metrics.ds_trk_iso_v")
          # Strictly 2D XZ & YZ Track-Pair Topology (index-invariant, no fake 3D)
          .Define("n_reco_tracks", "trk_metrics.n_reco_tracks")
          .Define("trk_xz_opening_angle", "trk_metrics.trk_xz_opening_angle")
          .Define("trk_xz_abs_angle_min", "trk_metrics.trk_xz_abs_angle_min")
          .Define("trk_xz_abs_angle_max", "trk_metrics.trk_xz_abs_angle_max")
          .Define("trk_xz_z_cross", "trk_metrics.trk_xz_z_cross")
          .Define("trk_xz_sep_target", "trk_metrics.trk_xz_sep_target")
          .Define("trk_xz_sep_ds0", "trk_metrics.trk_xz_sep_ds0")
          .Define("trk_xz_sep_ds3", "trk_metrics.trk_xz_sep_ds3")
          .Define("trk_xz_ds_hits_min", "trk_metrics.trk_xz_ds_hits_min")
          .Define("trk_xz_ds_hits_max", "trk_metrics.trk_xz_ds_hits_max")
          .Define("trk_xz_ds_hits_diff", "trk_metrics.trk_xz_ds_hits_diff")
          .Define("trk_xz_ds_planes_min", "trk_metrics.trk_xz_ds_planes_min")
          .Define("trk_xz_ds_planes_max", "trk_metrics.trk_xz_ds_planes_max")
          .Define("trk_xz_rms_min", "trk_metrics.trk_xz_rms_min")
          .Define("trk_xz_rms_max", "trk_metrics.trk_xz_rms_max")
          .Define("trk_xz_shared_ds_frac", "trk_metrics.trk_xz_shared_ds_frac")
          .Define("ds_trk_dt_xz", "trk_metrics.ds_trk_dt_xz")
          .Define("trk_yz_opening_angle", "trk_metrics.trk_yz_opening_angle")
          .Define("trk_yz_abs_angle_min", "trk_metrics.trk_yz_abs_angle_min")
          .Define("trk_yz_abs_angle_max", "trk_metrics.trk_yz_abs_angle_max")
          .Define("trk_yz_z_cross", "trk_metrics.trk_yz_z_cross")
          .Define("trk_yz_sep_target", "trk_metrics.trk_yz_sep_target")
          .Define("trk_yz_sep_ds0", "trk_metrics.trk_yz_sep_ds0")
          .Define("trk_yz_sep_ds3", "trk_metrics.trk_yz_sep_ds3")
          .Define("trk_yz_ds_hits_min", "trk_metrics.trk_yz_ds_hits_min")
          .Define("trk_yz_ds_hits_max", "trk_metrics.trk_yz_ds_hits_max")
          .Define("trk_yz_ds_hits_diff", "trk_metrics.trk_yz_ds_hits_diff")
          .Define("trk_yz_ds_planes_min", "trk_metrics.trk_yz_ds_planes_min")
          .Define("trk_yz_ds_planes_max", "trk_metrics.trk_yz_ds_planes_max")
          .Define("trk_yz_rms_min", "trk_metrics.trk_yz_rms_min")
          .Define("trk_yz_rms_max", "trk_metrics.trk_yz_rms_max")
          .Define("trk_yz_shared_ds_frac", "trk_metrics.trk_yz_shared_ds_frac")
          .Define("ds_trk_dt_yz", "trk_metrics.ds_trk_dt_yz")
          .Define("trk_z_cross_mean", "trk_metrics.trk_z_cross_mean")
          .Define("trk_delta_z_cross", "trk_metrics.trk_delta_z_cross")
          .Define("trk_opening_angle_2d_hypot", "trk_metrics.trk_opening_angle_2d_hypot")
          .Define("tracks_shared_ds_frac", "trk_metrics.tracks_shared_ds_frac")
          .Define("ds_trk_dt_min", "trk_metrics.ds_trk_dt_min")
          .Define("ds_trk_dt_max", "trk_metrics.ds_trk_dt_max")
          .Define("trk_chi2_ndf_total", "trk_metrics.trk_chi2_ndf_total")
    )
    for idx, tag in SCIFI_PROX_RADII:
        df = (
            df
            .Define(f"scifi_dens_pm{tag}", f"hit_metrics.scifi_dens_pm[{idx}]")
            .Define(f"scifi_dens_v_pm{tag}", f"hit_metrics.scifi_dens_v_pm[{idx}]")
            .Define(f"scifi_dens_h_pm{tag}", f"hit_metrics.scifi_dens_h_pm[{idx}]")
            .Define(f"scifi_dens_far{tag}", f"hit_metrics.scifi_dens_far[{idx}]")
            .Define(f"scifi_dens_iso{tag}", f"hit_metrics.scifi_dens_iso[{idx}]")
            .Define(f"scifi_dens_intime_pm{tag}", f"hit_metrics.scifi_dens_intime_pm[{idx}]")
            .Define(f"scifi_trk_iso_all_pm{tag}", f"hit_metrics.scifi_trk_iso_all_pm[{idx}]")
        )
        if tag != "2cm":
            df = (
                df
                .Define(f"n_scifi_all_hits_pm{tag}", f"hit_metrics.n_scifi_all_hits_pm[{idx}]")
                .Define(f"n_scifi_v_hits_pm{tag}", f"hit_metrics.n_scifi_v_hits_pm[{idx}]")
                .Define(f"n_scifi_h_hits_pm{tag}", f"hit_metrics.n_scifi_h_hits_pm[{idx}]")
            )
    return df


CHARM_MU_BR = {
    411: 0.1656,
    421: 0.0656,
    431: 0.07536,
    4122: 0.045,
    4132: 0.025,
    4232: 0.035,
    4332: 0.018,
}

SCIFI_DENS_GLOBAL_COLUMNS = [
    "scifi_dens_weight_sum", "scifi_dens_weight_sum_v", "scifi_dens_weight_sum_h",
    "scifi_dens_st1", "scifi_dens_st2", "scifi_dens_st3", "scifi_dens_st4", "scifi_dens_st5",
    "scifi_dens_mean", "scifi_dens_max_st_ratio", "scifi_dens_st5_over_st1",
]
SCIFI_DENS_RAD_COLUMNS = [
    col
    for _, tag in SCIFI_PROX_RADII
    for col in (
        (
            f"scifi_dens_pm{tag}", f"scifi_dens_v_pm{tag}", f"scifi_dens_h_pm{tag}",
            f"scifi_dens_far{tag}", f"scifi_dens_iso{tag}", f"scifi_dens_intime_pm{tag}",
            f"scifi_trk_iso_all_pm{tag}",
        )
        + (() if tag == "2cm" else (
            f"n_scifi_all_hits_pm{tag}", f"n_scifi_v_hits_pm{tag}", f"n_scifi_h_hits_pm{tag}",
        ))
    )
]

FEATURE_COLUMNS = [
    # Hit, Occupancy & US/DS Shower Profile Metrics
    "n_scifi_hits", "n_ds_hits", "n_veto_hits", "us_n_hits",
    "n_ds_h_planes", "n_ds_v_planes", "ds_out_of_time_hits",
    "max_scifi_plane_hits", "us_total_qdc",
    "max_ds_plane_hits", "n_ds_h_hits", "n_ds_v_hits",
    "ds_min_max_ratio_all", "ds_min_max_ratio_h", "ds_min_max_ratio_v",
    "scifi_min_max_ratio_all", "scifi_min_max_ratio_h", "scifi_min_max_ratio_v",
    "us_qdc_min_max_ratio", "us_qdc_plane4_over_plane0",
    "us_qdc_plane1", "us_qdc_plane2", "us_qdc_plane3", "us_qdc_plane4", "us_qdc_plane5",
    "us_qdc_frac_p1", "us_qdc_frac_p2", "us_qdc_frac_p3", "us_qdc_frac_p4", "us_qdc_frac_p5",
    *SCIFI_DENS_GLOBAL_COLUMNS,
    *SCIFI_DENS_RAD_COLUMNS,
    # Backwards-compatible pm2cm & DS pm3cm isolation
    "n_scifi_v_hits_pm2cm", "n_scifi_h_hits_pm2cm", "n_scifi_all_hits_pm2cm",
    "n_scifi_v_hits_pm2cm_intime", "n_scifi_h_hits_pm2cm_intime", "n_scifi_all_hits_pm2cm_intime",
    "n_scifi_v_hits_pm2cm_outtime", "n_scifi_h_hits_pm2cm_outtime", "n_scifi_all_hits_pm2cm_outtime",
    "scifi_trk_iso_all", "scifi_trk_iso_h", "scifi_trk_iso_v",
    "n_ds_v_hits_pm3cm", "n_ds_h_hits_pm3cm", "n_ds_all_hits_pm3cm",
    "n_ds_v_hits_pm3cm_intime", "n_ds_h_hits_pm3cm_intime", "n_ds_all_hits_pm3cm_intime",
    "n_ds_v_hits_pm3cm_outtime", "n_ds_h_hits_pm3cm_outtime", "n_ds_all_hits_pm3cm_outtime",
    "ds_trk_iso_all", "ds_trk_iso_h", "ds_trk_iso_v",
    # Strictly 2D XZ & YZ Track-Pair Topology (index-invariant, no fake 3D)
    "n_reco_tracks",
    "trk_xz_opening_angle", "trk_xz_abs_angle_min", "trk_xz_abs_angle_max", "trk_xz_z_cross",
    "trk_xz_sep_target", "trk_xz_sep_ds0", "trk_xz_sep_ds3",
    "trk_xz_ds_hits_min", "trk_xz_ds_hits_max", "trk_xz_ds_hits_diff",
    "trk_xz_ds_planes_min", "trk_xz_ds_planes_max",
    "trk_xz_rms_min", "trk_xz_rms_max", "trk_xz_shared_ds_frac", "ds_trk_dt_xz",
    "trk_yz_opening_angle", "trk_yz_abs_angle_min", "trk_yz_abs_angle_max", "trk_yz_z_cross",
    "trk_yz_sep_target", "trk_yz_sep_ds0", "trk_yz_sep_ds3",
    "trk_yz_ds_hits_min", "trk_yz_ds_hits_max", "trk_yz_ds_hits_diff",
    "trk_yz_ds_planes_min", "trk_yz_ds_planes_max",
    "trk_yz_rms_min", "trk_yz_rms_max", "trk_yz_shared_ds_frac", "ds_trk_dt_yz",
    "trk_z_cross_mean", "trk_delta_z_cross", "trk_opening_angle_2d_hypot",
    "tracks_shared_ds_frac", "ds_trk_dt_min", "ds_trk_dt_max", "trk_chi2_ndf_total",
]


def resolve_file_list(pattern: str) -> list[str]:
    """Resolve file pattern or wildcard path (fast single-listdir optimization for EOS /*/ patterns)."""
    base, star, tail = pattern.rpartition("/*/")
    if star and "*" not in base and "*" not in tail and "?" not in base and "[" not in base:
        if os.path.isdir(base):
            parts = sorted(
                (d for d in os.listdir(base) if d.isdigit()),
                key=lambda s: int(s),
            )
            files = [os.path.join(base, d, tail) for d in parts]
            return [f for f in files if os.path.exists(f)]
    if "*" in pattern or "?" in pattern or "[" in pattern:
        files = sorted(glob.glob(pattern))
    elif os.path.isfile(pattern):
        files = [pattern]
    elif os.path.isdir(pattern):
        files = sorted(glob.glob(os.path.join(pattern, "*.root")))
    else:
        files = sorted(glob.glob(pattern))
    return [f for f in files if os.path.exists(f)]


_WORKER_GEO = None


def _init_geo_and_helpers(geo_path: str | None, prox_time_window: float):
    """Initialize geometry lookup tables and C++ extraction helpers in the current process."""
    global _WORKER_GEO
    ROOT.gROOT.SetBatch(True)
    ROOT.gErrorIgnoreLevel = ROOT.kError
    declare_cpp_extract_helpers()
    declare_key_helpers()
    if geo_path and os.path.exists(geo_path):
        import SndlhcGeo
        _WORKER_GEO = SndlhcGeo.GeoInterface(geo_path)
        ROOT.EdaExtract.init_scifi_geometry()
        n_ds_bars = ROOT.EdaExtract.init_ds_geometry()
        ROOT.EdaExtract.init_time_params(prox_time_window)
        return n_ds_bars
    return 0


def _filter_nonempty_root_files(files: list[str], tree_name: str = "cbmsim", require_mctruth: bool = True) -> list[str]:
    """Keep only ROOT files with >0 entries in tree_name (prevents TChain::AddFile empty-tree issues)."""
    valid = []
    for fpath in files:
        # Prefiltered empty ROOT files (~25 KB) have 0 entries; fast-verify any small/all files safely.
        f = ROOT.TFile.Open(fpath, "READ")
        if not f or f.IsZombie():
            if f:
                f.Close()
            continue
        t = f.Get(tree_name)
        n_t = int(t.GetEntries()) if t else 0
        ok = (n_t > 0)
        if ok and require_mctruth:
            tm = f.Get("mctruth")
            ok = bool(tm and int(tm.GetEntries()) == n_t)
        f.Close()
        if ok:
            valid.append(fpath)
    return valid


def _split_genie_df(pdf: pd.DataFrame, direct_col: str | None, indirect_col: str | None) -> pd.DataFrame:
    """Split a single-pass GENIE DataFrame into signal / indirect_fake / genie_bkg without 3x file I/O."""
    if len(pdf) == 0:
        return pd.DataFrame(columns=list(pdf.columns) + ["category", "is_signal"])
    if direct_col and direct_col in pdf.columns and indirect_col and indirect_col in pdf.columns:
        d = pdf[direct_col].to_numpy(dtype=int) == 1
        ind = (~d) & (pdf[indirect_col].to_numpy(dtype=int) == 1)
        pdf["category"] = np.where(d, "signal", np.where(ind, "indirect_fake", "genie_bkg"))
        pdf["is_signal"] = np.where(d, 1, 0).astype(int)
        pdf.drop(columns=[direct_col, indirect_col], inplace=True)
    else:
        pdf["category"] = "genie_inclusive"
        pdf["is_signal"] = 0
    return pdf


def _extract_single_chunk(
    files: list[str],
    kind: str,
    max_events: int | None = None,
) -> pd.DataFrame:
    """Single-process RDataFrame extraction on a chunk of files (no ROOT ImplicitMT)."""
    if not files:
        return pd.DataFrame()
    is_data = (kind == "data")
    tree_name = "cbmsim"
    if is_data:
        f0 = ROOT.TFile.Open(files[0], "READ")
        tree_name = "rawConv" if (f0 and f0.Get("rawConv")) else "cbmsim"
        if f0:
            f0.Close()

    valid_files = _filter_nonempty_root_files(files, tree_name=tree_name, require_mctruth=(not is_data))
    if not valid_files:
        return pd.DataFrame()

    ch = ROOT.TChain(tree_name)
    ch_mc = None if is_data else ROOT.TChain("mctruth")
    for fpath in valid_files:
        ch.Add(fpath)
        if ch_mc is not None:
            ch_mc.Add(fpath)
    if ch_mc is not None:
        ch.AddFriend(ch_mc)

    dm = DataManager(source=ch)
    df = dm.get_rdataframe()
    if max_events:
        df = df.Range(max_events)
    df = define_keys(define_features(df))

    try:
        col_names = {str(c) for c in df.GetColumnNames()}
        weight_col = "mctruth.mc_weight" if (not is_data and "mctruth.mc_weight" in col_names) else None
        cols_to_pull = list(FEATURE_COLUMNS) + KEY_COLUMNS + ([weight_col] if weight_col else [])

        if kind == "genie":
            has_truth = "mctruth.is_direct_charm_decay" in col_names and "mctruth.is_indirect_charm_decay" in col_names
            if has_truth:
                cols_to_pull.extend(["mctruth.is_direct_charm_decay", "mctruth.is_indirect_charm_decay"])
            pdf = pd.DataFrame(df.AsNumpy(columns=cols_to_pull))
            if weight_col and weight_col in pdf.columns:
                pdf["mc_weight"] = pdf[weight_col].astype(float)
                pdf.drop(columns=[weight_col], inplace=True)
            else:
                pdf["mc_weight"] = 1.0
            return _split_genie_df(
                pdf,
                "mctruth.is_direct_charm_decay" if has_truth else None,
                "mctruth.is_indirect_charm_decay" if has_truth else None,
            )

        if kind == "forced_sig":
            pdg_col = (
                "mctruth.abs_charm_pdg" if "mctruth.abs_charm_pdg" in col_names
                else ("mctruth.charm_pdg" if "mctruth.charm_pdg" in col_names else None)
            )
            if pdg_col:
                cols_to_pull.append(pdg_col)
            pdf = pd.DataFrame(df.AsNumpy(columns=cols_to_pull))
            pdf["category"] = "forced_sig"
            pdf["is_signal"] = 1
            if weight_col and weight_col in pdf.columns:
                w_arr = pdf[weight_col].astype(float)
                pdf.drop(columns=[weight_col], inplace=True)
            else:
                w_arr = np.ones(len(pdf), dtype=float)
            if pdg_col and pdg_col in pdf.columns:
                pdgs = np.abs(pdf[pdg_col].to_numpy(dtype=int))
                br = np.array([CHARM_MU_BR.get(int(p), 0.0) for p in pdgs], dtype=float)
                w_arr = w_arr * br
                pdf.drop(columns=[pdg_col], inplace=True)
            pdf["mc_weight"] = w_arr
            return pdf

        # nu12_bkg, pmu2022, data
        pdf = pd.DataFrame(df.AsNumpy(columns=cols_to_pull))
        pdf["category"] = kind
        pdf["is_signal"] = 0
        if weight_col and weight_col in pdf.columns:
            pdf["mc_weight"] = pdf[weight_col].astype(float)
            pdf.drop(columns=[weight_col], inplace=True)
        else:
            pdf["mc_weight"] = 1.0
        return pdf
    finally:
        del df, dm
        if ch_mc is not None:
            ch.RemoveFriend(ch_mc)
            del ch_mc
        del ch


def _spawn_worker_init(geo_path: str | None, prox_time_window: float):
    _init_geo_and_helpers(geo_path, prox_time_window)


def _spawn_worker_run(task: tuple[list[str], str]) -> pd.DataFrame:
    files, kind = task
    return _extract_single_chunk(files, kind=kind, max_events=None)


def _run_sample(
    files: list[str],
    kind: str,
    pool: mp.pool.Pool | None,
    workers: int,
    max_events: int | None,
    label: str,
) -> list[pd.DataFrame]:
    """Process one sample using single-threaded ROOT workers (process pool when multiple files)."""
    if not files:
        return []
    print(f"\nProcessing {label}: found {len(files)} files.", flush=True)
    if pool is None or max_events is not None or len(files) <= 1:
        pdf = _extract_single_chunk(files, kind=kind, max_events=max_events)
        if kind == "genie" and len(pdf):
            for c, n in pdf["category"].value_counts().items():
                print(f"  -> {n} {c} events", flush=True)
        elif kind == "forced_sig":
            wsum = pdf["mc_weight"].sum() if len(pdf) else 0.0
            print(f"  -> {len(pdf)} forced_sig events (BR-weighted sum={wsum:.3f})", flush=True)
        else:
            print(f"  -> {len(pdf)} {kind} events", flush=True)
        return [pdf] if len(pdf) else []

    n_chunks = min(len(files), max(workers * 3, math.ceil(len(files) / 32)))
    chunk_sz = max(1, math.ceil(len(files) / n_chunks))
    tasks = [(files[i:i + chunk_sz], kind) for i in range(0, len(files), chunk_sz)]
    out_dfs: list[pd.DataFrame] = []
    for idx, df_part in enumerate(pool.imap_unordered(_spawn_worker_run, tasks), 1):
        if len(df_part):
            out_dfs.append(df_part)
        if idx % max(1, len(tasks) // 4) == 0 or idx == len(tasks):
            n_so_far = sum(len(d) for d in out_dfs)
            print(f"  [{label}] {idx}/{len(tasks)} chunks done ({n_so_far} events)", flush=True)
    if out_dfs:
        merged = pd.concat(out_dfs, ignore_index=True)
        if kind == "genie":
            for c, n in merged["category"].value_counts().items():
                print(f"  -> {n} {c} events", flush=True)
        elif kind == "forced_sig":
            print(f"  -> {len(merged)} forced_sig events (BR-weighted sum={merged['mc_weight'].sum():.3f})", flush=True)
        else:
            print(f"  -> {len(merged)} {kind} events", flush=True)
        return [merged]
    print(f"  -> 0 {kind} events", flush=True)
    return []


def main():
    parser = argparse.ArgumentParser(
        description="Extract hit metrics, track isolation, and track line parameters to Parquet."
    )
    parser.add_argument("-i", "--input-genie", required=True,
                        help="Input nu_mu GENIE files or pattern (e.g. '/path/to/*/sndLHC.Genie-TGeant4*.root')")
    parser.add_argument("--input-nu12", default=None,
                        help="Optional input nu_e GENIE files or pattern (all events labeled as background category='nu12_bkg', is_signal=0)")
    parser.add_argument("--input-forced-sig", default=None,
                        help="Optional forced signal files or pattern (category='forced_sig', is_signal=1)")
    parser.add_argument("--input-pmu", default=None,
                        help="Optional input pmu2022 muon simulation files or pattern")
    parser.add_argument("--input-data", default=None,
                        help="Optional input collision data files or pattern")
    parser.add_argument("-o", "--output", default=os.path.join(_repo_root, "data/eda_features.parquet"),
                        help="Output Parquet file path (default: data/eda_features.parquet)")
    parser.add_argument("--minpe-us-qdc", default=None,
                        help="Parquet from scripts/eda/compute_minpe_us_qdc.py: use its MinPE US QDC for the US QDC "
                             "columns (sndsw values kept as *_sndsw); merged on (partition, mc_entry)")
    parser.add_argument("-g", "--geo", default=None,
                        help="Path to geometry file (auto-detected if omitted)")
    parser.add_argument("--prox-time-window", type=float, default=3.0,
                        help="Track-proximity hits are split into in-time / out-of-time: "
                             "|ToF-corrected hit time - view track time| <= this [ns] (default 3)")
    parser.add_argument("-j", "--threads", type=int, default=4,
                        help="Number of worker processes for extraction (each runs single-threaded ROOT)")
    parser.add_argument("-n", "--max-events", type=int, default=None,
                        help="Maximum events to process per sample")
    args = parser.parse_args()

    if args.max_events:
        args.threads = 1

    # Initialize geometry path
    geo_path = args.geo
    if not geo_path:
        for c in [
            "/eos/user/i/idioniso/snd-numu-charm/data/digi_v5_2022_nu14/1/geofile_full.Genie-TGeant4.root",
            "/eos/user/i/idioniso/snd-numu-charm/data/pmu2022/geofile_full.Ntuple-TGeant4.root",
            "/eos/experiment/sndlhc/convertedData/physics/2022/geofile_sndlhc_TI18_V4_2022.root",
        ]:
            if os.path.exists(c):
                geo_path = c
                break

    genie_files = resolve_file_list(args.input_genie)
    if not genie_files:
        raise FileNotFoundError(f"No files matched GENIE pattern: {args.input_genie}")
    nu12_files = resolve_file_list(args.input_nu12) if args.input_nu12 else []
    fs_files = resolve_file_list(args.input_forced_sig) if args.input_forced_sig else []
    pmu_files = resolve_file_list(args.input_pmu) if args.input_pmu else []
    data_files = resolve_file_list(args.input_data) if args.input_data else []

    total_files = len(genie_files) + len(nu12_files) + len(fs_files) + len(pmu_files) + len(data_files)
    use_pool = (args.threads > 1 and args.max_events is None and total_files > 2)

    dfs_to_concat: list[pd.DataFrame] = []
    if use_pool:
        print(f"Extracting across {args.threads} isolated single-threaded ROOT workers (no ImplicitMT).")
        if geo_path and os.path.exists(geo_path):
            print(f"Geometry: {geo_path}")
        else:
            print("Warning: Geometry file not found. SciFi track isolation window calculations will default to 0.")
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.threads, initializer=_spawn_worker_init, initargs=(geo_path, args.prox_time_window)) as pool:
            dfs_to_concat.extend(_run_sample(genie_files, "genie", pool, args.threads, None, "GENIE (nu14)"))
            if nu12_files:
                dfs_to_concat.extend(_run_sample(nu12_files, "nu12_bkg", pool, args.threads, None, "nu12 (nu_e background)"))
            if fs_files:
                dfs_to_concat.extend(_run_sample(fs_files, "forced_sig", pool, args.threads, None, "forced_sig"))
            if pmu_files:
                dfs_to_concat.extend(_run_sample(pmu_files, "pmu2022", pool, args.threads, None, "PMU2022"))
            if data_files:
                dfs_to_concat.extend(_run_sample(data_files, "data", pool, args.threads, None, "Collision Data"))
    else:
        n_ds_bars = _init_geo_and_helpers(geo_path, args.prox_time_window)
        if geo_path and os.path.exists(geo_path):
            print(f"Initialized geometry ({n_ds_bars} DS bars) from: {geo_path}")
        else:
            print("Warning: Geometry file not found. SciFi track isolation window calculations will default to 0.")
        dfs_to_concat.extend(_run_sample(genie_files, "genie", None, 1, args.max_events, "GENIE (nu14)"))
        if nu12_files:
            dfs_to_concat.extend(_run_sample(nu12_files, "nu12_bkg", None, 1, args.max_events, "nu12 (nu_e background)"))
        if fs_files:
            dfs_to_concat.extend(_run_sample(fs_files, "forced_sig", None, 1, args.max_events, "forced_sig"))
        if pmu_files:
            dfs_to_concat.extend(_run_sample(pmu_files, "pmu2022", None, 1, args.max_events, "PMU2022"))
        if data_files:
            dfs_to_concat.extend(_run_sample(data_files, "data", None, 1, args.max_events, "Collision Data"))

    if not dfs_to_concat:
        print("No events extracted. Exiting.")
        return

    # Combine into single DataFrame and export to Parquet
    full_df = pd.concat(dfs_to_concat, ignore_index=True)
    if args.minpe_us_qdc:
        full_df = merge_minpe_us_qdc(full_df, args.minpe_us_qdc)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"\nSaving {len(full_df)} events with {len(full_df.columns)} columns to: {args.output}")
    full_df.to_parquet(args.output, index=False)
    print("Parquet extraction complete!")


if __name__ == "__main__":
    main()
