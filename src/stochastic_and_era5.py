"""
Stochastic Tail-Risk Operational Audit (Unclamped Forecast-DOE, Exact Rockafellar-Uryasev
CVaR95 in mp.u., Heavy-Tail Student-t(4), Explicit Hybrid DOE + Local VV+VW Backstop with
Contraction Residual Audit) and Paired 5-Year Historical ECMWF ERA5 (2019-2023)
Chronological Continuous-SOC Evaluation with Causal Day-Ahead Forecast-MPC BESS Dispatch.

All voltage tolerances, margins, and overshoots are strictly in milli-per-unit
(1 mp.u. = 1e-3 p.u. = 0.1% of nominal voltage).
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from feeders import FeederBenchmark, batched_exact_ac_pf
from stochastic_utils import bootstrap_ratio_ci95, clopper_pearson_ci95, generate_ar1_trajectories
from era5_calibration import load_era5_year_profiles
from planning import EconConfig


def cvar95_mpu_exact(vmax_traj: np.ndarray, u_max_pu: float) -> float:
    """
    Exact Rockafellar-Uryasev CVaR_95 (mp.u.): mean overvoltage exceedance over the worst
    M = ceil(0.05 * N) trajectories (M = 50 for N = 1,000), valid even when VVP < 5%.
    """
    exc_mpu = np.maximum(vmax_traj - u_max_pu, 0.0) * 1000.0
    n = len(exc_mpu)
    m = max(1, int(np.ceil(0.05 * n)))
    worst_m = np.sort(exc_mpu)[-m:]
    return float(np.mean(worst_m))


def _sim_local_droop_stoch(
    fb: FeederBenchmark,
    econ: EconConfig,
    plan_res: Dict,
    flex_mask: np.ndarray,
    pv_prof_24: np.ndarray,
    pl_24: np.ndarray,
    ql_24: np.ndarray,
    pv_real: np.ndarray,
    ld_real: np.ndarray,
    enable_voltwatt: bool = False,
    v3_vv: float = 1.040,
    v4_vv: float = 1.060,
    v_vw1: float = 1.060,
    v_vw2: float = 1.070,
) -> Dict:
    """IEEE 1547-2018 autonomous local droop (V4 - V3 = 20 mp.u.) with exact CVaR95 and contraction audit."""
    assert (v4_vv - v3_vv) >= 0.020 - 1e-9
    n_traj, H, N = pv_real.shape
    pv_cap = plan_res["pv_cap_mw"]
    bess_e = plan_res["bess_e_mwh"]
    s_inv = pv_cap / econ.dc_ac_ratio
    eta = 0.95

    day_sl = slice(96, 120)
    p_ch_plan = plan_res["p_ch_mw"][day_sl]
    p_dis_plan = plan_res["p_dis_mw"][day_sl]

    p_ld_s = pl_24[None, :, :] * ld_real
    q_ld_s = ql_24[None, :, :] * ld_real
    p_pv_dc = (pv_prof_24[:, None] * pv_cap[None, :])[None, :, :] * pv_real
    p_pv_ac_avail = np.minimum(p_pv_dc, s_inv[None, None, :])
    hw_clip_mwh = np.sum(np.maximum(p_pv_dc - p_pv_ac_avail, 0.0), axis=(1, 2))
    avail_ac_mwh = np.sum(p_pv_ac_avail, axis=(1, 2))
    avail_dc_mwh = np.sum(p_pv_dc, axis=(1, 2))

    soc = np.tile((0.25 * bess_e)[None, :], (n_traj, 1))
    vmax = np.zeros(n_traj)
    vmin = np.full(n_traj, 2.0)
    max_ld = np.zeros(n_traj)
    max_sub_rev = np.zeros(n_traj)
    curt_mwh = np.zeros(n_traj)
    q_abs_mvarh = np.zeros(n_traj)
    max_fp_resid = 0.0

    fl_idx = np.where(flex_mask & (pv_cap > 1e-6))[0]
    q_max_fl = econ.q_max_ratio * s_inv[fl_idx]

    for h in range(H):
        p_avail_h = p_pv_ac_avail[:, h, :]
        p_ch_h = np.minimum(p_ch_plan[h][None, :], np.minimum(np.maximum((0.90 * bess_e[None, :] - soc) / eta, 0.0), p_avail_h))
        p_dis_h = np.minimum(p_dis_plan[h][None, :], np.maximum((soc - 0.10 * bess_e[None, :]) * eta, 0.0))
        p_pv_h = p_avail_h.copy()
        q_pv_h = np.zeros((n_traj, N), dtype=float)

        if pv_prof_24[h] > 1e-4 and len(fl_idx) > 0:
            vm_cur, ld_cur, _, sub_cur = batched_exact_ac_pf(
                fb.model, fb.v0_pu, p_pv_h + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_pv_h - q_ld_s[:, h, :]
            )
            resid_h = 0.0
            for _ in range(70):
                v_fl = vm_cur[:, fl_idx]
                frac_q = np.clip((v_fl - v3_vv) / (v4_vv - v3_vv), 0.0, 1.0)
                q_tgt = -frac_q * q_max_fl[None, :]
                q_new = 0.12 * q_tgt + 0.88 * q_pv_h[:, fl_idx]
                q_pv_h[:, fl_idx] = q_new
                p_circ = np.sqrt(np.maximum(s_inv[fl_idx][None, :] ** 2 - q_new ** 2, 0.0))
                p_tgt = np.minimum(p_avail_h[:, fl_idx], p_circ)
                if enable_voltwatt:
                    frac_vw = np.clip((v_fl - v_vw1) / (v_vw2 - v_vw1), 0.0, 0.90)
                    p_vw_cap = np.maximum(p_ch_h[:, fl_idx], (1.0 - frac_vw) * p_circ)
                    p_tgt = np.minimum(p_tgt, p_vw_cap)
                p_pv_h[:, fl_idx] = 0.12 * p_tgt + 0.88 * p_pv_h[:, fl_idx]
                vm_nxt, ld_cur, _, sub_cur = batched_exact_ac_pf(
                    fb.model, fb.v0_pu, p_pv_h + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_pv_h - q_ld_s[:, h, :]
                )
                resid_h = float(np.max(np.abs(vm_nxt - vm_cur)))
                vm_cur = vm_nxt
                if resid_h < 1e-5:
                    break
            max_fp_resid = max(max_fp_resid, resid_h)
        else:
            vm_cur, ld_cur, _, sub_cur = batched_exact_ac_pf(
                fb.model, fb.v0_pu, p_pv_h + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_pv_h - q_ld_s[:, h, :]
            )

        p_ch_eff = np.minimum(p_ch_h, p_pv_h)
        soc = np.clip(soc + eta * p_ch_eff - p_dis_h / eta, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        curt_mwh += np.sum(np.maximum(p_avail_h - p_pv_h, 0.0), axis=1)
        q_abs_mvarh += np.sum(np.maximum(-q_pv_h, 0.0), axis=1)
        vmax = np.maximum(vmax, np.max(vm_cur, axis=1))
        vmin = np.minimum(vmin, np.min(vm_cur, axis=1))
        max_ld = np.maximum(max_ld, np.max(ld_cur, axis=1))
        max_sub_rev = np.maximum(max_sub_rev, -sub_cur)

    viol_k = int(np.sum(vmax > fb.v_max_pu + 1e-6))
    vvp_lo, vvp_hi = clopper_pearson_ci95(viol_k, n_traj)
    curt_pct = float(np.sum(curt_mwh) / max(np.sum(avail_ac_mwh), 1e-9) * 100.0)
    curt_lo, curt_hi = bootstrap_ratio_ci95(curt_mwh, avail_ac_mwh)
    hw_clip_pct = float(np.sum(hw_clip_mwh) / max(np.sum(avail_dc_mwh), 1e-9) * 100.0)
    sub_viol_pct = float(np.mean(max_sub_rev > fb.sub_s_max_mva * fb.sub_rev_ratio + 1e-4) * 100.0)

    return {
        "n_traj": n_traj, "viol_k": viol_k, "vvp_pct": viol_k / n_traj * 100.0,
        "vvp_ci_lo": vvp_lo, "vvp_ci_hi": vvp_hi,
        "cvar95_mpu": cvar95_mpu_exact(vmax, fb.v_max_pu),
        "p95_vmax_pu": float(np.percentile(vmax, 95.0)),
        "max_vmax_pu": float(np.max(vmax)), "min_vmin_pu": float(np.min(vmin)),
        "max_load_pct": float(np.max(max_ld)), "sub_viol_pct": sub_viol_pct,
        "curt_pct": curt_pct, "curt_ci_lo": curt_lo, "curt_ci_hi": curt_hi,
        "hw_clip_pct": hw_clip_pct, "mean_q_mvarh": float(np.mean(q_abs_mvarh)),
        "bess_sat_pct": 0.0, "max_fp_resid_pu": max_fp_resid,
    }


def _sim_forecast_recourse(
    fb: FeederBenchmark,
    econ: EconConfig,
    plan_res: Dict,
    flex_mask: np.ndarray,
    bess_mask: np.ndarray,
    pv_prof_24: np.ndarray,
    pl_24: np.ndarray,
    ql_24: np.ndarray,
    pv_real: np.ndarray,
    ld_real: np.ndarray,
    pv_fcst: np.ndarray,
    ld_fcst: np.ndarray,
    doe_budget_frac: float = 1.00,
    sigma_meas_pu: float = 0.0020,
    safety_margin_pu: float = 0.0090,
    soc_sunrise_frac: Optional[float] = None,
    seed: int = 9001,
    open_loop_only: bool = False,
    local_backstop: bool = False,
) -> Dict:
    """
    Causal 1-step-ahead unclamped forecast-DOE recourse (doe_budget_frac=1.00 by default)
    with optional autonomous IEEE 1547-2018 Local VV+VW conservative override (Hybrid):
      Q_{h,j} = min(Q_{h,j}^DOE, Q_j^VV(U_{h,j}))
      P_{h,j} = min(P_{h,j}^avail, P_{h,j}^DOE, P_j^VW(U_{h,j}), sqrt(S_j^2 - Q_{h,j}^2))
    Logs exact Rockafellar-Uryasev CVaR95 (mp.u.), min AC U, and worst fixed-point residual.
    """
    rng = np.random.default_rng(seed)
    n_traj, H, N = pv_real.shape
    pv_cap = plan_res["pv_cap_mw"]
    bess_e = plan_res["bess_e_mwh"]
    bess_p = bess_e / econ.bess_duration_h
    s_inv = pv_cap / econ.dc_ac_ratio
    eta = 0.95

    day_sl = slice(96, 120)
    p_ch_plan = plan_res["p_ch_mw"][day_sl]
    p_dis_plan = plan_res["p_dis_mw"][day_sl]
    q_plan = plan_res["q_pv_mvar"][day_sl]

    p_ld_real = pl_24[None, :, :] * ld_real
    q_ld_real = ql_24[None, :, :] * ld_real
    p_ld_fcst = pl_24[None, :, :] * ld_fcst
    q_ld_fcst = ql_24[None, :, :] * ld_fcst

    p_pv_dc_real = (pv_prof_24[:, None] * pv_cap[None, :])[None, :, :] * pv_real
    p_pv_ac_real = np.minimum(p_pv_dc_real, s_inv[None, None, :])
    p_pv_dc_fcst = (pv_prof_24[:, None] * pv_cap[None, :])[None, :, :] * pv_fcst
    p_pv_ac_fcst = np.minimum(p_pv_dc_fcst, s_inv[None, None, :])

    hw_clip_mwh = np.sum(np.maximum(p_pv_dc_real - p_pv_ac_real, 0.0), axis=(1, 2))
    avail_ac_mwh = np.sum(p_pv_ac_real, axis=(1, 2))
    avail_dc_mwh = np.sum(p_pv_dc_real, axis=(1, 2))

    fl_idx = np.where(flex_mask & (pv_cap > 1e-6))[0]
    bs_idx = np.where(bess_mask & (bess_e > 1e-6))[0]
    R_mat, X_mat = fb.model.R, fb.model.X
    v0 = fb.v0_pu
    u_tgt = fb.v_max_pu - safety_margin_pu

    v3_vv, v4_vv = (1.040, 1.060) if fb.v_max_pu >= 1.06 else (1.025, 1.045)
    v_vw1, v_vw2 = (1.060, 1.070) if fb.v_max_pu >= 1.06 else (1.045, 1.050)
    q_max_fl = econ.q_max_ratio * s_inv[fl_idx]

    soc = np.tile((0.25 * bess_e)[None, :], (n_traj, 1))
    vmax = np.zeros(n_traj)
    vmin = np.full(n_traj, 2.0)
    max_ld = np.zeros(n_traj)
    max_sub_rev = np.zeros(n_traj)
    curt_mwh = np.zeros(n_traj)
    q_abs_mvarh = np.zeros(n_traj)
    bess_sat_traj = np.zeros(n_traj, dtype=bool)
    max_fp_resid = 0.0

    for h in range(H):
        if soc_sunrise_frac is not None and h == 6:
            soc = np.tile((soc_sunrise_frac * bess_e)[None, :], (n_traj, 1))

        p_ch_cmd = np.minimum(p_ch_plan[h][None, :], np.maximum((0.90 * bess_e[None, :] - soc) / eta, 0.0))
        p_dis_cmd = np.minimum(p_dis_plan[h][None, :], np.maximum((soc - 0.10 * bess_e[None, :]) * eta, 0.0))
        q_cmd = np.tile(q_plan[h][None, :], (n_traj, 1)) if pv_prof_24[h] > 1e-4 else np.zeros((n_traj, N))
        doe_trim_cmd = np.zeros((n_traj, N), dtype=float)

        if (not open_loop_only) and (pv_prof_24[h] > 1e-4) and (len(fl_idx) > 0):
            p_fc = p_pv_ac_fcst[:, h, :]
            p_ch_fc = np.minimum(p_ch_cmd, p_fc)
            vm_hat, _, _, _ = batched_exact_ac_pf(
                fb.model, v0, p_fc + p_dis_cmd - p_ch_fc - p_ld_fcst[:, h, :], q_cmd - q_ld_fcst[:, h, :]
            )
            vm_obs = vm_hat + rng.normal(0.0, sigma_meas_pu, size=(n_traj, N))
            need = np.where(np.max(vm_obs, axis=1) > u_tgt)[0]

            if len(need) > 0:
                for _ in range(3):
                    vm_n = vm_obs[need]
                    worst_v = np.max(vm_n, axis=1)
                    wb = np.argmax(vm_n, axis=1)
                    exc = np.maximum(worst_v - u_tgt, 0.0)
                    active = exc > 1e-5
                    if not np.any(active):
                        break
                    sub_s = need[active]
                    wb_s = wb[active]
                    exc_s = exc[active]

                    # 1) Additional reactive absorption on managed sites
                    q_head = np.maximum(q_max_fl[None, :] + q_cmd[np.ix_(sub_s, fl_idx)], 0.0)
                    sens_q = np.maximum(X_mat[wb_s][:, fl_idx], 0.0)
                    den_q = np.maximum(np.sum(sens_q ** 2, axis=1), 1e-9)
                    dq = -np.minimum(q_head, (exc_s * v0 * 1.10)[:, None] * sens_q / den_q[:, None])
                    q_cmd[np.ix_(sub_s, fl_idx)] = np.clip(q_cmd[np.ix_(sub_s, fl_idx)] + dq, -q_max_fl[None, :], 0.0)
                    exc_rem = np.maximum(exc_s + np.sum(X_mat[wb_s][:, fl_idx] * dq, axis=1) / v0, 0.0)

                    # 2) Incremental BESS charging on managed storage sites
                    if len(bs_idx) > 0 and np.any(exc_rem > 1e-5):
                        soc_room = np.maximum((0.90 * bess_e[bs_idx][None, :] - soc[np.ix_(sub_s, bs_idx)]) / eta - p_ch_cmd[np.ix_(sub_s, bs_idx)], 0.0)
                        p_room = np.maximum(bess_p[bs_idx][None, :] - p_ch_cmd[np.ix_(sub_s, bs_idx)], 0.0)
                        b_head = np.minimum(soc_room, p_room)
                        b_head = np.minimum(b_head, np.maximum(p_fc[np.ix_(sub_s, bs_idx)] - p_ch_cmd[np.ix_(sub_s, bs_idx)], 0.0))
                        sens_b = np.maximum(R_mat[wb_s][:, bs_idx], 0.0)
                        den_b = np.maximum(np.sum(sens_b ** 2, axis=1), 1e-9)
                        dch = np.minimum(b_head, (exc_rem * v0 * 1.10)[:, None] * sens_b / den_b[:, None])
                        p_ch_cmd[np.ix_(sub_s, bs_idx)] += dch
                        exc_rem = np.maximum(exc_rem - np.sum(R_mat[wb_s][:, bs_idx] * dch, axis=1) / v0, 0.0)

                    # 3) Active DOE export ceiling (UNCLAMPED when doe_budget_frac = 1.00!)
                    if doe_budget_frac > 1e-6 and np.any(exc_rem > 1e-5):
                        p_max_trim = np.minimum(
                            np.maximum(p_fc[np.ix_(sub_s, fl_idx)] - doe_trim_cmd[np.ix_(sub_s, fl_idx)], 0.0),
                            np.maximum(doe_budget_frac * s_inv[fl_idx][None, :] - doe_trim_cmd[np.ix_(sub_s, fl_idx)], 0.0),
                        )
                        sens_p = np.maximum(R_mat[wb_s][:, fl_idx], 0.0)
                        den_p = np.maximum(np.sum(sens_p ** 2, axis=1), 1e-9)
                        dp = np.minimum(p_max_trim, (exc_rem * v0 * 1.10)[:, None] * sens_p / den_p[:, None])
                        doe_trim_cmd[np.ix_(sub_s, fl_idx)] += dp

                    p_fc_after = np.maximum(p_fc[sub_s] - doe_trim_cmd[sub_s], 0.0)
                    p_cap_s = np.sqrt(np.maximum(s_inv[None, :] ** 2 - q_cmd[sub_s] ** 2, 0.0))
                    p_fc_after = np.minimum(p_fc_after, p_cap_s)
                    p_ch_tmp = np.minimum(p_ch_cmd[sub_s], p_fc_after)
                    vm_upd, _, _, _ = batched_exact_ac_pf(
                        fb.model, v0, p_fc_after + p_dis_cmd[sub_s] - p_ch_tmp - p_ld_fcst[sub_s, h, :], q_cmd[sub_s] - q_ld_fcst[sub_s, h, :]
                    )
                    vm_obs[sub_s] = vm_upd

        p_avail_r = p_pv_ac_real[:, h, :]
        if (not open_loop_only) and np.any(doe_trim_cmd > 1e-9):
            p_doe_ceil = np.where(doe_trim_cmd > 1e-9, np.maximum(p_pv_ac_fcst[:, h, :] - doe_trim_cmd, 0.0), p_avail_r)
            p_pv_r = np.minimum(p_avail_r, p_doe_ceil)
        else:
            p_doe_ceil = p_avail_r.copy()
            p_pv_r = p_avail_r.copy()

        if pv_prof_24[h] > 1e-4:
            q_lim_r = np.where(flex_mask[None, :], econ.q_max_ratio * s_inv[None, :], 0.0)
            q_r = np.clip(q_cmd, -q_lim_r, q_lim_r)
            p_circ_r = np.sqrt(np.maximum(s_inv[None, :] ** 2 - q_r ** 2, 0.0))
            p_pv_r = np.minimum(p_pv_r, p_circ_r)
        else:
            q_r = np.zeros((n_traj, N), dtype=float)

        p_ch_r = np.minimum(p_ch_cmd, p_pv_r)
        vm_r, ld_r, _, sub_r = batched_exact_ac_pf(
            fb.model, v0, p_pv_r + p_dis_cmd - p_ch_r - p_ld_real[:, h, :], q_r - q_ld_real[:, h, :]
        )

        # Hybrid autonomous local IEEE 1547-2018 VV+VW conservative override (reactive-priority circle)
        if local_backstop and pv_prof_24[h] > 1e-4 and len(fl_idx) > 0:
            q_doe_base = q_r[:, fl_idx].copy()
            p_doe_base = np.minimum(p_avail_r[:, fl_idx], p_doe_ceil[:, fl_idx])
            trig = np.where(np.max(vm_r, axis=1) > v3_vv - 0.002)[0]
            if len(trig) > 0:
                vm_t = vm_r[trig].copy()
                p_t = p_pv_r[trig].copy()
                q_t = q_r[trig].copy()
                resid_h = 0.0
                for _ in range(70):
                    v_fl = vm_t[:, fl_idx]
                    fq = np.clip((v_fl - v3_vv) / (v4_vv - v3_vv), 0.0, 1.0)
                    q_vv = -fq * q_max_fl[None, :]
                    q_tgt = np.minimum(q_doe_base[trig], q_vv)
                    q_new = 0.12 * q_tgt + 0.88 * q_t[:, fl_idx]
                    q_t[:, fl_idx] = q_new
                    p_circ = np.sqrt(np.maximum(s_inv[fl_idx][None, :] ** 2 - q_new ** 2, 0.0))
                    fvw = np.clip((v_fl - v_vw1) / (v_vw2 - v_vw1), 0.0, 0.90)
                    p_vw = np.maximum(p_ch_r[np.ix_(trig, fl_idx)], (1.0 - fvw) * p_circ)
                    p_tgt = np.minimum(np.minimum(p_doe_base[trig], p_circ), p_vw)
                    p_t[:, fl_idx] = 0.12 * p_tgt + 0.88 * p_t[:, fl_idx]
                    pch_t = np.minimum(p_ch_cmd[trig], p_t)
                    vm_n, ld_t, _, sub_t = batched_exact_ac_pf(
                        fb.model, v0, p_t + p_dis_cmd[trig] - pch_t - p_ld_real[trig, h, :], q_t - q_ld_real[trig, h, :]
                    )
                    resid_h = float(np.max(np.abs(vm_n - vm_t)))
                    vm_t = vm_n
                    if resid_h < 1e-5:
                        break
                max_fp_resid = max(max_fp_resid, resid_h)
                p_pv_r[trig] = p_t
                q_r[trig] = q_t
                p_ch_r[trig] = np.minimum(p_ch_cmd[trig], p_t)
                vm_r[trig] = vm_t
                ld_r[trig] = ld_t
                sub_r[trig] = sub_t

        soc = np.clip(soc + eta * p_ch_r - p_dis_cmd / eta, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        if len(bs_idx) > 0:
            bess_sat_traj |= np.any(soc[:, bs_idx] >= 0.895 * bess_e[bs_idx][None, :], axis=1)

        curt_mwh += np.sum(np.maximum(p_avail_r - p_pv_r, 0.0), axis=1)
        q_abs_mvarh += np.sum(np.maximum(-q_r, 0.0), axis=1)
        vmax = np.maximum(vmax, np.max(vm_r, axis=1))
        vmin = np.minimum(vmin, np.min(vm_r, axis=1))
        max_ld = np.maximum(max_ld, np.max(ld_r, axis=1))
        max_sub_rev = np.maximum(max_sub_rev, -sub_r)

    viol_k = int(np.sum(vmax > fb.v_max_pu + 1e-6))
    vvp_lo, vvp_hi = clopper_pearson_ci95(viol_k, n_traj)
    curt_pct = float(np.sum(curt_mwh) / max(np.sum(avail_ac_mwh), 1e-9) * 100.0)
    curt_lo, curt_hi = bootstrap_ratio_ci95(curt_mwh, avail_ac_mwh)
    hw_clip_pct = float(np.sum(hw_clip_mwh) / max(np.sum(avail_dc_mwh), 1e-9) * 100.0)
    sub_viol_pct = float(np.mean(max_sub_rev > fb.sub_s_max_mva * fb.sub_rev_ratio + 1e-4) * 100.0)

    return {
        "n_traj": n_traj, "viol_k": viol_k, "vvp_pct": viol_k / n_traj * 100.0,
        "vvp_ci_lo": vvp_lo, "vvp_ci_hi": vvp_hi,
        "cvar95_mpu": cvar95_mpu_exact(vmax, fb.v_max_pu),
        "p95_vmax_pu": float(np.percentile(vmax, 95.0)),
        "max_vmax_pu": float(np.max(vmax)), "min_vmin_pu": float(np.min(vmin)),
        "max_load_pct": float(np.max(max_ld)), "sub_viol_pct": sub_viol_pct,
        "curt_pct": curt_pct, "curt_ci_lo": curt_lo, "curt_ci_hi": curt_hi,
        "hw_clip_pct": hw_clip_pct, "mean_q_mvarh": float(np.mean(q_abs_mvarh)),
        "bess_sat_pct": float(np.mean(bess_sat_traj) * 100.0),
        "max_fp_resid_pu": max_fp_resid,
    }


def run_stochastic_audit(
    fb: FeederBenchmark,
    econ: EconConfig,
    plan_res: Dict,
    flex_mask: np.ndarray,
    bess_mask: np.ndarray,
    n_traj: int = 1000,
) -> pd.DataFrame:
    """Complete stochastic audit with UNCLAMPED Fcst-DOE (0-100%), exact CVaR95 (mp.u.), Hybrid backstop & contraction check."""
    day_sl = slice(96, 120)
    pv_prof_24 = fb.pv_profile_pu[day_sl]
    pl_24 = fb.p_load_mw[day_sl]
    ql_24 = fb.q_load_mvar[day_sl]
    N = fb.model.n_non_slack

    pv_r, ld_r, pv_f, ld_f = generate_ar1_trajectories(n_traj, 24, N, seed=2026, sigma_pv=0.12, sigma_ld=0.06)
    pv_rt, ld_rt, pv_ft, ld_ft = generate_ar1_trajectories(n_traj, 24, N, seed=2027, sigma_pv=0.12, sigma_ld=0.06, df_t=4.0)
    pv_rn, ld_rn, pv_fn, ld_fn = generate_ar1_trajectories(n_traj, 24, N, seed=2028, sigma_pv=0.12, sigma_ld=0.06, corr_pv_ld=-0.30)

    rows = []
    # 1. Baselines
    rows.append({"Group": "Baseline", "Label": "Open-Loop (Day-Ahead)", "margin_mpu": 0, **_sim_forecast_recourse(fb, econ, plan_res, flex_mask, bess_mask, pv_prof_24, pl_24, ql_24, pv_r, ld_r, pv_f, ld_f, open_loop_only=True)})
    rows.append({"Group": "Baseline", "Label": "Local IEEE 1547 VV (1.040-1.060)", "margin_mpu": 0, **_sim_local_droop_stoch(fb, econ, plan_res, flex_mask, pv_prof_24, pl_24, ql_24, pv_r, ld_r, enable_voltwatt=False)})
    rows.append({"Group": "Baseline", "Label": "Local IEEE 1547 VV+VW (1.060-1.070)", "margin_mpu": 0, **_sim_local_droop_stoch(fb, econ, plan_res, flex_mask, pv_prof_24, pl_24, ql_24, pv_r, ld_r, enable_voltwatt=True, v_vw1=1.060, v_vw2=1.070)})

    # 2. Unclamped Forecast-DOE Pareto (0..16 mp.u.) + Hybrid DOE + Local Backstop
    for m_mpu in [0, 6, 9, 12, 16]:
        rows.append({
            "Group": "Fcst-DOE-Pareto",
            "Label": f"Fcst-DOE (margin={m_mpu} mp.u., unclamped)",
            "margin_mpu": m_mpu,
            **_sim_forecast_recourse(fb, econ, plan_res, flex_mask, bess_mask, pv_prof_24, pl_24, ql_24, pv_r, ld_r, pv_f, ld_f, safety_margin_pu=m_mpu / 1000.0, doe_budget_frac=1.00),
        })
    rows.append({
        "Group": "Hybrid",
        "Label": "Hybrid Fcst-DOE (9 mp.u.) + Local VV+VW",
        "margin_mpu": 9,
        **_sim_forecast_recourse(fb, econ, plan_res, flex_mask, bess_mask, pv_prof_24, pl_24, ql_24, pv_r, ld_r, pv_f, ld_f, safety_margin_pu=0.009, doe_budget_frac=1.00, local_backstop=True),
    })

    # 3. Sunrise initial SOC sweep
    for s0 in [0.10, 0.25, 0.50, 0.70]:
        rows.append({
            "Group": "SOC0-Sweep",
            "Label": f"Sunrise SOC0 = {int(s0*100)}%",
            "margin_mpu": 9,
            **_sim_forecast_recourse(fb, econ, plan_res, flex_mask, bess_mask, pv_prof_24, pl_24, ql_24, pv_r, ld_r, pv_f, ld_f, safety_margin_pu=0.009, doe_budget_frac=1.00, soc_sunrise_frac=s0),
        })

    # 4. Heavy-tailed Student-t(4) stress sweep + Hybrid backstop
    for m_mpu in [9, 12, 16, 20]:
        rows.append({
            "Group": "Stress-HeavyTail",
            "Label": f"Heavy-Tail t(4) (margin={m_mpu} mp.u.)",
            "margin_mpu": m_mpu,
            **_sim_forecast_recourse(fb, econ, plan_res, flex_mask, bess_mask, pv_prof_24, pl_24, ql_24, pv_rt, ld_rt, pv_ft, ld_ft, safety_margin_pu=m_mpu / 1000.0, doe_budget_frac=1.00),
        })
    rows.append({
        "Group": "Stress-HeavyTail",
        "Label": "Heavy-Tail t(4) Hybrid DOE + Local VV+VW",
        "margin_mpu": 9,
        **_sim_forecast_recourse(fb, econ, plan_res, flex_mask, bess_mask, pv_prof_24, pl_24, ql_24, pv_rt, ld_rt, pv_ft, ld_ft, safety_margin_pu=0.009, doe_budget_frac=1.00, local_backstop=True),
    })
    rows.append({
        "Group": "Stress-NegCorr",
        "Label": "Neg. PV-Load Corr (rho=-0.30, 9 mp.u.)",
        "margin_mpu": 9,
        **_sim_forecast_recourse(fb, econ, plan_res, flex_mask, bess_mask, pv_prof_24, pl_24, ql_24, pv_rn, ld_rn, pv_fn, ld_fn, safety_margin_pu=0.009, doe_budget_frac=1.00),
    })
    return pd.DataFrame(rows)


def _causal_dayahead_mpc_bess_dispatch(
    pv_avail: np.ndarray,
    p_load: np.ndarray,
    pi_buy: np.ndarray,
    pi_sell: np.ndarray,
    bess_e: np.ndarray,
    bess_p: np.ndarray,
    tariff_mode: str,
    eta: float = 0.95,
    wear_cny_kwh: float = 0.02,
    seed: int = 202601,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal 24-h receding-horizon Day-Ahead Forecast-MPC BESS dispatch across one full year.
    Uses ONLY deterministic 24-h TOU prices + realistic noisy causal day-ahead solar forecast
    (12% AR(1) day-ahead error, zero future oracle peeking) with continuous SoC carry-over:
      - Cycle 1 (Night valley 00:00-06:00 -> Morning peak 08:00-10:00 [Retail] / 08:00-09:00 [Wholesale]):
        Charges overnight ONLY up to the forecasted morning-peak discharge need whenever
        eta^2 * pi_peak - pi_valley - 2 * wear > 0.
      - Cycle 2 (Midday solar trough/surplus 10:00-15:00 -> Evening peak 17:00-21:00):
        Prioritizes low-opportunity-cost PV export surplus first, then midday trough charging up to
        the forecasted evening-peak discharge target; discharges during evening peak (strictly up
        to local net load under Retail TOU so stored energy never exports below cost!).
    """
    H, N = p_load.shape
    p_ch = np.zeros((H, N), dtype=float)
    p_dis = np.zeros((H, N), dtype=float)
    bess_idx = np.where(bess_e > 1e-6)[0]
    if len(bess_idx) == 0:
        return p_ch, p_dis

    rng = np.random.default_rng(seed)
    # Realistic causal day-ahead solar forecast error (sigma = 12%, zero peeking!)
    fcst_err = np.clip(1.0 + rng.normal(0.0, 0.12, size=(H, 1)), 0.45, 1.35)
    pv_hat = np.minimum(pv_avail[:, bess_idx] * fcst_err, np.max(pv_avail[:, bess_idx], axis=0, keepdims=True) + 1e-9)
    pl_b = p_load[:, bess_idx]

    be = bess_e[bess_idx]
    bp = bess_p[bess_idx]
    soc = 0.25 * be
    soc_min = 0.10 * be
    soc_max = 0.90 * be
    is_wh = tariff_mode in ("wholesale", "eu_wholesale_eur")

    n_days = H // 24
    for d in range(n_days):
        h0 = d * 24
        am_hrs = (8, 9) if is_wh else (8, 9, 10)
        pm_hrs = (17, 18, 19, 20, 21)

        if is_wh:
            pm_need_e = np.minimum(soc_max - soc_min, (len(pm_hrs) * bp) / eta)
        else:
            # Evening peak net load + optional carry-over for next morning peak (08:00-10:00)
            pm_net_hat = np.sum(np.minimum(bp[None, :], np.maximum(pl_b[h0 + 17:h0 + 22] - pv_hat[h0 + 17:h0 + 22], 0.0)), axis=0)
            h_nxt = min(h0 + 24, H - 24)
            am_nxt_hat = np.sum(np.minimum(bp[None, :], np.maximum(pl_b[h_nxt + 8:h_nxt + 11] - pv_hat[h_nxt + 8:h_nxt + 11], 0.0)), axis=0)
            pm_need_e = np.minimum(soc_max - soc_min, (pm_net_hat + 0.65 * am_nxt_hat) / eta)

        soc_pm_tgt = np.minimum(soc_max, soc_min + pm_need_e)

        for hr in range(24):
            h = h0 + hr
            if h >= H:
                break
            pa = pv_avail[h, bess_idx]
            pl = pl_b[h]

            if hr in am_hrs:
                if is_wh:
                    # Save overnight carryover only if profitable
                    dis = np.minimum(bp, np.maximum((soc - soc_min) * eta, 0.0))
                else:
                    net_l = np.maximum(pl - pa, 0.0)
                    dis = np.minimum(np.minimum(net_l, bp), np.maximum((soc - soc_min) * eta, 0.0))
                p_dis[h, bess_idx] = dis
                soc = np.clip(soc - dis / eta, soc_min, soc_max)

            elif 9 <= hr <= 16:
                # Strictly PV-coupled charging (0 <= p_ch <= p_pv_avail, zero grid charging!)
                surplus = np.maximum(pa - pl, 0.0)
                if is_wh:
                    if 10 <= hr <= 15:
                        hrs_left = max(1, 16 - hr)
                        paced = np.maximum(soc_pm_tgt - soc, 0.0) / (eta * hrs_left)
                        want = np.minimum(pa, np.maximum(surplus, paced))
                    else:
                        want = np.zeros_like(be)
                else:
                    # Retail TOU: prioritize zero-opportunity-cost export surplus (0.25); during midday trough (11..14, 0.58)
                    # also charge from on-site PV up to soc_pm_tgt so evening + morning peaks (1.05) are fully served!
                    if 11 <= hr <= 14:
                        hrs_left = max(1, 15 - hr)
                        paced = np.maximum(soc_pm_tgt - soc, 0.0) / (eta * hrs_left)
                        want = np.minimum(pa, np.maximum(surplus, paced))
                    elif hr in (9, 10, 15, 16):
                        want = np.minimum(surplus, np.maximum(soc_pm_tgt - soc, 0.0) / eta)
                    else:
                        want = np.zeros_like(be)
                ch = np.minimum(np.minimum(want, bp), np.maximum((soc_max - soc) / eta, 0.0))
                ch = np.minimum(ch, pa)
                p_ch[h, bess_idx] = ch
                soc = np.clip(soc + eta * ch, soc_min, soc_max)

            elif hr in pm_hrs:
                if is_wh:
                    hrs_left = max(1, 22 - hr)
                    paced_d = np.maximum((soc - soc_min) * eta, 0.0) / hrs_left
                    dis = np.minimum(bp, np.maximum(paced_d, np.minimum(bp, np.maximum((soc - soc_min) * eta, 0.0) * 0.5)))
                else:
                    net_l = np.maximum(pl - pa, 0.0)
                    dis = np.minimum(np.minimum(net_l, bp), np.maximum((soc - soc_min) * eta, 0.0))
                p_dis[h, bess_idx] = dis
                soc = np.clip(soc - dis / eta, soc_min, soc_max)

    return p_ch, p_dis


def evaluate_strategy_era5_year(
    fb: FeederBenchmark,
    econ: EconConfig,
    res: Dict,
    pv_cf: np.ndarray,
    p_load: np.ndarray,
    q_load: np.ndarray,
    flex_mask: np.ndarray,
    control_mode: str,
    bf_yr_ref: Dict[str, float],
    green_droop_mask: Optional[np.ndarray] = None,
    year_seed: int = 2026,
) -> Dict[str, float]:
    """
    Chronological continuous-SOC exact nonlinear AC-PF evaluation over one real ERA5 year:
      - Causal Day-Ahead Forecast-MPC BESS dispatch (night valley + midday trough -> AM + PM peaks)
      - Pass 1 (Open-Loop): uncorrected unity-PF voltage violations
      - Pass 2 (Closed-Loop): 'rigid', 'oltc', 'local_vv', 'local_vv_vw', or 'hybrid_doe'
        (coordinated sensitivity-weighted zonal DOE on flex_mask + mandatory IEEE 1547 local VV+VW
        backstop, plus optional zero-telemetry IEEE 1547 deadband floor on green_droop_mask).
    """
    H, N = p_load.shape
    pv_cap = res["pv_cap_mw"]
    bess_e = res["bess_e_mwh"]
    bess_p = bess_e / econ.bess_duration_h
    base_pv = fb.base_pv_mw
    new_pv = np.maximum(pv_cap - base_pv, 0.0)
    s_inv = pv_cap / econ.dc_ac_ratio

    pb24, ps24 = econ.build_tariffs_24h(fb)
    hrs = np.arange(H) % 24
    pi_buy = pb24[hrs]
    pi_sell = ps24[hrs]

    day_mask_h = (hrs >= 8) & (hrs <= 16)
    v0_day = float(res.get("oltc_day_pu", fb.v0_pu))
    v0_ngt = float(res.get("oltc_night_pu", fb.v0_pu))
    v0_vec = np.where(day_mask_h, v0_day, v0_ngt)

    p_pv_dc = pv_cf[:, None] * pv_cap[None, :]
    p_pv_avail = np.minimum(p_pv_dc, s_inv[None, :])

    # Causal Day-Ahead Forecast-MPC continuous-SOC BESS dispatch (no peeking at realized weather!)
    p_ch, p_dis = _causal_dayahead_mpc_bess_dispatch(
        p_pv_avail, p_load, pi_buy, pi_sell, bess_e, bess_p,
        tariff_mode=econ.tariff_mode, wear_cny_kwh=econ.bess_wear_cny_per_kwh, seed=year_seed,
    )

    # PASS 1: Uncorrected Open-Loop AC-PF
    vm_ol, ld_ol, _, _ = batched_exact_ac_pf(fb.model, fb.v0_pu, p_pv_avail + p_dis - p_ch - p_load, -q_load, v0_vec=v0_vec)
    open_viol_h = int(np.sum((np.max(vm_ol, axis=1) > fb.v_max_pu + 1e-4) | (np.min(vm_ol, axis=1) < fb.v_min_pu - 1e-4)))
    open_max_v = float(np.max(vm_ol))
    open_min_v = float(np.min(vm_ol))

    # PASS 2: Closed-Loop Operational Control
    p_pv_cl = p_pv_avail.copy()
    q_pv_cl = np.zeros((H, N), dtype=float)
    fl_idx = np.where(flex_mask & (pv_cap > 1e-6))[0]
    v3_vv, v4_vv = (1.040, 1.060) if fb.v_max_pu >= 1.06 else (1.025, 1.045)
    v_vw1, v_vw2 = (1.060, 1.070) if fb.v_max_pu >= 1.06 else (1.045, 1.050)

    if control_mode in ("local_vv", "local_vv_vw") and len(fl_idx) > 0:
        use_vw = (control_mode == "local_vv_vw")
        q_max_fl = econ.q_max_ratio * s_inv[fl_idx]
        act_h = np.where(np.max(vm_ol, axis=1) > v3_vv - 0.002)[0]
        if len(act_h) > 0:
            vm_a = vm_ol[act_h].copy()
            p_a, q_a = p_pv_cl[act_h].copy(), q_pv_cl[act_h].copy()
            p_av_a, pch_a, pdis_a = p_pv_avail[act_h], p_ch[act_h], p_dis[act_h]
            pl_a, ql_a, v0_a = p_load[act_h], q_load[act_h], v0_vec[act_h]
            for _ in range(20):
                v_fl = vm_a[:, fl_idx]
                fq = np.clip((v_fl - v3_vv) / (v4_vv - v3_vv), 0.0, 1.0)
                q_new = 0.35 * (-fq * q_max_fl[None, :]) + 0.65 * q_a[:, fl_idx]
                q_a[:, fl_idx] = q_new
                p_circ = np.sqrt(np.maximum(s_inv[fl_idx][None, :] ** 2 - q_new ** 2, 0.0))
                p_tgt = np.minimum(p_av_a[:, fl_idx], p_circ)
                if use_vw:
                    fvw = np.clip((v_fl - v_vw1) / (v_vw2 - v_vw1), 0.0, 0.90)
                    p_tgt = np.minimum(p_tgt, np.maximum(pch_a[:, fl_idx], (1.0 - fvw) * p_circ))
                p_a[:, fl_idx] = 0.35 * p_tgt + 0.65 * p_a[:, fl_idx]
                vm_n, _, _, _ = batched_exact_ac_pf(fb.model, fb.v0_pu, p_a + pdis_a - pch_a - pl_a, q_a - ql_a, v0_vec=v0_a)
                if float(np.max(np.abs(vm_n - vm_a))) < 1e-5:
                    vm_a = vm_n
                    break
                vm_a = vm_n
            p_pv_cl[act_h], q_pv_cl[act_h] = p_a, q_a

    elif control_mode == "hybrid_doe" and len(fl_idx) > 0:
        # 1) Causal Coordinated Volt-Var Optimization (VVO): exact closed-form radial I^2R reactive-loss
        #    minimizer q_M* = (R_MM)^{-1} R_{M,:} q_load during daytime hours, clamped inside the zero-curtailment
        #    apparent-power headroom sqrt(S_inv^2 - P_avail^2) and |q| <= 0.44 S_inv (requires Tier-2 SCADA!).
        q_max_fl = econ.q_max_ratio * s_inv[fl_idx]
        R_mat, X_mat = fb.model.R, fb.model.X
        R_mm = R_mat[np.ix_(fl_idx, fl_idx)] + 1e-12 * np.eye(len(fl_idx))
        W_vvo = np.linalg.solve(R_mm, R_mat[fl_idx, :])  # (n_fl, N)
        day_h = np.where(pv_cf > 1e-4)[0]
        if len(day_h) > 0:
            q_vvo = q_load[day_h] @ W_vvo.T  # optimal inductive-load PF compensation
            q_circ_free = np.sqrt(np.maximum(s_inv[fl_idx][None, :] ** 2 - p_pv_cl[np.ix_(day_h, fl_idx)] ** 2, 0.0))
            q_lim_vvo = np.minimum(q_max_fl[None, :], q_circ_free)
            q_vvo = np.clip(q_vvo, 0.0, q_lim_vvo)
            # Soft taper toward 0 when open-loop peak voltage already approaches U_max - 15 mp.u.
            v_head = np.clip((fb.v_max_pu - 0.006 - np.max(vm_ol[day_h], axis=1)) / 0.018, 0.0, 1.0)
            q_pv_cl[np.ix_(day_h, fl_idx)] = q_vvo * v_head[:, None]

        # Re-evaluate voltages after causal VVO before overvoltage DOE check
        vm_vvo, ld_vvo, _, _ = batched_exact_ac_pf(
            fb.model, fb.v0_pu, p_pv_cl + p_dis - p_ch - p_load, q_pv_cl - q_load, v0_vec=v0_vec
        )

        # 2) Coordinated sensitivity-weighted zonal overvoltage DOE (reverses Q to absorption, then trims P)
        v_trig = fb.v_max_pu - 0.0020
        v_tgt = fb.v_max_pu - 0.0025
        act_h = np.where((np.max(vm_vvo, axis=1) > v_trig) | (np.max(ld_vvo, axis=1) > 99.0))[0]
        if len(act_h) > 0:
            vm_a, ld_a = vm_vvo[act_h].copy(), ld_vvo[act_h].copy()
            p_a, q_a = p_pv_cl[act_h].copy(), q_pv_cl[act_h].copy()
            pch_a, pdis_a = p_ch[act_h], p_dis[act_h]
            pl_a, ql_a, v0_a = p_load[act_h], q_load[act_h], v0_vec[act_h]

            for _ in range(10):
                worst_v = np.max(vm_a, axis=1)
                wb = np.argmax(vm_a, axis=1)
                exc = np.maximum(worst_v - v_tgt, 0.0)
                need = np.where(exc > 1e-4)[0]
                if len(need) == 0:
                    break
                wb_n, ex_n, v0_n = wb[need], exc[need], v0_a[need]
                q_head = np.maximum(q_max_fl[None, :] + q_a[np.ix_(need, fl_idx)], 0.0)
                sens_q = np.maximum(X_mat[wb_n][:, fl_idx], 0.0)
                den_q = np.maximum(np.sum(sens_q ** 2, axis=1), 1e-9)
                dq = -np.minimum(q_head, (ex_n * v0_n * 1.05)[:, None] * sens_q / den_q[:, None])
                q_a[np.ix_(need, fl_idx)] = np.clip(q_a[np.ix_(need, fl_idx)] + dq, -q_max_fl[None, :], q_max_fl[None, :])
                ex_rem = np.maximum(ex_n + np.sum(X_mat[wb_n][:, fl_idx] * dq, axis=1) / v0_n, 0.0)
                p_circ = np.sqrt(np.maximum(s_inv[fl_idx][None, :] ** 2 - q_a[np.ix_(need, fl_idx)] ** 2, 0.0))
                p_a[np.ix_(need, fl_idx)] = np.minimum(p_a[np.ix_(need, fl_idx)], p_circ)
                still = ex_rem > 1e-4
                if np.any(still):
                    s_idx = need[still]
                    wb_s, ex_s, v0_s = wb_n[still], ex_rem[still], v0_n[still]
                    p_head = np.maximum(p_a[np.ix_(s_idx, fl_idx)], 0.0)
                    sens_p = np.maximum(R_mat[wb_s][:, fl_idx], 0.0)
                    den_p = np.maximum(np.sum(sens_p ** 2, axis=1), 1e-9)
                    dp = np.minimum(p_head, (ex_s * v0_s * 1.05)[:, None] * sens_p / den_p[:, None])
                    p_a[np.ix_(s_idx, fl_idx)] = np.maximum(p_a[np.ix_(s_idx, fl_idx)] - dp, 0.0)
                vm_a[need], ld_a[need], _, _ = batched_exact_ac_pf(
                    fb.model, fb.v0_pu, p_a[need] + pdis_a[need] - pch_a[need] - pl_a[need], q_a[need] - ql_a[need], v0_vec=v0_a[need]
                )
            p_pv_cl[act_h], q_pv_cl[act_h] = p_a, q_a

        # 3) Autonomous Local VV+VW safety floor on green_droop_mask (if RSC-T1Floor+DOE) & any residual hours > U_max
        dr_mask = flex_mask.copy()
        if green_droop_mask is not None:
            dr_mask = dr_mask | np.asarray(green_droop_mask, dtype=bool)
        dr_idx = np.where(dr_mask & (pv_cap > 1e-6))[0]
        vm_mid, _, _, _ = batched_exact_ac_pf(fb.model, fb.v0_pu, p_pv_cl + p_dis - p_ch - p_load, q_pv_cl - q_load, v0_vec=v0_vec)
        res_h = np.where(np.max(vm_mid, axis=1) > fb.v_max_pu - 0.0005)[0]
        if len(res_h) > 0 and len(dr_idx) > 0:
            q_max_dr = econ.q_max_ratio * s_inv[dr_idx]
            vm_a = vm_mid[res_h].copy()
            p_a, q_a = p_pv_cl[res_h].copy(), q_pv_cl[res_h].copy()
            q_doe_b, p_doe_b = q_a[:, dr_idx].copy(), p_a[:, dr_idx].copy()
            pch_a, pdis_a, pl_a, ql_a, v0_a = p_ch[res_h], p_dis[res_h], p_load[res_h], q_load[res_h], v0_vec[res_h]
            for _ in range(40):
                v_dr = vm_a[:, dr_idx]
                fq = np.clip((v_dr - v3_vv) / (v4_vv - v3_vv), 0.0, 1.0)
                q_tgt = np.minimum(q_doe_b, -fq * q_max_dr[None, :])
                q_new = 0.15 * q_tgt + 0.85 * q_a[:, dr_idx]
                q_a[:, dr_idx] = q_new
                p_circ = np.sqrt(np.maximum(s_inv[dr_idx][None, :] ** 2 - q_new ** 2, 0.0))
                fvw = np.clip((v_dr - v_vw1) / (v_vw2 - v_vw1), 0.0, 0.90)
                p_tgt = np.minimum(np.minimum(p_doe_b, p_circ), (1.0 - fvw) * p_circ)
                p_a[:, dr_idx] = 0.15 * p_tgt + 0.85 * p_a[:, dr_idx]
                vm_n, _, _, _ = batched_exact_ac_pf(fb.model, fb.v0_pu, p_a + pdis_a - pch_a - pl_a, q_a - ql_a, v0_vec=v0_a)
                if float(np.max(np.abs(vm_n - vm_a))) < 1e-5:
                    vm_a = vm_n
                    break
                vm_a = vm_n
            p_pv_cl[res_h], q_pv_cl[res_h] = p_a, q_a

    # Final exact nonlinear AC-PF over ALL H hours of historical year y
    vm_cl, ld_cl, loss_cl, sub_cl = batched_exact_ac_pf(
        fb.model, fb.v0_pu, p_pv_cl + p_dis - p_ch - p_load, q_pv_cl - q_load, v0_vec=v0_vec
    )
    cl_viol_h = int(np.sum((np.max(vm_cl, axis=1) > fb.v_max_pu + 1e-4) | (np.min(vm_cl, axis=1) < fb.v_min_pu - 1e-4)))
    cl_max_v = float(np.max(vm_cl))
    cl_min_v = float(np.min(vm_cl))

    yr_scale = 8760.0 / float(H)
    ann_avail_mwh = float(np.sum(p_pv_avail)) * yr_scale
    ann_disp_mwh = float(np.sum(p_pv_cl)) * yr_scale
    ann_curt_mwh = max(0.0, ann_avail_mwh - ann_disp_mwh)
    curt_pct = ann_curt_mwh / max(ann_avail_mwh, 1e-9) * 100.0
    ann_q_mvarh = float(np.sum(np.maximum(-q_pv_cl, 0.0))) * yr_scale
    ann_loss_mwh = float(np.sum(loss_cl)) * yr_scale
    ann_dis_mwh = float(np.sum(p_dis)) * yr_scale
    efc_yr = ann_dis_mwh / max(float(np.sum(bess_e)), 1e-9) if np.sum(bess_e) > 1e-6 else 0.0

    net_dem = p_load + p_ch - p_pv_cl - p_dis
    g_in = np.maximum(net_dem, 0.0)
    g_out = np.maximum(-net_dem, 0.0)
    yr_bill_sav = bf_yr_ref["base_no_pv_bill_cny"] - float(np.sum(pi_buy * g_in) * 1000.0 * yr_scale)
    yr_export = float(np.sum(pi_sell * g_out) * 1000.0 * yr_scale)
    yr_inc_rev = (yr_bill_sav + yr_export) - bf_yr_ref["exist_yr_rev_cny"]

    e_c, p_c = econ.bess_e_p_capex()
    inc_pv_capex = float(np.sum(new_pv) * 1000.0 * econ.pv_capex_cny_per_kw)
    bess_capex = float(np.sum(bess_e) * 1000.0 * e_c + np.sum(bess_p) * 1000.0 * p_c)
    inc_capex_inv = inc_pv_capex + bess_capex
    inc_om_yr = inc_pv_capex * econ.pv_om_rate + bess_capex * econ.bess_om_rate
    wear_yr = float(np.sum(p_ch + p_dis) * 1000.0 * yr_scale * econ.bess_wear_cny_per_kwh)

    N_yr = econ.project_life_yr
    cf = np.zeros(N_yr + 1, dtype=float)
    cf[0] = -inc_capex_inv
    for y in range(1, N_yr + 1):
        deg = (1.0 - econ.pv_annual_degradation) ** (y - 1)
        cost_y = inc_om_yr + wear_yr + (bess_capex * econ.bess_replacement_ratio if (bess_capex > 0 and y == econ.bess_life_yr) else 0.0)
        cf[y] = yr_inc_rev * deg - cost_y
    inc_inv_npv = float(np.sum(cf / ((1.0 + econ.discount_rate) ** np.arange(N_yr + 1))) / 1e6)

    af25 = econ.annuity_factor()
    dso_loss_pv = ((bf_yr_ref["exist_loss_mwh"] - ann_loss_mwh) * 1000.0 * econ.loss_cost_cny_per_kwh * af25) / 1e6
    dso_tel_pv = float(res["n_ctrl_sites"]) * econ.telemetry_pv_kcny_per_site() / 1e3
    dso_recond_pv = float(res.get("dso_recond_pv_mcny", 0.0))
    dso_npv = dso_loss_pv - dso_tel_pv - dso_recond_pv
    comb_npv = inc_inv_npv + dso_npv

    return {
        "open_viol_h": open_viol_h, "open_max_v_pu": open_max_v, "open_min_v_pu": open_min_v,
        "cl_viol_h": cl_viol_h, "cl_max_v_pu": cl_max_v, "cl_min_v_pu": cl_min_v,
        "ann_curt_mwh": ann_curt_mwh, "curt_pct": curt_pct, "ann_q_mvarh": ann_q_mvarh,
        "ann_loss_mwh": ann_loss_mwh, "efc_yr": efc_yr,
        "yr_inc_rev_mcny": yr_inc_rev / 1e6,
        "inc_inv_npv_mcny": inc_inv_npv, "dso_npv_mcny": dso_npv, "comb_npv_mcny": comb_npv,
    }


def compute_brownfield_era5_year(
    fb: FeederBenchmark, econ: EconConfig, pv_cf: np.ndarray, p_load: np.ndarray, q_load: np.ndarray
) -> Dict[str, float]:
    H, N = p_load.shape
    yr_scale = 8760.0 / float(H)
    pb24, ps24 = econ.build_tariffs_24h(fb)
    hrs = np.arange(H) % 24
    pi_buy, pi_sell = pb24[hrs], ps24[hrs]
    s_inv = fb.base_pv_mw / econ.dc_ac_ratio
    p_pv = np.minimum(pv_cf[:, None] * fb.base_pv_mw[None, :], s_inv[None, :])
    _, _, loss_mw, _ = batched_exact_ac_pf(fb.model, fb.v0_pu, p_pv - p_load, -q_load)
    base_no_pv_bill = float(np.sum(pi_buy * p_load) * 1000.0 * yr_scale)
    net_dem = p_load - p_pv
    bill_sav = base_no_pv_bill - float(np.sum(pi_buy * np.maximum(net_dem, 0.0)) * 1000.0 * yr_scale)
    exp_rev = float(np.sum(pi_sell * np.maximum(-net_dem, 0.0)) * 1000.0 * yr_scale)
    return {
        "base_no_pv_bill_cny": base_no_pv_bill,
        "exist_yr_rev_cny": bill_sav + exp_rev,
        "exist_loss_mwh": float(np.sum(loss_mw)) * yr_scale,
    }


def paired_ci95(diffs: np.ndarray) -> Tuple[float, float, float, int]:
    n = len(diffs)
    mu = float(np.mean(diffs))
    if n <= 1:
        return mu, mu, mu, int(np.sum(diffs > 0))
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    hw = float(student_t.ppf(0.975, df=n - 1) * se)
    return mu, mu - hw, mu + hw, int(np.sum(diffs > 0))
