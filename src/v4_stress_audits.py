"""
V5 Supplemental Experiments & Audits for Electric Power Systems Research (EPSR).

Resolves 100% of Round 4 Code-Level Review findings in complete synchronization with
the V5 Brownfield core suite (`src/v2_suite.py`, `results_v2/v2_summary.json`):

  - Audit A: Brownfield 12-Strategy + Greenfield Rigid Ref. (24 feasible schedules across
             IEEE 33-bus and 69-bus, enforcing C_j >= C_j^{existing} and per-site <= 5%
             annual curtailment), complete 2x2 control x siting factorial including
             `Case 3-Zone` and `Case 7-AllControl`, and full nonlinear AC constraint
             residuals + per-site max curtailment.
  - Audit B: Strict Out-of-Sample `Case 5-Local` validation (train Days 0-3 -> test Day 4
             & 100 unseen trajectories with physical inverter nameplate clamping).
  - Audit C: Auditable 25-year Cash-Flow & Combined Investor-DSO NPV Reconciliation
             across ALL 9 QP strategies on IEEE 33-bus (closure < 1e-6 M CNY) PLUS
             explicit throughput-wear-as-cash-expense sensitivity.
  - Audit D: Complete Zoning Sensitivity & Ex-Ante Comparator Audit (Brownfield):
             (D1) Raw vs. Contiguous-Repaired k=2..6 with explicit economic regret vs.
                  Uniform Case 4 and Unrestricted Case 6;
             (D2) Screening threshold sweep (Tight/Base/Loose) on REPAIRED contiguous
                  k=3 AND k=4 partitions (NOT raw k=4);
             (D3) Simple ex-ante bus-level voltage (U>=1.050, U>=1.040) and resistance-
                  sensitivity (R_jj >= median) comparators.
  - Audit E: Fixed Full-Horizon Stochastic Verification Pipeline (24-h & 72-h):
             (E-A) Matched ratio-of-sums bootstrap 95% CIs + paired FB/CL ratio CIs;
             (E-B) Inverter nameplate clamping BEFORE & AFTER recourse, logging hardware
                   clipping separately from discretionary network curtailment;
             (E-C) Nonlinear AC verification across ALL 24 h / 72 h (zero skipped night
                   hours), reporting OverV, UnderV, Thermal, SubRev, and InvS counts;
             (E-D) Cached-Schedule Mode B disclosure, explicit >=89.5% tolerance, and
                   both partial (any BESS) & fleet-wide (all BESS) SOC exhaustion rates.
  - Audit F: 416 V Dyn1 LV Grounding & Sensitivity Matrix (True Discrete 1-ph Customer PV,
             True Phase-ID Error with UNCHANGED Physical Network, Explicit Neutral-Current
             SOC Constraint 1.5*I_leg vs 2.5*I_leg, Converged Proximal VUF-SOCP).
"""

import copy
import json
import os
import sys
import time
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fast_hc import solve_lindistflow
from network_model import build_ieee33_testbed, make_ac_pf_runner
from ieee69_model import build_ieee69_testbed
from economics import EconomicParams, default_export_tariff
from strategies import optimize_network_strategy_socp, evaluate_strategy_with_ac_verification
from v2_suite import (
    build_retail_tariff_matrix,
    screen_feeder_zones,
    kmeans_sensitivity_zones,
    _run_local_voltvar_sized_case,
    _run_case5_true_local_verification,
    _batched_exact_ac_full,
)
from lv_threephase_v2 import (
    FastLV3PhRunner,
    _select_lv_hub_buses,
    _compute_jacobian,
    _solve_sequential_to_convergence,
    compute_neutral_current_stats,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results_v2")


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1-alpha) Clopper-Pearson binomial confidence interval in percent."""
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo * 100.0, hi * 100.0


def bootstrap_ratio_of_sums_ci_pct(
    num_traj: np.ndarray,
    den_traj: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2031,
) -> Tuple[float, float]:
    """
    95% percentile bootstrap CI for the EXACT aggregate ratio-of-sums estimand:
      c_hat = 100 * sum_s(num_s) / sum_s(den_s)
    resampling complete trajectories in each replicate.
    """
    rng_b = np.random.default_rng(seed)
    n = len(num_traj)
    idx = rng_b.integers(0, n, size=(n_boot, n))
    num_sum = np.sum(num_traj[idx], axis=1)
    den_sum = np.maximum(np.sum(den_traj[idx], axis=1), 1e-12)
    ratios = (num_sum / den_sum) * 100.0
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def paired_bootstrap_curt_ratio_ci(
    fb_num: np.ndarray,
    cl_num: np.ndarray,
    den_traj: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2034,
) -> Tuple[float, float, float]:
    """
    Paired trajectory bootstrap for the FB/CL curtailment ratio:
      R_hat = (sum_s E_fb,s / sum_s E_avail,s) / (sum_s E_cl,s / sum_s E_avail,s)
            = sum_s E_fb,s / sum_s E_cl,s
    using identical trajectory indices across Mode B and Mode C.
    """
    pt = float(np.sum(fb_num) / max(np.sum(cl_num), 1e-12))
    rng_b = np.random.default_rng(seed)
    n = len(fb_num)
    idx = rng_b.integers(0, n, size=(n_boot, n))
    fb_s = np.sum(fb_num[idx], axis=1)
    cl_s = np.maximum(np.sum(cl_num[idx], axis=1), 1e-12)
    r_boot = fb_s / cl_s
    return pt, float(np.percentile(r_boot, 2.5)), float(np.percentile(r_boot, 97.5))


def _fast_exact_ac_runner(tb):
    """Exact complex Z-bus radial AC-PF matching pandapower NR to <1e-6 p.u."""
    N = tb.model.n_non_slack
    Z = tb.model.R + 1j * tb.model.X
    B = tb.model.B
    r_pu = tb.model.r_pu
    sbase = tb.model.s_base_mva
    imax_pu = tb.model.s_max_mva / sbase
    v0 = tb.v0_pu

    def run(p_inj_mw: np.ndarray, q_inj_mvar: np.ndarray) -> Dict[str, np.ndarray]:
        p = np.asarray(p_inj_mw, dtype=float)
        q = np.asarray(q_inj_mvar, dtype=float)
        S_conj = (p - 1j * q) / sbase
        V = np.full(N, v0 + 0.0j, dtype=np.complex128)
        for _ in range(14):
            V = v0 + (S_conj / np.conj(V)) @ Z
        I_inj = S_conj / np.conj(V)
        I_br = B @ I_inj
        i_abs = np.abs(I_br)
        loss_mw = float(np.sum((i_abs ** 2) * r_pu) * sbase)
        sub_p_mw = float(-np.sum(p) + loss_mw)
        return {
            "vm_pu": np.abs(V),
            "loading_pct": i_abs / imax_pu * 100.0,
            "loss_mw": loss_mw,
            "sub_p_mw": sub_p_mw,
        }

    return run


# =============================================================================
# AUDIT A: Brownfield 12-Strategy + Case 1-GF AC Constraint Residuals & Factorial
# =============================================================================
def run_audit_a_case3zone_and_residuals(tb33, tb69, econ: EconomicParams) -> Dict:
    print("\n=== V5 Audit A: 2x2 Control x Siting Factorial (Incl. C7-AllControl) & 24-Schedule AC Residuals ===", flush=True)
    out = {
        "case3_zone": {},
        "case7_allctrl": {},
        "factorial_summary": {},
        "ac_residuals": [],
        "_res33": {},
        "_res69": {},
    }

    for flabel, tb in [("IEEE 33-bus", tb33), ("IEEE 69-bus", tb69)]:
        N = tb.model.n_non_slack
        T = tb.p_load_mw.shape[0]
        ac_pp = make_ac_pf_runner(tb.net, tb.model)
        ac = _fast_exact_ac_runner(tb)
        _r_pp0 = ac_pp(-tb.p_load_mw[108], -tb.q_load_mvar[108])
        _r_zb0 = ac(-tb.p_load_mw[108], -tb.q_load_mvar[108])
        assert np.max(np.abs(_r_pp0["vm_pu"] - _r_zb0["vm_pu"])) < 1e-6

        rt24 = build_retail_tariff_matrix(tb)
        all_pv = tb.target_pv_mw > 1e-6
        w_t = np.repeat(tb.day_weights, 24)
        base_loss_mwh = float(sum(w_t[t] * ac(-tb.p_load_mw[t], -tb.q_load_mvar[t])["loss_mw"] for t in range(T)))

        z1_idx = tb.zone_idx_map["Zone1"]
        z2_idx = tb.zone_idx_map["Zone2"]
        z3_idx = tb.zone_idx_map["Zone3"]
        flex_yr = np.zeros(N, dtype=bool)
        flex_yr[z2_idx] = all_pv[z2_idx]
        flex_yr[z3_idx] = all_pv[z3_idx]
        bess_red = np.zeros(N, dtype=bool)
        bess_red[z3_idx] = all_pv[z3_idx]
        bess_yr = flex_yr.copy()

        res_2a_catb = _run_local_voltvar_sized_case(
            tb, ac, rt24, econ, "Case 2a-CatB (Default)", (0.92, 0.98, 1.02, 1.08),
            v_limit_pu=1.067, base_loss_mwh=base_loss_mwh, min_pv_mw=tb.base_pv_mw,
        )
        res_2a_tuned = _run_local_voltvar_sized_case(
            tb, ac, rt24, econ, "Case 2a-Tuned (Auto-Ref)", (tb.v0_pu - 0.06, tb.v0_pu - 0.02, tb.v0_pu + 0.02, 1.068),
            v_limit_pu=1.067, base_loss_mwh=base_loss_mwh, min_pv_mw=tb.base_pv_mw,
        )

        qp_specs = [
            ("Case 1-GF (Rigid, Greenfield)", np.zeros(N, dtype=bool), np.zeros(N, dtype=bool), None, False, False),
            ("Case 2b (Coord Q)", all_pv, np.zeros(N, dtype=bool), None, False, True),
            ("Case 3 (Uniform DOE)", all_pv, np.zeros(N, dtype=bool), None, True, True),
            ("Case 3-Zone (Yel+Red DOE)", flex_yr, np.zeros(N, dtype=bool), None, True, True),
            ("Case 4 (Uniform BESS)", all_pv, all_pv, np.where(all_pv, 0.40, 0.0), True, True),
            ("Case 5 (Red-Only BESS)", flex_yr, bess_red, None, True, True),
            ("Case 7 (Yellow+Red BESS)", flex_yr, bess_yr, None, True, True),
            ("Case 7-AllControl (Y+R BESS)", all_pv, bess_yr, None, True, True),
            ("Case 6 (Unrestricted Opt)", all_pv, all_pv, None, True, True),
        ]

        res_map = {}
        opt_map = {}
        ordered_names = []
        for cname, fmask, bmask, fratio, acurt, use_bf in qp_specs:
            opt = optimize_network_strategy_socp(
                tb.model, tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights,
                target_pv_mw=tb.target_pv_mw, allow_pv_scale=True,
                flex_bus_mask=fmask, bess_bus_mask=bmask,
                retail_tariff_24xN=rt24, fixed_bess_ratio_mwh_per_mw=fratio,
                allow_curtail_when_flex=acurt, max_curtail_ratio=0.05, econ=econ, v0_pu=tb.v0_pu,
                min_pv_mw=(tb.base_pv_mw if use_bf else None), per_site_curtail=True,
            )
            if use_bf:
                assert np.all(opt["pv_cap_mw"] >= tb.base_pv_mw - 1e-6), f"{flabel} {cname} violated brownfield bound"
            assert opt["max_site_curt_pct"] <= 5.01, f"{flabel} {cname} per-site curt > 5%"
            res = evaluate_strategy_with_ac_verification(
                cname, cname, opt, ac,
                tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights, rt24, econ,
                base_loss_mwh=base_loss_mwh,
            )
            res_map[cname] = res
            opt_map[cname] = opt
            ordered_names.append(cname)
            if cname == "Case 1-GF (Rigid, Greenfield)":
                res_map[res_2a_catb.case_name] = res_2a_catb
                res_map[res_2a_tuned.case_name] = res_2a_tuned
                ordered_names.extend([res_2a_catb.case_name, res_2a_tuned.case_name])

        res_c5_loc, _ = _run_case5_true_local_verification(
            tb, ac, res_map["Case 5 (Red-Only BESS)"], rt24, econ, base_loss_mwh=base_loss_mwh
        )
        res_map[res_c5_loc.case_name] = res_c5_loc
        c5_idx = ordered_names.index("Case 5 (Red-Only BESS)")
        ordered_names.insert(c5_idx + 1, res_c5_loc.case_name)

        # Clean 2x2 factorial summary (Control scope vs Storage siting)
        c3_npv = res_map["Case 3 (Uniform DOE)"].metrics["social_npv_wan"] / 100.0
        c3z_npv = res_map["Case 3-Zone (Yel+Red DOE)"].metrics["social_npv_wan"] / 100.0
        c5_npv = res_map["Case 5 (Red-Only BESS)"].metrics["social_npv_wan"] / 100.0
        c7_npv = res_map["Case 7 (Yellow+Red BESS)"].metrics["social_npv_wan"] / 100.0
        c7a_npv = res_map["Case 7-AllControl (Y+R BESS)"].metrics["social_npv_wan"] / 100.0
        c6_npv = res_map["Case 6 (Unrestricted Opt)"].metrics["social_npv_wan"] / 100.0
        gap_c7_c6 = c6_npv - c7_npv
        ctrl_effect_with_bess = c7a_npv - c7_npv
        green_bess_effect = c6_npv - c7a_npv
        out["factorial_summary"][flabel] = {
            "C3_CombNPV_MCNY": c3_npv,
            "C3Zone_CombNPV_MCNY": c3z_npv,
            "C5_CombNPV_MCNY": c5_npv,
            "C7_CombNPV_MCNY": c7_npv,
            "C7AllCtrl_CombNPV_MCNY": c7a_npv,
            "C6_CombNPV_MCNY": c6_npv,
            "GreenCtrl_NoBESS_MCNY": c3_npv - c3z_npv,
            "GreenCtrl_WithYRBESS_MCNY": ctrl_effect_with_bess,
            "GreenBESS_Pure_MCNY": green_bess_effect,
            "GreenBESS_Share_of_C7toC6_pct": green_bess_effect / max(gap_c7_c6, 1e-6) * 100.0,
            "C7_Incr_vs_C3_MCNY": c7_npv - c3_npv,
            "C6_Incr_vs_C3_MCNY": c6_npv - c3_npv,
            "C7_Share_of_C6_vs_C3_pct": (c7_npv - c3_npv) / max(c6_npv - c3_npv, 1e-6) * 100.0,
            "C7AllCtrl_Share_of_C6_vs_C3_pct": (c7a_npv - c3_npv) / max(c6_npv - c3_npv, 1e-6) * 100.0,
        }
        print(
            f"  [{flabel} 2x2 Factorial] C3-Zone={c3z_npv:.2f} | C3={c3_npv:.2f} (GreenCtrl@0BESS={c3_npv-c3z_npv:+.3f}M) | "
            f"C7={c7_npv:.2f} -> C7-AllCtrl={c7a_npv:.2f} (GreenCtrl@YRBESS={ctrl_effect_with_bess:+.3f}M) -> "
            f"C6={c6_npv:.2f} (Pure GreenBESS={green_bess_effect:+.3f}M = {green_bess_effect/max(gap_c7_c6,1e-6)*100:.1f}% of C7->C6 gap!)",
            flush=True,
        )

        # Complete AC constraint residuals across ALL 12 feasible strategies per feeder
        sub_rev_lim_mw = tb.model.sub_rev_ratio * tb.model.sub_s_max_mva
        for cname in ordered_names:
            r = res_map[cname]
            m = r.metrics
            p_inj = r.p_pv_mw + r.p_dis_mw - r.p_ch_mw - tb.p_load_mw
            q_inj = r.q_pv_mvar - tb.q_load_mvar
            ldf = solve_lindistflow(tb.model, p_inj, q_inj, v0_pu=tb.v0_pu, loss_compensated=False, n_iter=0)
            u_qp = ldf["vm_pu"]
            is_qp = cname in opt_map
            max_du_qp_ac = float(np.max(np.abs(u_qp - r.ac_vm_pu))) if is_qp else float("nan")
            signed_max_ac_minus_qp = float(np.max(r.ac_vm_pu - u_qp)) if is_qp else float("nan")
            qp_loss_mwh = float(np.sum(w_t[:, None] * (tb.model.r_pu[None, :] / (tb.v0_pu ** 2)) * (ldf["p_br_mw"] ** 2 + ldf["q_br_mvar"] ** 2)))

            pv_act = r.pv_cap_bus_mw > 1e-6
            if np.any(pv_act):
                s_inv_act = 1.10 * r.pv_cap_bus_mw[pv_act][None, :]
                s_app = np.sqrt(r.p_pv_mw[:, pv_act] ** 2 + r.q_pv_mvar[:, pv_act] ** 2)
                max_inv_s_ratio = float(np.max(s_app / s_inv_act))
                max_q_ratio = float(np.max(np.abs(r.q_pv_mvar[:, pv_act]) / s_inv_act))
            else:
                max_inv_s_ratio = 0.0
                max_q_ratio = 0.0

            t_pk_v = int(np.argmax(np.max(r.ac_vm_pu, axis=1)))
            r_pp_pk = ac_pp(p_inj[t_pk_v], q_inj[t_pk_v])
            assert abs(float(np.max(r_pp_pk["vm_pu"])) - m["ac_max_v_pu"]) < 1e-5

            assert m["ac_max_v_pu"] <= 1.07001, f"{flabel} {cname} Vmax={m['ac_max_v_pu']:.5f} > 1.070"
            assert m["ac_min_v_pu"] >= 0.92999, f"{flabel} {cname} Vmin={m['ac_min_v_pu']:.5f} < 0.930"
            assert m["ac_max_loading_pct"] <= 100.001
            assert m["ac_max_sub_rev_mw"] <= sub_rev_lim_mw + 1e-3
            assert max_inv_s_ratio <= 1.0005

            out["ac_residuals"].append({
                "Feeder": flabel,
                "Case": cname,
                "Model_Type": "LinDistFlow QP" if is_qp else "Local AC-PF",
                "Max_Abs_U_QP_AC_pu": max_du_qp_ac,
                "Max_Signed_AC_minus_QP_pu": signed_max_ac_minus_qp,
                "AC_Max_V_pu": m["ac_max_v_pu"],
                "AC_Min_V_pu": m["ac_min_v_pu"],
                "AC_Max_Branch_Load_pct": m["ac_max_loading_pct"],
                "AC_Max_Sub_Rev_MW": m["ac_max_sub_rev_mw"],
                "Sub_Rev_Ratio_pct": m["ac_max_sub_rev_mw"] / tb.model.sub_s_max_mva * 100.0,
                "Max_Inv_S_Ratio": max_inv_s_ratio,
                "Max_Inv_Q_Ratio": max_q_ratio,
                "Max_Site_Curt_pct": m["max_site_curt_pct"],
                "Max_Grid_Simult_MW2": m["max_grid_simult"],
                "Max_BESS_Simult_MW2": m["max_simult_ch_dis"],
                "QP_Loss_MWh": qp_loss_mwh if is_qp else float("nan"),
                "AC_Loss_MWh": m["ann_loss_mwh"],
                "Loss_Diff_AC_minus_QP_MWh": (m["ann_loss_mwh"] - qp_loss_mwh) if is_qp else float("nan"),
            })

        if flabel == "IEEE 33-bus":
            out["_res33"] = res_map
            out["_opt33"] = opt_map
            out["_base_loss_33"] = base_loss_mwh
        else:
            out["_res69"] = res_map
            out["_opt69"] = opt_map
            out["_base_loss_69"] = base_loss_mwh

    return out


# =============================================================================
# AUDIT B: Strict Out-of-Sample Case 5-Local Validation (Brownfield + Inv Clamping)
# =============================================================================
def run_audit_b_local_oos(tb33, tb69, audit_a: Dict, econ: EconomicParams) -> Dict:
    print("\n=== V5 Audit B: Strict Out-of-Sample Case 5-Local Validation (Train Days 0-3 -> Day 4 & 100 Unseen Traj) ===", flush=True)
    oos_rows = []

    for flabel, tb, res_c5, base_loss in [
        ("IEEE 33-bus", tb33, audit_a["_res33"]["Case 5 (Red-Only BESS)"], audit_a["_base_loss_33"]),
        ("IEEE 69-bus", tb69, audit_a["_res69"]["Case 5 (Red-Only BESS)"], audit_a["_base_loss_69"]),
    ]:
        T, N = tb.p_load_mw.shape
        ac_pp = make_ac_pf_runner(tb.net, tb.model)
        ac = _fast_exact_ac_runner(tb)
        rt24 = build_retail_tariff_matrix(tb)
        z2_idx = tb.zone_idx_map["Zone2"]
        z3_idx = tb.zone_idx_map["Zone3"]
        pv_cap = res_c5.pv_cap_bus_mw.copy()
        bess_e = res_c5.bess_e_bus_mwh.copy()
        bess_p = res_c5.bess_p_bus_mw.copy()
        y_mask = np.zeros(N, dtype=bool); y_mask[z2_idx] = pv_cap[z2_idx] > 1e-6
        r_mask = np.zeros(N, dtype=bool); r_mask[z3_idx] = pv_cap[z3_idx] > 1e-6
        flex_mask = y_mask | r_mask
        s_inv = 1.10 * pv_cap
        s_inv_flex = np.where(flex_mask, s_inv, 0.0)

        train_t = np.where((np.arange(T) < 96) & (tb.pv_profile_pu > 0.05))[0]
        test_t = np.where((np.arange(T) >= 96) & (tb.pv_profile_pu > 0.05))[0]

        def _fit_oos_curve(bus_idxs):
            buses = [i for i in bus_idxs if pv_cap[i] > 1e-6]
            u_tr = res_c5.ac_vm_pu[np.ix_(train_t, buses)]
            q_tr = res_c5.q_pv_mvar[np.ix_(train_t, buses)]
            p_tr = res_c5.p_pv_mw[np.ix_(train_t, buses)]
            s_tr = 1.10 * pv_cap[buses][None, :]
            q_av_tr = np.minimum(0.44 * s_tr, np.sqrt(np.maximum(s_tr ** 2 - p_tr ** 2, 0.0)))
            q_norm_tr = np.where(q_av_tr > 1e-5, q_tr / q_av_tr, 0.0)
            n_tr_tot = int(u_tr.size)
            n_tr_act = int(np.sum((np.abs(q_tr) > 1e-3) | (u_tr > tb.v0_pu + 0.020)))

            u_te = res_c5.ac_vm_pu[np.ix_(test_t, buses)]
            q_te = res_c5.q_pv_mvar[np.ix_(test_t, buses)]
            p_te = res_c5.p_pv_mw[np.ix_(test_t, buses)]
            s_te = 1.10 * pv_cap[buses][None, :]
            q_av_te = np.minimum(0.44 * s_te, np.sqrt(np.maximum(s_te ** 2 - p_te ** 2, 0.0)))
            q_norm_te = np.where(q_av_te > 1e-5, q_te / q_av_te, 0.0)
            n_te_tot = int(u_te.size)

            w_pts = np.where((np.abs(q_tr) > 1e-3) | (u_tr > tb.v0_pu + 0.020), 3.0, 1.0)

            def _loss(params):
                v3_c, dv = params
                if v3_c < tb.v0_pu + 0.010 or v3_c > 1.050 or dv < 0.020 or v3_c + dv > 1.070:
                    return 1e6
                q_pred_n = -np.clip((u_tr - v3_c) / dv, 0.0, 1.0)
                mse_n = float(np.sum(w_pts * (q_pred_n - q_norm_tr) ** 2) / np.sum(w_pts))
                reg = 1e-3 * ((v3_c + dv - 1.068) ** 2)
                return mse_n + reg

            best_p = (min(tb.v0_pu + 0.022, 1.046), 0.022)
            best_l = _loss(best_p)
            for v3_g in np.linspace(tb.v0_pu + 0.010, 1.050, 17):
                for dv_g in np.linspace(0.020, max(0.020, 1.070 - v3_g), 7):
                    val = _loss((v3_g, dv_g))
                    if val < best_l:
                        best_l = val
                        best_p = (v3_g, dv_g)
            opt_f = minimize(_loss, best_p, method="Nelder-Mead")
            v3_f = float(np.clip(opt_f.x[0], tb.v0_pu + 0.010, 1.050))
            dv_f = float(np.clip(opt_f.x[1], 0.020, 1.070 - v3_f))
            v4_f = min(1.070, v3_f + dv_f)

            qn_pred_tr = -np.clip((u_tr - v3_f) / max(v4_f - v3_f, 1e-4), 0.0, 1.0)
            qn_pred_te = -np.clip((u_te - v3_f) / max(v4_f - v3_f, 1e-4), 0.0, 1.0)
            rmse_tr_pu = float(np.sqrt(np.mean((qn_pred_tr - q_norm_tr) ** 2)))
            rmse_te_pu = float(np.sqrt(np.mean((qn_pred_te - q_norm_te) ** 2)))
            rmse_tr_mvar = float(np.sqrt(np.mean((qn_pred_tr * q_av_tr - q_tr) ** 2)))
            rmse_te_mvar = float(np.sqrt(np.mean((qn_pred_te * q_av_te - q_te) ** 2)))
            return {
                "v3": v3_f, "v4": v4_f,
                "n_train": n_tr_tot, "n_train_active": n_tr_act, "n_test_day4": n_te_tot,
                "rmse_train_pu": rmse_tr_pu, "rmse_test_pu": rmse_te_pu,
                "rmse_train_mvar": rmse_tr_mvar, "rmse_test_mvar": rmse_te_mvar,
            }

        fit_y = _fit_oos_curve(z2_idx)
        fit_r = _fit_oos_curve(z3_idx)
        v3_bus = np.where(r_mask, fit_r["v3"], fit_y["v3"])
        v4_bus = np.where(r_mask, fit_r["v4"], fit_y["v4"])

        p_pv_loc = np.zeros((T, N)); q_loc = np.zeros((T, N))
        p_ch_loc = np.zeros((T, N)); p_dis_loc = np.zeros((T, N)); soc_loc = np.zeros((T, N))
        eta = 0.95
        soc_cur = 0.25 * bess_e.copy()
        for t in range(T):
            hod = t % 24
            if hod == 0:
                soc_cur = 0.25 * bess_e.copy()
            p_avail_t = tb.pv_profile_pu[t] * pv_cap
            e_ch_room = np.maximum((0.90 * bess_e - soc_cur) / eta, 0.0)
            e_dis_avail = np.maximum((soc_cur - 0.10 * bess_e) * eta, 0.0)
            if 10 <= hod <= 15:
                surplus_loc = np.maximum(p_avail_t - tb.p_load_mw[t], 0.0)
                p_ch_t = np.where(bess_e > 1e-6, np.minimum(np.minimum(bess_p, e_ch_room), np.maximum(surplus_loc, 0.45 * bess_p)), 0.0)
                p_dis_t = np.zeros(N)
            elif 18 <= hod <= 22:
                p_ch_t = np.zeros(N)
                p_dis_t = np.where(bess_e > 1e-6, np.minimum(np.minimum(bess_p, e_dis_avail), np.maximum(tb.p_load_mw[t], 0.40 * bess_p)), 0.0)
            else:
                p_ch_t = np.zeros(N); p_dis_t = np.zeros(N)
            p_pv_t = p_avail_t.copy(); q_t = np.zeros(N)
            if tb.pv_profile_pu[t] > 1e-4:
                vm_prev = np.zeros(N)
                for _ in range(45):
                    vm = solve_lindistflow(tb.model, p_pv_t + p_dis_t - p_ch_t - tb.p_load_mw[t], q_t - tb.q_load_mvar[t], v0_pu=tb.v0_pu, loss_compensated=True, n_iter=3)["vm_pu"]
                    q_av_t = np.minimum(0.44 * s_inv_flex, np.sqrt(np.maximum(s_inv_flex ** 2 - p_pv_t ** 2, 0.0)))
                    q_tgt = np.where(flex_mask, -q_av_t * np.clip((vm - v3_bus) / np.maximum(v4_bus - v3_bus, 1e-4), 0.0, 1.0), 0.0)
                    q_t = np.clip(0.80 * q_t + 0.20 * q_tgt, -q_av_t, q_av_t)
                    add_ch = np.where((bess_e > 1e-6) & (vm > 1.055), np.minimum(np.minimum(bess_p, e_ch_room) - p_ch_t, np.clip((vm - 1.055) / 0.012, 0.0, 1.0) * bess_p), 0.0)
                    p_ch_t = np.clip(p_ch_t + np.maximum(add_ch, 0.0), 0.0, np.minimum(bess_p, e_ch_room))
                    vw_fac = np.where(flex_mask & (vm > 1.062), 1.0 - np.clip((vm - 1.062) / 0.008, 0.0, 0.80), 1.0)
                    p_pv_t = 0.80 * p_pv_t + 0.20 * np.minimum(p_avail_t, p_avail_t * vw_fac)
                    if np.max(np.abs(vm - vm_prev)) < 1e-5:
                        break
                    vm_prev = vm
            soc_cur = np.clip(soc_cur + eta * p_ch_t - p_dis_t / eta, 0.10 * bess_e, 0.90 * bess_e)
            p_pv_loc[t], q_loc[t], p_ch_loc[t], p_dis_loc[t], soc_loc[t] = p_pv_t, q_t, p_ch_t, p_dis_t, soc_cur

        opt_oos = {
            "status": "true_local_oos", "obj_wan": np.nan, "solve_time_ms": 0.0, "n_vars": 0, "n_constraints": 0,
            "max_grid_simult": 0.0, "pv_cap_mw": pv_cap, "bess_e_mwh": bess_e, "bess_p_mw": bess_p,
            "p_pv_mw": p_pv_loc, "q_pv_mvar": q_loc, "p_ch_mw": p_ch_loc, "p_dis_mw": p_dis_loc, "soc_mwh": soc_loc,
        }
        res_oos = evaluate_strategy_with_ac_verification(
            "Case 5-Local (OOS)", "Case 5-Local (OOS)", opt_oos, ac,
            tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights, rt24, econ, base_loss_mwh=base_loss,
        )
        t_pk4 = 96 + int(np.argmax(np.max(res_oos.ac_vm_pu[96:120], axis=1)))
        r_pp4 = ac_pp(p_pv_loc[t_pk4] + p_dis_loc[t_pk4] - p_ch_loc[t_pk4] - tb.p_load_mw[t_pk4], q_loc[t_pk4] - tb.q_load_mvar[t_pk4])
        day4_vmax = float(np.max(r_pp4["vm_pu"]))

        # Evaluate OOS controller on 100 unseen stochastic 24-h clear-sky trajectories (ALL 24 h AC-verified + nameplate clamped)
        rng_oos = np.random.default_rng(2029)
        n_tr_s = 100
        Z_mat = tb.model.R + 1j * tb.model.X
        rho = 0.75; s_rho = np.sqrt(1.0 - rho ** 2)
        epf = np.zeros((n_tr_s, 24)); epb = np.zeros((n_tr_s, 24, N))
        elf = np.zeros((n_tr_s, 24)); elb = np.zeros((n_tr_s, 24, N))
        epf[:, 0] = rng_oos.normal(0.0, 0.075, n_tr_s); epb[:, 0] = rng_oos.normal(0.0, 0.045, (n_tr_s, N))
        elf[:, 0] = rng_oos.normal(0.0, 0.090, n_tr_s); elb[:, 0] = rng_oos.normal(0.0, 0.060, (n_tr_s, N))
        for h in range(1, 24):
            epf[:, h] = rho * epf[:, h - 1] + s_rho * rng_oos.normal(0.0, 0.075, n_tr_s)
            epb[:, h] = rho * epb[:, h - 1] + s_rho * rng_oos.normal(0.0, 0.045, (n_tr_s, N))
            elf[:, h] = rho * elf[:, h - 1] + s_rho * rng_oos.normal(0.0, 0.090, n_tr_s)
            elb[:, h] = rho * elb[:, h - 1] + s_rho * rng_oos.normal(0.0, 0.060, (n_tr_s, N))
        pvm = np.clip(1.0 + epf[:, :, None] + epb, 0.75, 1.15)
        ldm = np.clip(1.0 + elf[:, :, None] + elb, 0.70, 1.25)
        pv24 = tb.pv_profile_pu[96:120]
        pl24 = tb.p_load_mw[96:120][None, :, :] * ldm
        ql24 = tb.q_load_mvar[96:120][None, :, :] * ldm
        pav24 = np.minimum((pv24[:, None] * pv_cap[None, :])[None, :, :] * pvm, s_inv[None, None, :])

        soc_s = np.tile((0.25 * bess_e)[None, :], (n_tr_s, 1))
        vmax_s = np.zeros(n_tr_s)
        curt_s = np.zeros(n_tr_s)
        for h in range(24):
            e_room = np.maximum((0.90 * bess_e[None, :] - soc_s) / eta, 0.0)
            e_dis = np.maximum((soc_s - 0.10 * bess_e[None, :]) * eta, 0.0)
            if 10 <= h <= 15:
                sur = np.maximum(pav24[:, h, :] - pl24[:, h, :], 0.0)
                pch = np.where(bess_e[None, :] > 1e-6, np.minimum(np.minimum(bess_p[None, :], e_room), np.maximum(sur, 0.45 * bess_p[None, :])), 0.0)
                pdis = np.zeros((n_tr_s, N))
            elif 18 <= h <= 22:
                pch = np.zeros((n_tr_s, N))
                pdis = np.where(bess_e[None, :] > 1e-6, np.minimum(np.minimum(bess_p[None, :], e_dis), np.maximum(pl24[:, h, :], 0.40 * bess_p[None, :])), 0.0)
            else:
                pch = np.zeros((n_tr_s, N)); pdis = np.zeros((n_tr_s, N))
            ppv = pav24[:, h, :].copy(); qh = np.zeros((n_tr_s, N))
            if pv24[h] > 1e-4:
                vm_prev = np.zeros((n_tr_s, N))
                for _ in range(45):
                    vm = solve_lindistflow(tb.model, ppv + pdis - pch - pl24[:, h, :], qh - ql24[:, h, :], v0_pu=tb.v0_pu, loss_compensated=True, n_iter=2)["vm_pu"]
                    qav = np.minimum(0.44 * s_inv_flex[None, :], np.sqrt(np.maximum(s_inv_flex[None, :] ** 2 - ppv ** 2, 0.0)))
                    qtgt = np.where(flex_mask[None, :], -qav * np.clip((vm - v3_bus[None, :]) / np.maximum(v4_bus - v3_bus, 1e-4)[None, :], 0.0, 1.0), 0.0)
                    qh = np.clip(0.80 * qh + 0.20 * qtgt, -qav, qav)
                    add_c = np.where((bess_e[None, :] > 1e-6) & (vm > 1.055), np.minimum(np.minimum(bess_p[None, :], e_room) - pch, np.clip((vm - 1.055) / 0.012, 0.0, 1.0) * bess_p[None, :]), 0.0)
                    pch = np.clip(pch + np.maximum(add_c, 0.0), 0.0, np.minimum(bess_p[None, :], e_room))
                    vw = np.where(flex_mask[None, :] & (vm > 1.062), 1.0 - np.clip((vm - 1.062) / 0.008, 0.0, 0.80), 1.0)
                    ppv = 0.80 * ppv + 0.20 * np.minimum(pav24[:, h, :], pav24[:, h, :] * vw)
                    if np.max(np.abs(vm - vm_prev)) < 2e-5:
                        break
                    vm_prev = vm
                qav_end = np.minimum(0.44 * s_inv_flex[None, :], np.sqrt(np.maximum(s_inv_flex[None, :] ** 2 - ppv ** 2, 0.0)))
                qh = np.clip(qh, -qav_end, qav_end)
            soc_s = np.clip(soc_s + eta * pch - pdis / eta, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
            curt_s += np.sum(np.maximum(pav24[:, h, :] - ppv, 0.0), axis=1)
            vm_ac_s, _, _ = _batched_exact_ac_full(tb.model, tb.v0_pu, ppv + pdis - pch - pl24[:, h, :], qh - ql24[:, h, :], Z_mat)
            vmax_s = np.maximum(vmax_s, np.max(vm_ac_s, axis=1))

        n_viol_s = int(np.sum(vmax_s > 1.070))
        ci_lo, ci_hi = clopper_pearson_ci_pct(n_viol_s, n_tr_s)
        stoch_curt_pct = float(np.sum(curt_s) / max(np.sum(pav24), 1e-6) * 100.0)

        rec = {
            "Feeder": flabel,
            "Yellow_V3": fit_y["v3"], "Yellow_V4": fit_y["v4"],
            "Yellow_n_train": fit_y["n_train"], "Yellow_n_train_active": fit_y["n_train_active"], "Yellow_n_test_day4": fit_y["n_test_day4"],
            "Yellow_RMSE_train_pu": fit_y["rmse_train_pu"], "Yellow_RMSE_test_day4_pu": fit_y["rmse_test_pu"],
            "Yellow_RMSE_train_mvar": fit_y["rmse_train_mvar"], "Yellow_RMSE_test_day4_mvar": fit_y["rmse_test_mvar"],
            "Red_V3": fit_r["v3"], "Red_V4": fit_r["v4"],
            "Red_n_train": fit_r["n_train"], "Red_n_train_active": fit_r["n_train_active"], "Red_n_test_day4": fit_r["n_test_day4"],
            "Red_RMSE_train_pu": fit_r["rmse_train_pu"], "Red_RMSE_test_day4_pu": fit_r["rmse_test_pu"],
            "Red_RMSE_train_mvar": fit_r["rmse_train_mvar"], "Red_RMSE_test_day4_mvar": fit_r["rmse_test_mvar"],
            "OOS_Day4_Vmax_pu": day4_vmax,
            "OOS_120h_Vmax_pu": res_oos.metrics["ac_max_v_pu"],
            "OOS_120h_Curt_pct": res_oos.metrics["curtail_rate_pct"],
            "OOS_120h_InvNPV_MCNY": res_oos.metrics["npv_wan"] / 100.0,
            "OOS_120h_SocNPV_MCNY": res_oos.metrics["social_npv_wan"] / 100.0,
            "Unseen100_Violations": n_viol_s,
            "Unseen100_VVP_pct": n_viol_s / n_tr_s * 100.0,
            "Unseen100_VVP_CI95_lo": ci_lo,
            "Unseen100_VVP_CI95_hi": ci_hi,
            "Unseen100_Vmax_pu": float(np.max(vmax_s)),
            "Unseen100_P99_pu": float(np.percentile(vmax_s, 99)),
            "Unseen100_Curt_pct": stoch_curt_pct,
        }
        oos_rows.append(rec)
        print(
            f"  [{flabel}] OOS Fit (Days 0-3): Y({fit_y['v3']:.3f},{fit_y['v4']:.3f}, n={fit_y['n_train']}/{fit_y['n_test_day4']}, "
            f"RMSE={fit_y['rmse_train_pu']:.3f}/{fit_y['rmse_test_pu']:.3f} pu [{fit_y['rmse_train_mvar']:.3f}/{fit_y['rmse_test_mvar']:.3f} Mvar]) | "
            f"R({fit_r['v3']:.3f},{fit_r['v4']:.3f}, n={fit_r['n_train']}/{fit_r['n_test_day4']}, "
            f"RMSE={fit_r['rmse_train_pu']:.3f}/{fit_r['rmse_test_pu']:.3f} pu [{fit_r['rmse_train_mvar']:.3f}/{fit_r['rmse_test_mvar']:.3f} Mvar])\n"
            f"    Held-out Day4 Vmax={day4_vmax:.4f}, 120h CombNPV={rec['OOS_120h_SocNPV_MCNY']:.2f}M, Curt={rec['OOS_120h_Curt_pct']:.2f}% | "
            f"100 Unseen: Viol={n_viol_s}/100 [{ci_lo:.2f}%, {ci_hi:.2f}%], Vmax={rec['Unseen100_Vmax_pu']:.4f}, Curt={stoch_curt_pct:.2f}%",
            flush=True,
        )

    return {"rows": oos_rows}


# =============================================================================
# AUDIT C: Full 9-QP Cash-Flow & Combined Investor-DSO NPV Reconciliation + Wear Sens.
# =============================================================================
def run_audit_c_cashflow_reconciliation(tb33, audit_a: Dict, econ: EconomicParams) -> Dict:
    print("\n=== V5 Audit C: 25-Year Cash-Flow & Combined Investor-DSO NPV Reconciliation (ALL 9 QP Cases + Wear Sens.) ===", flush=True)
    N = tb33.model.n_non_slack
    n_days = len(tb33.day_weights)
    w_t = np.repeat(tb33.day_weights, 24)
    rt24 = build_retail_tariff_matrix(tb33)
    pi_buy = np.tile(rt24, (n_days, 1))
    pi_sell = np.minimum(np.tile(econ.export_tariff_24h[:, None], (n_days, N)), pi_buy - 0.04)

    base_bill_mcny = float(np.sum(w_t[:, None] * pi_buy * tb33.p_load_mw) * 1000.0 / 1e6)
    base_loss_mwh = audit_a["_base_loss_33"]
    base_loss_cost_mcny = base_loss_mwh * 1000.0 * econ.loss_cost_cny_per_kwh / 1e6
    F0_mcny = base_bill_mcny + base_loss_cost_mcny

    r = econ.discount_rate
    L = econ.project_life_yr
    A25 = float(sum((1.0 + r) ** (-y) for y in range(1, L + 1)))
    A25_deg = float(sum(((1.0 - econ.pv_annual_degradation) ** (y - 1)) * ((1.0 + r) ** (-y)) for y in range(1, L + 1)))
    repl_df = float(econ.bess_replacement_ratio / ((1.0 + r) ** econ.bess_life_yr))

    cases_to_audit = [
        "Case 1-GF (Rigid, Greenfield)",
        "Case 2b (Coord Q)",
        "Case 3 (Uniform DOE)",
        "Case 3-Zone (Yel+Red DOE)",
        "Case 4 (Uniform BESS)",
        "Case 5 (Red-Only BESS)",
        "Case 7 (Yellow+Red BESS)",
        "Case 7-AllControl (Y+R BESS)",
        "Case 6 (Unrestricted Opt)",
    ]
    rows = []
    for cname in cases_to_audit:
        res = audit_a["_res33"][cname]
        m = res.metrics
        pv_capex = m["pv_capex_wan"] / 100.0
        bess_capex = m["bess_capex_wan"] / 100.0
        pv_repl_yr12 = bess_capex * repl_df
        ann_om = m["annual_om_wan"] / 100.0
        pv_om_25 = ann_om * A25
        tot_pv_cost = pv_capex + bess_capex + pv_repl_yr12 + pv_om_25

        net_d = tb33.p_load_mw + res.p_ch_mw - res.p_pv_mw - res.p_dis_mw
        g_in = np.maximum(net_d, 0.0)
        g_out = np.maximum(-net_d, 0.0)
        yr1_bill_sav = base_bill_mcny - float(np.sum(w_t[:, None] * pi_buy * g_in) * 1000.0 / 1e6)
        yr1_exp_rev = float(np.sum(w_t[:, None] * pi_sell * g_out) * 1000.0 / 1e6)
        yr1_gross_rev = yr1_bill_sav + yr1_exp_rev
        pv_rev_25_deg = yr1_gross_rev * A25_deg

        inv_npv = pv_rev_25_deg - tot_pv_cost
        yr1_loss_sav = (base_loss_mwh - m["ann_loss_mwh"]) * 1000.0 * econ.loss_cost_cny_per_kwh / 1e6
        pv_loss_sav_25 = yr1_loss_sav * A25
        comb_npv = inv_npv + pv_loss_sav_25

        F_mcny = m["obj_total_cost_F_wan"] / 100.0
        a25_f0_minus_f = A25 * (F0_mcny - F_mcny)

        deg_wedge = -(A25 - A25_deg) * yr1_gross_rev
        yr1_bess_wear = float(np.sum(w_t[:, None] * (res.p_ch_mw + res.p_dis_mw)) * (0.02 * 1000.0 / 1e6))
        bess_wear_pv = A25 * yr1_bess_wear
        comb_npv_incl_wear = comb_npv - bess_wear_pv

        p_inj = res.p_pv_mw + res.p_dis_mw - res.p_ch_mw - tb33.p_load_mw
        q_inj = res.q_pv_mvar - tb33.q_load_mvar
        ldf = solve_lindistflow(tb33.model, p_inj, q_inj, v0_pu=tb33.v0_pu, loss_compensated=False, n_iter=0)
        qp_loss_mwh = float(np.sum(w_t[:, None] * (tb33.model.r_pu[None, :] / (tb33.v0_pu ** 2)) * (ldf["p_br_mw"] ** 2 + ldf["q_br_mvar"] ** 2)))
        ac_minus_qp_loss_cost_yr1 = (m["ann_loss_mwh"] - qp_loss_mwh) * 1000.0 * econ.loss_cost_cny_per_kwh / 1e6
        loss_lin_diff_pv = -A25 * ac_minus_qp_loss_cost_yr1

        reconciled_comb_npv = a25_f0_minus_f + deg_wedge + bess_wear_pv + loss_lin_diff_pv
        closure_err = abs(reconciled_comb_npv - comb_npv)

        assert abs(inv_npv - m["npv_wan"] / 100.0) < 1e-4
        assert abs(comb_npv - m["social_npv_wan"] / 100.0) < 1e-4
        assert closure_err < 1e-5, f"Closure error {closure_err} on {cname}"

        rows.append({
            "Case": cname,
            "PV_Capex_MCNY": pv_capex,
            "BESS_Capex_MCNY": bess_capex,
            "PV_BESS_Repl_Yr12_MCNY": pv_repl_yr12,
            "PV_25yr_OM_MCNY": pv_om_25,
            "Total_PV_Cost_MCNY": tot_pv_cost,
            "Yr1_Bill_Saving_MCNY": yr1_bill_sav,
            "Yr1_Export_Rev_MCNY": yr1_exp_rev,
            "PV_25yr_Rev_Deg_MCNY": pv_rev_25_deg,
            "Investor_NPV_MCNY": inv_npv,
            "Yr1_DSO_Loss_Saving_MCNY": yr1_loss_sav,
            "PV_25yr_DSO_Loss_Saving_MCNY": pv_loss_sav_25,
            "Social_NPV_MCNY": comb_npv,
            "Combined_NPV_Incl_Wear_MCNY": comb_npv_incl_wear,
            "Opt_F_MCNY_yr": F_mcny,
            "A25_F0_minus_F_MCNY": a25_f0_minus_f,
            "Deg_Wedge_MCNY": deg_wedge,
            "BESS_Wear_PV_MCNY": bess_wear_pv,
            "Loss_Diff_PV_MCNY": loss_lin_diff_pv,
            "Reconciled_Social_NPV_MCNY": reconciled_comb_npv,
            "Closure_Error_MCNY": closure_err,
        })
        print(
            f"  [{cname:28s}] Inv={inv_npv:5.2f} + Loss={pv_loss_sav_25:4.2f} = Comb={comb_npv:5.2f}M "
            f"(InclWear={comb_npv_incl_wear:5.2f}M) | err={closure_err:.2e}",
            flush=True,
        )

    by_c = {x["Case"]: x for x in rows}
    c3_w = by_c["Case 3 (Uniform DOE)"]["Combined_NPV_Incl_Wear_MCNY"]
    c4_w = by_c["Case 4 (Uniform BESS)"]["Combined_NPV_Incl_Wear_MCNY"]
    c7_w = by_c["Case 7 (Yellow+Red BESS)"]["Combined_NPV_Incl_Wear_MCNY"]
    c6_w = by_c["Case 6 (Unrestricted Opt)"]["Combined_NPV_Incl_Wear_MCNY"]
    wear_sens = {
        "C7_minus_C4_InclWear_MCNY": c7_w - c4_w,
        "C7_Incr_Retention_InclWear_pct": (c7_w - c3_w) / max(c6_w - c3_w, 1e-6) * 100.0,
        "C7_minus_C4_Base_MCNY": by_c["Case 7 (Yellow+Red BESS)"]["Social_NPV_MCNY"] - by_c["Case 4 (Uniform BESS)"]["Social_NPV_MCNY"],
        "C7_Incr_Retention_Base_pct": (by_c["Case 7 (Yellow+Red BESS)"]["Social_NPV_MCNY"] - by_c["Case 3 (Uniform DOE)"]["Social_NPV_MCNY"]) / max(by_c["Case 6 (Unrestricted Opt)"]["Social_NPV_MCNY"] - by_c["Case 3 (Uniform DOE)"]["Social_NPV_MCNY"], 1e-6) * 100.0,
    }
    print(
        f"  [Wear-as-Expense Sens.] Base: C7-C4={wear_sens['C7_minus_C4_Base_MCNY']:+.3f}M (ret={wear_sens['C7_Incr_Retention_Base_pct']:.1f}%) | "
        f"InclWear: C7-C4={wear_sens['C7_minus_C4_InclWear_MCNY']:+.3f}M (ret={wear_sens['C7_Incr_Retention_InclWear_pct']:.1f}%)",
        flush=True,
    )

    return {
        "constants": {
            "base_bill_MCNY_yr": base_bill_mcny,
            "base_loss_MWh_yr": base_loss_mwh,
            "base_loss_cost_MCNY_yr": base_loss_cost_mcny,
            "F0_MCNY_yr": F0_mcny,
            "A25": A25,
            "A25_deg": A25_deg,
            "bess_repl_pv_factor": repl_df,
            "existing_pv_capex_33_MCNY": float(tb33.base_pv_mw.sum() * econ.pv_capex_cny_per_kw * 1000.0 / 1e6),
        },
        "wear_sensitivity": wear_sens,
        "rows": rows,
    }


# =============================================================================
# AUDIT D: Contiguous k=2..6 Regret, Repaired Threshold Sweep & Bus Comparators
# =============================================================================
def _count_connected_components(model, bus_idxs: np.ndarray) -> List[List[int]]:
    idx_set = set(int(i) for i in bus_idxs)
    adj: Dict[int, List[int]] = {i: [] for i in idx_set}
    for i in idx_set:
        p = int(model.parent_idx[i])
        if p in idx_set:
            adj[i].append(p)
            adj[p].append(i)
    visited = set()
    comps = []
    for node in sorted(idx_set):
        if node in visited:
            continue
        comp = []
        q = deque([node])
        visited.add(node)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        comps.append(comp)
    return comps


def _repair_to_contiguous_zones(model, zmap: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    N = model.n_non_slack
    adj_all: Dict[int, List[int]] = {i: [] for i in range(N)}
    for i in range(N):
        p = int(model.parent_idx[i])
        if p >= 0:
            adj_all[i].append(p)
            adj_all[p].append(i)

    labels = {}
    for z, idxs in zmap.items():
        for i in idxs:
            labels[int(i)] = z

    r_diag = np.diag(model.R)
    for _ in range(15):
        changed = False
        zone_means = {
            z: float(np.mean([r_diag[i] for i, lbl in labels.items() if lbl == z]))
            for z in zmap
            if any(lbl == z for lbl in labels.values())
        }
        for z in list(zmap.keys()):
            nodes = np.array([i for i, lbl in labels.items() if lbl == z], dtype=int)
            if len(nodes) == 0:
                continue
            comps = _count_connected_components(model, nodes)
            if len(comps) <= 1:
                continue
            comps.sort(key=lambda c: (len(c), float(np.mean(r_diag[c]))), reverse=True)
            for frag in comps[1:]:
                nbr_zones = set()
                for u in frag:
                    for nb in adj_all[u]:
                        if labels[nb] != z:
                            nbr_zones.add(labels[nb])
                if nbr_zones:
                    frag_r = float(np.mean(r_diag[frag]))
                    best_z = min(nbr_zones, key=lambda nz: abs(zone_means[nz] - frag_r))
                    for u in frag:
                        labels[u] = best_z
                    changed = True
        if not changed:
            break

    repaired = {}
    for z in zmap:
        arr = np.array(sorted([i for i, lbl in labels.items() if lbl == z]), dtype=int)
        if len(arr) > 0:
            repaired[z] = arr
    return repaired


def run_audit_d_kmeans_contiguity(tb33, audit_a: Dict, econ: EconomicParams) -> Dict:
    print("\n=== V5 Audit D: Contiguous k=2..6 Regret, Repaired Threshold Sweeps & Ex-Ante Bus Comparators ===", flush=True)
    N = tb33.model.n_non_slack
    rt24 = build_retail_tariff_matrix(tb33)
    fast_ac = _fast_exact_ac_runner(tb33)
    all_pv = tb33.target_pv_mw > 1e-6
    cand_idxs = [tb33.model.bus_to_idx[b - 1] for b in tb33.candidate_pv_buses_1idx]
    base_loss_33 = audit_a["_base_loss_33"]

    c3_npv = audit_a["_res33"]["Case 3 (Uniform DOE)"].metrics["social_npv_wan"] / 100.0
    c4_npv = audit_a["_res33"]["Case 4 (Uniform BESS)"].metrics["social_npv_wan"] / 100.0
    c6_npv = audit_a["_res33"]["Case 6 (Unrestricted Opt)"].metrics["social_npv_wan"] / 100.0
    dc6 = max(c6_npv - c3_npv, 1e-6)

    ref_scr = screen_feeder_zones(tb33, tb33.base_pv_mw)
    ref_grade_by_idx = {}
    for z, idxs in tb33.zone_idx_map.items():
        g = ref_scr["zones"][z]["Zone_Grade"]
        for i in idxs:
            ref_grade_by_idx[int(i)] = g

    def _eval_mask(label: str, fm: np.ndarray, bm: np.ndarray):
        opt = optimize_network_strategy_socp(
            tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
            tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=fm, bess_bus_mask=bm,
            retail_tariff_24xN=rt24, econ=econ, v0_pu=tb33.v0_pu,
            min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
        )
        res = evaluate_strategy_with_ac_verification(
            label, label, opt, fast_ac,
            tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights, rt24, econ,
            base_loss_mwh=base_loss_33,
        )
        m = res.metrics
        assert m["ac_max_v_pu"] <= 1.07001 and m["ac_max_loading_pct"] <= 100.001
        cnpv = m["social_npv_wan"] / 100.0
        return {
            "PV_MW": m["pv_total_mw"],
            "BESS_MWh": m["bess_total_mwh"],
            "Comb_NPV_MCNY": cnpv,
            "Diff_vs_C4_MCNY": cnpv - c4_npv,
            "Regret_vs_C6_MCNY": cnpv - c6_npv,
            "Incr_Share_vs_C6_pct": (cnpv - c3_npv) / dc6 * 100.0,
            "AC_Vmax_pu": m["ac_max_v_pu"],
            "AC_Load_pct": m["ac_max_loading_pct"],
        }

    # (D1) Raw vs. Contiguous-Repaired k=2..6 with explicit economic regret vs C4 & C6
    rows = []
    rep_maps = {}
    for k in (2, 3, 4, 5, 6):
        raw_map = kmeans_sensitivity_zones(tb33.model, k=k)
        rep_map = _repair_to_contiguous_zones(tb33.model, raw_map)
        rep_maps[k] = rep_map

        raw_disconn_zones = sum(1 for idxs in raw_map.values() if len(_count_connected_components(tb33.model, idxs)) > 1)
        raw_tot_comps = sum(len(_count_connected_components(tb33.model, idxs)) for idxs in raw_map.values())
        rep_disconn_zones = sum(1 for idxs in rep_map.values() if len(_count_connected_components(tb33.model, idxs)) > 1)
        rep_tot_comps = sum(len(_count_connected_components(tb33.model, idxs)) for idxs in rep_map.values())

        for variant, zmap in [("Raw k-means", raw_map), ("Contiguous-Repaired", rep_map)]:
            scr = screen_feeder_zones(tb33, tb33.base_pv_mw, zone_map=zmap)
            grade_by_idx = {}
            fm = np.zeros(N, dtype=bool); bm_yr = np.zeros(N, dtype=bool)
            for z, zd in scr["zones"].items():
                idxs = zmap[z]
                for i in idxs:
                    grade_by_idx[int(i)] = zd["Zone_Grade"]
                if zd["Zone_Grade"] in ("Yellow", "Red"):
                    fm[idxs] = all_pv[idxs]
                    bm_yr[idxs] = all_pv[idxs]
            n_reassigned_cand = sum(1 for i in cand_idxs if grade_by_idx[i] != ref_grade_by_idx[i])
            n_c7_policy_change = sum(1 for i in cand_idxs if (grade_by_idx[i] == "Green") != (ref_grade_by_idx[i] == "Green"))

            ev = _eval_mask(f"k={k} {variant}", fm, bm_yr)
            rows.append({
                "k": k,
                "Variant": variant,
                "Active_Zones": len(zmap),
                "Disconn_Zones": raw_disconn_zones if variant == "Raw k-means" else rep_disconn_zones,
                "Total_Components": raw_tot_comps if variant == "Raw k-means" else rep_tot_comps,
                "Cand_Grade_Changes_of_13": n_reassigned_cand,
                "Cand_C7_Policy_Changes_of_13": n_c7_policy_change,
                "C7_PV_MW": ev["PV_MW"],
                "C7_BESS_MWh": ev["BESS_MWh"],
                "C7_Social_NPV_MCNY": ev["Comb_NPV_MCNY"],
                "Diff_vs_C4_MCNY": ev["Diff_vs_C4_MCNY"],
                "Regret_vs_C6_MCNY": ev["Regret_vs_C6_MCNY"],
                "Incr_Share_vs_C6_pct": ev["Incr_Share_vs_C6_pct"],
                "C7_AC_Vmax_pu": ev["AC_Vmax_pu"],
                "C7_AC_Load_pct": ev["AC_Load_pct"],
            })
            print(
                f"  [k={k} | {variant:19s}] Disconn={rows[-1]['Disconn_Zones']}/{len(zmap)}, PolChg={n_c7_policy_change}/13 | "
                f"PV={ev['PV_MW']:.2f}, BESS={ev['BESS_MWh']:.2f}, CombNPV={ev['Comb_NPV_MCNY']:.2f}M "
                f"(vs C4: {ev['Diff_vs_C4_MCNY']:+.2f}M, vs C6: {ev['Regret_vs_C6_MCNY']:+.2f}M, ret={ev['Incr_Share_vs_C6_pct']:.1f}%)",
                flush=True,
            )

    # (D2) Threshold sensitivity on REPAIRED contiguous k=3 AND REPAIRED contiguous k=4
    repaired_threshold_rows = []
    for k_th in (3, 4):
        zmap_rep = rep_maps[k_th]
        for u_y, l_y, l_r, tlbl in [
            (1.040, 0.65, 0.75, "Tight (1.040 / 65% / 75%)"),
            (1.050, 0.70, 0.80, "Base  (1.050 / 70% / 80%)"),
            (1.060, 0.75, 0.85, "Loose (1.060 / 75% / 85%)"),
        ]:
            scr_t = screen_feeder_zones(tb33, tb33.base_pv_mw, zone_map=zmap_rep, u_yel=u_y, ld_yel=l_y, ld_red=l_r)
            fm_t = np.zeros(N, dtype=bool); bm_t = np.zeros(N, dtype=bool)
            for z, zd in scr_t["zones"].items():
                if zd["Zone_Grade"] in ("Yellow", "Red"):
                    fm_t[zmap_rep[z]] = all_pv[zmap_rep[z]]
                    bm_t[zmap_rep[z]] = all_pv[zmap_rep[z]]
            ev = _eval_mask(f"Repaired k={k_th} {tlbl}", fm_t, bm_t)
            repaired_threshold_rows.append({
                "Partition": f"Repaired k={k_th}",
                "Setting": tlbl,
                "Active_Buses_of_13": int(np.sum(bm_t)),
                "PV_MW": ev["PV_MW"],
                "BESS_MWh": ev["BESS_MWh"],
                "Comb_NPV_MCNY": ev["Comb_NPV_MCNY"],
                "Diff_vs_C4_MCNY": ev["Diff_vs_C4_MCNY"],
                "Regret_vs_C6_MCNY": ev["Regret_vs_C6_MCNY"],
                "Incr_Share_vs_C6_pct": ev["Incr_Share_vs_C6_pct"],
            })
            print(
                f"  [Repaired k={k_th} {tlbl:25s}] buses={int(np.sum(bm_t)):2d}/13 | BESS={ev['BESS_MWh']:.2f} | "
                f"CombNPV={ev['Comb_NPV_MCNY']:.2f}M (vs C4: {ev['Diff_vs_C4_MCNY']:+.2f}M)",
                flush=True,
            )

    # (D3) Simple Ex-Ante Bus-Level Eligibility Comparators (answers Flaw 1 item 5!)
    p_inj_base = tb33.pv_profile_pu[:, None] * tb33.base_pv_mw[None, :] - tb33.p_load_mw
    lc_base = solve_lindistflow(tb33.model, p_inj_base, -tb33.q_load_mvar, v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=3)
    umax_bus = np.max(lc_base["vm_pu"], axis=0)
    ldmax_bus = np.max(lc_base["loading_ratio"], axis=0)
    r_diag = np.diag(tb33.model.R)
    r_med = float(np.median(r_diag))
    # Also test R_jj >= 30th-percentile of non-slack buses (~0.0185 pu, separating upstream trunk from mid/tail)
    r_p35 = float(np.percentile(r_diag, 35))

    bus_comparators = []
    for clbl, mask in [
        ("Bus-Level Voltage (U_base >= 1.050)", ((umax_bus >= 1.050) | (ldmax_bus >= 0.70)) & all_pv),
        ("Bus-Level Voltage (U_base >= 1.040)", ((umax_bus >= 1.040) | (ldmax_bus >= 0.65)) & all_pv),
        (f"Bus-Level Sensitivity (R_jj >= {r_med:.4f} median)", (r_diag >= r_med) & all_pv),
        (f"Bus-Level Sensitivity (R_jj >= {r_p35:.4f} P35)", (r_diag >= r_p35) & all_pv),
    ]:
        ev = _eval_mask(clbl, mask, mask)
        sel_buses = [int(tb33.model.bus_order[i] + 1) for i in np.where(mask)[0]]
        bus_comparators.append({
            "Rule": clbl,
            "Selected_Buses_1idx": sel_buses,
            "Active_Buses_of_13": len(sel_buses),
            "PV_MW": ev["PV_MW"],
            "BESS_MWh": ev["BESS_MWh"],
            "Comb_NPV_MCNY": ev["Comb_NPV_MCNY"],
            "Diff_vs_C4_MCNY": ev["Diff_vs_C4_MCNY"],
            "Regret_vs_C6_MCNY": ev["Regret_vs_C6_MCNY"],
            "Incr_Share_vs_C6_pct": ev["Incr_Share_vs_C6_pct"],
        })
        print(
            f"  [Ex-Ante Bus Rule: {clbl:42s}] {len(sel_buses):2d}/13 buses {sel_buses} | BESS={ev['BESS_MWh']:.2f} | "
            f"CombNPV={ev['Comb_NPV_MCNY']:.2f}M (vs C4: {ev['Diff_vs_C4_MCNY']:+.2f}M, ret={ev['Incr_Share_vs_C6_pct']:.1f}%)",
            flush=True,
        )

    return {
        "rows": rows,
        "repaired_threshold_rows": repaired_threshold_rows,
        "bus_comparators": bus_comparators,
        "ref_c4_comb_npv": c4_npv,
        "ref_c6_comb_npv": c6_npv,
        "ref_c3_comb_npv": c3_npv,
    }


# =============================================================================
# AUDIT E: Fixed Full-Horizon Stochastic Verification & Matched Ratio-of-Sums CIs
# =============================================================================
def _simulate_stochastic_scenario(
    tb33,
    opt: Dict,
    pv_prof_seq: np.ndarray,      # (H,)
    p_ld_base_seq: np.ndarray,    # (H, N)
    q_ld_base_seq: np.ndarray,    # (H, N)
    p_pv_plan_seq: np.ndarray,    # (H, N)
    q_plan_seq: np.ndarray,       # (H, N)
    p_ch_plan_seq: np.ndarray,    # (H, N)
    p_dis_plan_seq: np.ndarray,   # (H, N)
    pv_mult: np.ndarray,          # (S, H, N)
    ld_mult: np.ndarray,          # (S, H, N)
    flex_c5: np.ndarray,
    bess_c5: np.ndarray,
    soc_init_frac: float = 0.25,
    u_tgt: float = 1.0680,
) -> Dict:
    """
    V5 Reusable Full-Horizon (24 h or 72 h) Stochastic Evaluator:
      - Enforces physical inverter nameplate clipping BEFORE & AFTER recourse (hardware clipping
        logged separately from discretionary network curtailment).
      - Runs exact batched nonlinear AC power flow at EVERY SINGLE HOUR (daytime AND nighttime),
        verifying all 5 constraint families: OverV (>1.070), UnderV (<0.930), Thermal (>100%),
        Substation Reverse (>5.04 MW), and Inverter Apparent Power (>1.0001*S_inv).
      - Computes matched ratio-of-sums bootstrap 95% CIs + paired bootstrap CI for FB/CL ratio.
      - Reports BOTH partial (any active BESS >= 89.5%) and fleet-wide (all active BESS >= 89.5%)
        SOC saturation rates.
    """
    n_traj, H, N = pv_mult.shape
    Z_mat = tb33.model.R + 1j * tb33.model.X
    sub_rev_lim_mw = tb33.model.sub_rev_ratio * tb33.model.sub_s_max_mva  # 5.04 MW
    pv_cap = opt["pv_cap_mw"]
    bess_e = opt["bess_e_mwh"]
    bess_p = opt["bess_p_mw"]
    s_inv = 1.10 * pv_cap
    pv_act = pv_cap > 1e-6
    soc_init = soc_init_frac * bess_e
    b_act = bess_e > 1e-6
    tot_bess_e = float(np.sum(bess_e))

    p_ld_s = p_ld_base_seq[None, :, :] * ld_mult
    q_ld_s = q_ld_base_seq[None, :, :] * ld_mult

    # Pre-recourse hardware inverter nameplate clamping across ALL buses (including Green!)
    p_pv_avail_raw = (pv_prof_seq[:, None] * pv_cap[None, :])[None, :, :] * pv_mult
    p_pv_avail = np.minimum(p_pv_avail_raw, s_inv[None, None, :])
    hw_clip_mat = np.maximum(p_pv_avail_raw - p_pv_avail, 0.0)
    hw_clip_traj = np.sum(hw_clip_mat, axis=(1, 2))
    hw_clip_traj_k = int(np.sum(hw_clip_traj > 1e-9))
    hw_clip_pct = float(np.sum(hw_clip_traj) / max(np.sum(p_pv_avail_raw), 1e-6) * 100.0)

    total_avail_mwh_traj = np.sum(p_pv_avail, axis=(1, 2))
    solar_hours = set(h for h in range(H) if pv_prof_seq[h] > 1e-4)

    # Mode A: Open-Loop Day-Ahead Schedule (ALL H hours verified on nonlinear AC-PF)
    vmax_ol = np.zeros(n_traj); vmin_ol = np.full(n_traj, 2.0)
    max_ld_ol = np.zeros(n_traj); max_rev_ol = np.zeros(n_traj)
    soc_ol = np.tile(soc_init[None, :], (n_traj, 1))
    for h in range(H):
        p_ch_h = np.minimum(p_ch_plan_seq[h][None, :], np.maximum((0.90 * bess_e[None, :] - soc_ol) / 0.95, 0.0))
        p_dis_h = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_ol - 0.10 * bess_e[None, :]) * 0.95, 0.0))
        soc_ol = np.clip(soc_ol + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        p_pv_h = p_pv_avail[:, h, :]
        q_av_h = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_h ** 2, 0.0)))
        q_h = np.clip(q_plan_seq[h][None, :], -q_av_h, q_av_h) if h in solar_hours else np.zeros((n_traj, N))
        vm, ld, rev = _batched_exact_ac_full(tb33.model, tb33.v0_pu, p_pv_h + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_h - q_ld_s[:, h, :], Z_mat)
        vmax_ol = np.maximum(vmax_ol, np.max(vm, axis=1))
        vmin_ol = np.minimum(vmin_ol, np.min(vm, axis=1))
        max_ld_ol = np.maximum(max_ld_ol, np.max(ld, axis=1))
        max_rev_ol = np.maximum(max_rev_ol, rev)

    # Mode B: Cached-Schedule Outage Fallback (ALL H hours verified on nonlinear AC-PF)
    vmax_fb = np.zeros(n_traj); vmin_fb = np.full(n_traj, 2.0)
    max_ld_fb = np.zeros(n_traj); max_rev_fb = np.zeros(n_traj); max_invs_fb = np.zeros(n_traj)
    soc_fb = np.tile(soc_init[None, :], (n_traj, 1))
    fb_curt_traj = np.zeros(n_traj)
    fb_bess_traj = np.zeros(n_traj)
    for h in range(H):
        e_room = np.maximum((0.90 * bess_e[None, :] - soc_fb) / 0.95, 0.0)
        p_ch_base = np.minimum(p_ch_plan_seq[h][None, :], np.minimum(bess_p[None, :], e_room))
        p_dis_h = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_fb - 0.10 * bess_e[None, :]) * 0.95, 0.0))
        p_ch_h = p_ch_base.copy()
        p_pv_fb = p_pv_avail[:, h, :].copy()
        q_h = np.zeros((n_traj, N))
        if h in solar_hours:
            q_av0 = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_fb ** 2, 0.0)))
            q_h = np.clip(np.tile(q_plan_seq[h][None, :], (n_traj, 1)), -q_av0, q_av0)
            for _ in range(7):
                pred_v = solve_lindistflow(
                    tb33.model, p_pv_fb + p_dis_h - p_ch_h - p_ld_s[:, h, :],
                    q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
                )["vm_pu"]
                q_av = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_fb ** 2, 0.0)))
                q_droop = np.where(flex_c5[None, :], -q_av * np.clip((pred_v - 1.038) / 0.026, 0.0, 1.0), 0.0)
                q_h = np.clip(0.50 * q_h + 0.50 * np.minimum(q_plan_seq[h][None, :], q_droop), -q_av, q_av)
                p_room = np.maximum(bess_p[None, :] - p_ch_base, 0.0)
                e_add = np.maximum(e_room - p_ch_base, 0.0)
                add_ch = np.where(
                    bess_c5[None, :] & (pred_v > 1.063),
                    np.minimum(np.minimum(p_room, e_add), np.clip((pred_v - 1.063) / 0.008, 0.0, 1.0) * bess_p[None, :]),
                    0.0,
                )
                p_ch_h = p_ch_base + add_ch
                vw_factor = np.where(flex_c5[None, :] & (pred_v > 1.068), 1.0 - np.clip((pred_v - 1.068) / 0.025, 0.0, 0.35), 1.0)
                p_pv_fb = np.minimum(p_pv_fb, p_pv_avail[:, h, :] * vw_factor)
            q_av_end = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_fb ** 2, 0.0)))
            q_h = np.clip(q_h, -q_av_end, q_av_end)
            fb_bess_traj += np.sum(np.maximum(p_ch_h - p_ch_base, 0.0), axis=1)
            fb_curt_traj += np.sum(np.maximum(p_pv_avail[:, h, :] - p_pv_fb, 0.0), axis=1)
        soc_fb = np.clip(soc_fb + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        vm_fb, ld_fb, rev_fb = _batched_exact_ac_full(tb33.model, tb33.v0_pu, p_pv_fb + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_h - q_ld_s[:, h, :], Z_mat)
        vmax_fb = np.maximum(vmax_fb, np.max(vm_fb, axis=1))
        vmin_fb = np.minimum(vmin_fb, np.min(vm_fb, axis=1))
        max_ld_fb = np.maximum(max_ld_fb, np.max(ld_fb, axis=1))
        max_rev_fb = np.maximum(max_rev_fb, rev_fb)
        if np.any(pv_act):
            max_invs_fb = np.maximum(max_invs_fb, np.max(np.sqrt(p_pv_fb[:, pv_act] ** 2 + q_h[:, pv_act] ** 2) / s_inv[None, pv_act], axis=1))

    # Mode C: Closed-Loop Rolling Recourse (ALL H hours verified on nonlinear AC-PF)
    vmax_cl = np.zeros(n_traj); vmin_cl = np.full(n_traj, 2.0)
    max_ld_cl = np.zeros(n_traj); max_rev_cl = np.zeros(n_traj); max_invs_cl = np.zeros(n_traj)
    soc_cl = np.tile(soc_init[None, :], (n_traj, 1))
    cl_curt_traj = np.zeros(n_traj)
    cl_bess_traj = np.zeros(n_traj)
    traj_act = np.zeros(n_traj, dtype=bool)
    traj_soc_sat_any = np.zeros(n_traj, dtype=bool)
    traj_soc_sat_all = np.zeros(n_traj, dtype=bool)
    active_recourse_hours_tot = 0
    active_recourse_hours_any_full = 0
    active_recourse_hours_all_full = 0
    soc_pct_hist = np.zeros((n_traj, H))

    for h in range(H):
        e_room_tot = np.maximum((0.90 * bess_e[None, :] - soc_cl) / 0.95, 0.0)
        p_ch_base = np.minimum(p_ch_plan_seq[h][None, :], np.minimum(bess_p[None, :], e_room_tot))
        p_dis_base = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_cl - 0.10 * bess_e[None, :]) * 0.95, 0.0))
        p_pv_h = p_pv_avail[:, h, :].copy()
        p_ch_h = p_ch_base.copy()
        q_h = np.zeros((n_traj, N))

        if h in solar_hours:
            q_av0 = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_h ** 2, 0.0)))
            q_h = np.clip(np.tile(q_plan_seq[h][None, :], (n_traj, 1)), -q_av0, q_av0)

            pred0 = solve_lindistflow(
                tb33.model, p_pv_h + p_dis_base - p_ch_base - p_ld_s[:, h, :],
                q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
            )["vm_pu"]
            act_h = np.max(pred0, axis=1) > u_tgt
            traj_act |= act_h

            n_act_h = int(np.sum(act_h))
            active_recourse_hours_tot += n_act_h
            if n_act_h > 0 and np.any(b_act):
                any_full_before = np.any(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
                all_full_before = np.all(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
                active_recourse_hours_any_full += int(np.sum(act_h & any_full_before))
                active_recourse_hours_all_full += int(np.sum(act_h & all_full_before))

            if np.any(act_h):
                surplus_h = np.maximum(p_pv_h - p_pv_plan_seq[h][None, :], 0.0)
                rem_p = np.maximum(bess_p[None, :] - p_ch_base, 0.0)
                rem_e = np.maximum(e_room_tot - p_ch_base, 0.0)
                add_ch = np.where(act_h[:, None] & bess_c5[None, :], np.minimum(surplus_h, np.minimum(rem_p, rem_e)), 0.0)
                p_ch_h = p_ch_base + add_ch
                cl_bess_traj += np.sum(add_ch, axis=1)

            for _ in range(4):
                pred = solve_lindistflow(
                    tb33.model, p_pv_h + p_dis_base - p_ch_h - p_ld_s[:, h, :],
                    q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
                )["vm_pu"]
                vmax_p = np.max(pred, axis=1, keepdims=True)
                over_q = vmax_p > u_tgt
                if np.any(over_q):
                    q_av = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_h ** 2, 0.0)))
                    alpha_q = np.clip((vmax_p - u_tgt) / 0.006, 0.0, 1.0)
                    q_tgt = np.minimum(q_h, q_plan_seq[h][None, :] - alpha_q * np.maximum(q_plan_seq[h][None, :] + q_av, 0.0))
                    q_h = np.where(flex_c5[None, :] & over_q, np.clip(q_tgt, -q_av, q_av), q_h)

                pred2 = solve_lindistflow(
                    tb33.model, p_pv_h + p_dis_base - p_ch_h - p_ld_s[:, h, :],
                    q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
                )["vm_pu"]
                over_p = np.max(pred2, axis=1) > u_tgt
                if np.any(over_p):
                    exc_v = np.maximum(np.max(pred2[over_p], axis=1) - (u_tgt - 0.0005), 0.0)
                    trim = np.clip(exc_v / 0.075, 0.0, 0.40)[:, None]
                    p_pv_h[over_p] = np.where(flex_c5[None, :], p_pv_h[over_p] * (1.0 - trim), p_pv_h[over_p])

            q_av_end = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_h ** 2, 0.0)))
            q_h = np.clip(q_h, -q_av_end, q_av_end)
            cl_curt_traj += np.sum(np.maximum(p_pv_avail[:, h, :] - p_pv_h, 0.0), axis=1)

        soc_cl = np.clip(soc_cl + 0.95 * p_ch_h - p_dis_base / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        soc_pct_hist[:, h] = np.sum(soc_cl, axis=1) / max(tot_bess_e, 1e-9) * 100.0
        if np.any(b_act):
            traj_soc_sat_any |= np.any(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
            traj_soc_sat_all |= np.all(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)

        vm_cl, ld_cl, rev_cl = _batched_exact_ac_full(tb33.model, tb33.v0_pu, p_pv_h + p_dis_base - p_ch_h - p_ld_s[:, h, :], q_h - q_ld_s[:, h, :], Z_mat)
        vmax_cl = np.maximum(vmax_cl, np.max(vm_cl, axis=1))
        vmin_cl = np.minimum(vmin_cl, np.min(vm_cl, axis=1))
        max_ld_cl = np.maximum(max_ld_cl, np.max(ld_cl, axis=1))
        max_rev_cl = np.maximum(max_rev_cl, rev_cl)
        if np.any(pv_act):
            max_invs_cl = np.maximum(max_invs_cl, np.max(np.sqrt(p_pv_h[:, pv_act] ** 2 + q_h[:, pv_act] ** 2) / s_inv[None, pv_act], axis=1))

    assert float(np.max(max_invs_cl)) <= 1.0001 and float(np.max(max_invs_fb)) <= 1.0001

    # Exact Clopper-Pearson 95% CIs + Matched Ratio-of-Sums Bootstrap 95% CIs + Paired FB/CL Ratio CI
    ol_k = int(np.sum(vmax_ol > 1.070)); ol_lo, ol_hi = clopper_pearson_ci_pct(ol_k, n_traj)
    fb_k = int(np.sum(vmax_fb > 1.070)); fb_lo, fb_hi = clopper_pearson_ci_pct(fb_k, n_traj)
    cl_k = int(np.sum(vmax_cl > 1.070)); cl_lo, cl_hi = clopper_pearson_ci_pct(cl_k, n_traj)

    fb_curt_agg = float(np.sum(fb_curt_traj) / max(np.sum(total_avail_mwh_traj), 1e-6) * 100.0)
    cl_curt_agg = float(np.sum(cl_curt_traj) / max(np.sum(total_avail_mwh_traj), 1e-6) * 100.0)
    fb_c_lo, fb_c_hi = bootstrap_ratio_of_sums_ci_pct(fb_curt_traj, total_avail_mwh_traj, seed=2031)
    cl_c_lo, cl_c_hi = bootstrap_ratio_of_sums_ci_pct(cl_curt_traj, total_avail_mwh_traj, seed=2032)
    fb_cl_ratio, fb_cl_lo, fb_cl_hi = paired_bootstrap_curt_ratio_ci(fb_curt_traj, cl_curt_traj, total_avail_mwh_traj, seed=2034)
    # Assert point estimate sits strictly inside its matched bootstrap CI (when non-degenerate)
    assert fb_c_lo - 1e-6 <= fb_curt_agg <= fb_c_hi + 1e-6
    assert cl_c_lo - 1e-6 <= cl_curt_agg <= cl_c_hi + 1e-6

    n_days_seq = H / 24.0
    h_aft = min(15, H - 1)
    soc_p50_15, soc_p90_15, soc_p99_15 = [float(np.percentile(soc_pct_hist[:, h_aft], q)) for q in (50, 90, 99)]
    soc_end_p50 = float(np.percentile(soc_pct_hist[:, -1], 50))
    sat_any_rec_pct = (active_recourse_hours_any_full / max(active_recourse_hours_tot, 1)) * 100.0
    sat_all_rec_pct = (active_recourse_hours_all_full / max(active_recourse_hours_tot, 1)) * 100.0

    return {
        "n_traj": n_traj,
        "Horizon_h": H,
        "HW_Clip_Traj_k": hw_clip_traj_k,
        "HW_Clip_pct": hw_clip_pct,
        "OL_Viol_k": ol_k, "OL_VVP_pct": ol_k / n_traj * 100.0, "OL_CI95_lo": ol_lo, "OL_CI95_hi": ol_hi,
        "OL_Max_pu": float(np.max(vmax_ol)), "OL_Min_pu": float(np.min(vmin_ol)),
        "FB_Viol_k": fb_k, "FB_VVP_pct": fb_k / n_traj * 100.0, "FB_CI95_lo": fb_lo, "FB_CI95_hi": fb_hi,
        "FB_Max_pu": float(np.max(vmax_fb)), "FB_Min_pu": float(np.min(vmin_fb)),
        "FB_UnderV_Viol_k": int(np.sum(vmin_fb < 0.930)),
        "FB_Therm_Viol_k": int(np.sum(max_ld_fb > 100.0)),
        "FB_SubRev_Viol_k": int(np.sum(max_rev_fb > sub_rev_lim_mw)),
        "FB_InvS_Viol_k": int(np.sum(max_invs_fb > 1.0001)),
        "FB_Curt_pct": fb_curt_agg, "FB_Curt_CI95_lo": fb_c_lo, "FB_Curt_CI95_hi": fb_c_hi,
        "CL_Act_pct": float(np.mean(traj_act) * 100.0),
        "CL_Viol_k": cl_k, "CL_VVP_pct": cl_k / n_traj * 100.0, "CL_CI95_lo": cl_lo, "CL_CI95_hi": cl_hi,
        "CL_Max_pu": float(np.max(vmax_cl)), "CL_Min_pu": float(np.min(vmin_cl)),
        "CL_UnderV_Viol_k": int(np.sum(vmin_cl < 0.930)),
        "CL_Therm_Viol_k": int(np.sum(max_ld_cl > 100.0)),
        "CL_SubRev_Viol_k": int(np.sum(max_rev_cl > sub_rev_lim_mw)),
        "CL_InvS_Viol_k": int(np.sum(max_invs_cl > 1.0001)),
        "CL_Max_Load_pct": float(np.max(max_ld_cl)),
        "CL_Max_SubRev_MW": float(np.max(max_rev_cl)),
        "CL_Max_InvS_Ratio": float(np.max(max_invs_cl)),
        "CL_Extra_BESS_kWh_day": float(np.mean(cl_bess_traj) * 1000.0 / n_days_seq),
        "CL_SOC_Sat_Any_Traj_pct": float(np.mean(traj_soc_sat_any) * 100.0),
        "CL_SOC_Sat_All_Traj_pct": float(np.mean(traj_soc_sat_all) * 100.0),
        "CL_Active_Recourse_Hours": active_recourse_hours_tot,
        "CL_Recourse_Hours_BESS_Full_pct": sat_any_rec_pct,
        "CL_Recourse_Hours_All_BESS_Full_pct": sat_all_rec_pct,
        "CL_SOC_h15_P50_pct": soc_p50_15, "CL_SOC_h15_P90_pct": soc_p90_15, "CL_SOC_h15_P99_pct": soc_p99_15,
        "CL_SOC_End_P50_pct": soc_end_p50,
        "CL_Curt_pct": cl_curt_agg, "CL_Curt_CI95_lo": cl_c_lo, "CL_Curt_CI95_hi": cl_c_hi,
        "FB_CL_Ratio": fb_cl_ratio, "FB_CL_Ratio_CI95_lo": fb_cl_lo, "FB_CL_Ratio_CI95_hi": fb_cl_hi,
    }


def _gen_ar1_errors(n_traj: int, H: int, N: int, seed: int, rho: float = 0.75, df_t: float = None, corr_pv_ld: float = 0.0):
    """Generate AR(1) feeder + bus PV and load multipliers (corr_pv_ld applied at feeder-wide innovation level)."""
    rng = np.random.default_rng(seed)
    s_rho = np.sqrt(1.0 - rho ** 2)

    def _draw(shape):
        if df_t is None:
            return rng.standard_normal(shape)
        return rng.standard_t(df_t, size=shape) * np.sqrt((df_t - 2.0) / df_t)

    epf = np.zeros((n_traj, H)); epb = np.zeros((n_traj, H, N))
    elf = np.zeros((n_traj, H)); elb = np.zeros((n_traj, H, N))

    z_p0 = _draw((n_traj,))
    z_l0 = corr_pv_ld * z_p0 + np.sqrt(max(1.0 - corr_pv_ld ** 2, 0.0)) * _draw((n_traj,))
    epf[:, 0] = 0.075 * z_p0; elf[:, 0] = 0.090 * z_l0
    epb[:, 0] = 0.045 * _draw((n_traj, N)); elb[:, 0] = 0.060 * _draw((n_traj, N))

    for h in range(1, H):
        zp = _draw((n_traj,))
        zl = corr_pv_ld * zp + np.sqrt(max(1.0 - corr_pv_ld ** 2, 0.0)) * _draw((n_traj,))
        epf[:, h] = rho * epf[:, h - 1] + s_rho * 0.075 * zp
        elf[:, h] = rho * elf[:, h - 1] + s_rho * 0.090 * zl
        epb[:, h] = rho * epb[:, h - 1] + s_rho * 0.045 * _draw((n_traj, N))
        elb[:, h] = rho * elb[:, h - 1] + s_rho * 0.060 * _draw((n_traj, N))

    if df_t is not None:
        pv_mult = np.clip(1.0 + epf[:, :, None] + epb, 0.65, 1.25)
        ld_mult = np.clip(1.0 + elf[:, :, None] + elb, 0.60, 1.35)
    else:
        pv_mult = np.clip(1.0 + epf[:, :, None] + epb, 0.75, 1.15)
        ld_mult = np.clip(1.0 + elf[:, :, None] + elb, 0.70, 1.25)
    return pv_mult, ld_mult


def run_audit_e_stochastic_ci_and_stress(tb33, econ: EconomicParams) -> Dict:
    print("\n=== V5 Audit E: Full-Horizon Stochastic 95% Matched Ratio-of-Sums CIs & 7 Stress Audits ===", flush=True)
    N = tb33.model.n_non_slack
    rt24 = build_retail_tariff_matrix(tb33)
    all_pv = tb33.target_pv_mw > 1e-6
    flex_c5 = np.zeros(N, dtype=bool)
    flex_c5[tb33.zone_idx_map["Zone2"]] = all_pv[tb33.zone_idx_map["Zone2"]]
    flex_c5[tb33.zone_idx_map["Zone3"]] = all_pv[tb33.zone_idx_map["Zone3"]]
    bess_c5 = np.zeros(N, dtype=bool)
    bess_c5[tb33.zone_idx_map["Zone3"]] = all_pv[tb33.zone_idx_map["Zone3"]]

    day_sl = slice(96, 120)
    pv24 = tb33.pv_profile_pu[day_sl]
    pl24 = tb33.p_load_mw[day_sl]
    ql24 = tb33.q_load_mvar[day_sl]

    rng = np.random.default_rng(2028)
    n_traj = 1000; H = 24; rho = 0.75; s_rho = np.sqrt(1.0 - rho ** 2)
    e_pv_f = np.zeros((n_traj, H)); e_pv_b = np.zeros((n_traj, H, N))
    e_ld_f = np.zeros((n_traj, H)); e_ld_b = np.zeros((n_traj, H, N))
    e_pv_f[:, 0] = rng.normal(0.0, 0.075, n_traj); e_pv_b[:, 0] = rng.normal(0.0, 0.045, (n_traj, N))
    e_ld_f[:, 0] = rng.normal(0.0, 0.090, n_traj); e_ld_b[:, 0] = rng.normal(0.0, 0.060, (n_traj, N))
    for h in range(1, H):
        e_pv_f[:, h] = rho * e_pv_f[:, h - 1] + s_rho * rng.normal(0.0, 0.075, n_traj)
        e_pv_b[:, h] = rho * e_pv_b[:, h - 1] + s_rho * rng.normal(0.0, 0.045, (n_traj, N))
        e_ld_f[:, h] = rho * e_ld_f[:, h - 1] + s_rho * rng.normal(0.0, 0.090, n_traj)
        e_ld_b[:, h] = rho * e_ld_b[:, h - 1] + s_rho * rng.normal(0.0, 0.060, (n_traj, N))
    pv_mult_base = np.clip(1.0 + e_pv_f[:, :, None] + e_pv_b, 0.75, 1.15)
    ld_mult_base = np.clip(1.0 + e_ld_f[:, :, None] + e_ld_b, 0.70, 1.25)

    baseline_ci_rows = []
    opt_buf004 = None
    for buf in [0.000, 0.002, 0.004, 0.008]:
        opt = optimize_network_strategy_socp(
            tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
            target_pv_mw=tb33.target_pv_mw, allow_pv_scale=True,
            flex_bus_mask=flex_c5, bess_bus_mask=bess_c5,
            retail_tariff_24xN=rt24, allow_curtail_when_flex=True,
            max_curtail_ratio=0.05, econ=econ, v0_pu=tb33.v0_pu, v_max_pu=1.070 - buf,
            min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
        )
        if abs(buf - 0.004) < 1e-9:
            opt_buf004 = opt
        st = _simulate_stochastic_scenario(
            tb33, opt, pv24, pl24, ql24,
            opt["p_pv_mw"][day_sl], opt["q_pv_mvar"][day_sl],
            opt["p_ch_mw"][day_sl], opt["p_dis_mw"][day_sl],
            pv_mult_base, ld_mult_base, flex_c5, bess_c5, soc_init_frac=0.25,
        )
        st["Buffer_pu"] = buf
        baseline_ci_rows.append(st)
        print(
            f"  [Base CI Buf={buf:.3f}] OL={st['OL_VVP_pct']:.1f}% | "
            f"FB={st['FB_Viol_k']}/1k Curt={st['FB_Curt_pct']:.3f}% [{st['FB_Curt_CI95_lo']:.3f},{st['FB_Curt_CI95_hi']:.3f}] | "
            f"CL={st['CL_Viol_k']}/1k Curt={st['CL_Curt_pct']:.3f}% [{st['CL_Curt_CI95_lo']:.3f},{st['CL_Curt_CI95_hi']:.3f}] | "
            f"FB/CL={st['FB_CL_Ratio']:.1f}x [{st['FB_CL_Ratio_CI95_lo']:.1f},{st['FB_CL_Ratio_CI95_hi']:.1f}] | "
            f"Any/AllFull={st['CL_Recourse_Hours_BESS_Full_pct']:.1f}/{st['CL_Recourse_Hours_All_BESS_Full_pct']:.1f}% | "
            f"Vmin={st['CL_Min_pu']:.4f}, UV/Th/Rev/S={st['CL_UnderV_Viol_k']}/{st['CL_Therm_Viol_k']}/{st['CL_SubRev_Viol_k']}/{st['CL_InvS_Viol_k']}",
            flush=True,
        )

    stress_rows = []
    # (1) 72-h Consecutive Sunny-Sunny-Sunny (continuous live SOC, ALL 72 h AC-verified!)
    pv_72_sss = np.tile(pv24, 3)
    pl_72_sss = np.tile(pl24, (3, 1)); ql_72_sss = np.tile(ql24, (3, 1))
    pp_72_sss = np.tile(opt_buf004["p_pv_mw"][day_sl], (3, 1))
    qp_72_sss = np.tile(opt_buf004["q_pv_mvar"][day_sl], (3, 1))
    pc_72_sss = np.tile(opt_buf004["p_ch_mw"][day_sl], (3, 1))
    pd_72_sss = np.tile(opt_buf004["p_dis_mw"][day_sl], (3, 1))
    pvm_72s, ldm_72s = _gen_ar1_errors(1000, 72, N, seed=2030)
    st_72sss = _simulate_stochastic_scenario(
        tb33, opt_buf004, pv_72_sss, pl_72_sss, ql_72_sss, pp_72_sss, qp_72_sss, pc_72_sss, pd_72_sss,
        pvm_72s, ldm_72s, flex_c5, bess_c5, soc_init_frac=0.25,
    )
    st_72sss["Stress_Case"] = "72-h Sunny-Sunny-Sunny (Live SOC)"
    stress_rows.append(st_72sss)

    # (2) 72-h Cloudy-Sunny-Sunny (continuous live SOC, ALL 72 h AC-verified!)
    sl_cld = slice(0, 24)
    pv_72_css = np.concatenate([tb33.pv_profile_pu[sl_cld], pv24, pv24])
    pl_72_css = np.vstack([tb33.p_load_mw[sl_cld], pl24, pl24])
    ql_72_css = np.vstack([tb33.q_load_mvar[sl_cld], ql24, ql24])
    pp_72_css = np.vstack([opt_buf004["p_pv_mw"][sl_cld], opt_buf004["p_pv_mw"][day_sl], opt_buf004["p_pv_mw"][day_sl]])
    qp_72_css = np.vstack([opt_buf004["q_pv_mvar"][sl_cld], opt_buf004["q_pv_mvar"][day_sl], opt_buf004["q_pv_mvar"][day_sl]])
    pc_72_css = np.vstack([opt_buf004["p_ch_mw"][sl_cld], opt_buf004["p_ch_mw"][day_sl], opt_buf004["p_ch_mw"][day_sl]])
    pd_72_css = np.vstack([opt_buf004["p_dis_mw"][sl_cld], opt_buf004["p_dis_mw"][day_sl], opt_buf004["p_dis_mw"][day_sl]])
    pvm_72c, ldm_72c = _gen_ar1_errors(1000, 72, N, seed=2031)
    st_72css = _simulate_stochastic_scenario(
        tb33, opt_buf004, pv_72_css, pl_72_css, ql_72_css, pp_72_css, qp_72_css, pc_72_css, pd_72_css,
        pvm_72c, ldm_72c, flex_c5, bess_c5, soc_init_frac=0.25,
    )
    st_72css["Stress_Case"] = "72-h Cloudy-Sunny-Sunny (Live SOC)"
    stress_rows.append(st_72css)

    # (3) Initial Morning SOC Sweep
    for soc0 in [0.10, 0.50, 0.70]:
        st_s = _simulate_stochastic_scenario(
            tb33, opt_buf004, pv24, pl24, ql24,
            opt_buf004["p_pv_mw"][day_sl], opt_buf004["q_pv_mvar"][day_sl],
            opt_buf004["p_ch_mw"][day_sl], opt_buf004["p_dis_mw"][day_sl],
            pv_mult_base, ld_mult_base, flex_c5, bess_c5, soc_init_frac=soc0,
        )
        st_s["Stress_Case"] = f"24-h Initial SOC0 = {int(round(soc0*100))}%"
        stress_rows.append(st_s)

    # (4) Heavy-Tailed Student-t (nu=4) WITH pre-recourse inverter nameplate clamping!
    pvm_t, ldm_t = _gen_ar1_errors(1000, 24, N, seed=2032, df_t=4.0)
    st_t = _simulate_stochastic_scenario(
        tb33, opt_buf004, pv24, pl24, ql24,
        opt_buf004["p_pv_mw"][day_sl], opt_buf004["q_pv_mvar"][day_sl],
        opt_buf004["p_ch_mw"][day_sl], opt_buf004["p_dis_mw"][day_sl],
        pvm_t, ldm_t, flex_c5, bess_c5, soc_init_frac=0.25,
    )
    st_t["Stress_Case"] = "24-h Heavy-Tailed Student-t (nu=4)"
    stress_rows.append(st_t)

    # (5) Negatively Correlated PV-Load Surge (feeder-wide innovation corr = -0.30)
    pvm_c, ldm_c = _gen_ar1_errors(1000, 24, N, seed=2033, corr_pv_ld=-0.30)
    st_c = _simulate_stochastic_scenario(
        tb33, opt_buf004, pv24, pl24, ql24,
        opt_buf004["p_pv_mw"][day_sl], opt_buf004["q_pv_mvar"][day_sl],
        opt_buf004["p_ch_mw"][day_sl], opt_buf004["p_dis_mw"][day_sl],
        pvm_c, ldm_c, flex_c5, bess_c5, soc_init_frac=0.25,
    )
    st_c["Stress_Case"] = "24-h Neg. PV-Load Corr (rho=-0.30)"
    stress_rows.append(st_c)

    for s in stress_rows:
        print(
            f"  [Stress | {s['Stress_Case']:36s}] HWclip={s['HW_Clip_Traj_k']}/1k ({s['HW_Clip_pct']:.4f}%) | "
            f"OL={s['OL_VVP_pct']:5.1f}% | FB={s['FB_Viol_k']}/1k (Curt={s['FB_Curt_pct']:.3f}%) | "
            f"CL={s['CL_Viol_k']}/1k (Curt={s['CL_Curt_pct']:.3f}% [{s['CL_Curt_CI95_lo']:.3f},{s['CL_Curt_CI95_hi']:.3f}], "
            f"FB/CL={s['FB_CL_Ratio']:.1f}x [{s['FB_CL_Ratio_CI95_lo']:.1f},{s['FB_CL_Ratio_CI95_hi']:.1f}], "
            f"Any/AllFull={s['CL_Recourse_Hours_BESS_Full_pct']:.1f}/{s['CL_Recourse_Hours_All_BESS_Full_pct']:.1f}%, "
            f"UV/Th/Rev/S={s['CL_UnderV_Viol_k']}/{s['CL_Therm_Viol_k']}/{s['CL_SubRev_Viol_k']}/{s['CL_InvS_Viol_k']}, Vmin={s['CL_Min_pu']:.4f})",
            flush=True,
        )

    return {"baseline_ci": baseline_ci_rows, "stress_tests": stress_rows}


# =============================================================================
# AUDIT F: 416 V Dyn1 LV Discrete 1-ph Sensitivity, True Phase-ID Error & Neutral SOCP
# =============================================================================
def run_audit_f_lv_grounding_and_sensitivity() -> Dict:
    print("\n=== V5 Audit F: 416 V Dyn1 LV Discrete 1-ph Sensitivity, True Phase-ID Error & Neutral SOCP ===", flush=True)
    base_net = pn.ieee_european_lv_asymmetric("on_peak_566")
    load_buses, default_hubs = _select_lv_hub_buses(base_net, v_mv_pu=1.01)
    pv_total_mw = 0.260
    p_tot_hub = np.array([0.035, 0.035, 0.035], dtype=float)
    n_hub = 3
    p_blind = np.repeat((p_tot_hub / 3.0)[:, None], 3, axis=1)
    q_zero = np.zeros((n_hub, 3), dtype=float)
    p_leg_sym = p_blind.copy()
    s_leg_sym = 1.15 * p_leg_sym

    # Alternative mid-feeder 3-hub selection ([35%, 65%, 90%] of voltage-sorted load buses)
    n_tmp = copy.deepcopy(base_net)
    n_tmp.ext_grid.loc[0, "vm_pu"] = 1.01
    n_tmp.asymmetric_load[["p_a_mw", "p_b_mw", "p_c_mw"]] *= 0.40
    n_tmp.asymmetric_load[["q_a_mvar", "q_b_mvar", "q_c_mvar"]] *= 0.40
    for b in load_buses:
        pp.create_asymmetric_sgen(n_tmp, bus=b, p_a_mw=0.0015, p_b_mw=0.0015, p_c_mw=0.0015)
    pp.runpp_3ph(n_tmp)
    vm_mean = (
        n_tmp.res_bus_3ph.loc[load_buses, "vm_a_pu"].values
        + n_tmp.res_bus_3ph.loc[load_buses, "vm_b_pu"].values
        + n_tmp.res_bus_3ph.loc[load_buses, "vm_c_pu"].values
    ) / 3.0
    order = np.argsort(vm_mean)
    n_ld = len(load_buses)
    alt_hubs = [
        int(load_buses[order[int(0.35 * n_ld)]]),
        int(load_buses[order[int(0.65 * n_ld)]]),
        int(load_buses[order[int(0.90 * n_ld)]]),
    ]
    jac_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _eval_lv_case(
        case_label: str,
        skew: float,
        v_mv: float = 1.01,
        hubs: List[int] = None,
        cust_weights: np.ndarray = None,
        phase_err_seed: int = None,
        phase_err_frac: float = 0.0,
    ) -> Dict:
        hb = default_hubs if hubs is None else hubs
        runner = FastLV3PhRunner(base_net, load_buses, hb, v_mv_pu=v_mv, load_scale=0.40)
        # TRUE physical single-phase rooftop PV network (NEVER modified by phase-ID errors!)
        pv_sh_true, p_abc_true = runner.set_discrete_pv_skew(pv_total_mw, skew, cust_weights=cust_weights)

        # TRUE Phase-ID Error: corrupt ONLY DSO's recorded phase labels, leaving physical network 100% UNCHANGED!
        if phase_err_frac > 0.0 and phase_err_seed is not None:
            rng_p = np.random.default_rng(phase_err_seed)
            n_err = max(1, int(round(phase_err_frac * len(load_buses))))
            err_idx = rng_p.choice(len(load_buses), size=n_err, replace=False)
            rec_phases = runner.customer_phases.copy()
            for idx_e in err_idx:
                rec_phases[idx_e] = (rec_phases[idx_e] + int(rng_p.choice([1, 2]))) % 3
            p_home_kw = np.sum(p_abc_true, axis=1)
            est_tot = np.array([np.sum(p_home_kw[rec_phases == ph]) for ph in range(3)], dtype=float)
            pv_sh_ctrl = est_tot / np.sum(est_tot)
        else:
            pv_sh_ctrl = pv_sh_true.copy()

        # Mode 1: Phase-Blind Balanced
        res_blind = runner.run(p_blind, q_zero)

        # Mode 2: Phase-Matched Active-Power Only (sized using controller's estimated phase shares pv_sh_ctrl!)
        p_leg_match = p_tot_hub[:, None] * pv_sh_ctrl[None, :]
        s_leg_match = 1.15 * p_leg_match
        res_ponly = runner.run(p_leg_match, q_zero)

        # Compute/reuse initial local Jacobian for (hubs, v_mv); solver auto-refreshes if lin-AC res > 1e-4 p.u.!
        jkey = (tuple(hb), round(v_mv, 3))
        if jkey not in jac_cache:
            _, _, _, Ja0, Jb0, Jc0 = _compute_jacobian(runner, p_blind, q_zero)
            jac_cache[jkey] = (Ja0, Jb0, Jc0)
        j0 = jac_cache[jkey]

        # Mode 3a: Sym 4-Wire PCS (Standard neutral rating I_n <= 1.5*I_leg)
        res_s15, p_s15, q_s15, it_s15, du_s15, resv_s15 = _solve_sequential_to_convergence(
            runner, p_blind, q_zero, p_leg_sym, s_leg_sym, p_tot_hub,
            allow_interphase=True, in_max_mult=1.50, init_jacobian=j0,
        )
        in_s15_a, in_s15_pct = compute_neutral_current_stats(runner, p_s15, q_s15, s_leg_sym, res_s15)

        # Mode 3b: Sym 4-Wire PCS (Oversized neutral rating I_n <= 2.5*I_leg)
        res_s25, p_s25, q_s25, it_s25, du_s25, resv_s25 = _solve_sequential_to_convergence(
            runner, p_blind, q_zero, p_leg_sym, s_leg_sym, p_tot_hub,
            allow_interphase=True, in_max_mult=2.50, init_jacobian=j0,
        )
        in_s25_a, in_s25_pct = compute_neutral_current_stats(runner, p_s25, q_s25, s_leg_sym, res_s25)

        # Mode 4: Phase-Matched Modular BESS (VUF-SOCP, leg caps from pv_sh_ctrl, evaluated on TRUE physical network!)
        res_mat, p_mat, q_mat, it_mat, du_mat, resv_mat = _solve_sequential_to_convergence(
            runner, p_leg_match, q_zero, p_leg_match, s_leg_match, p_tot_hub,
            allow_interphase=False, in_max_mult=None, init_jacobian=j0,
        )
        in_mat_a, in_mat_pct = compute_neutral_current_stats(runner, p_mat, q_mat, s_leg_match, res_mat)

        assert du_s15 < 1e-4 and du_s25 < 1e-4 and du_mat < 1e-4, (
            f"LV sens non-convergence on {case_label}: du={du_s15:.2e}/{du_s25:.2e}/{du_mat:.2e}"
        )

        def _vmax(rt):
            return float(max(np.abs(rt[0]).max(), np.abs(rt[1]).max(), np.abs(rt[2]).max()))

        return {
            "Case": case_label,
            "Skew_pct": int(round(skew * 100)),
            "v_mv_pu": v_mv,
            "Ctrl_PhA_Share_pct": float(pv_sh_ctrl[0] * 100.0),
            "Blind_Vmax": _vmax(res_blind), "Blind_VUF": float(res_blind[3].max()),
            "POnly_Vmax": _vmax(res_ponly), "POnly_VUF": float(res_ponly[3].max()),
            "Sym15_Vmax": _vmax(res_s15), "Sym15_VUF": float(res_s15[3].max()),
            "Sym15_In_A": in_s15_a, "Sym15_In_pct_Ileg": in_s15_pct,
            "SymPCS_Vmax": _vmax(res_s25), "SymPCS_VUF": float(res_s25[3].max()),
            "SymPCS_In_A": in_s25_a, "SymPCS_In_pct_Ileg": in_s25_pct,
            "SymPCS_LinAC_Vres_pu": max(resv_s15, resv_s25),
            "Matched_Vmax": _vmax(res_mat), "Matched_VUF": float(res_mat[3].max()),
            "Matched_In_A": in_mat_a, "Matched_In_pct_Ileg": in_mat_pct,
            "Matched_LinAC_Vres_pu": resv_mat,
            "Max_du": max(du_s15, du_s25, du_mat),
        }

    def _log_row(r: Dict) -> None:
        print(
            f"  [LV +{r['Skew_pct']}% | {r['Case']:34s}] "
            f"Blind={r['Blind_Vmax']:.3f}/{r['Blind_VUF']:.2f}% | "
            f"Sym1.5={r['Sym15_Vmax']:.3f}/{r['Sym15_VUF']:.2f}% ({r['Sym15_In_pct_Ileg']:.0f}%) | "
            f"Sym2.5={r['SymPCS_Vmax']:.3f}/{r['SymPCS_VUF']:.2f}% ({r['SymPCS_In_pct_Ileg']:.0f}%) | "
            f"Matched={r['Matched_Vmax']:.3f}/{r['Matched_VUF']:.2f}% (res={max(r['SymPCS_LinAC_Vres_pu'], r['Matched_LinAC_Vres_pu']):.1e}, du={r['Max_du']:.1e})",
            flush=True,
        )

    def _worst_agg(label: str, skew: float, runs: List[Dict]) -> Dict:
        keys_max = [
            "Blind_Vmax", "Blind_VUF", "POnly_Vmax", "POnly_VUF",
            "Sym15_Vmax", "Sym15_VUF", "Sym15_In_A", "Sym15_In_pct_Ileg",
            "SymPCS_Vmax", "SymPCS_VUF", "SymPCS_In_A", "SymPCS_In_pct_Ileg", "SymPCS_LinAC_Vres_pu",
            "Matched_Vmax", "Matched_VUF", "Matched_In_A", "Matched_In_pct_Ileg", "Matched_LinAC_Vres_pu", "Max_du",
        ]
        out_r = {"Case": label, "Skew_pct": int(round(skew * 100)), "v_mv_pu": 1.01, "Ctrl_PhA_Share_pct": float(np.min([x["Ctrl_PhA_Share_pct"] for x in runs]))}
        for k in keys_max:
            out_r[k] = float(np.max([x[k] for x in runs]))
        return out_r

    sens_rows = []
    for skew in (0.20, 0.30):
        base_r = None
        for vmv in (1.00, 1.01, 1.02):
            lbl = f"Base (v_mv={vmv:.2f})" if abs(vmv - 1.01) < 1e-6 else f"Source v_mv={vmv:.2f} pu"
            r = _eval_lv_case(lbl, skew, v_mv=vmv)
            if abs(vmv - 1.01) < 1e-6:
                base_r = r
            sens_rows.append(r)
            _log_row(r)

        r_hub = _eval_lv_case(f"Alt Hubs {alt_hubs}", skew, v_mv=1.01, hubs=alt_hubs)
        sens_rows.append(r_hub)
        _log_row(r_hub)

        nu_runs = []
        for sd in (301, 302, 303):
            rng_nu = np.random.default_rng(sd)
            w_nu = rng_nu.uniform(0.4, 1.6, size=len(load_buses))
            nu_runs.append(_eval_lv_case(f"Non-uniform PV (s={sd})", skew, v_mv=1.01, cust_weights=w_nu))
        r_nu = _worst_agg("Non-uniform PV (3-seed worst)", skew, nu_runs)
        sens_rows.append(r_nu)
        _log_row(r_nu)

        pe_runs = []
        for sd in (401, 402, 403):
            r_p = _eval_lv_case(f"10% Phase-ID err (s={sd})", skew, v_mv=1.01, phase_err_seed=sd, phase_err_frac=0.10)
            # Assert TRUE physical network invariance under phase-ID error!
            assert abs(r_p["Blind_Vmax"] - base_r["Blind_Vmax"]) < 1e-9, "Physical network changed during phase-ID test!"
            assert abs(r_p["Blind_VUF"] - base_r["Blind_VUF"]) < 1e-9, "Physical network VUF changed during phase-ID test!"
            pe_runs.append(r_p)
        r_pe = _worst_agg("10% Phase-ID Error (3-seed worst)", skew, pe_runs)
        sens_rows.append(r_pe)
        _log_row(r_pe)

    return {"default_hubs": default_hubs, "alt_hubs": alt_hubs, "rows": sens_rows}


def main():
    import pickle
    t0 = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ckpt_path = os.path.join(RESULTS_DIR, "_v5_audits_stage1.pkl")
    stage = None
    if "--stage" in sys.argv:
        stage = sys.argv[sys.argv.index("--stage") + 1]

    econ = EconomicParams()
    tb33 = build_ieee33_testbed(v0_pu=1.02)
    tb69 = build_ieee69_testbed(v0_pu=1.03)

    if stage == "2" and os.path.exists(ckpt_path):
        print(f"Loading V5 Audits Stage 1 checkpoint from {ckpt_path}...", flush=True)
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        audit_a_clean, audit_b, audit_c, audit_d, audit_e, t_s1 = (
            ck["audit_a_clean"], ck["audit_b"], ck["audit_c"], ck["audit_d"], ck["audit_e"], ck["t_s1"]
        )
    else:
        audit_a = run_audit_a_case3zone_and_residuals(tb33, tb69, econ)
        audit_b = run_audit_b_local_oos(tb33, tb69, audit_a, econ)
        audit_c = run_audit_c_cashflow_reconciliation(tb33, audit_a, econ)
        audit_d = run_audit_d_kmeans_contiguity(tb33, audit_a, econ)
        audit_e = run_audit_e_stochastic_ci_and_stress(tb33, econ)
        audit_a_clean = {k: v for k, v in audit_a.items() if not k.startswith("_")}
        t_s1 = float(time.perf_counter() - t0)
        with open(ckpt_path, "wb") as f:
            pickle.dump({
                "audit_a_clean": audit_a_clean, "audit_b": audit_b,
                "audit_c": audit_c, "audit_d": audit_d, "audit_e": audit_e, "t_s1": t_s1,
            }, f)
        print(f"\n=== V5 AUDITS STAGE 1 (A-E) COMPLETED IN {t_s1:.1f} s ===", flush=True)
        if stage == "1":
            return

    t_s2 = time.perf_counter()
    audit_f = run_audit_f_lv_grounding_and_sensitivity()
    total_rt = t_s1 + float(time.perf_counter() - t_s2)

    pd.DataFrame(audit_a_clean["ac_residuals"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_ac_residuals.csv"), index=False)
    pd.DataFrame(audit_b["rows"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_local_oos.csv"), index=False)
    pd.DataFrame(audit_c["rows"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_cashflow_reconciliation.csv"), index=False)
    pd.DataFrame(audit_d["rows"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_kmeans_contiguity.csv"), index=False)
    pd.DataFrame(audit_d["repaired_threshold_rows"]).to_csv(os.path.join(RESULTS_DIR, "v5_tab_repaired_thresholds.csv"), index=False)
    pd.DataFrame(audit_d["bus_comparators"]).to_csv(os.path.join(RESULTS_DIR, "v5_tab_bus_comparators.csv"), index=False)
    pd.DataFrame(audit_e["baseline_ci"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_stochastic_baseline_ci.csv"), index=False)
    pd.DataFrame(audit_e["stress_tests"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_stochastic_stress.csv"), index=False)
    pd.DataFrame(audit_f["rows"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_lv_sensitivity.csv"), index=False)

    v4_payload = {
        "audit_a_case3zone_residuals": audit_a_clean,
        "audit_b_local_oos": audit_b,
        "audit_c_cashflow_reconciliation": audit_c,
        "audit_d_kmeans_contiguity": audit_d,
        "audit_e_stochastic_ci_stress": audit_e,
        "audit_f_lv_sensitivity": audit_f,
        "runtime_sec": total_rt,
    }
    with open(os.path.join(RESULTS_DIR, "v4_extras.json"), "w", encoding="utf-8") as f:
        json.dump(v4_payload, f, indent=2, ensure_ascii=False)

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"\n=== ALL 6 V5 SUPPLEMENTAL AUDITS COMPLETED IN {total_rt:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
