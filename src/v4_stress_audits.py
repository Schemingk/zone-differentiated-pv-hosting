"""
V4 Supplemental Experiments & Audits for Electric Power Systems Research (EPSR).

Directly addresses every methodological, statistical, auditability, and sensitivity
item raised in Round 3 External Peer Review while preserving exact consistency with
the frozen V3 core studies (`results_v2/v2_summary.json`):

  - Audit A: Matched single-factor comparator `Case 3-Zone (Yellow+Red Q+DOE, 0 BESS)`
             on IEEE 33-bus, IEEE 69-bus, and the 3 stylized tariff archetypes, PLUS
             complete Nonlinear AC Constraint Residuals across all 11 strategies on
             both feeders (QP-vs-AC voltage gap, max/min AC voltage, branch thermal,
             substation reverse flow, inverter apparent-power ratio, complementarity,
             and QP-vs-AC loss difference).
  - Audit B: Strict Out-of-Sample `Case 5-Local` validation: fit zone-specific
             Volt-Var parameters (V3, V4) ONLY on Days 0-3 (96 h seasonal typical),
             report exact training/test sample counts and RMSE in normalized p.u. of
             Q_avail (with Mvar in parentheses), and evaluate out-of-sample on
             held-out Day 4 (clear-sky peak) AND 100 unseen stochastic trajectories.
  - Audit C: Auditable 25-year Cash-Flow & Loss-Inclusive Social NPV Reconciliation
             Table mapping annualized objective F algebraically to 25-year Investor
             NPV and Social NPV (showing PV degradation wedge, BESS throughput wear,
             and QP-vs-AC loss difference with <1e-6 MCNY closure error).
  - Audit D: Automated R-Matrix k-means Spatial Contiguity & Candidate-Bus Reassignment
             Audit (k=2..6 on IEEE 33-bus), including radial-tree connected-component
             counts, deterministic contiguous-zone repair, and AC feasibility/NPV check.
  - Audit E: Exact 95% Clopper-Pearson & Bootstrap CIs, Hourly SOC Percentiles &
             Active-Recourse SOC-Saturation Rates on baseline 24-h AR(1) (seed=2028),
             PLUS 5 targeted operational stress tests (1,000 trajectories each,
             Buf=0.004, seed=2030):
               (E1) 72-h consecutive Sunny-Sunny-Sunny (live SOC, no nightly reset)
               (E2) 72-h Cloudy-Sunny-Sunny sequence (live SOC)
               (E3) Initial morning SOC sweep SOC_0 in {10%, 25%, 50%, 70%}
               (E4) Heavy-tailed Student-t (nu=4) AR(1) forecast errors
               (E5) Negatively correlated PV-load surge (rho_pv_ld = -0.30)
  - Audit F: 416 V Dyn1 LV VUF-SOCP Grounding & Sensitivity Matrix at +20%/+30% skew:
               - Post-solve linearized-vs-nonlinear AC voltage & VUF residuals
               - 4-wire PCS neutral current ratio |I_a + I_b + I_c| / I_leg_max
               - Source voltage sweep v_mv in {1.00, 1.01, 1.02} p.u.
               - Alternative mid-feeder 3-hub placement
               - Randomized non-uniform customer PV shares (3 seeds)
               - 10% phase-identification misassignment error (3 seeds)
"""

import copy
import json
import os
import sys
import time
from collections import deque
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fast_hc import solve_lindistflow, solve_batched_zbus_bfs
from network_model import build_ieee33_testbed, make_ac_pf_runner
from ieee69_model import build_ieee69_testbed
from economics import EconomicParams, default_export_tariff, evaluate_project_economics
from strategies import optimize_network_strategy_socp, evaluate_strategy_with_ac_verification
from v2_suite import (
    build_retail_tariff_matrix,
    screen_feeder_zones,
    kmeans_sensitivity_zones,
    _run_local_voltvar_sized_case,
    _run_case5_true_local_verification,
)
from lv_threephase_v2 import (
    FastLV3PhRunner,
    _select_lv_hub_buses,
    _compute_jacobian,
    _solve_vuf_socp_step,
    _solve_sequential_to_convergence,
    _A_ROT,
    _A2_ROT,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results_v2")


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1-alpha) Clopper-Pearson binomial confidence interval in percent."""
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo * 100.0, hi * 100.0


def bootstrap_mean_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 2031) -> Tuple[float, float]:
    """95% percentile bootstrap confidence interval for sample mean."""
    rng_b = np.random.default_rng(seed)
    n = len(arr)
    idx = rng_b.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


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
# AUDIT A: Case 3-Zone Comparator & Complete AC Constraint Residuals (11 Cases)
# =============================================================================
def run_audit_a_case3zone_and_residuals(tb33, tb69, econ: EconomicParams) -> Dict:
    print("\n=== V4 Audit A: Case 3-Zone Single-Factor Comparator & Complete AC Constraint Residuals ===", flush=True)
    out = {"case3_zone": {}, "ac_residuals": [], "case3_zone_regimes": [], "_res33": {}, "_res69": {}}

    for flabel, tb in [("IEEE 33-bus", tb33), ("IEEE 69-bus", tb69)]:
        N = tb.model.n_non_slack
        T = tb.p_load_mw.shape[0]
        ac_pp = make_ac_pf_runner(tb.net, tb.model)
        ac = _fast_exact_ac_runner(tb)
        # Cross-verify fast exact AC runner against pandapower NR on midday peak hour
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
            v_limit_pu=1.066, base_loss_mwh=base_loss_mwh,
        )
        res_2a_tuned = _run_local_voltvar_sized_case(
            tb, ac, rt24, econ, "Case 2a-Tuned (Auto-Ref)", (tb.v0_pu - 0.06, tb.v0_pu - 0.02, tb.v0_pu + 0.02, 1.068),
            v_limit_pu=1.066, base_loss_mwh=base_loss_mwh,
        )

        qp_specs = [
            ("Case 1 (Rigid)", np.zeros(N, dtype=bool), np.zeros(N, dtype=bool), None, False),
            ("Case 2b (Coord Q)", all_pv, np.zeros(N, dtype=bool), None, False),
            ("Case 3 (Uniform DOE)", all_pv, np.zeros(N, dtype=bool), None, True),
            ("Case 3-Zone (Yel+Red DOE)", flex_yr, np.zeros(N, dtype=bool), None, True),
            ("Case 4 (Uniform BESS)", all_pv, all_pv, np.where(all_pv, 0.40, 0.0), True),
            ("Case 5 (Red-Only BESS)", flex_yr, bess_red, None, True),
            ("Case 7 (Yellow+Red BESS)", flex_yr, bess_yr, None, True),
            ("Case 6 (Unrestricted Opt)", all_pv, all_pv, None, True),
        ]

        res_map = {}
        opt_map = {}
        ordered_names = []
        for cname, fmask, bmask, fratio, acurt in qp_specs:
            opt = optimize_network_strategy_socp(
                tb.model, tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights,
                target_pv_mw=tb.target_pv_mw, allow_pv_scale=True,
                flex_bus_mask=fmask, bess_bus_mask=bmask,
                retail_tariff_24xN=rt24, fixed_bess_ratio_mwh_per_mw=fratio,
                allow_curtail_when_flex=acurt, max_curtail_ratio=0.05, econ=econ, v0_pu=tb.v0_pu,
            )
            res = evaluate_strategy_with_ac_verification(
                cname, cname, opt, ac,
                tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights, rt24, econ,
                base_loss_mwh=base_loss_mwh,
            )
            res_map[cname] = res
            opt_map[cname] = opt
            ordered_names.append(cname)
            if cname == "Case 1 (Rigid)":
                res_map[res_2a_catb.case_name] = res_2a_catb
                res_map[res_2a_tuned.case_name] = res_2a_tuned
                ordered_names.extend([res_2a_catb.case_name, res_2a_tuned.case_name])

        res_c5_loc, _ = _run_case5_true_local_verification(
            tb, ac, res_map["Case 5 (Red-Only BESS)"], rt24, econ, base_loss_mwh=base_loss_mwh
        )
        res_map[res_c5_loc.case_name] = res_c5_loc
        c5_idx = ordered_names.index("Case 5 (Red-Only BESS)")
        ordered_names.insert(c5_idx + 1, res_c5_loc.case_name)

        # Save Case 3-Zone full row
        r3z = res_map["Case 3-Zone (Yel+Red DOE)"]
        m3z = r3z.metrics
        snpv_c3 = res_map["Case 3 (Uniform DOE)"].metrics["social_npv_wan"] / 100.0
        npv_c3 = res_map["Case 3 (Uniform DOE)"].metrics["npv_wan"] / 100.0
        ds_c6 = res_map["Case 6 (Unrestricted Opt)"].metrics["social_npv_wan"] / 100.0 - snpv_c3
        dn_c6 = res_map["Case 6 (Unrestricted Opt)"].metrics["npv_wan"] / 100.0 - npv_c3

        c3z_row = {
            "Feeder": flabel,
            "Case": "Case 3-Zone (Yel+Red DOE)",
            "PV_Total_MW": m3z["pv_total_mw"],
            "Z1_PV_MW": float(r3z.pv_cap_bus_mw[z1_idx].sum()),
            "Z2_PV_MW": float(r3z.pv_cap_bus_mw[z2_idx].sum()),
            "Z3_PV_MW": float(r3z.pv_cap_bus_mw[z3_idx].sum()),
            "BESS_Total_MWh": m3z["bess_total_mwh"],
            "Z1_BESS_MWh": 0.0,
            "Z2_BESS_MWh": 0.0,
            "Z3_BESS_MWh": 0.0,
            "PV_Capex_MCNY": m3z["pv_capex_wan"] / 100.0,
            "BESS_Capex_MCNY": 0.0,
            "Total_Capex_MCNY": m3z["total_capex_wan"] / 100.0,
            "Obj_F_MCNY_yr": m3z["obj_total_cost_F_wan"] / 100.0,
            "Ann_NetBen_MCNY_yr": m3z["ann_net_benefit_wan"] / 100.0,
            "Ann_Social_NetBen_MCNY_yr": m3z["ann_social_net_benefit_wan"] / 100.0,
            "NPV_MCNY": m3z["npv_wan"] / 100.0,
            "Social_NPV_MCNY": m3z["social_npv_wan"] / 100.0,
            "dNPV_vs_C3_MCNY": m3z["npv_wan"] / 100.0 - npv_c3,
            "dSocial_NPV_vs_C3_MCNY": m3z["social_npv_wan"] / 100.0 - snpv_c3,
            "Incr_NPV_Share_vs_C6_pct": (m3z["npv_wan"] / 100.0 - npv_c3) / max(dn_c6, 1e-6) * 100.0,
            "Incr_Social_NPV_Share_vs_C6_pct": (m3z["social_npv_wan"] / 100.0 - snpv_c3) / max(ds_c6, 1e-6) * 100.0,
            "IRR_pct": m3z["irr_pct"],
            "DPP_yr": m3z["dpp_yr"],
            "LCOE_CNY_kWh": m3z["lcoe_cny_kwh"],
            "Loss_MWh": m3z["ann_loss_mwh"],
            "Curt_pct": m3z["curtail_rate_pct"],
            "SelfUse_pct": m3z["self_use_rate_pct"],
            "Max_V_pu": m3z["ac_max_v_pu"],
            "Min_V_pu": m3z["ac_min_v_pu"],
            "Max_Load_pct": m3z["ac_max_loading_pct"],
            "Sub_Rev_MW": m3z["ac_max_sub_rev_mw"],
            "Max_Grid_Simult": m3z["max_grid_simult"],
            "Max_Bess_Simult": m3z["max_simult_ch_dis"],
            "QP_Vars": m3z["n_vars"],
            "QP_Constraints": m3z["n_constraints"],
            "Solve_ms": m3z["solve_time_ms"],
        }
        out["case3_zone"][flabel] = c3z_row

        # Single-factor decomposition vs Case 3-Zone!
        snpv_3z = c3z_row["Social_NPV_MCNY"]
        snpv_c5 = res_map["Case 5 (Red-Only BESS)"].metrics["social_npv_wan"] / 100.0
        snpv_c7 = res_map["Case 7 (Yellow+Red BESS)"].metrics["social_npv_wan"] / 100.0
        snpv_c6 = res_map["Case 6 (Unrestricted Opt)"].metrics["social_npv_wan"] / 100.0
        print(
            f"  [{flabel}] Case 3-Zone: PV={c3z_row['PV_Total_MW']:.2f} MW, F={c3z_row['Obj_F_MCNY_yr']:.3f}M, "
            f"InvNPV={c3z_row['NPV_MCNY']:.2f}M, SocNPV={snpv_3z:.2f}M (vs C3: {snpv_3z - snpv_c3:+.3f}M), "
            f"Loss={c3z_row['Loss_MWh']:.1f} MWh, Vmax={c3z_row['Max_V_pu']:.4f} p.u.",
            flush=True,
        )
        print(
            f"    Single-factor storage ladder (fixed Yellow+Red Q+DOE): "
            f"C3-Zone(0 BESS)={snpv_3z:.2f}M -> C5(Red)={snpv_c5:.2f}M ({snpv_c5-snpv_3z:+.2f}M) -> "
            f"C7(Yel+Red)={snpv_c7:.2f}M ({snpv_c7-snpv_3z:+.2f}M, {(snpv_c7-snpv_3z)/(snpv_c6-snpv_3z)*100:.1f}% of C6-C3Z) -> "
            f"C6(All)={snpv_c6:.2f}M ({snpv_c6-snpv_3z:+.2f}M)",
            flush=True,
        )

        # Complete AC constraint residuals across all 11 strategies
        sub_rev_lim_mw = tb.model.sub_rev_ratio * tb.model.sub_s_max_mva  # 5.04 MW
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
            # Linearized QP active loss estimate: sum w_t * r_pu/v0^2 * (P_br^2 + Q_br^2)
            p_br = ldf["p_br_mw"]
            q_br = ldf["q_br_mvar"]
            qp_loss_mwh = float(np.sum(w_t[:, None] * (tb.model.r_pu[None, :] / (tb.v0_pu ** 2)) * (p_br ** 2 + q_br ** 2)))

            # Inverter apparent power ratio max(sqrt(P^2+Q^2) / (1.10 * P_cap))
            pv_act = r.pv_cap_bus_mw > 1e-6
            if np.any(pv_act):
                s_inv_act = 1.10 * r.pv_cap_bus_mw[pv_act][None, :]
                s_app = np.sqrt(r.p_pv_mw[:, pv_act] ** 2 + r.q_pv_mvar[:, pv_act] ** 2)
                max_inv_s_ratio = float(np.max(s_app / s_inv_act))
                max_q_ratio = float(np.max(np.abs(r.q_pv_mvar[:, pv_act]) / s_inv_act))
            else:
                max_inv_s_ratio = 0.0
                max_q_ratio = 0.0

            # Cross-verify peak-voltage hour directly with pandapower NR (<1e-5 p.u. agreement)
            t_pk_v = int(np.argmax(np.max(r.ac_vm_pu, axis=1)))
            r_pp_pk = ac_pp(p_inj[t_pk_v], q_inj[t_pk_v])
            assert abs(float(np.max(r_pp_pk["vm_pu"])) - m["ac_max_v_pu"]) < 1e-5, (
                f"{flabel} {cname} NR vs Z-bus peak V mismatch"
            )

            # Assertions: strict AC physical feasibility on every single strategy!
            assert m["ac_max_v_pu"] <= 1.07001, f"{flabel} {cname} Vmax={m['ac_max_v_pu']:.5f} > 1.070"
            assert m["ac_min_v_pu"] >= 0.92999, f"{flabel} {cname} Vmin={m['ac_min_v_pu']:.5f} < 0.930"
            assert m["ac_max_loading_pct"] <= 100.001, f"{flabel} {cname} Load={m['ac_max_loading_pct']:.2f}% > 100%"
            assert m["ac_max_sub_rev_mw"] <= sub_rev_lim_mw + 1e-3, f"{flabel} {cname} SubRev={m['ac_max_sub_rev_mw']:.3f} > {sub_rev_lim_mw}"
            assert max_inv_s_ratio <= 1.0005, f"{flabel} {cname} InvS ratio={max_inv_s_ratio:.5f} > 1.0"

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

    # Also run Case 3-Zone across the 3 stylized tariff archetypes on IEEE 33-bus
    N33 = tb33.model.n_non_slack
    rt24_33 = build_retail_tariff_matrix(tb33)
    all_pv_33 = tb33.target_pv_mw > 1e-6
    flex_yr_33 = np.zeros(N33, dtype=bool)
    flex_yr_33[tb33.zone_idx_map["Zone2"]] = all_pv_33[tb33.zone_idx_map["Zone2"]]
    flex_yr_33[tb33.zone_idx_map["Zone3"]] = all_pv_33[tb33.zone_idx_map["Zone3"]]
    fast_ac33 = _fast_exact_ac_runner(tb33)
    FX = 7.20

    t24_B = np.full(24, 1.25)
    for h in (0, 1, 2, 3, 4, 5, 6, 23): t24_B[h] = 1.00
    for h in (10, 11, 12, 13, 14, 15): t24_B[h] = 1.08
    for h in (17, 18, 19, 20, 21): t24_B[h] = 2.55
    ret_B = np.tile(t24_B[:, None], (1, N33))
    exp_B = np.full(24, 0.22); exp_B[10:16] = 0.072
    econ_B = EconomicParams(
        pv_capex_cny_per_kw=6120.0, bess_e_capex_cny_per_kwh=1300.0, bess_p_capex_cny_per_kw=580.0,
        loss_cost_cny_per_kwh=1.10, export_tariff_24h=exp_B,
    )
    pv_B = np.clip(tb33.pv_profile_pu * 1.12, 0.0, 0.96)

    t24_C = np.full(24, 1.55)
    for h in (0, 1, 2, 3, 4, 5, 6, 23): t24_C[h] = 1.37
    for h in (9, 10, 11, 12, 13, 14, 15, 16, 17): t24_C[h] = 1.94
    for h in (18, 19, 20, 21): t24_C[h] = 1.78
    ret_C = np.tile(t24_C[:, None], (1, N33))
    exp_C = np.full(24, 0.68); exp_C[10:16] = 0.58
    econ_C = EconomicParams(
        pv_capex_cny_per_kw=5760.0, bess_e_capex_cny_per_kwh=1220.0, bess_p_capex_cny_per_kw=580.0,
        loss_cost_cny_per_kwh=1.20, export_tariff_24h=exp_C,
    )
    pv_C = np.clip(tb33.pv_profile_pu * 1.06, 0.0, 0.93)

    for rname, rmat, ec, pvp in [
        ("Archetype A: China Post-136 TOU", rt24_33, EconomicParams(), tb33.pv_profile_pu),
        ("Archetype B: Duck-Curve Low-Export", ret_B, econ_B, pv_B),
        ("Archetype C: Tropical High-Load C&I", ret_C, econ_C, pv_C),
    ]:
        opt = optimize_network_strategy_socp(
            tb33.model, tb33.p_load_mw, tb33.q_load_mvar, pvp, tb33.day_weights,
            tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=flex_yr_33,
            bess_bus_mask=np.zeros(N33, dtype=bool), retail_tariff_24xN=rmat,
            allow_curtail_when_flex=True, max_curtail_ratio=0.05, econ=ec, v0_pu=tb33.v0_pu,
        )
        res = evaluate_strategy_with_ac_verification(
            "Case 3-Zone", "Case 3-Zone", opt, fast_ac33,
            tb33.p_load_mw, tb33.q_load_mvar, pvp, tb33.day_weights, rmat, ec,
            base_loss_mwh=out["_base_loss_33"],
        )
        m = res.metrics
        out["case3_zone_regimes"].append({
            "Regime": rname,
            "Strategy": "Case 3-Zone (Yel+Red DOE)",
            "PV_MW": m["pv_total_mw"],
            "BESS_MWh": 0.0,
            "Vmax_pu": m["ac_max_v_pu"],
            "Loss_MWh": m["ann_loss_mwh"],
            "Obj_F_MUSD_yr": m["obj_total_cost_F_wan"] * 1e4 / FX / 1e6,
            "NPV_MUSD": m["npv_wan"] * 1e4 / FX / 1e6,
            "Social_NPV_MUSD": m["social_npv_wan"] * 1e4 / FX / 1e6,
        })
        print(f"  [Case 3-Zone | {rname:35s}] PV={m['pv_total_mw']:.2f}, SocNPV=${m['social_npv_wan']*1e4/FX/1e6:.2f}M, F=${m['obj_total_cost_F_wan']*1e4/FX/1e6:.3f}M", flush=True)

    return out


# =============================================================================
# AUDIT B: Strict Out-of-Sample Case 5-Local Validation
# =============================================================================
def run_audit_b_local_oos(tb33, tb69, audit_a: Dict, econ: EconomicParams) -> Dict:
    print("\n=== V4 Audit B: Strict Out-of-Sample Case 5-Local Validation (Train Days 0-3 -> Eval Day 4 & 100 Unseen Traj) ===", flush=True)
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
        s_inv_flex = np.where(flex_mask, 1.10 * pv_cap, 0.0)

        # Strict chronological split: Train = Days 0-3 (t in 0..95, pv > 0.05), Test = Held-out Day 4 (t in 96..119, pv > 0.05)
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

            # Enforce IEEE 1547-2018 minimum Volt-Var slope width dv >= 0.020 p.u. for local stability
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
                "u_train_max": float(np.max(u_tr)), "u_test_max": float(np.max(u_te)),
                "rmse_train_pu": rmse_tr_pu, "rmse_test_pu": rmse_te_pu,
                "rmse_train_mvar": rmse_tr_mvar, "rmse_test_mvar": rmse_te_mvar,
            }

        fit_y = _fit_oos_curve(z2_idx)
        fit_r = _fit_oos_curve(z3_idx)
        v3_bus = np.where(r_mask, fit_r["v3"], fit_y["v3"])
        v4_bus = np.where(r_mask, fit_r["v4"], fit_y["v4"])

        # Simulate full 120 h with OOS-fitted curves (converged damped fixed-point equilibrium)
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
                    q_t = 0.80 * q_t + 0.20 * q_tgt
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
        # Cross-verify held-out Day 4 peak directly with pandapower NR
        t_pk4 = 96 + int(np.argmax(np.max(res_oos.ac_vm_pu[96:120], axis=1)))
        r_pp4 = ac_pp(p_pv_loc[t_pk4] + p_dis_loc[t_pk4] - p_ch_loc[t_pk4] - tb.p_load_mw[t_pk4], q_loc[t_pk4] - tb.q_load_mvar[t_pk4])
        day4_vmax = float(np.max(r_pp4["vm_pu"]))

        # Evaluate OOS controller on 100 unseen stochastic 24-h clear-sky trajectories (seed=2029)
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
        pav24 = (pv24[:, None] * pv_cap[None, :])[None, :, :] * pvm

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
                    qh = 0.80 * qh + 0.20 * qtgt
                    add_c = np.where((bess_e[None, :] > 1e-6) & (vm > 1.055), np.minimum(np.minimum(bess_p[None, :], e_room) - pch, np.clip((vm - 1.055) / 0.012, 0.0, 1.0) * bess_p[None, :]), 0.0)
                    pch = np.clip(pch + np.maximum(add_c, 0.0), 0.0, np.minimum(bess_p[None, :], e_room))
                    vw = np.where(flex_mask[None, :] & (vm > 1.062), 1.0 - np.clip((vm - 1.062) / 0.008, 0.0, 0.80), 1.0)
                    ppv = 0.80 * ppv + 0.20 * np.minimum(pav24[:, h, :], pav24[:, h, :] * vw)
                    if np.max(np.abs(vm - vm_prev)) < 2e-5:
                        break
                    vm_prev = vm
            soc_s = np.clip(soc_s + eta * pch - pdis / eta, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
            curt_s += np.sum(np.maximum(pav24[:, h, :] - ppv, 0.0), axis=1)
            vm_ac_s = solve_batched_zbus_bfs(tb.model, ppv + pdis - pch - pl24[:, h, :], qh - ql24[:, h, :], v0_pu=tb.v0_pu, n_iter=8, Z_mat=Z_mat)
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
            f"  [{flabel}] OOS Fit (Train Days 0-3): Y(V3={fit_y['v3']:.3f}, V4={fit_y['v4']:.3f}, n={fit_y['n_train']}/{fit_y['n_test_day4']}, "
            f"RMSE_tr={fit_y['rmse_train_pu']:.3f}, RMSE_day4={fit_y['rmse_test_pu']:.3f} pu) | "
            f"R(V3={fit_r['v3']:.3f}, V4={fit_r['v4']:.3f}, n={fit_r['n_train']}/{fit_r['n_test_day4']}, "
            f"RMSE_tr={fit_r['rmse_train_pu']:.3f}, RMSE_day4={fit_r['rmse_test_pu']:.3f} pu)\n"
            f"    Held-out Day4 Vmax={day4_vmax:.4f}, 120h SocNPV={rec['OOS_120h_SocNPV_MCNY']:.2f}M, Curt={rec['OOS_120h_Curt_pct']:.2f}% | "
            f"100 Unseen Traj: Viol={n_viol_s}/100 (95% CI [{ci_lo:.2f}%, {ci_hi:.2f}%]), Vmax={rec['Unseen100_Vmax_pu']:.4f}, Curt={stoch_curt_pct:.2f}%",
            flush=True,
        )

    return {"rows": oos_rows}


# =============================================================================
# AUDIT C: Auditable 25-Year Cash-Flow & Social NPV Reconciliation Table
# =============================================================================
def run_audit_c_cashflow_reconciliation(tb33, audit_a: Dict, econ: EconomicParams) -> Dict:
    print("\n=== V4 Audit C: Auditable 25-Year Cash-Flow & Social NPV Reconciliation (IEEE 33-Bus) ===", flush=True)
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
        "Case 3 (Uniform DOE)",
        "Case 3-Zone (Yel+Red DOE)",
        "Case 4 (Uniform BESS)",
        "Case 5 (Red-Only BESS)",
        "Case 7 (Yellow+Red BESS)",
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
        soc_npv = inv_npv + pv_loss_sav_25

        # Exact algebraic reconciliation with QP annualized objective F
        F_mcny = m["obj_total_cost_F_wan"] / 100.0
        a25_f0_minus_f = A25 * (F0_mcny - F_mcny)

        # Reconciling items
        deg_wedge = -(A25 - A25_deg) * yr1_gross_rev
        yr1_bess_wear = float(np.sum(w_t[:, None] * (res.p_ch_mw + res.p_dis_mw)) * (0.02 * 1000.0 / 1e6))
        bess_wear_pv = A25 * yr1_bess_wear
        # QP linearized loss cost vs exact AC loss cost
        p_inj = res.p_pv_mw + res.p_dis_mw - res.p_ch_mw - tb33.p_load_mw
        q_inj = res.q_pv_mvar - tb33.q_load_mvar
        ldf = solve_lindistflow(tb33.model, p_inj, q_inj, v0_pu=tb33.v0_pu, loss_compensated=False, n_iter=0)
        qp_loss_mwh = float(np.sum(w_t[:, None] * (tb33.model.r_pu[None, :] / (tb33.v0_pu ** 2)) * (ldf["p_br_mw"] ** 2 + ldf["q_br_mvar"] ** 2)))
        ac_minus_qp_loss_cost_yr1 = (m["ann_loss_mwh"] - qp_loss_mwh) * 1000.0 * econ.loss_cost_cny_per_kwh / 1e6
        loss_lin_diff_pv = -A25 * ac_minus_qp_loss_cost_yr1

        reconciled_soc_npv = a25_f0_minus_f + deg_wedge + bess_wear_pv + loss_lin_diff_pv
        closure_err = abs(reconciled_soc_npv - soc_npv)

        assert abs(inv_npv - m["npv_wan"] / 100.0) < 1e-4, f"InvNPV mismatch: {inv_npv} vs {m['npv_wan']/100}"
        assert abs(soc_npv - m["social_npv_wan"] / 100.0) < 1e-4, f"SocNPV mismatch: {soc_npv} vs {m['social_npv_wan']/100}"
        assert closure_err < 1e-3, f"Reconciliation closure error too large for {cname}: {closure_err}"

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
            "Social_NPV_MCNY": soc_npv,
            "Opt_F_MCNY_yr": F_mcny,
            "A25_F0_minus_F_MCNY": a25_f0_minus_f,
            "Deg_Wedge_MCNY": deg_wedge,
            "BESS_Wear_PV_MCNY": bess_wear_pv,
            "Loss_Diff_PV_MCNY": loss_lin_diff_pv,
            "Reconciled_Social_NPV_MCNY": reconciled_soc_npv,
            "Closure_Error_MCNY": closure_err,
        })
        print(
            f"  [{cname:25s}] InvNPV={inv_npv:5.2f} + LossPV={pv_loss_sav_25:4.2f} = SocNPV={soc_npv:5.2f}M | "
            f"A25*(F0-F)={a25_f0_minus_f:5.2f} + Deg({deg_wedge:+.2f}) + Wear({bess_wear_pv:+.2f}) + LossDiff({loss_lin_diff_pv:+.2f}) = {reconciled_soc_npv:5.2f}M (err={closure_err:.2e})",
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
        },
        "rows": rows,
    }


# =============================================================================
# AUDIT D: k-Means Spatial Contiguity & Candidate-Bus Reassignment (k=2..6)
# =============================================================================
def _count_connected_components(model, bus_idxs: np.ndarray) -> List[List[int]]:
    """Return connected components (lists of non-slack indices) of a subset on the undirected radial tree."""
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
    """
    Deterministic spatial-contiguity post-processing for k-means zones:
    Keep the largest connected component of each cluster as its core; reassign any
    disconnected minor fragment to the adjacent cluster in the radial tree with the
    closest mean diagonal resistance R_ii. Repeat until every zone is a single connected subtree.
    """
    N = model.n_non_slack
    # Build full undirected radial adjacency (non-slack nodes; also link children of slack together via slack if needed)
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
            # Keep largest component (tie-break by highest mean R_ii to preserve downstream Red tail)
            comps.sort(key=lambda c: (len(c), float(np.mean(r_diag[c]))), reverse=True)
            for frag in comps[1:]:
                # Find neighboring zones adjacent to this fragment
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


def run_audit_d_kmeans_contiguity(tb33, base_loss_33: float, econ: EconomicParams) -> Dict:
    print("\n=== V4 Audit D: k-Means Spatial Contiguity, Candidate-Bus Reassignment & Repaired-Zone Check ===", flush=True)
    N = tb33.model.n_non_slack
    rt24 = build_retail_tariff_matrix(tb33)
    fast_ac = _fast_exact_ac_runner(tb33)
    all_pv = tb33.target_pv_mw > 1e-6
    cand_idxs = [tb33.model.bus_to_idx[b - 1] for b in tb33.candidate_pv_buses_1idx]

    # Reference physical 3-zone policy grade at each candidate PV bus
    ref_scr = screen_feeder_zones(tb33, tb33.base_pv_mw)
    ref_grade_by_idx = {}
    for z, idxs in tb33.zone_idx_map.items():
        g = ref_scr["zones"][z]["Zone_Grade"]
        for i in idxs:
            ref_grade_by_idx[int(i)] = g

    rows = []
    for k in (2, 3, 4, 5, 6):
        raw_map = kmeans_sensitivity_zones(tb33.model, k=k)
        rep_map = _repair_to_contiguous_zones(tb33.model, raw_map)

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
            # Count candidate PV buses whose Green/Yellow/Red grade differs from physical 3-zone baseline
            n_reassigned_cand = sum(1 for i in cand_idxs if grade_by_idx[i] != ref_grade_by_idx[i])
            # Count candidate PV buses that switch between Green (no flex/BESS) and Yellow/Red (flex+BESS under C7)
            n_c7_policy_change = sum(
                1 for i in cand_idxs
                if (grade_by_idx[i] == "Green") != (ref_grade_by_idx[i] == "Green")
            )

            opt = optimize_network_strategy_socp(
                tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
                tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=fm, bess_bus_mask=bm_yr,
                retail_tariff_24xN=rt24, econ=econ, v0_pu=tb33.v0_pu,
            )
            res = evaluate_strategy_with_ac_verification(
                f"k={k} {variant}", f"k={k} {variant}", opt, fast_ac,
                tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights, rt24, econ,
                base_loss_mwh=base_loss_33,
            )
            m = res.metrics
            assert m["ac_max_v_pu"] <= 1.07001 and m["ac_max_loading_pct"] <= 100.001
            rows.append({
                "k": k,
                "Variant": variant,
                "Active_Zones": len(zmap),
                "Disconn_Zones": raw_disconn_zones if variant == "Raw k-means" else rep_disconn_zones,
                "Total_Components": raw_tot_comps if variant == "Raw k-means" else rep_tot_comps,
                "Cand_Grade_Changes_of_13": n_reassigned_cand,
                "Cand_C7_Policy_Changes_of_13": n_c7_policy_change,
                "C7_PV_MW": m["pv_total_mw"],
                "C7_BESS_MWh": m["bess_total_mwh"],
                "C7_Social_NPV_MCNY": m["social_npv_wan"] / 100.0,
                "C7_AC_Vmax_pu": m["ac_max_v_pu"],
                "C7_AC_Load_pct": m["ac_max_loading_pct"],
            })
            print(
                f"  [k={k} | {variant:19s}] Disconn={rows[-1]['Disconn_Zones']}/{len(zmap)} (comps={rows[-1]['Total_Components']}), "
                f"CandGradeChg={n_reassigned_cand}/13 (C7-policy chg={n_c7_policy_change}/13) | "
                f"PV={m['pv_total_mw']:.2f} MW, BESS={m['bess_total_mwh']:.2f} MWh, SocNPV={m['social_npv_wan']/100:.2f}M, Vmax={m['ac_max_v_pu']:.4f}",
                flush=True,
            )

    return {"rows": rows}


# =============================================================================
# AUDIT E: Stochastic 95% CIs, SOC Saturation & 5 New Stress Tests (72h/SOC0/t/corr)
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
    """Reusable multi-hour (24 h or 72 h) stochastic evaluator for Modes A, B, and C with live SOC."""
    n_traj, H, N = pv_mult.shape
    Z_mat = tb33.model.R + 1j * tb33.model.X
    pv_cap = opt["pv_cap_mw"]
    bess_e = opt["bess_e_mwh"]
    bess_p = opt["bess_p_mw"]
    s_inv = 1.10 * pv_cap
    soc_init = soc_init_frac * bess_e
    b_act = bess_e > 1e-6
    tot_bess_e = float(np.sum(bess_e))

    p_ld_s = p_ld_base_seq[None, :, :] * ld_mult
    q_ld_s = q_ld_base_seq[None, :, :] * ld_mult
    p_pv_avail = (pv_prof_seq[:, None] * pv_cap[None, :])[None, :, :] * pv_mult
    total_avail_mwh_traj = np.sum(p_pv_avail, axis=(1, 2))
    solar_hours = set(h for h in range(H) if pv_prof_seq[h] > 1e-4)

    # Mode A: Open-Loop Day-Ahead Schedule (fixed inverter Q & BESS P clamped only to physical SOC; slack bus clears mismatch)
    vmax_ol = np.zeros(n_traj)
    soc_ol = np.tile(soc_init[None, :], (n_traj, 1))
    for h in range(H):
        p_ch_h = np.minimum(p_ch_plan_seq[h][None, :], np.maximum((0.90 * bess_e[None, :] - soc_ol) / 0.95, 0.0))
        p_dis_h = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_ol - 0.10 * bess_e[None, :]) * 0.95, 0.0))
        soc_ol = np.clip(soc_ol + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        if h in solar_hours:
            p_inj = p_pv_avail[:, h, :] + p_dis_h - p_ch_h - p_ld_s[:, h, :]
            q_inj = q_plan_seq[h][None, :] - q_ld_s[:, h, :]
            vm = solve_batched_zbus_bfs(tb33.model, p_inj, q_inj, v0_pu=tb33.v0_pu, n_iter=8, Z_mat=Z_mat)
            vmax_ol = np.maximum(vmax_ol, np.max(vm, axis=1))

    # Mode B: Communication-Outage Local Fallback
    vmax_fb = np.zeros(n_traj)
    soc_fb = np.tile(soc_init[None, :], (n_traj, 1))
    fb_curt_traj = np.zeros(n_traj)
    fb_bess_traj = np.zeros(n_traj)
    for h in range(H):
        if h not in solar_hours:
            p_ch_h = np.minimum(p_ch_plan_seq[h][None, :], np.maximum((0.90 * bess_e[None, :] - soc_fb) / 0.95, 0.0))
            p_dis_h = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_fb - 0.10 * bess_e[None, :]) * 0.95, 0.0))
            soc_fb = np.clip(soc_fb + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
            continue
        e_room = np.maximum((0.90 * bess_e[None, :] - soc_fb) / 0.95, 0.0)
        p_ch_base = np.minimum(p_ch_plan_seq[h][None, :], np.minimum(bess_p[None, :], e_room))
        p_dis_h = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_fb - 0.10 * bess_e[None, :]) * 0.95, 0.0))
        p_ch_h = p_ch_base.copy()
        p_pv_fb = p_pv_avail[:, h, :].copy()
        q_h = np.tile(q_plan_seq[h][None, :], (n_traj, 1))
        for _ in range(7):
            pred_v = solve_lindistflow(
                tb33.model, p_pv_fb + p_dis_h - p_ch_h - p_ld_s[:, h, :],
                q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
            )["vm_pu"]
            q_av = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_fb ** 2, 0.0)))
            q_droop = np.where(flex_c5[None, :], -q_av * np.clip((pred_v - 1.038) / 0.026, 0.0, 1.0), 0.0)
            q_h = 0.50 * q_h + 0.50 * np.minimum(q_plan_seq[h][None, :], q_droop)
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
        fb_bess_traj += np.sum(np.maximum(p_ch_h - p_ch_base, 0.0), axis=1)
        fb_curt_traj += np.sum(np.maximum(p_pv_avail[:, h, :] - p_pv_fb, 0.0), axis=1)
        soc_fb = np.clip(soc_fb + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        vm_fb = solve_batched_zbus_bfs(tb33.model, p_pv_fb + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, n_iter=8, Z_mat=Z_mat)
        vmax_fb = np.maximum(vmax_fb, np.max(vm_fb, axis=1))

    # Mode C: Closed-Loop Rolling Recourse
    vmax_cl = np.zeros(n_traj)
    soc_cl = np.tile(soc_init[None, :], (n_traj, 1))
    cl_curt_traj = np.zeros(n_traj)
    cl_bess_traj = np.zeros(n_traj)
    traj_act = np.zeros(n_traj, dtype=bool)
    traj_soc_sat = np.zeros(n_traj, dtype=bool)
    active_recourse_hours_tot = 0
    active_recourse_hours_bess_full = 0
    soc_pct_hist = np.zeros((n_traj, H))

    for h in range(H):
        if h not in solar_hours:
            p_ch_h = np.minimum(p_ch_plan_seq[h][None, :], np.maximum((0.90 * bess_e[None, :] - soc_cl) / 0.95, 0.0))
            p_dis_h = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_cl - 0.10 * bess_e[None, :]) * 0.95, 0.0))
            soc_cl = np.clip(soc_cl + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
            soc_pct_hist[:, h] = np.sum(soc_cl, axis=1) / max(tot_bess_e, 1e-9) * 100.0
            continue

        e_room_tot = np.maximum((0.90 * bess_e[None, :] - soc_cl) / 0.95, 0.0)
        p_ch_base = np.minimum(p_ch_plan_seq[h][None, :], np.minimum(bess_p[None, :], e_room_tot))
        p_dis_base = np.minimum(p_dis_plan_seq[h][None, :], np.maximum((soc_cl - 0.10 * bess_e[None, :]) * 0.95, 0.0))
        p_pv_h = p_pv_avail[:, h, :].copy()
        q_h = np.tile(q_plan_seq[h][None, :], (n_traj, 1))

        pred0 = solve_lindistflow(
            tb33.model, p_pv_h + p_dis_base - p_ch_base - p_ld_s[:, h, :],
            q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
        )["vm_pu"]
        act_h = np.max(pred0, axis=1) > u_tgt
        traj_act |= act_h

        # Measure how often active recourse triggers when BESS headroom is already exhausted (at least one Red BESS >= 89.5%)
        n_act_h = int(np.sum(act_h))
        active_recourse_hours_tot += n_act_h
        if n_act_h > 0 and np.any(b_act):
            full_before = np.any(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
            active_recourse_hours_bess_full += int(np.sum(act_h & full_before))

        p_ch_h = p_ch_base.copy()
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
                q_h = np.where(flex_c5[None, :] & over_q, np.maximum(q_tgt, -q_av), q_h)

            pred2 = solve_lindistflow(
                tb33.model, p_pv_h + p_dis_base - p_ch_h - p_ld_s[:, h, :],
                q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
            )["vm_pu"]
            over_p = np.max(pred2, axis=1) > u_tgt
            if np.any(over_p):
                exc_v = np.maximum(np.max(pred2[over_p], axis=1) - (u_tgt - 0.0005), 0.0)
                trim = np.clip(exc_v / 0.075, 0.0, 0.40)[:, None]
                p_pv_h[over_p] = np.where(flex_c5[None, :], p_pv_h[over_p] * (1.0 - trim), p_pv_h[over_p])

        soc_cl = np.clip(soc_cl + 0.95 * p_ch_h - p_dis_base / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
        soc_pct_hist[:, h] = np.sum(soc_cl, axis=1) / max(tot_bess_e, 1e-9) * 100.0
        if np.any(b_act):
            traj_soc_sat |= np.any(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
        cl_curt_traj += np.sum(np.maximum(p_pv_avail[:, h, :] - p_pv_h, 0.0), axis=1)
        vm_cl = solve_batched_zbus_bfs(tb33.model, p_pv_h + p_dis_base - p_ch_h - p_ld_s[:, h, :], q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, n_iter=8, Z_mat=Z_mat)
        vmax_cl = np.maximum(vmax_cl, np.max(vm_cl, axis=1))

    # Summarize with exact Clopper-Pearson 95% CIs and Bootstrap 95% CIs
    ol_k = int(np.sum(vmax_ol > 1.070)); ol_lo, ol_hi = clopper_pearson_ci_pct(ol_k, n_traj)
    fb_k = int(np.sum(vmax_fb > 1.070)); fb_lo, fb_hi = clopper_pearson_ci_pct(fb_k, n_traj)
    cl_k = int(np.sum(vmax_cl > 1.070)); cl_lo, cl_hi = clopper_pearson_ci_pct(cl_k, n_traj)

    fb_curt_vec = fb_curt_traj / np.maximum(total_avail_mwh_traj, 1e-6) * 100.0
    cl_curt_vec = cl_curt_traj / np.maximum(total_avail_mwh_traj, 1e-6) * 100.0
    fb_c_lo, fb_c_hi = bootstrap_mean_ci(fb_curt_vec, seed=2031)
    cl_c_lo, cl_c_hi = bootstrap_mean_ci(cl_curt_vec, seed=2032)

    fb_curt_agg = float(np.sum(fb_curt_traj) / max(np.sum(total_avail_mwh_traj), 1e-6) * 100.0)
    cl_curt_agg = float(np.sum(cl_curt_traj) / max(np.sum(total_avail_mwh_traj), 1e-6) * 100.0)
    n_days_seq = H / 24.0

    # Sample afternoon peak SOC percentiles (hour 15 of Day 1, and last hour of sequence)
    h_aft = min(15, H - 1)
    soc_p50_15, soc_p90_15, soc_p99_15 = [float(np.percentile(soc_pct_hist[:, h_aft], q)) for q in (50, 90, 99)]
    soc_end_p50 = float(np.percentile(soc_pct_hist[:, -1], 50))
    sat_recourse_pct = (active_recourse_hours_bess_full / max(active_recourse_hours_tot, 1)) * 100.0

    return {
        "n_traj": n_traj,
        "Horizon_h": H,
        "OL_Viol_k": ol_k, "OL_VVP_pct": ol_k / n_traj * 100.0, "OL_CI95_lo": ol_lo, "OL_CI95_hi": ol_hi,
        "OL_Max_pu": float(np.max(vmax_ol)),
        "FB_Viol_k": fb_k, "FB_VVP_pct": fb_k / n_traj * 100.0, "FB_CI95_lo": fb_lo, "FB_CI95_hi": fb_hi,
        "FB_Max_pu": float(np.max(vmax_fb)),
        "FB_Curt_pct": fb_curt_agg, "FB_Curt_CI95_lo": fb_c_lo, "FB_Curt_CI95_hi": fb_c_hi,
        "CL_Act_pct": float(np.mean(traj_act) * 100.0),
        "CL_Viol_k": cl_k, "CL_VVP_pct": cl_k / n_traj * 100.0, "CL_CI95_lo": cl_lo, "CL_CI95_hi": cl_hi,
        "CL_Max_pu": float(np.max(vmax_cl)),
        "CL_Extra_BESS_kWh_day": float(np.mean(cl_bess_traj) * 1000.0 / n_days_seq),
        "CL_SOC_Sat_Traj_pct": float(np.mean(traj_soc_sat) * 100.0),
        "CL_Active_Recourse_Hours": active_recourse_hours_tot,
        "CL_Recourse_Hours_BESS_Full_pct": sat_recourse_pct,
        "CL_SOC_h15_P50_pct": soc_p50_15, "CL_SOC_h15_P90_pct": soc_p90_15, "CL_SOC_h15_P99_pct": soc_p99_15,
        "CL_SOC_End_P50_pct": soc_end_p50,
        "CL_Curt_pct": cl_curt_agg, "CL_Curt_CI95_lo": cl_c_lo, "CL_Curt_CI95_hi": cl_c_hi,
    }


def _gen_ar1_errors(n_traj: int, H: int, N: int, seed: int, rho: float = 0.75, df_t: float = None, corr_pv_ld: float = 0.0):
    """Generate AR(1) feeder + bus PV and load multipliers (Gaussian or scaled Student-t, optional PV-load correlation)."""
    rng = np.random.default_rng(seed)
    s_rho = np.sqrt(1.0 - rho ** 2)

    def _draw(shape):
        if df_t is None:
            return rng.standard_normal(shape)
        # Scaled Student-t with unit variance: Var(t_nu) = nu/(nu-2)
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
        # Wider clipping bounds for heavy-tailed Student-t so tail extremes actually manifest
        pv_mult = np.clip(1.0 + epf[:, :, None] + epb, 0.65, 1.25)
        ld_mult = np.clip(1.0 + elf[:, :, None] + elb, 0.60, 1.35)
    else:
        pv_mult = np.clip(1.0 + epf[:, :, None] + epb, 0.75, 1.15)
        ld_mult = np.clip(1.0 + elf[:, :, None] + elb, 0.70, 1.25)
    return pv_mult, ld_mult


def run_audit_e_stochastic_ci_and_stress(tb33, econ: EconomicParams) -> Dict:
    print("\n=== V4 Audit E: Stochastic 95% CIs, SOC Saturation & 5 Multi-Day / Tail Stress Audits ===", flush=True)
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

    # Exact baseline AR(1) (seed=2028) matching Study 4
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
            f"  [Base CI Buf={buf:.3f}] OL={st['OL_VVP_pct']:.1f}% [{st['OL_CI95_lo']:.1f},{st['OL_CI95_hi']:.1f}] | "
            f"FB={st['FB_Viol_k']}/1000 [0,{st['FB_CI95_hi']:.2f}%] Curt={st['FB_Curt_pct']:.3f}% [{st['FB_Curt_CI95_lo']:.3f},{st['FB_Curt_CI95_hi']:.3f}] | "
            f"CL={st['CL_Viol_k']}/1000 [0,{st['CL_CI95_hi']:.2f}%] Curt={st['CL_Curt_pct']:.3f}% [{st['CL_Curt_CI95_lo']:.3f},{st['CL_Curt_CI95_hi']:.3f}] | "
            f"RecourseHrsFull={st['CL_Recourse_Hours_BESS_Full_pct']:.1f}% ({st['CL_Active_Recourse_Hours']} hrs), SOC15(P50/P90)={st['CL_SOC_h15_P50_pct']:.1f}/{st['CL_SOC_h15_P90_pct']:.1f}%",
            flush=True,
        )

    # 5 Targeted Stress Tests at default planning buffer Buf = 0.004 (1,000 trajectories each!)
    stress_rows = []
    # (1) 72-h Consecutive Sunny-Sunny-Sunny (continuous live SOC, NO nightly reset!)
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

    # (2) 72-h Cloudy(Spring Day 0)-Sunny-Sunny (continuous live SOC)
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

    # (3) Initial Morning SOC Sweep SOC_0 in {10%, 50%, 70%} (25% is baseline)
    for soc0 in [0.10, 0.50, 0.70]:
        st_s = _simulate_stochastic_scenario(
            tb33, opt_buf004, pv24, pl24, ql24,
            opt_buf004["p_pv_mw"][day_sl], opt_buf004["q_pv_mvar"][day_sl],
            opt_buf004["p_ch_mw"][day_sl], opt_buf004["p_dis_mw"][day_sl],
            pv_mult_base, ld_mult_base, flex_c5, bess_c5, soc_init_frac=soc0,
        )
        st_s["Stress_Case"] = f"24-h Initial SOC0 = {int(round(soc0*100))}%"
        stress_rows.append(st_s)

    # (4) Heavy-Tailed Student-t (nu=4) AR(1) with wider clipping [0.65, 1.25] / [0.60, 1.35]
    pvm_t, ldm_t = _gen_ar1_errors(1000, 24, N, seed=2032, df_t=4.0)
    st_t = _simulate_stochastic_scenario(
        tb33, opt_buf004, pv24, pl24, ql24,
        opt_buf004["p_pv_mw"][day_sl], opt_buf004["q_pv_mvar"][day_sl],
        opt_buf004["p_ch_mw"][day_sl], opt_buf004["p_dis_mw"][day_sl],
        pvm_t, ldm_t, flex_c5, bess_c5, soc_init_frac=0.25,
    )
    st_t["Stress_Case"] = "24-h Heavy-Tailed Student-t (nu=4)"
    stress_rows.append(st_t)

    # (5) Negatively Correlated PV-Load Surge (rho_pv_ld = -0.30)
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
            f"  [Stress | {s['Stress_Case']:36s}] OL={s['OL_VVP_pct']:5.1f}% (Max={s['OL_Max_pu']:.4f}) | "
            f"FB={s['FB_Viol_k']:2d}/1000 (Curt={s['FB_Curt_pct']:.3f}%) | "
            f"CL={s['CL_Viol_k']:2d}/1000 [CI<= {s['CL_CI95_hi']:.2f}%] (Max={s['CL_Max_pu']:.4f}, Curt={s['CL_Curt_pct']:.3f}% [{s['CL_Curt_CI95_lo']:.3f},{s['CL_Curt_CI95_hi']:.3f}], "
            f"FullHrs={s['CL_Recourse_Hours_BESS_Full_pct']:.1f}%)",
            flush=True,
        )

    return {"baseline_ci": baseline_ci_rows, "stress_tests": stress_rows}


# =============================================================================
# AUDIT F: 416 V Dyn1 LV Grounding (Residuals + Neutral Current) & Sensitivity
# =============================================================================
def _compute_neutral_current_ratio(
    runner: FastLV3PhRunner, p_ch: np.ndarray, q_inj: np.ndarray, s_leg_max: np.ndarray
) -> Tuple[float, float, float]:
    """
    Evaluate exact 4-wire hub neutral current |I_a + I_b + I_c| relative to per-leg rated current
    and exact post-solve linearization residual on the converged LV solution.
    """
    Va, Vb, Vc, vuf = runner.run(p_ch, q_inj)
    v_ln_kv = 0.416 / np.sqrt(3.0)
    max_in_ratio = 0.0
    max_in_amp = 0.0
    for k, hb in enumerate(runner.hub_buses):
        pos = runner.load_buses.index(hb)
        V_vec = np.array([Va[pos], Vb[pos], Vc[pos]]) * v_ln_kv  # kV complex line-to-neutral
        # Load convention: p_ch > 0 absorbs active power, q_inj > 0 injects reactive power (so load Q = -q_inj)
        S_vec = p_ch[k] - 1j * q_inj[k]  # MVA per phase
        I_vec_ka = np.conj(S_vec / V_vec)
        I_n_ka = float(np.abs(np.sum(I_vec_ka)))
        I_leg_rated_ka = float(np.mean(s_leg_max[k]) / v_ln_kv)
        max_in_amp = max(max_in_amp, I_n_ka * 1000.0)
        max_in_ratio = max(max_in_ratio, I_n_ka / max(I_leg_rated_ka, 1e-9))
    return max_in_amp, max_in_ratio * 100.0, float(vuf.max())


def run_audit_f_lv_grounding_and_sensitivity() -> Dict:
    print("\n=== V4 Audit F: 416 V Dyn1 LV Post-Solve Residuals, Neutral Current & Sensitivity Matrix ===", flush=True)
    base_net = pn.ieee_european_lv_asymmetric("on_peak_566")
    load_buses, default_hubs = _select_lv_hub_buses(base_net, v_mv_pu=1.01)
    pv_total_mw = 0.260
    p_tot_hub = np.array([0.035, 0.035, 0.035], dtype=float)
    n_hub = 3
    p_blind = np.repeat((p_tot_hub / 3.0)[:, None], 3, axis=1)
    q_zero = np.zeros((n_hub, 3), dtype=float)
    p_leg_sym = np.repeat((p_tot_hub / 3.0)[:, None], 3, axis=1)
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

    def _run_seq_cached(
        runner: FastLV3PhRunner,
        Ja: np.ndarray,
        Jb: np.ndarray,
        Jc: np.ndarray,
        p_init: np.ndarray,
        q_init: np.ndarray,
        p_leg_max: np.ndarray,
        s_leg_max: np.ndarray,
        allow_interphase: bool,
        vuf_cap_pct: float = None,
        max_iters: int = 6,
    ):
        p_cur, q_cur = p_init.copy(), q_init.copy()
        res_cur = runner.run(p_cur, q_cur)
        prev_vuf = float(res_cur[3].max())
        max_lin_v_res = 0.0
        for it in range(1, max_iters + 1):
            Va, Vb, Vc, _ = res_cur
            p_new, q_new = _solve_vuf_socp_step(
                Va, Vb, Vc, Ja, Jb, Jc, p_cur, q_cur,
                p_leg_max=p_leg_max, s_leg_max=s_leg_max, p_tot_hub=p_tot_hub,
                allow_interphase=allow_interphase, v_max_pu=1.070, v_min_pu=0.930,
                vuf_target_pct=1.90, vuf_cap_pct=vuf_cap_pct,
                trust_step=0.030 if it <= 3 else 0.012,
            )
            du = np.concatenate([(p_new - p_cur).reshape(-1), (q_new - q_cur).reshape(-1)])
            max_du = float(np.max(np.abs(du)))
            pred_va = np.abs(Va + Ja @ du)
            pred_vb = np.abs(Vb + Jb @ du)
            pred_vc = np.abs(Vc + Jc @ du)
            p_cur, q_cur = p_new, q_new
            res_cur = runner.run(p_cur, q_cur)
            max_lin_v_res = float(max(
                np.max(np.abs(pred_va - np.abs(res_cur[0]))),
                np.max(np.abs(pred_vb - np.abs(res_cur[1]))),
                np.max(np.abs(pred_vc - np.abs(res_cur[2]))),
            ))
            cur_vuf = float(res_cur[3].max())
            if max_du < 1e-4 and abs(cur_vuf - prev_vuf) < 0.005:
                break
            prev_vuf = cur_vuf
        return res_cur, p_cur, q_cur, max_lin_v_res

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
        pv_sh = np.array([1.0 / 3.0 + skew, (2.0 / 3.0 - skew) / 2.0, (2.0 / 3.0 - skew) / 2.0])

        if cust_weights is None:
            w_c = np.full(len(load_buses), 1.0 / len(load_buses))
        else:
            w_c = cust_weights / np.sum(cust_weights)

        p_abc = np.outer(pv_total_mw * w_c, pv_sh)
        if phase_err_frac > 0.0 and phase_err_seed is not None:
            rng_p = np.random.default_rng(phase_err_seed)
            n_err = max(1, int(round(phase_err_frac * len(load_buses))))
            err_idx = rng_p.choice(len(load_buses), size=n_err, replace=False)
            for idx_e in err_idx:
                shift = int(rng_p.choice([1, 2]))
                p_abc[idx_e] = np.roll(p_abc[idx_e], shift)

        runner.net.asymmetric_sgen.loc[runner.pv_sgen_idx, "p_a_mw"] = p_abc[:, 0]
        runner.net.asymmetric_sgen.loc[runner.pv_sgen_idx, "p_b_mw"] = p_abc[:, 1]
        runner.net.asymmetric_sgen.loc[runner.pv_sgen_idx, "p_c_mw"] = p_abc[:, 2]

        # Mode 1: Blind, Mode 2: Matched P-Only
        res_blind = runner.run(p_blind, q_zero)
        p_leg_match = p_tot_hub[:, None] * pv_sh[None, :]
        s_leg_match = 1.15 * p_leg_match
        res_ponly = runner.run(p_leg_match, q_zero)
        vuf_ponly = float(res_ponly[3].max())

        # Reuse hub/source-voltage exact finite-difference Jacobian (exact nonlinear AC run at every iterate!)
        jkey = (tuple(hb), round(v_mv, 3))
        if jkey not in jac_cache:
            _, _, _, Ja, Jb, Jc = _compute_jacobian(runner, p_blind, q_zero)
            jac_cache[jkey] = (Ja, Jb, Jc)
        Ja, Jb, Jc = jac_cache[jkey]

        # Mode 3: Sym 4-Wire PCS VUF-SOCP
        res_sym, p_sym, q_sym, max_lin_v_res = _run_seq_cached(
            runner, Ja, Jb, Jc, p_blind, q_zero, p_leg_sym, s_leg_sym,
            allow_interphase=True, vuf_cap_pct=None, max_iters=6,
        )
        in_sym_amp, in_sym_pct, _ = _compute_neutral_current_ratio(runner, p_sym, q_sym, s_leg_sym)

        # Mode 4: Matched VUF-SOCP (modular single-phase BESS)
        res_mat, p_mat, q_mat, mat_lin_v_res = _run_seq_cached(
            runner, Ja, Jb, Jc, p_leg_match, q_zero, p_leg_match, s_leg_match,
            allow_interphase=False, vuf_cap_pct=vuf_ponly, max_iters=6,
        )
        in_mat_amp, in_mat_pct, _ = _compute_neutral_current_ratio(runner, p_mat, q_mat, s_leg_match)

        def _vmax(res_tuple):
            return float(max(np.abs(res_tuple[0]).max(), np.abs(res_tuple[1]).max(), np.abs(res_tuple[2]).max()))

        return {
            "Case": case_label,
            "Skew_pct": int(round(skew * 100)),
            "v_mv_pu": v_mv,
            "Blind_Vmax": _vmax(res_blind), "Blind_VUF": float(res_blind[3].max()),
            "POnly_Vmax": _vmax(res_ponly), "POnly_VUF": float(res_ponly[3].max()),
            "SymPCS_Vmax": _vmax(res_sym), "SymPCS_VUF": float(res_sym[3].max()),
            "SymPCS_In_A": in_sym_amp, "SymPCS_In_pct_Ileg": in_sym_pct,
            "SymPCS_LinAC_Vres_pu": max_lin_v_res,
            "Matched_Vmax": _vmax(res_mat), "Matched_VUF": float(res_mat[3].max()),
            "Matched_In_A": in_mat_amp, "Matched_In_pct_Ileg": in_mat_pct,
            "Matched_LinAC_Vres_pu": mat_lin_v_res,
        }

    def _log_row(r: Dict) -> None:
        print(
            f"  [LV +{r['Skew_pct']}% | {r['Case']:34s}] "
            f"Blind={r['Blind_Vmax']:.3f}/{r['Blind_VUF']:.2f}% | "
            f"SymPCS={r['SymPCS_Vmax']:.3f}/{r['SymPCS_VUF']:.2f}% (In={r['SymPCS_In_A']:.1f}A={r['SymPCS_In_pct_Ileg']:.0f}%Ileg, res={r['SymPCS_LinAC_Vres_pu']:.1e}) | "
            f"Matched={r['Matched_Vmax']:.3f}/{r['Matched_VUF']:.2f}% (In={r['Matched_In_A']:.1f}A)",
            flush=True,
        )

    sens_rows = []
    for skew in (0.20, 0.30):
        for vmv in (1.00, 1.01, 1.02):
            lbl = f"Base (v_mv={vmv:.2f})" if abs(vmv - 1.01) < 1e-6 else f"Source v_mv={vmv:.2f} pu"
            r = _eval_lv_case(lbl, skew, v_mv=vmv)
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
        r_nu = {
            "Case": "Non-uniform PV (3-seed worst)",
            "Skew_pct": int(round(skew * 100)), "v_mv_pu": 1.01,
            "Blind_Vmax": float(np.max([x["Blind_Vmax"] for x in nu_runs])),
            "Blind_VUF": float(np.max([x["Blind_VUF"] for x in nu_runs])),
            "POnly_Vmax": float(np.max([x["POnly_Vmax"] for x in nu_runs])),
            "POnly_VUF": float(np.max([x["POnly_VUF"] for x in nu_runs])),
            "SymPCS_Vmax": float(np.max([x["SymPCS_Vmax"] for x in nu_runs])),
            "SymPCS_VUF": float(np.max([x["SymPCS_VUF"] for x in nu_runs])),
            "SymPCS_In_A": float(np.max([x["SymPCS_In_A"] for x in nu_runs])),
            "SymPCS_In_pct_Ileg": float(np.max([x["SymPCS_In_pct_Ileg"] for x in nu_runs])),
            "SymPCS_LinAC_Vres_pu": float(np.max([x["SymPCS_LinAC_Vres_pu"] for x in nu_runs])),
            "Matched_Vmax": float(np.max([x["Matched_Vmax"] for x in nu_runs])),
            "Matched_VUF": float(np.max([x["Matched_VUF"] for x in nu_runs])),
            "Matched_In_A": float(np.max([x["Matched_In_A"] for x in nu_runs])),
            "Matched_In_pct_Ileg": float(np.max([x["Matched_In_pct_Ileg"] for x in nu_runs])),
            "Matched_LinAC_Vres_pu": float(np.max([x["Matched_LinAC_Vres_pu"] for x in nu_runs])),
        }
        sens_rows.append(r_nu)
        _log_row(r_nu)

        pe_runs = []
        for sd in (401, 402, 403):
            pe_runs.append(_eval_lv_case(f"10% Phase-ID err (s={sd})", skew, v_mv=1.01, phase_err_seed=sd, phase_err_frac=0.10))
        r_pe = {
            "Case": "10% Phase-ID Error (3-seed worst)",
            "Skew_pct": int(round(skew * 100)), "v_mv_pu": 1.01,
            "Blind_Vmax": float(np.max([x["Blind_Vmax"] for x in pe_runs])),
            "Blind_VUF": float(np.max([x["Blind_VUF"] for x in pe_runs])),
            "POnly_Vmax": float(np.max([x["POnly_Vmax"] for x in pe_runs])),
            "POnly_VUF": float(np.max([x["POnly_VUF"] for x in pe_runs])),
            "SymPCS_Vmax": float(np.max([x["SymPCS_Vmax"] for x in pe_runs])),
            "SymPCS_VUF": float(np.max([x["SymPCS_VUF"] for x in pe_runs])),
            "SymPCS_In_A": float(np.max([x["SymPCS_In_A"] for x in pe_runs])),
            "SymPCS_In_pct_Ileg": float(np.max([x["SymPCS_In_pct_Ileg"] for x in pe_runs])),
            "SymPCS_LinAC_Vres_pu": float(np.max([x["SymPCS_LinAC_Vres_pu"] for x in pe_runs])),
            "Matched_Vmax": float(np.max([x["Matched_Vmax"] for x in pe_runs])),
            "Matched_VUF": float(np.max([x["Matched_VUF"] for x in pe_runs])),
            "Matched_In_A": float(np.max([x["Matched_In_A"] for x in pe_runs])),
            "Matched_In_pct_Ileg": float(np.max([x["Matched_In_pct_Ileg"] for x in pe_runs])),
            "Matched_LinAC_Vres_pu": float(np.max([x["Matched_LinAC_Vres_pu"] for x in pe_runs])),
        }
        sens_rows.append(r_pe)
        _log_row(r_pe)

    return {"default_hubs": default_hubs, "alt_hubs": alt_hubs, "rows": sens_rows}


def main():
    import pickle
    t0 = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ckpt_path = os.path.join(RESULTS_DIR, "_v4_stage1.pkl")
    stage = None
    if "--stage" in sys.argv:
        stage = sys.argv[sys.argv.index("--stage") + 1]

    econ = EconomicParams()
    tb33 = build_ieee33_testbed(v0_pu=1.02)
    tb69 = build_ieee69_testbed(v0_pu=1.03)

    if stage == "2" and os.path.exists(ckpt_path):
        print(f"Loading V4 Stage 1 checkpoint from {ckpt_path}...", flush=True)
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        audit_a_clean, audit_b, audit_c, audit_d, audit_e, t_s1 = (
            ck["audit_a_clean"], ck["audit_b"], ck["audit_c"], ck["audit_d"], ck["audit_e"], ck["t_s1"]
        )
    else:
        audit_a = run_audit_a_case3zone_and_residuals(tb33, tb69, econ)
        audit_b = run_audit_b_local_oos(tb33, tb69, audit_a, econ)
        audit_c = run_audit_c_cashflow_reconciliation(tb33, audit_a, econ)
        audit_d = run_audit_d_kmeans_contiguity(tb33, audit_a["_base_loss_33"], econ)
        audit_e = run_audit_e_stochastic_ci_and_stress(tb33, econ)
        audit_a_clean = {k: v for k, v in audit_a.items() if not k.startswith("_")}
        t_s1 = float(time.perf_counter() - t0)
        with open(ckpt_path, "wb") as f:
            pickle.dump({
                "audit_a_clean": audit_a_clean, "audit_b": audit_b,
                "audit_c": audit_c, "audit_d": audit_d, "audit_e": audit_e, "t_s1": t_s1,
            }, f)
        print(f"\n=== V4 STAGE 1 (AUDITS A-E) COMPLETED IN {t_s1:.1f} s ===", flush=True)
        if stage == "1":
            return

    t_s2 = time.perf_counter()
    audit_f = run_audit_f_lv_grounding_and_sensitivity()
    total_rt = t_s1 + float(time.perf_counter() - t_s2)

    # Export clean V4 CSVs
    pd.DataFrame(list(audit_a_clean["case3_zone"].values())).to_csv(os.path.join(RESULTS_DIR, "v4_tab_case3zone.csv"), index=False)
    pd.DataFrame(audit_a_clean["ac_residuals"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_ac_residuals.csv"), index=False)
    pd.DataFrame(audit_a_clean["case3_zone_regimes"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_case3zone_regimes.csv"), index=False)
    pd.DataFrame(audit_b["rows"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_local_oos.csv"), index=False)
    pd.DataFrame(audit_c["rows"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_cashflow_reconciliation.csv"), index=False)
    pd.DataFrame(audit_d["rows"]).to_csv(os.path.join(RESULTS_DIR, "v4_tab_kmeans_contiguity.csv"), index=False)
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
    print(f"\n=== ALL 6 V4 SUPPLEMENTAL AUDITS COMPLETED IN {total_rt:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
