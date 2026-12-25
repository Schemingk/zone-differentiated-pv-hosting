"""
V6 Master Reproducible Experiment Suite Driver.

Executes all V6 simulations across IEEE-33 (12.66 kV), IEEE-69 (12.66 kV), and
Oberrhein-108 (20 kV) and freezes every numerical result into `results_v6/`:
  - Block 1: Three-feeder characterization & ex-ante RSC zoning vs. k-Means / Ubase
  - Block 2: First-line DSO baselines & substation setpoint sweep U0 in {1.00..1.03}
  - Block 3: Main 12-strategy like-for-like comparison (0.80 Low-Capex & 1.30 Binding-Mandate)
             + telemetry break-even sweep + clean per-bus hosted capacities (bus_capacities.csv)
  - Block 4: 300-deployment Monte Carlo (100 random brownfield deployments x 3 feeders)
             with KKT convex-duality coupling regret bound verification
  - Block 5: Forecast-based stochastic operational audit on recommended Opt-Zonal-ZonalCtrl
             + 8,760-hour full-year continuous-SOC AC-PF verification across all 3 feeders
  - Block 6: Multi-feeder BESS capex phase diagram (0.50..1.50 CNY/Wh on all 3 feeders)
             + One-Factor-at-a-Time (OFAT) economic & technical robustness sweep

CLI flags:
  --only-core : run Blocks 1, 2, 3, 5, 6 only
  --only-mc   : run Block 4 (300-run Monte Carlo) only
  (default)   : run all blocks 1..6
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from typing import Dict, List
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
OUT_DIR = os.path.join(ROOT_DIR, "results_v6") if os.path.isdir(os.path.join(ROOT_DIR, "results_v6")) else os.path.join(ROOT_DIR, "results")
sys.path.insert(0, SRC_DIR)

from v6_feeders import (
    build_feeder_ieee33,
    build_feeder_ieee69,
    build_feeder_oberrhein108,
)
from v6_exante_zoning import (
    compute_kmeans_repaired_zoning,
    compute_rsc_zoning,
    compute_voltage_threshold_zoning,
)
from v6_planning import (
    V6EconConfig,
    compute_brownfield_reference,
    compute_reconductoring_mask,
    compute_telemetry_breakeven_kcny,
    solve_v6_strategy,
    verify_8760h_operation,
)
from v6_stochastic import (
    _simulate_local_droop,
    generate_ar1_trajectories,
    simulate_forecast_based_recourse,
)
from v6_montecarlo import run_300_montecarlo, run_mc_chunk


def _summarize_mc_df(df_mc: pd.DataFrame) -> pd.DataFrame:
    sum_rows = []
    for fk in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        g = df_mc[df_mc["feeder"] == fk]
        if len(g) == 0:
            continue
        for tag in ["RSC", "KM3", "KM4", "UBase"]:
            valid = g[g[f"{tag}_feasible"]]
            sum_rows.append({
                "Feeder": fk,
                "Method": tag,
                "N_runs": int(len(g)),
                "Feasible_pct": float(g[f"{tag}_feasible"].mean() * 100.0),
                "G_Contig_pct": float(g[f"{tag}_g_contig"].mean() * 100.0),
                "Exempt_mean_pct": float(g[f"{tag}_exempt_pct"].mean()),
                "Regret_NoTel_med_M": float(valid[f"{tag}_regret_mcny"].median()) if len(valid) else np.nan,
                "Regret_NoTel_p90_M": float(valid[f"{tag}_regret_mcny"].quantile(0.90)) if len(valid) else np.nan,
                "Regret_NoTel_max_M": float(valid[f"{tag}_regret_mcny"].max()) if len(valid) else np.nan,
                "Regret_pct_med": float(valid[f"{tag}_regret_pct"].median()) if len(valid) else np.nan,
                "Regret_pct_p90": float(valid[f"{tag}_regret_pct"].quantile(0.90)) if len(valid) else np.nan,
                "Regret_pct_max": float(valid[f"{tag}_regret_pct"].max()) if len(valid) else np.nan,
                "NetGain_Tel_med_M": float(valid[f"{tag}_netgain_tel_mcny"].median()) if len(valid) else np.nan,
                "NetGain_Tel_win_pct": float((valid[f"{tag}_netgain_tel_mcny"] > 0).mean() * 100.0) if len(valid) else np.nan,
                "Rule_MandZ_Gain_med_M": float(g["mand_zonal_gain_mcny"].median()) if tag == "RSC" else np.nan,
                "Rule_MandZ_Win_pct": float((g["mand_zonal_gain_mcny"] > 0).mean() * 100.0) if tag == "RSC" else np.nan,
                "Rule_BESS_Saved_med_pct": float(g["mand_zonal_bess_saved_pct"].median()) if tag == "RSC" else np.nan,
                "Duality_Bound_med_M": float(g["rsc_duality_bound_mcny"].median()) if tag == "RSC" else np.nan,
                "Max_Coup_med_mV": float(g["rsc_max_coup_mv"].median()) if tag == "RSC" else np.nan,
            })
    return pd.DataFrame(sum_rows)


def _rebuild_core_summary(audit_8760: Dict) -> Dict:
    """Assemble v6_core_summary.json cleanly from frozen tab4_main_strategies.csv + RSC + 8760h audit."""
    feeders = [build_feeder_ieee33(), build_feeder_ieee69(), build_feeder_oberrhein108()]
    df4 = pd.read_csv(os.path.join(OUT_DIR, "tab4_main_strategies.csv"))
    summary: Dict = {"feeders": {}, "telemetry_breakeven": {}, "audit_8760": audit_8760}
    for fb in feeders:
        rsc = compute_rsc_zoning(fb)
        summary["feeders"][fb.short_name] = {
            "green_buses_idx": np.where(rsc.green_mask)[0].tolist(),
            "yellow_buses_idx": np.where(rsc.yellow_mask)[0].tolist(),
            "red_buses_idx": np.where(rsc.red_mask)[0].tolist(),
            "candidate_buses_idx": np.where(fb.candidate_mask)[0].tolist(),
            "max_coup_mv": float(rsc.max_interzone_coupling_pu * 1000.0),
        }
        for reg_tag, cx in [("LowCapex_0.80", 0.80), ("Binding_1.30", 1.30)]:
            ec = V6EconConfig(bess_allin_cny_per_wh=cx, dc_ac_ratio=1.20)
            sub = df4[(df4["feeder"] == fb.short_name) & (df4["regime"] == reg_tag)].set_index("strategy")
            rmap = {k: sub.loc[k].to_dict() for k in sub.index}
            summary["telemetry_breakeven"][f"{fb.short_name}_{reg_tag}"] = {
                "flex_zonal_vs_all_kcny": compute_telemetry_breakeven_kcny(rmap["Flex-Zonal"], rmap["Flex-All"], ec),
                "opt_zonal_ctrl_vs_allctrl_kcny": compute_telemetry_breakeven_kcny(rmap["Opt-Zonal-ZonalCtrl"], rmap["Opt-Zonal-AllCtrl"], ec),
                "opt_zonal_vs_opt_all_kcny": compute_telemetry_breakeven_kcny(rmap["Opt-Zonal-ZonalCtrl"], rmap["Opt-All"], ec),
                "n_exempt_sites": int(rmap["Flex-All"]["n_ctrl_sites"] - rmap["Flex-Zonal"]["n_ctrl_sites"]),
            }
    with open(os.path.join(OUT_DIR, "v6_core_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_block5_standalone():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    print("=== BLOCK 5 (Standalone): Forecast-Based Stochastic Audit & 8,760-h Validation ===", flush=True)
    feeders = [build_feeder_ieee33(), build_feeder_ieee69(), build_feeder_oberrhein108()]
    econ = V6EconConfig(bess_allin_cny_per_wh=1.30, dc_ac_ratio=1.20, tariff_mode="uniform_retail")

    saved_plans = {}
    for fb in feeders:
        rsc = compute_rsc_zoning(fb)
        bf = compute_brownfield_reference(fb, econ)
        plan = solve_v6_strategy(fb, econ, "Opt-Zonal-ZonalCtrl", rsc.managed_mask, rsc.managed_mask, brownfield_ref=bf)
        saved_plans[fb.short_name] = (fb, econ, rsc, plan)
        print(f"  [Plan ready] {fb.short_name}: PV_new={plan['pv_new_mw']:.2f} MW, BESS={plan['bess_total_mwh']:.2f} MWh ({time.perf_counter()-t0:.1f}s)", flush=True)

    v8760_rows = []
    soc_traces = {}
    audit_8760 = {}
    for fk, (fb, ec, rsc, plan) in saved_plans.items():
        v8 = verify_8760h_operation(fb, ec, plan, rsc.managed_mask, seed=2026)
        soc_traces[fk] = v8.pop("soc_trace_8760_avg_pct").tolist()
        v8["Feeder"] = fk
        v8760_rows.append(v8)
        audit_8760[fk] = v8
        print(f"  [8760h] {fk:13s} | Umax={v8['ac_max_v_8760_pu']:.4f} | ViolH={v8['viol_hours_8760']}/8760 | Curt={v8['curt_8760_pct']:.2f}% | EFC={v8['efc_8760_yr']:.0f}/yr | RevDiff={v8['rev_diff_pct']:+.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    pd.DataFrame(v8760_rows).to_csv(os.path.join(OUT_DIR, "tab6b_8760h_validation.csv"), index=False)
    with open(os.path.join(OUT_DIR, "soc_traces_8760.json"), "w") as f:
        json.dump(soc_traces, f)

    # Forecast-based stochastic audit on Recommended Opt-Zonal-ZonalCtrl (IEEE-33, Binding 1.30, N=1,000)
    fb33, econ33, rsc33, plan33 = saved_plans["IEEE-33"]
    man33 = rsc33.managed_mask
    day_sl = slice(96, 120)
    pv24, pl24, ql24 = fb33.pv_profile_pu[day_sl], fb33.p_load_mw[day_sl], fb33.q_load_mvar[day_sl]
    N33 = fb33.model.n_non_slack
    pv_r, ld_r, pv_f, ld_f = generate_ar1_trajectories(1000, 24, N33, seed=2026)

    stoch_rows = []
    def _add_st(group, label, r):
        r2 = dict(r)
        r2["Group"] = group
        r2["Label"] = label
        stoch_rows.append(r2)
        print(f"  [Stoch] {label:42s} | VVP={r['vvp_pct']:5.1f}% | CVaR95={r['cvar95_mv']:5.2f} mV | Curt={r['curt_pct']:5.2f}%", flush=True)

    _add_st("Baseline", "Open-Loop (Day-Ahead)", simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, open_loop_only=True))
    _add_st("Baseline", "Local IEEE 1547 VV (1.040-1.060)", _simulate_local_droop(fb33, econ33, plan33, man33, pv24, pl24, ql24, pv_r, ld_r, enable_voltwatt=False, v3_vv=1.040, v4_vv=1.060))
    _add_st("Baseline", "Local IEEE 1547 VV+VW (1.060-1.075)", _simulate_local_droop(fb33, econ33, plan33, man33, pv24, pl24, ql24, pv_r, ld_r, enable_voltwatt=True, v3_vv=1.040, v4_vv=1.060, v_vw1=1.060, v_vw2=1.075))

    for mmv in [0, 3, 6, 9, 12, 16]:
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, doe_budget_frac=0.15, safety_margin_pu=mmv / 1000.0)
        r["margin_mv"] = mmv
        _add_st("MarginPareto", f"Fcst-Recourse (margin={mmv} mV, DOE<=15%)", r)

    for b_pct in [0.0, 1.0, 2.0, 5.0, 10.0, 15.0]:
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, doe_budget_frac=b_pct / 100.0, safety_margin_pu=0.009)
        r["margin_mv"] = 9
        _add_st("BudgetSweep", f"Fcst-Recourse (margin=9 mV, DOE<={b_pct:.0f}%)", r)

    for s0 in [0.10, 0.25, 0.50, 0.70]:
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, doe_budget_frac=0.15, safety_margin_pu=0.009, soc_sunrise_frac=s0)
        r["margin_mv"] = 9
        _add_st("Stress", f"Sunrise SOC0 = {int(s0*100)}%", r)

    for tag, kw in [("Heavy-Tail Student-t (nu=4)", dict(df_t=4.0, seed=2027)), ("Neg. PV-Load Corr (rho=-0.30)", dict(corr_pv_ld=-0.30, seed=2028))]:
        pr2, lr2, pf2, lf2 = generate_ar1_trajectories(1000, 24, N33, **kw)
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pr2, lr2, pf2, lf2, doe_budget_frac=0.15, safety_margin_pu=0.009)
        r["margin_mv"] = 9
        _add_st("Stress", tag, r)

    pd.DataFrame(stoch_rows).to_csv(os.path.join(OUT_DIR, "tab6_stochastic_audit.csv"), index=False)
    _rebuild_core_summary(audit_8760)
    print(f"=== BLOCK 5 COMPLETED in {time.perf_counter()-t0:.1f}s ===", flush=True)


def run_block6a_capex():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    print("=== BLOCK 6A: 3-Feeder BESS Capex Phase Diagram (0.50..1.50 CNY/Wh) ===", flush=True)
    feeders = [build_feeder_ieee33(), build_feeder_ieee69(), build_feeder_oberrhein108()]
    capex_rows = []
    for fb in feeders:
        rsc = compute_rsc_zoning(fb)
        N = fb.model.n_non_slack
        all_m, none_m, man_m = np.ones(N, bool), np.zeros(N, bool), rsc.managed_mask
        for cx in [0.50, 0.70, 0.80, 1.00, 1.15, 1.30, 1.50]:
            econ_c = V6EconConfig(bess_allin_cny_per_wh=cx, dc_ac_ratio=1.20)
            bf_c = compute_brownfield_reference(fb, econ_c)
            r_fz = solve_v6_strategy(fb, econ_c, "Flex-Zonal", man_m, none_m, brownfield_ref=bf_c)
            r_mu = solve_v6_strategy(fb, econ_c, "Mandate-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf_c)
            r_mz = solve_v6_strategy(fb, econ_c, "Mandate-Zonal", man_m, man_m, mandate_new_ratio=np.where(man_m, 0.40, 0.0), brownfield_ref=bf_c)
            r_oz = solve_v6_strategy(fb, econ_c, "Opt-Zonal-ZonalCtrl", man_m, man_m, brownfield_ref=bf_c)
            r_oa = solve_v6_strategy(fb, econ_c, "Opt-All", all_m, all_m, brownfield_ref=bf_c)
            capex_rows.append({
                "Feeder": fb.short_name,
                "Capex_CNY_Wh": cx,
                "FlexZ_Comb_M": r_fz["comb_inc_npv_mcny"],
                "MandU_Comb_M": r_mu["comb_inc_npv_mcny"],
                "MandZ_Comb_M": r_mz["comb_inc_npv_mcny"],
                "MandZ_minus_MandU_M": r_mz["comb_inc_npv_mcny"] - r_mu["comb_inc_npv_mcny"],
                "OptZ_Comb_M": r_oz["comb_inc_npv_mcny"],
                "OptAll_Comb_M": r_oa["comb_inc_npv_mcny"],
                "OptZ_minus_OptAll_M": r_oz["comb_inc_npv_mcny"] - r_oa["comb_inc_npv_mcny"],
                "OptZ_NoTel_M": r_oz["comb_inc_npv_notel_mcny"],
                "OptAll_NoTel_M": r_oa["comb_inc_npv_notel_mcny"],
                "OptZ_BESS_MWh": r_oz["bess_total_mwh"],
                "OptAll_Green_BESS_MWh": float(r_oa["bess_e_mwh"][rsc.green_mask].sum()),
                "OptAll_Managed_BESS_MWh": float(r_oa["bess_e_mwh"][man_m].sum()),
            })
        print(f"  [Block 6A] {fb.short_name} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    pd.DataFrame(capex_rows).to_csv(os.path.join(OUT_DIR, "tab7b_capex_sweep_3feeders.csv"), index=False)
    print(f"=== BLOCK 6A COMPLETED in {time.perf_counter()-t0:.1f}s ===", flush=True)


def run_block6b_ofat():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    print("=== BLOCK 6B: OFAT Sensitivity on IEEE-33 & IEEE-69 ===", flush=True)
    feeders = [build_feeder_ieee33(), build_feeder_ieee69()]
    ofat_specs = [
        ("Baseline (Uniform Retail, 1.30, DC/AC=1.2, 2h, 6%, 5%)", dict(bess_allin_cny_per_wh=1.30)),
        ("Tariff: Zone-Differentiated Retail",                     dict(bess_allin_cny_per_wh=1.30, tariff_mode="zone_retail")),
        ("Valuation: Wholesale-Only (Zero Retail Transfer)",       dict(bess_allin_cny_per_wh=1.30, tariff_mode="wholesale")),
        ("Valuation: Wholesale-Only at Low Capex (0.80)",          dict(bess_allin_cny_per_wh=0.80, tariff_mode="wholesale")),
        ("Inverter Sizing: DC/AC = 1.00",                          dict(bess_allin_cny_per_wh=1.30, dc_ac_ratio=1.00)),
        ("Inverter Sizing: DC/AC = 1.30",                          dict(bess_allin_cny_per_wh=1.30, dc_ac_ratio=1.30)),
        ("BESS Duration: 1 h (1C)",                                dict(bess_allin_cny_per_wh=1.30, bess_duration_h=1.0)),
        ("BESS Duration: 4 h (0.25C)",                             dict(bess_allin_cny_per_wh=1.30, bess_duration_h=4.0)),
        ("Discount Rate (WACC): 4%",                               dict(bess_allin_cny_per_wh=1.30, discount_rate=0.04)),
        ("Discount Rate (WACC): 8%",                               dict(bess_allin_cny_per_wh=1.30, discount_rate=0.08)),
        ("Per-Site Curtailment Cap: 2%",                           dict(bess_allin_cny_per_wh=1.30, max_curtail_ratio=0.02)),
        ("Per-Site Curtailment Cap: 10%",                          dict(bess_allin_cny_per_wh=1.30, max_curtail_ratio=0.10)),
        ("Midday Export Tariff: 0.15 CNY/kWh",                     dict(bess_allin_cny_per_wh=1.30, midday_export_cny=0.15)),
        ("Midday Export Tariff: 0.40 CNY/kWh",                     dict(bess_allin_cny_per_wh=1.30, midday_export_cny=0.40)),
    ]
    ofat_rows = []
    for fb in feeders:
        N = fb.model.n_non_slack
        all_m, none_m = np.ones(N, bool), np.zeros(N, bool)
        for label, kw in ofat_specs:
            ec = V6EconConfig(**kw)
            rsc_o = compute_rsc_zoning(fb, dc_ac_ratio=ec.dc_ac_ratio)
            man_m = rsc_o.managed_mask
            bf_o = compute_brownfield_reference(fb, ec)
            r_fa = solve_v6_strategy(fb, ec, "Flex-All", all_m, none_m, brownfield_ref=bf_o)
            r_fz = solve_v6_strategy(fb, ec, "Flex-Zonal", man_m, none_m, brownfield_ref=bf_o)
            r_mu = solve_v6_strategy(fb, ec, "Mandate-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf_o)
            r_mz = solve_v6_strategy(fb, ec, "Mandate-Zonal", man_m, man_m, mandate_new_ratio=np.where(man_m, 0.40, 0.0), brownfield_ref=bf_o)
            r_oz = solve_v6_strategy(fb, ec, "Opt-Zonal-ZonalCtrl", man_m, man_m, brownfield_ref=bf_o)
            r_oa = solve_v6_strategy(fb, ec, "Opt-All", all_m, all_m, brownfield_ref=bf_o)
            ofat_rows.append({
                "Feeder": fb.short_name,
                "Case": label,
                "FlexZ_Comb_M": r_fz["comb_inc_npv_mcny"],
                "MandU_Comb_M": r_mu["comb_inc_npv_mcny"],
                "MandZ_Comb_M": r_mz["comb_inc_npv_mcny"],
                "MandZ_minus_MandU_M": r_mz["comb_inc_npv_mcny"] - r_mu["comb_inc_npv_mcny"],
                "OptZ_Comb_M": r_oz["comb_inc_npv_mcny"],
                "OptAll_Comb_M": r_oa["comb_inc_npv_mcny"],
                "OptZ_minus_OptAll_M": r_oz["comb_inc_npv_mcny"] - r_oa["comb_inc_npv_mcny"],
                "OptZ_NoTel_Regret_M": max(0.0, r_oa["comb_inc_npv_notel_mcny"] - r_oz["comb_inc_npv_notel_mcny"]),
                "Flex_c_tel_star_kcny": compute_telemetry_breakeven_kcny(r_fz, r_fa, ec),
                "OptZ_BESS_MWh": r_oz["bess_total_mwh"],
                "OptAll_BESS_MWh": r_oa["bess_total_mwh"],
            })
        print(f"  [Block 6B] {fb.short_name} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    pd.DataFrame(ofat_rows).to_csv(os.path.join(OUT_DIR, "tab7_ofat_sensitivity.csv"), index=False)
    print(f"=== BLOCK 6B COMPLETED in {time.perf_counter()-t0:.1f}s ===", flush=True)


def merge_mc_chunks() -> pd.DataFrame:
    cdir = os.path.join(OUT_DIR, "mc_chunks")
    dfs = [pd.read_csv(os.path.join(cdir, fn)) for fn in sorted(os.listdir(cdir)) if fn.endswith(".csv")]
    df_mc = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["feeder", "run_id"]).sort_values(["feeder", "run_id"]).reset_index(drop=True)
    df_mc.to_csv(os.path.join(OUT_DIR, "mc_300_raw.csv"), index=False)
    df_sum = _summarize_mc_df(df_mc)
    df_sum.to_csv(os.path.join(OUT_DIR, "tab5_mc_300_summary.csv"), index=False)
    print(f"=== MERGED {len(df_mc)} MC ROWS -> tab5_mc_300_summary.csv ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    return df_sum


def _strip_arrays(d: Dict) -> Dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            continue
        if isinstance(v, (np.floating, float)):
            out[k] = None if np.isnan(v) or np.isinf(v) else float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def run_core_blocks() -> Dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    t_all = time.perf_counter()
    feeders = [build_feeder_ieee33(), build_feeder_ieee69(), build_feeder_oberrhein108()]
    summary: Dict = {"feeders": {}, "telemetry_breakeven": {}, "audit_8760": {}}

    # =========================================================================
    # BLOCK 1: Three-Feeder Characterization & Ex-Ante RSC Zoning Summary
    # =========================================================================
    print("=== BLOCK 1: Three-Feeder Characterization & Ex-Ante RSC Zoning ===", flush=True)
    b1_rows = []
    rsc_map = {}
    recond_map = {}
    for fb in feeders:
        rsc = compute_rsc_zoning(fb)
        km3 = compute_kmeans_repaired_zoning(fb, k=3)
        km4 = compute_kmeans_repaired_zoning(fb, k=4)
        ub  = compute_voltage_threshold_zoning(fb)
        rsc_map[fb.short_name] = rsc
        recond_map[fb.short_name] = compute_reconductoring_mask(fb, V6EconConfig())

        bf0 = compute_brownfield_reference(fb, V6EconConfig())
        for zp in [rsc, km3, km4, ub]:
            g_sites = int((zp.green_mask & fb.candidate_mask).sum())
            m_sites = int((zp.managed_mask & fb.candidate_mask).sum())
            b1_rows.append({
                "Feeder": fb.short_name,
                "Vn_kV": fb.vn_kv,
                "N_buses": fb.model.n_non_slack + 1,
                "Peak_Load_MW": float(fb.p_peak_mw.sum()),
                "Exist_PV_MW": float(fb.base_pv_mw.sum()),
                "Pending_PV_MW": float((fb.target_pv_mw - fb.base_pv_mw).sum()),
                "U_lim_lo": fb.v_min_pu,
                "U_lim_hi": fb.v_max_pu,
                "Base_Umax_pu": bf0["exist_ac_max_v_pu"],
                "Prosp_Umax_pu": float(zp.u_prosp.max()),
                "Method": zp.method_name,
                "G_buses": int(zp.green_mask.sum()),
                "Y_buses": int(zp.yellow_mask.sum()),
                "R_buses": int(zp.red_mask.sum()),
                "G_app_sites": g_sites,
                "M_app_sites": m_sites,
                "Exempt_pct": g_sites / max(g_sites + m_sites, 1) * 100.0,
                "Max_Coupling_mV": float(zp.max_interzone_coupling_pu * 1000.0),
                "G_Contiguous": bool(zp.is_green_contiguous),
                "Recond_km": float(fb.branch_length_km[recond_map[fb.short_name]].sum()),
            })
        summary["feeders"][fb.short_name] = {
            "green_buses_idx": np.where(rsc.green_mask)[0].tolist(),
            "yellow_buses_idx": np.where(rsc.yellow_mask)[0].tolist(),
            "red_buses_idx": np.where(rsc.red_mask)[0].tolist(),
            "candidate_buses_idx": np.where(fb.candidate_mask)[0].tolist(),
            "max_coup_mv": float(rsc.max_interzone_coupling_pu * 1000.0),
        }
    pd.DataFrame(b1_rows).to_csv(os.path.join(OUT_DIR, "tab2_feeders_zoning.csv"), index=False)
    print(f"  [Block 1 saved] {len(b1_rows)} rows ({time.perf_counter()-t_all:.1f}s)", flush=True)

    # =========================================================================
    # BLOCK 2: First-Line DSO Baselines & Substation Setpoint Sweep U0
    # =========================================================================
    print("=== BLOCK 2: First-Line DSO Baselines & U0 Setpoint Sweep ===", flush=True)
    b2_rows = []
    econ_b2 = V6EconConfig(bess_allin_cny_per_wh=1.30, dc_ac_ratio=1.20)
    for fb in feeders:
        N = fb.model.n_non_slack
        all_m, none_m = np.ones(N, bool), np.zeros(N, bool)
        for u0 in [1.00, 1.01, 1.02, 1.03]:
            rsc_u = compute_rsc_zoning(fb, v0_pu=u0)
            man_m = rsc_u.managed_mask
            bf_u = compute_brownfield_reference(fb, econ_b2, v0_pu=u0)
            rc_u = compute_reconductoring_mask(fb, econ_b2, v0_pu=u0)
            specs_u = [
                ("Rigid-NoCtrl",        none_m, none_m, False, None, False, None),
                ("OLTC-Opt",            none_m, none_m, True,  None, False, None),
                ("Fixed-PF95",          none_m, none_m, False, 0.95, False, None),
                ("VoltWatt-Only",       all_m,  none_m, False, None, True,  None),
                ("Reconductoring",      none_m, none_m, False, None, False, rc_u),
                ("Flex-Zonal",          man_m,  none_m, False, None, False, None),
                ("Opt-Zonal-ZonalCtrl", man_m,  man_m,  False, None, False, None),
            ]
            for sname, fm, bm, oltc, fpf, vw, rcm in specs_u:
                r = solve_v6_strategy(
                    fb, econ_b2, sname, fm, bm, allow_oltc=oltc,
                    fixed_pf_absorbing=fpf, volt_watt_only=vw, recond_branch_mask=rcm,
                    v0_pu=u0, brownfield_ref=bf_u,
                )
                row = _strip_arrays(r)
                row["u0_pu"] = u0
                row["base_umax_pu"] = bf_u["exist_ac_max_v_pu"]
                row["base_umin_pu"] = bf_u["exist_ac_min_v_pu"]
                b2_rows.append(row)
        print(f"  [Block 2] {fb.short_name} U0 sweep done ({time.perf_counter()-t_all:.1f}s)", flush=True)
    pd.DataFrame(b2_rows).to_csv(os.path.join(OUT_DIR, "tab3_baselines_u0.csv"), index=False)

    # =========================================================================
    # BLOCK 3: Main 12-Strategy Like-for-Like Comparison (0.80 & 1.30 CNY/Wh)
    # =========================================================================
    print("=== BLOCK 3: Main 12-Strategy Matrix Across 3 Feeders & 2 Regimes ===", flush=True)
    b3_rows = []
    bus_cap_rows = []
    tel_sweep_rows = []
    saved_plans: Dict = {}

    for fb in feeders:
        rsc = rsc_map[fb.short_name]
        recond_m = recond_map[fb.short_name]
        N = fb.model.n_non_slack
        all_m, none_m, man_m = np.ones(N, bool), np.zeros(N, bool), rsc.managed_mask

        for regime_tag, capex in [("LowCapex_0.80", 0.80), ("Binding_1.30", 1.30)]:
            econ = V6EconConfig(bess_allin_cny_per_wh=capex, dc_ac_ratio=1.20, tariff_mode="uniform_retail")
            bf = compute_brownfield_reference(fb, econ)
            specs = [
                ("Rigid-NoCtrl",        none_m, none_m, None,                        False, None, False, None),
                ("OLTC-Opt",            none_m, none_m, None,                        True,  None, False, None),
                ("Fixed-PF95",          none_m, none_m, None,                        False, 0.95, False, None),
                ("VoltWatt-Only",       all_m,  none_m, None,                        False, None, True,  None),
                ("Reconductoring",      none_m, none_m, None,                        False, None, False, recond_m),
                ("Flex-All",            all_m,  none_m, None,                        False, None, False, None),
                ("Flex-Zonal",          man_m,  none_m, None,                        False, None, False, None),
                ("Mandate-Uniform",     all_m,  all_m,  np.full(N, 0.40),            False, None, False, None),
                ("Mandate-Zonal",       man_m,  man_m,  np.where(man_m, 0.40, 0.0),  False, None, False, None),
                ("Opt-Zonal-AllCtrl",   all_m,  man_m,  None,                        False, None, False, None),
                ("Opt-Zonal-ZonalCtrl", man_m,  man_m,  None,                        False, None, False, None),
                ("Opt-All",             all_m,  all_m,  None,                        False, None, False, None),
            ]
            rmap = {}
            for sname, fm, bm, mr, oltc, fpf, vw, rcm in specs:
                r = solve_v6_strategy(
                    fb, econ, sname, fm, bm, mandate_new_ratio=mr, allow_oltc=oltc,
                    fixed_pf_absorbing=fpf, volt_watt_only=vw, recond_branch_mask=rcm,
                    brownfield_ref=bf,
                )
                rmap[sname] = r
                row = _strip_arrays(r)
                row["regime"] = regime_tag
                row["bess_capex_wh"] = capex
                b3_rows.append(row)

                # Save per-bus hosted capacities for public CSV (clean filename: bus_capacities.csv)
                if regime_tag == "Binding_1.30" and sname in (
                    "Rigid-NoCtrl", "OLTC-Opt", "Flex-Zonal", "Mandate-Uniform",
                    "Mandate-Zonal", "Opt-Zonal-ZonalCtrl", "Opt-All",
                ) and r["feasible"]:
                    for j in range(N):
                        if fb.candidate_mask[j]:
                            z_lbl = "Green" if rsc.green_mask[j] else ("Red" if rsc.red_mask[j] else "Yellow")
                            bus_cap_rows.append({
                                "Feeder": fb.short_name,
                                "Strategy": sname,
                                "Bus_Idx": int(fb.model.bus_order[j] + 1),
                                "RSC_Zone": z_lbl,
                                "Exist_PV_MW": float(fb.base_pv_mw[j]),
                                "Target_PV_MW": float(fb.target_pv_mw[j]),
                                "Hosted_PV_MW": float(r["pv_cap_mw"][j]),
                                "New_PV_MW": float(r["pv_cap_mw"][j] - fb.base_pv_mw[j]),
                                "BESS_MWh": float(r["bess_e_mwh"][j]),
                            })

            # Telemetry break-even calculations
            be_flex = compute_telemetry_breakeven_kcny(rmap["Flex-Zonal"], rmap["Flex-All"], econ)
            be_opt = compute_telemetry_breakeven_kcny(rmap["Opt-Zonal-ZonalCtrl"], rmap["Opt-Zonal-AllCtrl"], econ)
            be_opt_vs_all = compute_telemetry_breakeven_kcny(rmap["Opt-Zonal-ZonalCtrl"], rmap["Opt-All"], econ)
            summary["telemetry_breakeven"][f"{fb.short_name}_{regime_tag}"] = {
                "flex_zonal_vs_all_kcny": be_flex,
                "opt_zonal_ctrl_vs_allctrl_kcny": be_opt,
                "opt_zonal_vs_opt_all_kcny": be_opt_vs_all,
                "n_exempt_sites": int(rmap["Flex-All"]["n_ctrl_sites"] - rmap["Flex-Zonal"]["n_ctrl_sites"]),
            }

            # Telemetry cost sweep (0..80 kCNY/site) for Fig. 3(b)
            pv_fac = 1.0 + 0.10 * econ.annuity_factor()
            for c_tel in [0, 5, 10, 15, 25, 40, 60, 80]:
                tel_pv_site_m = c_tel * pv_fac / 1000.0
                tel_sweep_rows.append({
                    "Feeder": fb.short_name,
                    "Regime": regime_tag,
                    "c_tel_kcny": c_tel,
                    "Flex_Diff_Zonal_minus_All_M": (
                        (rmap["Flex-Zonal"]["comb_inc_npv_notel_mcny"] - rmap["Flex-Zonal"]["n_ctrl_sites"] * tel_pv_site_m)
                        - (rmap["Flex-All"]["comb_inc_npv_notel_mcny"] - rmap["Flex-All"]["n_ctrl_sites"] * tel_pv_site_m)
                    ),
                    "OptZ_Diff_ZonalCtrl_minus_AllCtrl_M": (
                        (rmap["Opt-Zonal-ZonalCtrl"]["comb_inc_npv_notel_mcny"] - rmap["Opt-Zonal-ZonalCtrl"]["n_ctrl_sites"] * tel_pv_site_m)
                        - (rmap["Opt-Zonal-AllCtrl"]["comb_inc_npv_notel_mcny"] - rmap["Opt-Zonal-AllCtrl"]["n_ctrl_sites"] * tel_pv_site_m)
                    ),
                    "OptZ_Diff_vs_OptAll_M": (
                        (rmap["Opt-Zonal-ZonalCtrl"]["comb_inc_npv_notel_mcny"] - rmap["Opt-Zonal-ZonalCtrl"]["n_ctrl_sites"] * tel_pv_site_m)
                        - (rmap["Opt-All"]["comb_inc_npv_notel_mcny"] - rmap["Opt-All"]["n_ctrl_sites"] * tel_pv_site_m)
                    ),
                })

            if regime_tag == "Binding_1.30":
                saved_plans[fb.short_name] = (fb, econ, rsc, rmap["Opt-Zonal-ZonalCtrl"])
            print(f"  [Block 3] {fb.short_name} {regime_tag} done | c_tel*(Flex)={be_flex:.2f}, c_tel*(OptZ)={be_opt:.2f} kCNY/site ({time.perf_counter()-t_all:.1f}s)", flush=True)

    pd.DataFrame(b3_rows).to_csv(os.path.join(OUT_DIR, "tab4_main_strategies.csv"), index=False)
    pd.DataFrame(bus_cap_rows).to_csv(os.path.join(OUT_DIR, "bus_capacities.csv"), index=False)
    pd.DataFrame(tel_sweep_rows).to_csv(os.path.join(OUT_DIR, "fig3b_telemetry_sweep.csv"), index=False)

    # =========================================================================
    # BLOCK 5: Forecast-Based Stochastic Audit + 8,760-h Full-Year Validation
    # =========================================================================
    print("=== BLOCK 5: Forecast-Based Stochastic Audit & 8,760-h Validation ===", flush=True)
    # 5a. 8,760-h continuous-SOC exact AC-PF validation on ALL 3 feeders!
    v8760_rows = []
    soc_traces = {}
    for fk, (fb, econ, rsc, plan) in saved_plans.items():
        v8 = verify_8760h_operation(fb, econ, plan, rsc.managed_mask, seed=2026)
        soc_traces[fk] = v8.pop("soc_trace_8760_avg_pct").tolist()
        v8["Feeder"] = fk
        v8760_rows.append(v8)
        summary["audit_8760"][fk] = v8
        print(f"  [8760h] {fk:13s} | Umax={v8['ac_max_v_8760_pu']:.4f} | ViolH={v8['viol_hours_8760']}/8760 | Curt={v8['curt_8760_pct']:.2f}% | EFC={v8['efc_8760_yr']:.0f}/yr | RevDiff={v8['rev_diff_pct']:+.2f}%", flush=True)
    pd.DataFrame(v8760_rows).to_csv(os.path.join(OUT_DIR, "tab6b_8760h_validation.csv"), index=False)
    with open(os.path.join(OUT_DIR, "soc_traces_8760.json"), "w") as f:
        json.dump(soc_traces, f)

    # 5b. Forecast-based stochastic audit on Recommended Opt-Zonal-ZonalCtrl (IEEE-33, N=1,000)
    fb33, econ33, rsc33, plan33 = saved_plans["IEEE-33"]
    man33 = rsc33.managed_mask
    day_sl = slice(96, 120)
    pv24, pl24, ql24 = fb33.pv_profile_pu[day_sl], fb33.p_load_mw[day_sl], fb33.q_load_mvar[day_sl]
    N33 = fb33.model.n_non_slack
    pv_r, ld_r, pv_f, ld_f = generate_ar1_trajectories(1000, 24, N33, seed=2026)

    stoch_rows = []
    def _add_st(group, label, r):
        r2 = dict(r)
        r2["Group"] = group
        r2["Label"] = label
        stoch_rows.append(r2)

    _add_st("Baseline", "Open-Loop (Day-Ahead)", simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, open_loop_only=True))
    _add_st("Baseline", "Local IEEE 1547 VV (1.040-1.060)", _simulate_local_droop(fb33, econ33, plan33, man33, pv24, pl24, ql24, pv_r, ld_r, enable_voltwatt=False, v3_vv=1.040, v4_vv=1.060))
    _add_st("Baseline", "Local IEEE 1547 VV+VW (1.060-1.075)", _simulate_local_droop(fb33, econ33, plan33, man33, pv24, pl24, ql24, pv_r, ld_r, enable_voltwatt=True, v3_vv=1.040, v4_vv=1.060, v_vw1=1.060, v_vw2=1.075))

    # Pareto frontier over forecast safety margin (0..16 mV, DOE <= 15%)
    for mmv in [0, 3, 6, 9, 12, 16]:
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, doe_budget_frac=0.15, safety_margin_pu=mmv / 1000.0)
        r["margin_mv"] = mmv
        _add_st("MarginPareto", f"Fcst-Recourse (margin={mmv} mV, DOE<=15%)", r)

    # DOE curtailment budget cap sweep at 9 mV safety margin
    for b_pct in [0.0, 1.0, 2.0, 5.0, 10.0, 15.0]:
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, doe_budget_frac=b_pct / 100.0, safety_margin_pu=0.009)
        r["margin_mv"] = 9
        _add_st("BudgetSweep", f"Fcst-Recourse (margin=9 mV, DOE<={b_pct:.0f}%)", r)

    # Sunrise SOC0 stress at h=6 (distinct physical trajectories!) & tail / correlation stress
    for s0 in [0.10, 0.25, 0.50, 0.70]:
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pv_r, ld_r, pv_f, ld_f, doe_budget_frac=0.15, safety_margin_pu=0.009, soc_sunrise_frac=s0)
        r["margin_mv"] = 9
        _add_st("Stress", f"Sunrise SOC0 = {int(s0*100)}%", r)

    for tag, kw in [("Heavy-Tail Student-t (nu=4)", dict(df_t=4.0, seed=2027)), ("Neg. PV-Load Corr (rho=-0.30)", dict(corr_pv_ld=-0.30, seed=2028))]:
        pr2, lr2, pf2, lf2 = generate_ar1_trajectories(1000, 24, N33, **kw)
        r = simulate_forecast_based_recourse(fb33, econ33, plan33, man33, man33, pv24, pl24, ql24, pr2, lr2, pf2, lf2, doe_budget_frac=0.15, safety_margin_pu=0.009)
        r["margin_mv"] = 9
        _add_st("Stress", tag, r)

    pd.DataFrame(stoch_rows).to_csv(os.path.join(OUT_DIR, "tab6_stochastic_audit.csv"), index=False)
    print(f"  [Block 5 saved] {len(stoch_rows)} stochastic rows ({time.perf_counter()-t_all:.1f}s)", flush=True)

    # =========================================================================
    # BLOCK 6: Multi-Feeder BESS Capex Phase Diagram + OFAT Economic Robustness
    # =========================================================================
    print("=== BLOCK 6: 3-Feeder BESS Capex Sweep & OFAT Economic Robustness ===", flush=True)
    capex_rows = []
    for fb in feeders:
        rsc = rsc_map[fb.short_name]
        N = fb.model.n_non_slack
        all_m, none_m, man_m = np.ones(N, bool), np.zeros(N, bool), rsc.managed_mask
        for cx in [0.50, 0.70, 0.80, 1.00, 1.15, 1.30, 1.50]:
            econ_c = V6EconConfig(bess_allin_cny_per_wh=cx, dc_ac_ratio=1.20)
            bf_c = compute_brownfield_reference(fb, econ_c)
            r_fz = solve_v6_strategy(fb, econ_c, "Flex-Zonal", man_m, none_m, brownfield_ref=bf_c)
            r_mu = solve_v6_strategy(fb, econ_c, "Mandate-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf_c)
            r_mz = solve_v6_strategy(fb, econ_c, "Mandate-Zonal", man_m, man_m, mandate_new_ratio=np.where(man_m, 0.40, 0.0), brownfield_ref=bf_c)
            r_oz = solve_v6_strategy(fb, econ_c, "Opt-Zonal-ZonalCtrl", man_m, man_m, brownfield_ref=bf_c)
            r_oa = solve_v6_strategy(fb, econ_c, "Opt-All", all_m, all_m, brownfield_ref=bf_c)
            g_bess_optall = float(r_oa["bess_e_mwh"][rsc.green_mask].sum())
            m_bess_optall = float(r_oa["bess_e_mwh"][man_m].sum())
            capex_rows.append({
                "Feeder": fb.short_name,
                "Capex_CNY_Wh": cx,
                "FlexZ_Comb_M": r_fz["comb_inc_npv_mcny"],
                "MandU_Comb_M": r_mu["comb_inc_npv_mcny"],
                "MandZ_Comb_M": r_mz["comb_inc_npv_mcny"],
                "MandZ_minus_MandU_M": r_mz["comb_inc_npv_mcny"] - r_mu["comb_inc_npv_mcny"],
                "OptZ_Comb_M": r_oz["comb_inc_npv_mcny"],
                "OptAll_Comb_M": r_oa["comb_inc_npv_mcny"],
                "OptZ_minus_OptAll_M": r_oz["comb_inc_npv_mcny"] - r_oa["comb_inc_npv_mcny"],
                "OptZ_NoTel_M": r_oz["comb_inc_npv_notel_mcny"],
                "OptAll_NoTel_M": r_oa["comb_inc_npv_notel_mcny"],
                "OptZ_BESS_MWh": r_oz["bess_total_mwh"],
                "OptAll_Green_BESS_MWh": g_bess_optall,
                "OptAll_Managed_BESS_MWh": m_bess_optall,
            })
        print(f"  [Block 6 Capex] {fb.short_name} done ({time.perf_counter()-t_all:.1f}s)", flush=True)
    pd.DataFrame(capex_rows).to_csv(os.path.join(OUT_DIR, "tab7b_capex_sweep_3feeders.csv"), index=False)

    # OFAT Sensitivity on IEEE-33 and IEEE-69 (at Binding 1.30 CNY/Wh & LowCapex 0.80 CNY/Wh)
    ofat_specs = [
        ("Baseline (Uniform Retail, 1.30, DC/AC=1.2, 2h, 6%, 5%)", dict(bess_allin_cny_per_wh=1.30)),
        ("Tariff: Zone-Differentiated Retail",                     dict(bess_allin_cny_per_wh=1.30, tariff_mode="zone_retail")),
        ("Valuation: Wholesale-Only (Zero Retail Transfer)",       dict(bess_allin_cny_per_wh=1.30, tariff_mode="wholesale")),
        ("Valuation: Wholesale-Only at Low Capex (0.80)",          dict(bess_allin_cny_per_wh=0.80, tariff_mode="wholesale")),
        ("Inverter Sizing: DC/AC = 1.00",                          dict(bess_allin_cny_per_wh=1.30, dc_ac_ratio=1.00)),
        ("Inverter Sizing: DC/AC = 1.30",                          dict(bess_allin_cny_per_wh=1.30, dc_ac_ratio=1.30)),
        ("BESS Duration: 1 h (1C)",                                dict(bess_allin_cny_per_wh=1.30, bess_duration_h=1.0)),
        ("BESS Duration: 4 h (0.25C)",                             dict(bess_allin_cny_per_wh=1.30, bess_duration_h=4.0)),
        ("Discount Rate (WACC): 4%",                               dict(bess_allin_cny_per_wh=1.30, discount_rate=0.04)),
        ("Discount Rate (WACC): 8%",                               dict(bess_allin_cny_per_wh=1.30, discount_rate=0.08)),
        ("Per-Site Curtailment Cap: 2%",                           dict(bess_allin_cny_per_wh=1.30, max_curtail_ratio=0.02)),
        ("Per-Site Curtailment Cap: 10%",                          dict(bess_allin_cny_per_wh=1.30, max_curtail_ratio=0.10)),
        ("Midday Export Tariff: 0.15 CNY/kWh",                     dict(bess_allin_cny_per_wh=1.30, midday_export_cny=0.15)),
        ("Midday Export Tariff: 0.40 CNY/kWh",                     dict(bess_allin_cny_per_wh=1.30, midday_export_cny=0.40)),
    ]
    ofat_rows = []
    for fb in [feeders[0], feeders[1]]:  # IEEE-33 and IEEE-69
        N = fb.model.n_non_slack
        all_m, none_m = np.ones(N, bool), np.zeros(N, bool)
        for label, kw in ofat_specs:
            ec = V6EconConfig(**kw)
            rsc_o = compute_rsc_zoning(fb, dc_ac_ratio=ec.dc_ac_ratio)
            man_m = rsc_o.managed_mask
            bf_o = compute_brownfield_reference(fb, ec)
            r_fa = solve_v6_strategy(fb, ec, "Flex-All", all_m, none_m, brownfield_ref=bf_o)
            r_fz = solve_v6_strategy(fb, ec, "Flex-Zonal", man_m, none_m, brownfield_ref=bf_o)
            r_mu = solve_v6_strategy(fb, ec, "Mandate-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf_o)
            r_mz = solve_v6_strategy(fb, ec, "Mandate-Zonal", man_m, man_m, mandate_new_ratio=np.where(man_m, 0.40, 0.0), brownfield_ref=bf_o)
            r_oz = solve_v6_strategy(fb, ec, "Opt-Zonal-ZonalCtrl", man_m, man_m, brownfield_ref=bf_o)
            r_oa = solve_v6_strategy(fb, ec, "Opt-All", all_m, all_m, brownfield_ref=bf_o)
            ofat_rows.append({
                "Feeder": fb.short_name,
                "Case": label,
                "FlexZ_Comb_M": r_fz["comb_inc_npv_mcny"],
                "MandU_Comb_M": r_mu["comb_inc_npv_mcny"],
                "MandZ_Comb_M": r_mz["comb_inc_npv_mcny"],
                "MandZ_minus_MandU_M": r_mz["comb_inc_npv_mcny"] - r_mu["comb_inc_npv_mcny"],
                "OptZ_Comb_M": r_oz["comb_inc_npv_mcny"],
                "OptAll_Comb_M": r_oa["comb_inc_npv_mcny"],
                "OptZ_minus_OptAll_M": r_oz["comb_inc_npv_mcny"] - r_oa["comb_inc_npv_mcny"],
                "OptZ_NoTel_Regret_M": max(0.0, r_oa["comb_inc_npv_notel_mcny"] - r_oz["comb_inc_npv_notel_mcny"]),
                "Flex_c_tel_star_kcny": compute_telemetry_breakeven_kcny(r_fz, r_fa, ec),
                "OptZ_BESS_MWh": r_oz["bess_total_mwh"],
                "OptAll_BESS_MWh": r_oa["bess_total_mwh"],
            })
        print(f"  [Block 6 OFAT] {fb.short_name} done ({time.perf_counter()-t_all:.1f}s)", flush=True)
    pd.DataFrame(ofat_rows).to_csv(os.path.join(OUT_DIR, "tab7_ofat_sensitivity.csv"), index=False)

    with open(os.path.join(OUT_DIR, "v6_core_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== ALL CORE BLOCKS (1,2,3,5,6) COMPLETED in {time.perf_counter()-t_all:.1f}s ===", flush=True)
    return summary


def run_mc_block(n_runs: int = 100, n_workers: int = 4) -> pd.DataFrame:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"=== BLOCK 4: {n_runs*3}-Deployment Monte Carlo ({n_runs}/feeder x 3 feeders, {n_workers} cores) ===", flush=True)
    t0 = time.perf_counter()
    df_mc = run_300_montecarlo(n_runs_per_feeder=n_runs, capex_bess=1.30, n_workers=n_workers)
    df_mc.to_csv(os.path.join(OUT_DIR, "mc_300_raw.csv"), index=False)
    df_sum = _summarize_mc_df(df_mc)
    df_sum.to_csv(os.path.join(OUT_DIR, "tab5_mc_300_summary.csv"), index=False)
    print(f"=== BLOCK 4 COMPLETED in {time.perf_counter()-t0:.1f}s ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    return df_sum


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-core", action="store_true")
    ap.add_argument("--only-mc", action="store_true")
    ap.add_argument("--only-block5", action="store_true")
    ap.add_argument("--only-block6a", action="store_true")
    ap.add_argument("--only-block6b", action="store_true")
    ap.add_argument("--mc-chunk", nargs=3, metavar=("FEEDER", "START", "COUNT"))
    ap.add_argument("--merge-mc", action="store_true")
    ap.add_argument("--mc-runs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.only_block5:
        run_block5_standalone()
    elif args.only_block6a:
        run_block6a_capex()
    elif args.only_block6b:
        run_block6b_ofat()
    elif args.mc_chunk:
        fk, st, cnt = args.mc_chunk[0], int(args.mc_chunk[1]), int(args.mc_chunk[2])
        cdir = os.path.join(OUT_DIR, "mc_chunks")
        os.makedirs(cdir, exist_ok=True)
        out_p = os.path.join(cdir, f"mc_{fk}_{st:03d}_{cnt:03d}.csv")
        df_c = run_mc_chunk(fk, st, cnt, capex_bess=1.30, n_workers=args.workers, out_csv=out_p)
        df_c.to_csv(out_p, index=False)
        print(f"  Saved {out_p} ({len(df_c)} rows)", flush=True)
    elif args.merge_mc:
        merge_mc_chunks()
    elif args.only_mc:
        run_mc_block(n_runs=args.mc_runs, n_workers=args.workers)
    elif args.only_core:
        run_core_blocks()
    else:
        run_core_blocks()
        run_mc_block(n_runs=args.mc_runs, n_workers=args.workers)
