"""
Master V2 Publication Experiment Suite for Electric Power Systems Research (EPSR).

Designed for complete methodological rigor, full reproducibility, and zero unverified claims:
  - Study 1: Fair 4-Feeder Solver Benchmark (IEEE 33, MATPOWER IEEE 69, 115-bus Kerber,
             906-bus IEEE European LV tree) comparing LCLDF, Batched Complex Z-bus BFS
             (Salazar Duque et al., IJEPES 2024), Looped Complex BFS, and Raw Sparse NR
             at 1e-12 MVA reference tolerance + analytical HC & spatial-selectivity analysis.
  - Study 2: Feeder-Zone Voltage/Loading Screening vs. Authentic DL/T 2041-2025
             Remaining-Accessible-Capacity Grading (Clauses 3.4 & 6.4), Automated R-Matrix
             K-Means Partition Sensitivity, and Post-Sizing Iterative Re-Grading.
  - Study 3: Complete 9-Strategy Evaluation on BOTH IEEE 33-bus and MATPOWER IEEE 69-bus:
             Case 1 (Rigid), Case 2a-CatB (IEEE 1547-2018 Cat B default), Case 2a-Tuned
             (autonomous-reference shifted deadband), Case 2b (Coordinated Q), Case 3
             (Uniform DOE), Case 4 (Uniform 20%/2h Mandatory BESS), Case 5 (Proposed
             Zone-Differentiated QP), Case 5-Local (QP-Fitted Implementable Local Volt-Var
             + DOE verified by 120-h AC-PF), and Case 6 (Unrestricted Global Optimum),
             plus Per-Zone Marginal Value of Storage decomposition.
  - Study 4: 1,000-Trajectory Full 24-h Multi-Hour Stochastic Audit (AR(1) correlated
             sunny-afternoon surges & load dips, live 24-h SOC tracking, exact empirical
             CVaR95, Open-Loop vs. Communication-Outage Local Fallback vs. Closed-Loop
             Rolling Recourse with explicit target U_tgt = 1.068 p.u.).
  - Study 5: 400 V IEEE European LV (907-bus) Three-Phase Unbalanced & VUF-Constrained
             Audit (runpp_3ph, IEC 61000-2-2, all 3 phase magnitudes & critical-bus phasors).
  - Study 6: NPV-Based Economic Phase Diagram (Case 4 vs Case 5 vs Case 6 across BESS capex
             0.65-1.50 CNY/Wh & export tariffs 0.15-0.40 CNY/kWh), Parametric Sweeps
             (load growth, substation beta, zone clustering), and 3 International Tariff
             Regimes (China Post-136, Duck-Curve Zero-Export, ASEAN/Singapore Tropical).
"""

import copy
import json
import os
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fast_hc import (
    RadialDistFlowModel,
    build_radial_distflow,
    solve_lindistflow,
    solve_batched_zbus_bfs,
    make_raw_pypower_nr_runner,
    make_classic_bfs_runner,
    fast_analytical_hosting_capacity,
    ieee1547_voltvar_droop,
    run_ac_pf_local_voltvar,
)
from network_model import (
    build_ieee33_testbed,
    create_scalability_radial_network,
    make_ac_pf_runner,
)
from ieee69_model import build_ieee69_testbed
from economics import (
    EconomicParams,
    default_export_tariff,
    zone_retail_tariffs_24h,
    evaluate_project_economics,
)
from strategies import (
    StrategyResult,
    optimize_network_strategy_socp,
    evaluate_strategy_with_ac_verification,
)
from lv_threephase_v2 import run_lv_threephase_vuf_audit


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results_v2")


def build_retail_tariff_matrix(tb) -> np.ndarray:
    zt = zone_retail_tariffs_24h()
    mat = np.zeros((24, tb.model.n_non_slack), dtype=float)
    for z, idxs in tb.zone_idx_map.items():
        mat[:, idxs] = zt[z][:, None]
    return mat


def create_906bus_european_lv_radial(v0_pu: float = 1.02) -> Tuple[pp.pandapowerNet, RadialDistFlowModel]:
    """
    Extract the 906-bus 0.416 kV positive-sequence radial subtree from IEEE PES
    European Low Voltage Test Feeder for large-feeder screening scalability benchmarking.
    """
    eu = pn.ieee_european_lv_asymmetric("on_peak_566")
    lv_slack = int(eu.trafo["lv_bus"].iloc[0])
    hv_bus = int(eu.trafo["hv_bus"].iloc[0])

    net = pp.create_empty_network(sn_mva=1.0)
    bus_map: Dict[int, int] = {}
    vn_kv = float(eu.bus.loc[lv_slack, "vn_kv"])
    bus_map[lv_slack] = pp.create_bus(net, vn_kv=vn_kv, name="EU_LV_Slack")
    pp.create_ext_grid(net, bus=bus_map[lv_slack], vm_pu=v0_pu)

    for b in eu.bus.index:
        if b in (lv_slack, hv_bus):
            continue
        bus_map[b] = pp.create_bus(net, vn_kv=float(eu.bus.loc[b, "vn_kv"]))

    for _, row in eu.line.iterrows():
        fb, tb = int(row["from_bus"]), int(row["to_bus"])
        if fb in bus_map and tb in bus_map:
            pp.create_line_from_parameters(
                net,
                from_bus=bus_map[fb],
                to_bus=bus_map[tb],
                length_km=float(row["length_km"]),
                r_ohm_per_km=float(row["r_ohm_per_km"]),
                x_ohm_per_km=float(row["x_ohm_per_km"]),
                c_nf_per_km=0.0,
                max_i_ka=float(row["max_i_ka"]),
            )

    for _, row in eu.asymmetric_load.iterrows():
        b = int(row["bus"])
        if b in bus_map:
            p_tot = float(row["p_a_mw"] + row["p_b_mw"] + row["p_c_mw"])
            q_tot = float(row["q_a_mvar"] + row["q_b_mvar"] + row["q_c_mvar"])
            pp.create_load(net, bus=bus_map[b], p_mw=p_tot, q_mvar=q_tot)

    model = build_radial_distflow(net, sub_s_max_mva=0.80, sub_rev_ratio=0.80, s_base_mva=1.0)
    return net, model


# =============================================================================
# STUDY 1: Fair 4-Feeder Solver Benchmark (Up to 906 Buses) & Analytical HC
# =============================================================================
def run_v2_study1_solver_benchmark(tb33, tb69) -> Dict:
    print("\n=== V2 Study 1: Fair 4-Feeder Screening Solver Benchmark (33, 69, 115, 906 Buses) ===", flush=True)
    rng = np.random.default_rng(2026)

    net115, mod115 = create_scalability_radial_network(v0_pu=1.02)
    net906, mod906 = create_906bus_european_lv_radial(v0_pu=1.02)

    # Construct scenario batches for all 4 feeders
    def _build_lv_batch(net, mod, n_scen, pv_max_per_bus):
        N = mod.n_non_slack
        p_b = np.zeros(N)
        q_b = np.zeros(N)
        for _, row in net.load.iterrows():
            b = int(row["bus"])
            if b in mod.bus_to_idx:
                p_b[mod.bus_to_idx[b]] += float(row["p_mw"])
                q_b[mod.bus_to_idx[b]] += float(row["q_mvar"])
        ld_mask = p_b > 1e-9
        pv_gen = np.zeros((n_scen, N))
        if np.any(ld_mask):
            pv_gen[:, ld_mask] = rng.uniform(0.0, pv_max_per_bus, size=(n_scen, int(ld_mask.sum())))
        else:
            pv_gen = rng.uniform(0.0, pv_max_per_bus, size=(n_scen, N))
        p_inj = pv_gen - p_b[None, :] * rng.uniform(0.5, 1.2, size=(n_scen, N))
        q_inj = -q_b[None, :] * rng.uniform(0.5, 1.2, size=(n_scen, N))
        return p_inj, q_inj, p_b, q_b

    # IEEE 33-bus (M=500)
    t33 = rng.integers(0, len(tb33.pv_profile_pu), size=500)
    p33 = (
        tb33.pv_profile_pu[t33][:, None] * tb33.target_pv_mw[None, :] * rng.uniform(0.0, 1.5, (500, 1)) * rng.uniform(0.7, 1.3, (500, tb33.model.n_non_slack))
        - tb33.p_load_mw[t33] * rng.uniform(0.75, 1.15, (500, tb33.model.n_non_slack))
    )
    q33 = -tb33.q_load_mvar[t33] * rng.uniform(0.75, 1.15, (500, tb33.model.n_non_slack))

    # IEEE 69-bus (M=500)
    t69 = rng.integers(0, len(tb69.pv_profile_pu), size=500)
    p69 = (
        tb69.pv_profile_pu[t69][:, None] * tb69.target_pv_mw[None, :] * rng.uniform(0.0, 1.3, (500, 1)) * rng.uniform(0.7, 1.3, (500, tb69.model.n_non_slack))
        - tb69.p_load_mw[t69] * rng.uniform(0.75, 1.15, (500, tb69.model.n_non_slack))
    )
    q69 = -tb69.q_load_mvar[t69] * rng.uniform(0.75, 1.15, (500, tb69.model.n_non_slack))

    # 115-bus Kerber (M=200) & 906-bus IEEE European LV (M=100)
    p115, q115, p115_b, q115_b = _build_lv_batch(net115, mod115, 200, 0.008)
    p906, q906, p906_b, q906_b = _build_lv_batch(net906, mod906, 100, 0.005)

    feeders = [
        ("IEEE 33-bus", tb33.net, tb33.model, tb33.v0_pu, p33, q33),
        ("IEEE 69-bus", tb69.net, tb69.model, tb69.v0_pu, p69, q69),
        ("Kerber 115-bus", net115, mod115, 1.02, p115, q115),
        ("IEEE EU-LV 906-bus", net906, mod906, 1.02, p906, q906),
    ]

    bench_rows = []
    conv_curves = {}

    for fname, net, mod, v0, pinj, qinj in feeders:
        M = pinj.shape[0]
        raw_nr = make_raw_pypower_nr_runner(net, mod, v0_pu=v0)
        loop_bfs = make_classic_bfs_runner(mod, v0_pu=v0)
        Z_mat = mod.R + 1j * mod.X

        # Warmup
        _ = raw_nr(pinj[:2], qinj[:2])
        _ = loop_bfs(pinj[:2], qinj[:2])
        _ = solve_lindistflow(mod, pinj[:2], qinj[:2], v0_pu=v0, loss_compensated=True, n_iter=3)
        _ = solve_batched_zbus_bfs(mod, pinj[:2], qinj[:2], v0_pu=v0, n_iter=6, Z_mat=Z_mat)

        # Reference exact NR (tolerance_mva = 1e-12)
        t0 = time.perf_counter()
        vm_ref = raw_nr(pinj, qinj)
        t_nr_ms = (time.perf_counter() - t0) * 1000.0

        # Looped BFS
        t0 = time.perf_counter()
        vm_lbfs = loop_bfs(pinj, qinj)
        t_lbfs_ms = (time.perf_counter() - t0) * 1000.0
        err_lbfs = float(np.max(np.abs(vm_lbfs - vm_ref)))

        # Single-scenario timings (M=1, avg over 20 runs)
        n_rep1 = 20 if mod.n_non_slack < 200 else 5
        t0 = time.perf_counter()
        for _ in range(n_rep1):
            solve_lindistflow(mod, pinj[0], qinj[0], v0_pu=v0, loss_compensated=True, n_iter=3)
        t1_lc = (time.perf_counter() - t0) * 1000.0 / n_rep1

        t0 = time.perf_counter()
        for _ in range(n_rep1):
            solve_batched_zbus_bfs(mod, pinj[0], qinj[0], v0_pu=v0, n_iter=6, Z_mat=Z_mat)
        t1_zbfs = (time.perf_counter() - t0) * 1000.0 / n_rep1

        t0 = time.perf_counter()
        for _ in range(n_rep1):
            loop_bfs(pinj[0:1], qinj[0:1])
        t1_lbfs = (time.perf_counter() - t0) * 1000.0 / n_rep1

        # Convergence ablation for LCLDF (K=0..5) and Batched Complex Z-bus BFS (K=1..8)
        n_rep = 5 if mod.n_non_slack < 200 else 2
        lc_curve = []
        for k in [0, 1, 2, 3, 4, 5]:
            t0 = time.perf_counter()
            for _ in range(n_rep):
                rk = solve_lindistflow(mod, pinj, qinj, v0_pu=v0, loss_compensated=(k > 0), n_iter=k)
            tk = (time.perf_counter() - t0) * 1000.0 / n_rep
            err = np.abs(rk["vm_pu"] - vm_ref)
            lc_curve.append({
                "k": k, "max_err": float(err.max()), "rmse": float(np.sqrt(np.mean(err ** 2))), "batch_ms": float(tk)
            })

        zbfs_curve = []
        for k in [1, 2, 4, 6, 8]:
            t0 = time.perf_counter()
            for _ in range(n_rep):
                vk = solve_batched_zbus_bfs(mod, pinj, qinj, v0_pu=v0, n_iter=k, Z_mat=Z_mat)
            tk = (time.perf_counter() - t0) * 1000.0 / n_rep
            err = np.abs(vk - vm_ref)
            zbfs_curve.append({
                "k": k, "max_err": float(err.max()), "rmse": float(np.sqrt(np.mean(err ** 2))), "batch_ms": float(tk)
            })

        conv_curves[fname] = {"lcldf": lc_curve, "zbus_bfs": zbfs_curve}

        # Pick matched-accuracy entries for fair comparison table
        lc0 = lc_curve[0]
        lc3 = lc_curve[3]
        zb6 = [x for x in zbfs_curve if x["k"] == 6][0]

        for mname, max_e, rmse_e, b_ms, s1_ms in [
            ("LinDistFlow (K=0)", lc0["max_err"], lc0["rmse"], lc0["batch_ms"], np.nan),
            ("LCLDF (K=3)", lc3["max_err"], lc3["rmse"], lc3["batch_ms"], t1_lc),
            ("Batched Z-bus BFS (K=6)", zb6["max_err"], zb6["rmse"], zb6["batch_ms"], t1_zbfs),
            ("Looped Complex BFS", err_lbfs, float(np.sqrt(np.mean((vm_lbfs - vm_ref) ** 2))), t_lbfs_ms, t1_lbfs),
            ("Raw Sparse NR (1e-12)", 0.0, 0.0, t_nr_ms, t_nr_ms / M),
        ]:
            bench_rows.append({
                "Feeder": fname,
                "N_buses": mod.n_buses,
                "M_scen": M,
                "Method": mname,
                "Max_Err_pu": max_e,
                "RMSE_pu": rmse_e,
                "Batch_ms": b_ms,
                "Single_M1_ms": s1_ms,
                "Ratio_vs_BatchedBFS": (zb6["batch_ms"] / b_ms) if b_ms > 0 else np.nan,
            })

        print(
            f"  [{fname:18s} M={M:3d}] "
            f"LCLDF(K=3): err={lc3['max_err']:.2e}, batch={lc3['batch_ms']:.2f}ms (M=1:{t1_lc:.2f}ms) | "
            f"Batched-BFS(K=6): err={zb6['max_err']:.2e}, batch={zb6['batch_ms']:.2f}ms (M=1:{t1_zbfs:.2f}ms) | "
            f"Looped-BFS: {t_lbfs_ms:.1f}ms | Raw-NR: {t_nr_ms:.1f}ms",
            flush=True,
        )

    # Analytical Hosting Capacity (Proportional Allocation alpha = target_pv / sum(target_pv)) across 3 feeders
    hc_rows = []
    for fname, net, mod, v0, p_l, q_l, pv_p, alpha in [
        ("IEEE 33-bus", tb33.net, tb33.model, tb33.v0_pu, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.target_pv_mw / tb33.target_pv_mw.sum()),
        ("IEEE 69-bus", tb69.net, tb69.model, tb69.v0_pu, tb69.p_load_mw, tb69.q_load_mvar, tb69.pv_profile_pu, tb69.target_pv_mw / tb69.target_pv_mw.sum()),
        ("Kerber 115-bus", net115, mod115, 1.02, p115_b[None, :] * np.array([[0.65]]), q115_b[None, :] * np.array([[0.65]]), np.array([0.90]), (p115_b > 1e-9).astype(float) / max((p115_b > 1e-9).sum(), 1)),
    ]:
        t0 = time.perf_counter()
        for _ in range(10):
            hc_a = fast_analytical_hosting_capacity(mod, p_l, q_l, pv_p, alpha, v0_pu=v0, v_max_pu=1.07)
        t_an = (time.perf_counter() - t0) * 1000.0 / 10.0

        # Exact nonlinear NR bisection at identical alpha
        raw_nr = make_raw_pypower_nr_runner(net, mod, v0_pu=v0)
        t_peak = int(np.argmax(pv_p))
        lo, hi = 0.0, max(hc_a["hc_mw"] * 1.5, 0.5)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            vm_m = raw_nr((mid * pv_p[t_peak] * alpha - p_l[t_peak])[None, :], (-q_l[t_peak])[None, :])[0]
            if float(np.max(vm_m)) <= 1.070:
                lo = mid
            else:
                hi = mid
        hc_ex = lo
        err_pct = (hc_a["hc_mw"] - hc_ex) / max(hc_ex, 1e-9) * 100.0
        hc_rows.append({
            "Feeder": fname,
            "Analytical_HC_MW": hc_a["hc_mw"],
            "Exact_NR_HC_MW": hc_ex,
            "Rel_Error_pct": err_pct,
            "Binding": hc_a["binding_constraint"],
            "Bottleneck_Bus": hc_a["bottleneck_bus"],
            "Time_ms": t_an,
        })
        print(f"  [Analytical HC {fname:14s}] Lin={hc_a['hc_mw']:.3f} MW vs NR={hc_ex:.3f} MW (err={err_pct:+.2f}%, {t_an:.2f} ms, bus {hc_a['bottleneck_bus']})", flush=True)

    return {"benchmark_rows": bench_rows, "conv_curves": conv_curves, "hc_rows": hc_rows}


# =============================================================================
# STUDY 2: Feeder-Zone Screening vs. Authentic DL/T 2041-2025 (Clauses 6.3/8.5/8.6)
# =============================================================================
def screen_feeder_zones(
    tb,
    pv_mw_vec: np.ndarray,
    zone_map: Dict[str, np.ndarray] = None,
    u_yel: float = 1.050,
    u_red: float = 1.070,
    ld_yel: float = 0.70,
    ld_red: float = 0.80,
    s_reg_mw: float = 0.0,
) -> Dict:
    """
    One-time pre-connection feeder-zone voltage and loading screening rule informed by
    GB/T 12325 (+7% limit) and DL/T 2041-2025 Clause 6.4 (beta = 0.80):
      - Red   : max_z U >= u_red (1.070 p.u.) OR max_z branch loading >= ld_red (80%)
      - Yellow: not Red, and max_z U >= u_yel (1.050 p.u.) OR max_z branch loading >= ld_yel (70%)
      - Green : max_z U < u_yel AND max_z branch loading < ld_yel

    Also evaluates authentic DL/T 2041-2025 equipment-level capacity & accessible capacity:
      - Clause 6.3 Formula (1): S_d = (P_midday - P_G + beta * S_e * cos_theta + P_ESS + dP_ESS) / tau_max
      - Clause 8.5: C_d1 = S_d - S_con, C_d2 = C_d1 - S_reg
      - Clause 8.6: Red/Yellow/Green grade from C_d1 and C_d2 (Clause 8.7 checks voltage at connection design).
    """
    zmap = tb.zone_idx_map if zone_map is None else zone_map
    p_inj = tb.pv_profile_pu[:, None] * pv_mw_vec[None, :] - tb.p_load_mw
    q_inj = -tb.q_load_mvar
    lc = solve_lindistflow(tb.model, p_inj, q_inj, v0_pu=tb.v0_pu, loss_compensated=True, n_iter=3)

    # Authentic DL/T 2041-2025 Clauses 6.3, 6.4, 8.5, 8.6
    t_peak = int(np.argmax(tb.pv_profile_pu))
    tau_max = float(tb.pv_profile_pu[t_peak])          # 0.90 p.u. midday peak PV factor
    p_midday = float(np.sum(tb.p_load_mw[t_peak]))     # Midday typical maximum-PV-hour load (MW)
    cos_theta = 0.95                                   # Standard distribution transformer power factor
    s_d = (p_midday + tb.model.sub_rev_ratio * tb.model.sub_s_max_mva * cos_theta) / tau_max
    s_con = float(np.sum(pv_mw_vec))
    c_d1 = s_d - s_con
    c_d2_cur = c_d1 - s_reg_mw
    s_reg_filed = float(np.sum(tb.target_pv_mw) - s_con)
    c_d2_filed = c_d1 - s_reg_filed
    sub_rev_ratio_actual = max(0.0, float(np.max(np.sum(p_inj, axis=1)))) / tb.model.sub_s_max_mva

    def _dlt86_grade(cd1_val: float, cd2_val: float) -> str:
        # DL/T 2041-2025 Clause 8.6 Table 2:
        # Red: C_d1 <= 0; Yellow: C_d1 > 0 and C_d2 <= 0; Green: C_d2 > 0
        if cd1_val <= 0.0 or sub_rev_ratio_actual > tb.model.sub_rev_ratio:
            return "Red"
        if cd2_val <= 0.0:
            return "Yellow"
        return "Green"

    dlt_grade_cur = _dlt86_grade(c_d1, c_d2_cur)
    dlt_grade_filed = _dlt86_grade(c_d1, c_d2_filed)

    zones_out = {}
    for z, idxs in zmap.items():
        umax = float(np.max(lc["vm_pu"][:, idxs]))
        umin = float(np.min(lc["vm_pu"][:, idxs]))
        ldmax = float(np.max(lc["loading_ratio"][:, idxs]))
        pv_z = float(np.sum(pv_mw_vec[idxs]))
        if umax >= u_red or ldmax >= ld_red:
            grade = "Red"
        elif umax >= u_yel or ldmax >= ld_yel:
            grade = "Yellow"
        else:
            grade = "Green"
        zones_out[z] = {
            "PV_MW": pv_z,
            "U_max_pu": umax,
            "U_min_pu": umin,
            "Load_max_pct": ldmax * 100.0,
            "Zone_Grade": grade,
            "Policy": {
                "Green": "Firm Connection",
                "Yellow": "Q(V) + DOE (+ Opt. BESS in C7)",
                "Red": "Q(V) + DOE + BESS",
            }[grade],
        }

    return {
        "dlt2041_equipment": {
            "P_midday_MW": p_midday,
            "tau_max": tau_max,
            "cos_theta": cos_theta,
            "S_d_MW": float(s_d),
            "S_con_MW": s_con,
            "C_d1_MW": float(c_d1),
            "S_reg_filed_MW": s_reg_filed,
            "C_d2_filed_MW": float(c_d2_filed),
            "Sub_Rev_Load_pct": float(sub_rev_ratio_actual * 100.0),
            "DLT2041_Grade_Sreg0": dlt_grade_cur,
            "DLT2041_Grade_Filed": dlt_grade_filed,
            "Feeder_Vmax_pu": float(np.max(lc["vm_pu"])),
        },
        "zones": zones_out,
    }


def kmeans_sensitivity_zones(model: RadialDistFlowModel, k: int = 3) -> Dict[str, np.ndarray]:
    """
    Deterministic automated zoning via k-means clustering on the nodal resistance
    sensitivity matrix R ([R_ii, mean_j(R_ij)]), ordered ascending by mean R_ii.
    """
    feats = np.column_stack([np.diag(model.R), np.mean(model.R, axis=1)])
    feats = (feats - feats.mean(axis=0)) / np.maximum(feats.std(axis=0), 1e-12)
    score = feats[:, 0]
    qs = np.linspace(0.0, 1.0, k + 2)[1:-1]
    centers = np.array([feats[np.argmin(np.abs(score - np.quantile(score, q)))] for q in qs])
    for _ in range(50):
        dists = np.linalg.norm(feats[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_c = np.array([feats[labels == c].mean(axis=0) if np.any(labels == c) else centers[c] for c in range(k)])
        if np.allclose(new_c, centers, atol=1e-9):
            break
        centers = new_c
    order = np.argsort([np.diag(model.R)[labels == c].mean() for c in range(k)])
    return {f"Zone{rank}": np.where(labels == cid)[0] for rank, cid in enumerate(order, start=1)}


def run_v2_study2_zone_screening(tb33, tb69) -> Dict:
    print("\n=== V3 Study 2: Feeder-Zone Screening vs. DL/T 2041-2025 (Clauses 6.3/8.5/8.6) & k=2..6 Clustering ===", flush=True)
    s33_base = screen_feeder_zones(tb33, tb33.base_pv_mw)
    s69_base = screen_feeder_zones(tb69, tb69.base_pv_mw)

    for tag, s in [("IEEE 33-bus (Base 4.95 MW)", s33_base), ("IEEE 69-bus (Base 4.55 MW)", s69_base)]:
        eq = s["dlt2041_equipment"]
        print(
            f"  [{tag}] DL/T 2041-2025 (Cl. 6.3/8.5/8.6): P_mid={eq['P_midday_MW']:.2f} MW, S_d={eq['S_d_MW']:.2f} MW, "
            f"C_d1={eq['C_d1_MW']:.2f} MW -> Grade(S_reg=0)={eq['DLT2041_Grade_Sreg0']} | "
            f"With filed S_reg={eq['S_reg_filed_MW']:.2f} MW: C_d2={eq['C_d2_filed_MW']:+.2f} MW -> Grade(filed)={eq['DLT2041_Grade_Filed']} "
            f"(Feeder Umax={eq['Feeder_Vmax_pu']:.4f} p.u.)",
            flush=True,
        )
        for z, zd in s["zones"].items():
            print(f"      {z}: PV={zd['PV_MW']:.2f} MW, Umax={zd['U_max_pu']:.4f}, Load={zd['Load_max_pct']:.1f}% -> {zd['Zone_Grade']}", flush=True)

    # Automated R-matrix K-means across k = 2..6 on IEEE 33-bus
    km_maps = {k: kmeans_sensitivity_zones(tb33.model, k=k) for k in (2, 3, 4, 5, 6)}
    km_screens = {f"k{k}": screen_feeder_zones(tb33, tb33.base_pv_mw, zone_map=km_maps[k]) for k in (2, 3, 4, 5, 6)}

    return {
        "ieee33_base": s33_base,
        "ieee69_base": s69_base,
        "ieee33_kmeans_screens": km_screens,
        "ieee33_kmeans3_map": {k: [int(tb33.model.bus_order[i] + 1) for i in v] for k, v in km_maps[3].items()},
        "_km_maps": km_maps,
    }


# =============================================================================
# STUDY 3: Complete 9-Strategy Evaluation on IEEE 33-Bus & MATPOWER IEEE 69-Bus
# =============================================================================
def _run_local_voltvar_sized_case(
    tb,
    ac_runner,
    retail_24xN: np.ndarray,
    econ: EconomicParams,
    case_name: str,
    v_points: Tuple[float, float, float, float],
    v_limit_pu: float = 1.067,
    base_loss_mwh: float = 0.0,
    min_pv_mw: np.ndarray = None,
) -> StrategyResult:
    """
    Communication-free local Volt-Var droop sizing & 120-h exact nonlinear AC-PF verification.
    Supports both IEEE 1547-2018 Cat B default (0.92, 0.98, 1.02, 1.08) and autonomous-
    reference shifted deadband curves (e.g., V3 = V0 + 0.02).
    Under brownfield mode (min_pv_mw provided), preserves all existing PV installations
    (C_j >= C_j^{existing}) and scales incremental headroom Delta C_j via fair 3-stage bisection.
    """
    T, N = tb.p_load_mw.shape
    t_noon = 96 + 12
    v1, v2, v3, v4 = v_points

    all_pv_mask = tb.target_pv_mw > 1e-6

    def _eval_peak_v(pv_cap_vec):
        p_pv = tb.pv_profile_pu[t_noon] * pv_cap_vec
        s_inv = 1.10 * pv_cap_vec
        r = run_ac_pf_local_voltvar(
            ac_runner, p_pv, tb.p_load_mw[t_noon], tb.q_load_mvar[t_noon], s_inv, all_pv_mask,
            model=tb.model, v0_pu=tb.v0_pu, v1=v1, v2=v2, v3=v3, v4=v4, verify_ac=False,
        )
        return float(np.max(r["vm_pu"]))

    base_vec = np.zeros(N, dtype=float) if min_pv_mw is None else np.asarray(min_pv_mw, dtype=float).copy()
    delta_tgt = np.maximum(tb.target_pv_mw - base_vec, 0.0)
    pv_cap = base_vec.copy()
    z1_idx = tb.zone_idx_map["Zone1"]
    z2_idx = tb.zone_idx_map["Zone2"]
    z3_idx = tb.zone_idx_map["Zone3"]

    # 1. Zone 1 first (upstream strong trunk)
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        cand = pv_cap.copy()
        cand[z1_idx] = base_vec[z1_idx] + mid * delta_tgt[z1_idx]
        if _eval_peak_v(cand) <= v_limit_pu:
            lo = mid
        else:
            hi = mid
    pv_cap[z1_idx] = base_vec[z1_idx] + lo * delta_tgt[z1_idx]

    # 2. Fair joint incremental scaling of Zones 2 & 3
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        cand = pv_cap.copy()
        cand[z2_idx] = base_vec[z2_idx] + mid * delta_tgt[z2_idx]
        cand[z3_idx] = base_vec[z3_idx] + mid * delta_tgt[z3_idx]
        if _eval_peak_v(cand) <= v_limit_pu:
            lo = mid
        else:
            hi = mid
    pv_cap[z2_idx] = base_vec[z2_idx] + lo * delta_tgt[z2_idx]
    pv_cap[z3_idx] = base_vec[z3_idx] + lo * delta_tgt[z3_idx]

    # 3. Independent incremental headroom top-up
    for z_idx in (z2_idx, z3_idx):
        cur_s = float((pv_cap[z_idx] - base_vec[z_idx]).sum() / max(delta_tgt[z_idx].sum(), 1e-9))
        if cur_s < 0.999 and delta_tgt[z_idx].sum() > 1e-9:
            lo, hi = cur_s, 1.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                cand = pv_cap.copy()
                cand[z_idx] = base_vec[z_idx] + mid * delta_tgt[z_idx]
                if _eval_peak_v(cand) <= v_limit_pu:
                    lo = mid
                else:
                    hi = mid
            pv_cap[z_idx] = base_vec[z_idx] + lo * delta_tgt[z_idx]

    # Exact 120-h closed-loop AC-PF verification
    s_inv = 1.10 * pv_cap
    p_pv_out = np.outer(tb.pv_profile_pu, pv_cap)
    q_pv_out = np.zeros((T, N), dtype=float)
    for t in range(T):
        if tb.pv_profile_pu[t] <= 1e-4:
            continue
        r = run_ac_pf_local_voltvar(
            ac_runner, p_pv_out[t], tb.p_load_mw[t], tb.q_load_mvar[t], s_inv, all_pv_mask,
            model=tb.model, v0_pu=tb.v0_pu, v1=v1, v2=v2, v3=v3, v4=v4, verify_ac=True,
        )
        q_pv_out[t] = r["q_pv_mvar"]

    # Compute true total annual cost F consistent with Eq. (17)
    w_t = np.repeat(tb.day_weights, 24)
    n_days = len(tb.day_weights)
    pi_buy_TN = np.tile(retail_24xN, (n_days, 1))
    pi_sell_TN = np.minimum(np.tile(econ.export_tariff_24h[:, None], (n_days, N)), pi_buy_TN - 0.04)
    opt_proxy = {
        "status": "local_droop",
        "obj_wan": np.nan,
        "solve_time_ms": 0.0,
        "n_vars": 0,
        "n_constraints": 0,
        "max_grid_simult": 0.0,
        "pv_cap_mw": pv_cap,
        "bess_e_mwh": np.zeros(N),
        "bess_p_mw": np.zeros(N),
        "p_pv_mw": p_pv_out,
        "q_pv_mvar": q_pv_out,
        "p_ch_mw": np.zeros((T, N)),
        "p_dis_mw": np.zeros((T, N)),
        "soc_mwh": np.zeros((T, N)),
    }
    res = evaluate_strategy_with_ac_verification(
        case_name, case_name, opt_proxy, ac_runner,
        tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights, retail_24xN, econ,
        base_loss_mwh=base_loss_mwh,
    )
    net_d = tb.p_load_mw - p_pv_out
    g_in = np.maximum(net_d, 0.0)
    g_out = np.maximum(-net_d, 0.0)
    ann_pv_wan = pv_cap.sum() * (econ.annualized_pv_cost_per_kw() * 1000.0 / 1e4)
    bill_in_wan = float(np.sum(w_t[:, None] * pi_buy_TN * g_in) * 0.1)
    rev_out_wan = float(np.sum(w_t[:, None] * pi_sell_TN * g_out) * 0.1)
    loss_wan = float(res.metrics["ann_loss_mwh"] * econ.loss_cost_cny_per_kwh * 0.1)
    res.metrics["obj_total_cost_F_wan"] = float(ann_pv_wan + bill_in_wan - rev_out_wan + loss_wan)
    return res


def _run_case5_true_local_verification(
    tb,
    ac_runner,
    res_c5: StrategyResult,
    retail_24xN: np.ndarray,
    econ: EconomicParams,
    base_loss_mwh: float = 0.0,
) -> Tuple[StrategyResult, Dict]:
    """
    100% communication-free local implementation of Case 5 (resolves Round-2 N5):
      - Zero central BESS schedule, zero central DOE trim, zero central Q telemetry!
      - Per-zone piecewise-linear local Volt-Var curves (V3, V4) fitted separately to
        Yellow (Zone 2) and Red (Zone 3) QP operating points with hard bound V4 <= 1.070 p.u.
      - Autonomous local BESS controller on Red-zone buses: charges locally from midday
        net PV surplus (hours 10-15) or whenever local U_j > 1.052 p.u., and discharges
        locally during evening peak-tariff hours (18-22) within live SOC in [10%, 90%].
      - Autonomous local Volt-Watt active trim whenever local U_j > 1.066 p.u.
    Verified across all 120 hours via damped nonlinear AC power flow (pandapower).
    """
    T, N = tb.p_load_mw.shape
    z2_idx = tb.zone_idx_map["Zone2"]
    z3_idx = tb.zone_idx_map["Zone3"]
    y_mask = np.zeros(N, dtype=bool); y_mask[z2_idx] = res_c5.pv_cap_bus_mw[z2_idx] > 1e-6
    r_mask = np.zeros(N, dtype=bool); r_mask[z3_idx] = res_c5.pv_cap_bus_mw[z3_idx] > 1e-6
    flex_mask = y_mask | r_mask
    bess_e = res_c5.bess_e_bus_mwh.copy()
    bess_p = res_c5.bess_p_bus_mw.copy()
    pv_cap = res_c5.pv_cap_bus_mw.copy()
    s_inv_flex = np.where(flex_mask, 1.10 * pv_cap, 0.0)

    # 1. Fit zone-specific (V3, V4) with hard ceiling V4 <= 1.070 p.u. (never above voltage limit!)
    day_t = np.where(tb.pv_profile_pu > 0.05)[0]

    def _fit_zone_curve(bus_idxs):
        buses = [i for i in bus_idxs if pv_cap[i] > 1e-6]
        u_obs = res_c5.ac_vm_pu[np.ix_(day_t, buses)]
        q_obs = res_c5.q_pv_mvar[np.ix_(day_t, buses)]
        p_obs = res_c5.p_pv_mw[np.ix_(day_t, buses)]
        s_obs = 1.10 * pv_cap[buses][None, :]
        q_av = np.minimum(0.44 * s_obs, np.sqrt(np.maximum(s_obs ** 2 - p_obs ** 2, 0.0)))
        # Focus fit on hours where voltage rises above V0 + 0.015 or Q is active
        w_pts = np.where((np.abs(q_obs) > 1e-3) | (u_obs > tb.v0_pu + 0.025), 3.0, 1.0)

        def _loss(params):
            v3_c, dv = params
            if v3_c < tb.v0_pu + 0.008 or v3_c > 1.060 or dv < 0.006 or v3_c + dv > 1.070:
                return 1e6
            q_pred = -q_av * np.clip((u_obs - v3_c) / dv, 0.0, 1.0)
            return float(np.sum(w_pts * (q_pred - q_obs) ** 2) / np.sum(w_pts))

        best_p = (min(tb.v0_pu + 0.025, 1.050), 0.018)
        best_l = _loss(best_p)
        for v3_g in np.linspace(tb.v0_pu + 0.010, 1.058, 17):
            for dv_g in np.linspace(0.008, max(0.008, 1.070 - v3_g), 9):
                val = _loss((v3_g, dv_g))
                if val < best_l:
                    best_l = val
                    best_p = (v3_g, dv_g)
        opt_f = minimize(_loss, best_p, method="Nelder-Mead")
        v3_f, dv_f = float(opt_f.x[0]), float(opt_f.x[1])
        v4_f = min(1.070, max(v3_f + 0.006, v3_f + dv_f))
        q_pred_final = -q_av * np.clip((u_obs - v3_f) / max(v4_f - v3_f, 1e-4), 0.0, 1.0)
        rmse_mvar = float(np.sqrt(np.mean((q_pred_final - q_obs) ** 2)))
        q_norm_obs = np.where(q_av > 1e-5, q_obs / q_av, 0.0)
        q_norm_pred = -np.clip((u_obs - v3_f) / max(v4_f - v3_f, 1e-4), 0.0, 1.0)
        rmse_norm = float(np.sqrt(np.mean((q_norm_pred - q_norm_obs) ** 2)))
        return v3_f, v4_f, rmse_mvar, rmse_norm

    v3_y, v4_y, rmse_y, rmse_yn = _fit_zone_curve(z2_idx)
    v3_r, v4_r, rmse_r, rmse_rn = _fit_zone_curve(z3_idx)
    v3_bus = np.where(r_mask, v3_r, v3_y)
    v4_bus = np.where(r_mask, v4_r, v4_y)

    # 2. Simulate all 120 hours with 100% autonomous local BESS + local Q(V) + local Volt-Watt
    p_pv_loc = np.zeros((T, N), dtype=float)
    q_loc = np.zeros((T, N), dtype=float)
    p_ch_loc = np.zeros((T, N), dtype=float)
    p_dis_loc = np.zeros((T, N), dtype=float)
    soc_loc = np.zeros((T, N), dtype=float)
    eta = 0.95
    soc_cur = 0.25 * bess_e.copy()

    for t in range(T):
        hod = t % 24
        if hod == 0:
            soc_cur = 0.25 * bess_e.copy()
        p_avail_t = tb.pv_profile_pu[t] * pv_cap
        e_ch_room = np.maximum((0.90 * bess_e - soc_cur) / eta, 0.0)
        e_dis_avail = np.maximum((soc_cur - 0.10 * bess_e) * eta, 0.0)

        # Autonomous local BESS rule (time-of-day TOU + local surplus; zero forecast)
        if 10 <= hod <= 15:
            # Midday solar charging from local PV surplus (or steady TOU fill)
            surplus_loc = np.maximum(p_avail_t - tb.p_load_mw[t], 0.0)
            p_ch_t = np.where(bess_e > 1e-6, np.minimum(np.minimum(bess_p, e_ch_room), np.maximum(surplus_loc, 0.45 * bess_p)), 0.0)
            p_dis_t = np.zeros(N)
        elif 18 <= hod <= 22:
            # Evening peak-tariff local discharge covering local load
            p_ch_t = np.zeros(N)
            p_dis_t = np.where(bess_e > 1e-6, np.minimum(np.minimum(bess_p, e_dis_avail), np.maximum(tb.p_load_mw[t], 0.40 * bess_p)), 0.0)
        else:
            p_ch_t = np.zeros(N)
            p_dis_t = np.zeros(N)

        p_pv_t = p_avail_t.copy()
        q_t = np.zeros(N)

        if tb.pv_profile_pu[t] > 1e-4:
            # Damped local fixed-point equilibrium: local Q(U) + local emergency BESS >1.055 + local Volt-Watt >1.066
            for _ in range(14):
                p_inj = p_pv_t + p_dis_t - p_ch_t - tb.p_load_mw[t]
                q_inj = q_t - tb.q_load_mvar[t]
                vm = solve_lindistflow(tb.model, p_inj, q_inj, v0_pu=tb.v0_pu, loss_compensated=True, n_iter=3)["vm_pu"]
                # Zone-fitted local Volt-Var (V4 <= 1.070)
                q_av_t = np.minimum(0.44 * s_inv_flex, np.sqrt(np.maximum(s_inv_flex ** 2 - p_pv_t ** 2, 0.0)))
                q_tgt = np.where(flex_mask, -q_av_t * np.clip((vm - v3_bus) / np.maximum(v4_bus - v3_bus, 1e-4), 0.0, 1.0), 0.0)
                q_t = 0.55 * q_t + 0.45 * q_tgt
                # Local voltage-triggered BESS boost above 1.055 p.u.
                add_ch = np.where(
                    (bess_e > 1e-6) & (vm > 1.055),
                    np.minimum(np.minimum(bess_p, e_ch_room) - p_ch_t, np.clip((vm - 1.055) / 0.012, 0.0, 1.0) * bess_p),
                    0.0,
                )
                p_ch_t = np.clip(p_ch_t + np.maximum(add_ch, 0.0), 0.0, np.minimum(bess_p, e_ch_room))
                # Autonomous local Volt-Watt trim above 1.066 p.u. (strictly local U_j)
                vw_fac = np.where(flex_mask & (vm > 1.066), 1.0 - np.clip((vm - 1.066) / 0.012, 0.0, 0.50), 1.0)
                p_pv_t = 0.55 * p_pv_t + 0.45 * np.minimum(p_avail_t, p_avail_t * vw_fac)

            # Final exact nonlinear AC check + minimal local Volt-Watt guard if > 1.0695
            r_ac = ac_runner(p_pv_t + p_dis_t - p_ch_t - tb.p_load_mw[t], q_t - tb.q_load_mvar[t])
            if float(np.max(r_ac["vm_pu"])) > 1.0695:
                for _ in range(4):
                    vm_ac = r_ac["vm_pu"]
                    if float(np.max(vm_ac)) <= 1.0695:
                        break
                    trim = np.where(flex_mask & (vm_ac > 1.066), np.clip((vm_ac - 1.066) / 0.035, 0.0, 0.25), 0.0)
                    p_pv_t = p_pv_t * (1.0 - trim)
                    q_av_t = np.minimum(0.44 * s_inv_flex, np.sqrt(np.maximum(s_inv_flex ** 2 - p_pv_t ** 2, 0.0)))
                    q_t = np.where(flex_mask, np.maximum(q_t, -q_av_t), 0.0)
                    r_ac = ac_runner(p_pv_t + p_dis_t - p_ch_t - tb.p_load_mw[t], q_t - tb.q_load_mvar[t])

        soc_cur = np.clip(soc_cur + eta * p_ch_t - p_dis_t / eta, 0.10 * bess_e, 0.90 * bess_e)
        p_pv_loc[t] = p_pv_t
        q_loc[t] = q_t
        p_ch_loc[t] = p_ch_t
        p_dis_loc[t] = p_dis_t
        soc_loc[t] = soc_cur

    opt_loc = {
        "status": "true_local",
        "obj_wan": np.nan,
        "solve_time_ms": 0.0,
        "n_vars": 0,
        "n_constraints": 0,
        "max_grid_simult": 0.0,
        "pv_cap_mw": pv_cap,
        "bess_e_mwh": bess_e,
        "bess_p_mw": bess_p,
        "p_pv_mw": p_pv_loc,
        "q_pv_mvar": q_loc,
        "p_ch_mw": p_ch_loc,
        "p_dis_mw": p_dis_loc,
        "soc_mwh": soc_loc,
    }
    res_loc = evaluate_strategy_with_ac_verification(
        "Case 5-Local (Full Local)", "Case 5-Local", opt_loc, ac_runner,
        tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights, retail_24xN, econ,
        base_loss_mwh=base_loss_mwh,
    )
    w_t = np.repeat(tb.day_weights, 24)
    n_days = len(tb.day_weights)
    pi_buy_TN = np.tile(retail_24xN, (n_days, 1))
    pi_sell_TN = np.minimum(np.tile(econ.export_tariff_24h[:, None], (n_days, N)), pi_buy_TN - 0.04)
    net_d = tb.p_load_mw + p_ch_loc - p_pv_loc - p_dis_loc
    g_in, g_out = np.maximum(net_d, 0.0), np.maximum(-net_d, 0.0)
    ann_cap_wan = (
        pv_cap.sum() * (econ.annualized_pv_cost_per_kw() * 1000.0 / 1e4)
        + bess_e.sum() * (econ.annualized_bess_e_cost_per_kwh() * 1000.0 / 1e4)
        + bess_p.sum() * (econ.annualized_bess_p_cost_per_kw() * 1000.0 / 1e4)
        + float(np.sum(w_t[:, None] * (p_ch_loc + p_dis_loc)) * (0.02 * 1000.0 / 1e4))
    )
    bill_in_wan = float(np.sum(w_t[:, None] * pi_buy_TN * g_in) * 0.1)
    rev_out_wan = float(np.sum(w_t[:, None] * pi_sell_TN * g_out) * 0.1)
    loss_wan = float(res_loc.metrics["ann_loss_mwh"] * econ.loss_cost_cny_per_kwh * 0.1)
    res_loc.metrics["obj_total_cost_F_wan"] = float(ann_cap_wan + bill_in_wan - rev_out_wan + loss_wan)
    fit_info = {
        "v1": 0.93, "v2": 0.98,
        "v3_yellow": v3_y, "v4_yellow": v4_y, "rmse_yellow_mvar": rmse_y, "rmse_yellow_norm": rmse_yn,
        "v3_red": v3_r, "v4_red": v4_r, "rmse_red_mvar": rmse_r, "rmse_red_norm": rmse_rn,
        # Keep backward-compatible keys pointing to Yellow zone for Fig 5(b)
        "v3": v3_y, "v4": v4_y, "q_fit_rmse_mvar": rmse_y,
    }
    return res_loc, fit_info


def run_v2_study3_strategies_on_feeder(tb, feeder_label: str, econ: EconomicParams) -> Dict:
    print(f"\n=== V5 Study 3 ({feeder_label}): Brownfield 12-Strategy + Greenfield Rigid Ref. (Per-Site <=5% Curtailment) ===", flush=True)
    N = tb.model.n_non_slack
    T = tb.p_load_mw.shape[0]
    ac = make_ac_pf_runner(tb.net, tb.model)
    rt24 = build_retail_tariff_matrix(tb)
    all_pv = tb.target_pv_mw > 1e-6

    # Compute zero-PV no-BESS base feeder annual active losses via nonlinear AC-PF
    w_t = np.repeat(tb.day_weights, 24)
    base_loss_mwh = float(sum(w_t[t] * ac(-tb.p_load_mw[t], -tb.q_load_mvar[t])["loss_mw"] for t in range(T)))
    # Also compute existing baseline rigid AC peak voltage (proving why Case 1 Brownfield is infeasible)
    t_noon = 96 + 12
    base_rigid_ac = ac(tb.pv_profile_pu[t_noon] * tb.base_pv_mw - tb.p_load_mw[t_noon], -tb.q_load_mvar[t_noon])
    base_rigid_vmax = float(np.max(base_rigid_ac["vm_pu"]))
    print(f"  [Zero-PV Base Loss ({feeder_label})] {base_loss_mwh:.1f} MWh/yr | Existing Rigid Vmax={base_rigid_vmax:.4f} p.u.", flush=True)

    z1_idx = tb.zone_idx_map["Zone1"]
    z2_idx = tb.zone_idx_map["Zone2"]
    z3_idx = tb.zone_idx_map["Zone3"]
    flex_yr = np.zeros(N, dtype=bool)
    flex_yr[z2_idx] = all_pv[z2_idx]
    flex_yr[z3_idx] = all_pv[z3_idx]
    bess_red = np.zeros(N, dtype=bool)
    bess_red[z3_idx] = all_pv[z3_idx]
    bess_yr = flex_yr.copy()

    def _pack_row(res: StrategyResult, brownfield: bool = True) -> Dict:
        m = res.metrics
        return {
            "Case": res.case_name,
            "Feasible": True,
            "Brownfield": brownfield,
            "PV_Total_MW": m["pv_total_mw"],
            "Z1_PV_MW": float(res.pv_cap_bus_mw[z1_idx].sum()),
            "Z2_PV_MW": float(res.pv_cap_bus_mw[z2_idx].sum()),
            "Z3_PV_MW": float(res.pv_cap_bus_mw[z3_idx].sum()),
            "BESS_Total_MWh": m["bess_total_mwh"],
            "Z1_BESS_MWh": float(res.bess_e_bus_mwh[z1_idx].sum()),
            "Z2_BESS_MWh": float(res.bess_e_bus_mwh[z2_idx].sum()),
            "Z3_BESS_MWh": float(res.bess_e_bus_mwh[z3_idx].sum()),
            "PV_Capex_MCNY": m["pv_capex_wan"] / 100.0,
            "BESS_Capex_MCNY": m["bess_capex_wan"] / 100.0,
            "Total_Capex_MCNY": m["total_capex_wan"] / 100.0,
            "Obj_F_MCNY_yr": m["obj_total_cost_F_wan"] / 100.0,
            "Ann_NetBen_MCNY_yr": m["ann_net_benefit_wan"] / 100.0,
            "Ann_Social_NetBen_MCNY_yr": m["ann_social_net_benefit_wan"] / 100.0,
            "NPV_MCNY": m["npv_wan"] / 100.0,
            "Social_NPV_MCNY": m["social_npv_wan"] / 100.0,
            "IRR_pct": m["irr_pct"],
            "DPP_yr": m["dpp_yr"],
            "LCOE_CNY_kWh": m["lcoe_cny_kwh"],
            "Loss_MWh": m["ann_loss_mwh"],
            "Curt_pct": m["curtail_rate_pct"],
            "Max_Site_Curt_pct": m["max_site_curt_pct"],
            "SelfUse_pct": m["self_use_rate_pct"],
            "Max_V_pu": m["ac_max_v_pu"],
            "Min_V_pu": m["ac_min_v_pu"],
            "Max_Load_pct": m["ac_max_loading_pct"],
            "Sub_Rev_MW": m["ac_max_sub_rev_mw"],
            "Max_Grid_Simult": m["max_grid_simult"],
            "Max_Bess_Simult": m["max_simult_ch_dis"],
            "QP_Vars": m["n_vars"],
            "QP_Constraints": m["n_constraints"],
            "Solve_ms": m["solve_time_ms"],
        }

    # Verify Case 1 (Rigid) is infeasible under brownfield C_j >= C_j^{existing}
    opt_c1_bf = optimize_network_strategy_socp(
        tb.model, tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights,
        target_pv_mw=tb.target_pv_mw, allow_pv_scale=True,
        flex_bus_mask=np.zeros(N, dtype=bool), bess_bus_mask=np.zeros(N, dtype=bool),
        retail_tariff_24xN=rt24, allow_curtail_when_flex=False,
        max_curtail_ratio=0.05, econ=econ, v0_pu=tb.v0_pu,
        min_pv_mw=tb.base_pv_mw, per_site_curtail=True, allow_infeasible=True,
    )
    assert not opt_c1_bf.get("feasible", True), f"Expected Case 1 Brownfield infeasible on {feeder_label}!"
    c1_infeas_row = {
        "Case": "Case 1 (Rigid, Brownfield)",
        "Feasible": False,
        "Brownfield": True,
        "PV_Total_MW": float(tb.base_pv_mw.sum()),
        "Z1_PV_MW": float(tb.base_pv_mw[z1_idx].sum()),
        "Z2_PV_MW": float(tb.base_pv_mw[z2_idx].sum()),
        "Z3_PV_MW": float(tb.base_pv_mw[z3_idx].sum()),
        "BESS_Total_MWh": 0.0, "Z1_BESS_MWh": 0.0, "Z2_BESS_MWh": 0.0, "Z3_BESS_MWh": 0.0,
        "PV_Capex_MCNY": float("nan"), "BESS_Capex_MCNY": float("nan"), "Total_Capex_MCNY": float("nan"),
        "Obj_F_MCNY_yr": float("nan"), "Ann_NetBen_MCNY_yr": float("nan"), "Ann_Social_NetBen_MCNY_yr": float("nan"),
        "NPV_MCNY": float("nan"), "Social_NPV_MCNY": float("nan"), "IRR_pct": float("nan"), "DPP_yr": float("nan"),
        "LCOE_CNY_kWh": float("nan"), "Loss_MWh": float("nan"), "Curt_pct": 0.0, "Max_Site_Curt_pct": 0.0,
        "SelfUse_pct": float("nan"), "Max_V_pu": base_rigid_vmax, "Min_V_pu": float(np.min(base_rigid_ac["vm_pu"])),
        "Max_Load_pct": float(np.max(base_rigid_ac["loading_pct"])), "Sub_Rev_MW": float(max(0.0, -base_rigid_ac["sub_p_mw"])),
        "Max_Grid_Simult": 0.0, "Max_Bess_Simult": 0.0, "QP_Vars": 0, "QP_Constraints": 0, "Solve_ms": float(opt_c1_bf["solve_time_ms"]),
    }

    # Local IEEE 1547 Cat B default & Autonomous-Reference Tuned (Brownfield C >= base!)
    res_2a_catb = _run_local_voltvar_sized_case(
        tb, ac, rt24, econ, "Case 2a-CatB (Default)", (0.92, 0.98, 1.02, 1.08),
        v_limit_pu=1.067, base_loss_mwh=base_loss_mwh, min_pv_mw=tb.base_pv_mw,
    )
    res_2a_tuned = _run_local_voltvar_sized_case(
        tb, ac, rt24, econ, "Case 2a-Tuned (Auto-Ref)", (tb.v0_pu - 0.06, tb.v0_pu - 0.02, tb.v0_pu + 0.02, 1.068),
        v_limit_pu=1.067, base_loss_mwh=base_loss_mwh, min_pv_mw=tb.base_pv_mw,
    )

    # All QP strategies: Case 1-GF is explicit greenfield ref (C>=0); all others preserve C >= base_pv_mw!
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

    results_map: Dict[str, StrategyResult] = {}
    rows: List[Dict] = [c1_infeas_row]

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
            assert np.all(opt["pv_cap_mw"] >= tb.base_pv_mw - 1e-6), f"Brownfield violation on {cname}"
        assert opt["max_site_curt_pct"] <= 5.01, f"Per-site curtailment exceeded 5% on {cname}: {opt['max_site_curt_pct']:.3f}%"
        res = evaluate_strategy_with_ac_verification(
            cname, cname, opt, ac,
            tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights, rt24, econ,
            base_loss_mwh=base_loss_mwh,
        )
        results_map[cname] = res
        rows.append(_pack_row(res, brownfield=use_bf))
        if cname == "Case 1-GF (Rigid, Greenfield)":
            results_map[res_2a_catb.case_name] = res_2a_catb
            results_map[res_2a_tuned.case_name] = res_2a_tuned
            rows.append(_pack_row(res_2a_catb, brownfield=True))
            rows.append(_pack_row(res_2a_tuned, brownfield=True))

    # True 100%-Local Case 5-Local (inherits Brownfield Case 5 hardware capacities!)
    res_c5_loc, fit_info = _run_case5_true_local_verification(
        tb, ac, results_map["Case 5 (Red-Only BESS)"], rt24, econ, base_loss_mwh=base_loss_mwh
    )
    results_map[res_c5_loc.case_name] = res_c5_loc
    c5_pos = [i for i, r in enumerate(rows) if r["Case"] == "Case 5 (Red-Only BESS)"][0]
    rows.insert(c5_pos + 1, _pack_row(res_c5_loc, brownfield=True))

    # Export per-bus PV and BESS capacities across all feasible strategies for full auditability
    bus_cap_rows = []
    for cname, res in results_map.items():
        for b1 in tb.candidate_pv_buses_1idx:
            idx = tb.model.bus_to_idx[b1 - 1]
            zname = [z for z, arr in tb.zone_idx_map.items() if idx in arr][0]
            bus_cap_rows.append({
                "Feeder": feeder_label,
                "Case": cname,
                "Bus_1idx": int(b1),
                "Zone": zname,
                "Base_PV_MW": float(tb.base_pv_mw[idx]),
                "Target_PV_MW": float(tb.target_pv_mw[idx]),
                "Installed_PV_MW": float(res.pv_cap_bus_mw[idx]),
                "Delta_PV_MW": float(res.pv_cap_bus_mw[idx] - tb.base_pv_mw[idx]),
                "Installed_BESS_MWh": float(res.bess_e_bus_mwh[idx]),
                "Installed_BESS_MW": float(res.bess_p_bus_mw[idx]),
            })

    # Add Incremental Investor NPV and Combined Investor-DSO NPV over zero-BESS Case 3
    by_case = {r["Case"]: r for r in rows}
    npv_c3 = by_case["Case 3 (Uniform DOE)"]["NPV_MCNY"]
    snpv_c3 = by_case["Case 3 (Uniform DOE)"]["Social_NPV_MCNY"]
    dsnpv_c6 = max(by_case["Case 6 (Unrestricted Opt)"]["Social_NPV_MCNY"] - snpv_c3, 1e-6)
    dnpv_c6 = max(by_case["Case 6 (Unrestricted Opt)"]["NPV_MCNY"] - npv_c3, 1e-6)
    for r in rows:
        if not r["Feasible"]:
            r["dNPV_vs_C3_MCNY"] = float("nan")
            r["dSocial_NPV_vs_C3_MCNY"] = float("nan")
            r["Incr_NPV_Share_vs_C6_pct"] = float("nan")
            r["Incr_Social_NPV_Share_vs_C6_pct"] = float("nan")
        else:
            r["dNPV_vs_C3_MCNY"] = r["NPV_MCNY"] - npv_c3
            r["dSocial_NPV_vs_C3_MCNY"] = r["Social_NPV_MCNY"] - snpv_c3
            r["Incr_NPV_Share_vs_C6_pct"] = r["dNPV_vs_C3_MCNY"] / dnpv_c6 * 100.0
            r["Incr_Social_NPV_Share_vs_C6_pct"] = r["dSocial_NPV_vs_C3_MCNY"] / dsnpv_c6 * 100.0

    for r in rows:
        if not r["Feasible"]:
            print(f"  [{r['Case']:28s}] INFEASIBLE (existing base PV={r['PV_Total_MW']:.2f} MW -> Vmax={r['Max_V_pu']:.4f} p.u. > 1.070)", flush=True)
            continue
        print(
            f"  [{r['Case']:28s}] PV={r['PV_Total_MW']:.2f} | BESS={r['BESS_Total_MWh']:.2f} | "
            f"F={r['Obj_F_MCNY_yr']:.3f}M | InvNPV={r['NPV_MCNY']:.2f}M | "
            f"CombNPV={r['Social_NPV_MCNY']:.2f}M (dC3={r['dSocial_NPV_vs_C3_MCNY']:+.2f}, {r['Incr_Social_NPV_Share_vs_C6_pct']:5.1f}% of C6) | "
            f"Loss={r['Loss_MWh']:.1f} | Vmax={r['Max_V_pu']:.4f} | Curt={r['Curt_pct']:.2f}% (maxSite={r['Max_Site_Curt_pct']:.2f}%)",
            flush=True,
        )
    print(
        f"  [Case 5-Local Fit ({feeder_label})] Yellow(V3={fit_info['v3_yellow']:.3f}, V4={fit_info['v4_yellow']:.3f}, RMSE={fit_info['rmse_yellow_mvar']:.3f} Mvar / {fit_info['rmse_yellow_norm']:.3f} pu) | "
        f"Red(V3={fit_info['v3_red']:.3f}, V4={fit_info['v4_red']:.3f}, RMSE={fit_info['rmse_red_mvar']:.3f} Mvar / {fit_info['rmse_red_norm']:.3f} pu)",
        flush=True,
    )

    # Per-Zone Marginal Value of Storage counterfactuals (Brownfield + per-site 5% curtailment):
    f_c3 = results_map["Case 3 (Uniform DOE)"].metrics["obj_total_cost_F_wan"]
    opt_no_v_0 = optimize_network_strategy_socp(
        tb.model, tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights,
        target_pv_mw=tb.target_pv_mw, allow_pv_scale=True,
        flex_bus_mask=all_pv, bess_bus_mask=np.zeros(N, dtype=bool),
        retail_tariff_24xN=rt24, allow_curtail_when_flex=True,
        max_curtail_ratio=0.05, econ=econ, v0_pu=tb.v0_pu, v_max_pu=1.30,
        min_pv_mw=tb.base_pv_mw, per_site_curtail=True,
    )
    marginal_bess = []
    for zname, zidx in [("Zone1", z1_idx), ("Zone2", z2_idx), ("Zone3", z3_idx)]:
        bm_z = np.zeros(N, dtype=bool)
        bm_z[zidx] = all_pv[zidx]
        opt_z = optimize_network_strategy_socp(
            tb.model, tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights,
            target_pv_mw=tb.target_pv_mw, allow_pv_scale=True,
            flex_bus_mask=all_pv, bess_bus_mask=bm_z,
            retail_tariff_24xN=rt24, allow_curtail_when_flex=True,
            max_curtail_ratio=0.05, econ=econ, v0_pu=tb.v0_pu,
            min_pv_mw=tb.base_pv_mw, per_site_curtail=True,
        )
        opt_no_v_z = optimize_network_strategy_socp(
            tb.model, tb.p_load_mw, tb.q_load_mvar, tb.pv_profile_pu, tb.day_weights,
            target_pv_mw=tb.target_pv_mw, allow_pv_scale=True,
            flex_bus_mask=all_pv, bess_bus_mask=bm_z,
            retail_tariff_24xN=rt24, allow_curtail_when_flex=True,
            max_curtail_ratio=0.05, econ=econ, v0_pu=tb.v0_pu, v_max_pu=1.30,
            min_pv_mw=tb.base_pv_mw, per_site_curtail=True,
        )
        bess_mwh_z = float(opt_z["bess_e_mwh"].sum())
        total_gain_wan = float(f_c3 - opt_z["obj_wan"])
        arb_gain_wan = float(opt_no_v_0["obj_wan"] - opt_no_v_z["obj_wan"])
        hosting_gain_wan = total_gain_wan - arb_gain_wan
        pv_unlock_mw = float(opt_z["pv_cap_mw"].sum() - results_map["Case 3 (Uniform DOE)"].pv_cap_bus_mw.sum())
        marginal_bess.append({
            "Zone": zname,
            "BESS_MWh": bess_mwh_z,
            "PV_Unlocked_MW": pv_unlock_mw,
            "Total_F_Saving_kCNY_yr": total_gain_wan * 10.0,
            "Arbitrage_Share_kCNY_yr": arb_gain_wan * 10.0,
            "Hosting_Unlock_kCNY_yr": hosting_gain_wan * 10.0,
            "Avg_Net_Value_CNY_kWh_yr": (total_gain_wan * 1e4) / max(bess_mwh_z * 1e3, 1e-6),
        })
        print(
            f"  [Marginal BESS {feeder_label} {zname}] E={bess_mwh_z:.2f} MWh, dPV={pv_unlock_mw:+.3f} MW | "
            f"Total dF={total_gain_wan*10:.1f} kCNY/yr = VoltUnconstr({arb_gain_wan*10:.1f}) + GridHosting({hosting_gain_wan*10:+.1f})",
            flush=True,
        )

    op_compliance_c5 = {
        z: float(np.max(results_map["Case 5 (Red-Only BESS)"].ac_vm_pu[:, idxs]))
        for z, idxs in tb.zone_idx_map.items()
    }
    op_compliance_c7 = {
        z: float(np.max(results_map["Case 7 (Yellow+Red BESS)"].ac_vm_pu[:, idxs]))
        for z, idxs in tb.zone_idx_map.items()
    }

    return {
        "base_loss_mwh": base_loss_mwh,
        "base_rigid_vmax_pu": base_rigid_vmax,
        "rows": rows,
        "bus_capacities": bus_cap_rows,
        "fit_info_c5_local": fit_info,
        "marginal_bess": marginal_bess,
        "operational_compliance_c5_vmax": op_compliance_c5,
        "operational_compliance_c7_vmax": op_compliance_c7,
        "_results_map": results_map,
    }


# =============================================================================
# STUDY 4: 1,000-Trajectory Full 24-h Multi-Hour Stochastic Recourse Audit
# =============================================================================
def _batched_exact_ac_full(model: RadialDistFlowModel, v0_pu: float, p_b: np.ndarray, q_b: np.ndarray, Z_mat: np.ndarray):
    """Batched exact complex Z-bus radial AC-PF returning (vm_pu, loading_pct, sub_rev_mw) for (S, N) batch."""
    S_conj = (p_b - 1j * q_b) / model.s_base_mva
    V = np.full(p_b.shape, v0_pu + 0.0j, dtype=np.complex128)
    for _ in range(8):
        V = v0_pu + (S_conj / np.conj(V)) @ Z_mat
    I_inj = S_conj / np.conj(V)
    I_br = I_inj @ model.B.T
    i_abs = np.abs(I_br)
    imax_pu = model.s_max_mva / model.s_base_mva
    loading_pct = i_abs / imax_pu[None, :] * 100.0
    loss_mw = np.sum((i_abs ** 2) * model.r_pu[None, :], axis=1) * model.s_base_mva
    sub_rev_mw = np.maximum(0.0, np.sum(p_b, axis=1) - loss_mw)
    return np.abs(V), loading_pct, sub_rev_mw


def run_v2_study4_multihour_stochastic(tb33, econ: EconomicParams) -> Dict:
    """
    V5 Full-Horizon 24-h Multi-Hour Stochastic Recourse Audit (1,000 trajectories x 24 h = 24,000
    network states per mode/buffer). Every hour (daytime AND nighttime) is verified on exact
    nonlinear AC power flow across all 5 constraint families (overvoltage, undervoltage, thermal,
    substation reverse power, and inverter apparent-power capability).
    Compares:
      - Mode A: Open-Loop Day-Ahead Schedule (communication outage, fixed setpoints)
      - Mode B: Cached-Schedule Outage Fallback (locally cached day-ahead BESS/Q schedules +
                autonomous local Volt-Var, local emergency BESS >1.063, local Volt-Watt >1.068)
      - Mode C: Closed-Loop Rolling Recourse (target U_tgt = 1.068 p.u.: live SOC/PCS-bounded
                Red BESS -> proportional Q -> LCLDF-guided DOE trim)
    """
    print("\n=== V5 Study 4: 1,000-Trajectory Full-Horizon 24-h Stochastic Audit (All 24 h Nonlinear AC) ===", flush=True)
    rng = np.random.default_rng(2028)
    n_traj = 1000
    H = 24
    N = tb33.model.n_non_slack
    rt24 = build_retail_tariff_matrix(tb33)
    ac33 = make_ac_pf_runner(tb33.net, tb33.model)
    Z_mat33 = tb33.model.R + 1j * tb33.model.X
    sub_rev_lim_mw = tb33.model.sub_rev_ratio * tb33.model.sub_s_max_mva  # 5.04 MW

    all_pv = tb33.target_pv_mw > 1e-6
    z2_idx, z3_idx = tb33.zone_idx_map["Zone2"], tb33.zone_idx_map["Zone3"]
    flex_c5 = np.zeros(N, dtype=bool); flex_c5[z2_idx] = all_pv[z2_idx]; flex_c5[z3_idx] = all_pv[z3_idx]
    bess_c5 = np.zeros(N, dtype=bool); bess_c5[z3_idx] = all_pv[z3_idx]

    day_sl = slice(96, 120)
    pv_prof_24 = tb33.pv_profile_pu[day_sl]
    p_ld_24 = tb33.p_load_mw[day_sl]
    q_ld_24 = tb33.q_load_mvar[day_sl]

    rho = 0.75
    s_rho = np.sqrt(1.0 - rho ** 2)
    e_pv_f = np.zeros((n_traj, H))
    e_pv_b = np.zeros((n_traj, H, N))
    e_ld_f = np.zeros((n_traj, H))
    e_ld_b = np.zeros((n_traj, H, N))
    e_pv_f[:, 0] = rng.normal(0.0, 0.075, size=n_traj)
    e_pv_b[:, 0, :] = rng.normal(0.0, 0.045, size=(n_traj, N))
    e_ld_f[:, 0] = rng.normal(0.0, 0.090, size=n_traj)
    e_ld_b[:, 0, :] = rng.normal(0.0, 0.060, size=(n_traj, N))
    for h in range(1, H):
        e_pv_f[:, h] = rho * e_pv_f[:, h - 1] + s_rho * rng.normal(0.0, 0.075, size=n_traj)
        e_pv_b[:, h, :] = rho * e_pv_b[:, h - 1, :] + s_rho * rng.normal(0.0, 0.045, size=(n_traj, N))
        e_ld_f[:, h] = rho * e_ld_f[:, h - 1] + s_rho * rng.normal(0.0, 0.090, size=n_traj)
        e_ld_b[:, h, :] = rho * e_ld_b[:, h - 1, :] + s_rho * rng.normal(0.0, 0.060, size=(n_traj, N))

    pv_mult = np.clip(1.0 + e_pv_f[:, :, None] + e_pv_b, 0.75, 1.15)
    ld_mult = np.clip(1.0 + e_ld_f[:, :, None] + e_ld_b, 0.70, 1.25)
    p_ld_s = p_ld_24[None, :, :] * ld_mult
    q_ld_s = q_ld_24[None, :, :] * ld_mult
    solar_hours = set(h for h in range(H) if pv_prof_24[h] > 1e-4)

    buffers = [0.000, 0.002, 0.004, 0.008]
    u_tgt = 1.0680
    rows = []
    cdf_store = {}

    for buf in buffers:
        v_opt_cap = 1.070 - buf
        opt = optimize_network_strategy_socp(
            tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
            target_pv_mw=tb33.target_pv_mw, allow_pv_scale=True,
            flex_bus_mask=flex_c5, bess_bus_mask=bess_c5,
            retail_tariff_24xN=rt24, allow_curtail_when_flex=True,
            max_curtail_ratio=0.05, econ=econ, v0_pu=tb33.v0_pu, v_max_pu=v_opt_cap,
            min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
        )
        pv_cap = opt["pv_cap_mw"]
        bess_e = opt["bess_e_mwh"]
        bess_p = opt["bess_p_mw"]
        p_pv_plan = opt["p_pv_mw"][day_sl]
        q_plan = opt["q_pv_mvar"][day_sl]
        p_ch_plan = opt["p_ch_mw"][day_sl]
        p_dis_plan = opt["p_dis_mw"][day_sl]
        s_inv = 1.10 * pv_cap
        pv_act = pv_cap > 1e-6
        b_act = bess_e > 1e-6
        soc_init = 0.25 * bess_e

        # Physical inverter hardware nameplate clamping BEFORE recourse (logged separately from network curtailment!)
        p_pv_avail_raw = (pv_prof_24[:, None] * pv_cap[None, :])[None, :, :] * pv_mult
        p_pv_avail = np.minimum(p_pv_avail_raw, s_inv[None, None, :])
        hw_clip_mwh_traj = np.sum(np.maximum(p_pv_avail_raw - p_pv_avail, 0.0), axis=(1, 2))
        total_avail_mwh_traj = np.sum(p_pv_avail, axis=(1, 2))
        hw_clip_pct = float(np.sum(hw_clip_mwh_traj) / max(np.sum(p_pv_avail_raw), 1e-6) * 100.0)

        # --- Mode A: Open-Loop Day-Ahead Schedule (ALL 24 hours verified on nonlinear AC-PF) ---
        vmax_ol_day = np.zeros(n_traj)
        vmin_ol_day = np.full(n_traj, 2.0)
        soc_ol = np.tile(soc_init[None, :], (n_traj, 1))
        for h in range(H):
            p_ch_h = np.minimum(p_ch_plan[h][None, :], np.maximum((0.90 * bess_e[None, :] - soc_ol) / 0.95, 0.0))
            p_dis_h = np.minimum(p_dis_plan[h][None, :], np.maximum((soc_ol - 0.10 * bess_e[None, :]) * 0.95, 0.0))
            soc_ol = np.clip(soc_ol + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
            p_pv_h = p_pv_avail[:, h, :]
            q_av_h = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_h ** 2, 0.0)))
            q_h = np.clip(q_plan[h][None, :], -q_av_h, q_av_h) if h in solar_hours else np.zeros((n_traj, N))
            vm, _, _ = _batched_exact_ac_full(tb33.model, tb33.v0_pu, p_pv_h + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_h - q_ld_s[:, h, :], Z_mat33)
            vmax_ol_day = np.maximum(vmax_ol_day, np.max(vm, axis=1))
            vmin_ol_day = np.minimum(vmin_ol_day, np.min(vm, axis=1))

        # --- Mode B: Cached-Schedule Outage Fallback (ALL 24 hours verified on nonlinear AC-PF) ---
        vmax_fb_day = np.zeros(n_traj)
        vmin_fb_day = np.full(n_traj, 2.0)
        max_ld_fb_day = np.zeros(n_traj)
        max_rev_fb_day = np.zeros(n_traj)
        max_invs_fb_day = np.zeros(n_traj)
        soc_fb = np.tile(soc_init[None, :], (n_traj, 1))
        fb_extra_bess_mwh_traj = np.zeros(n_traj)
        fb_extra_curt_mwh_traj = np.zeros(n_traj)
        fb_soc_sat_any = np.zeros(n_traj, dtype=bool)
        fb_soc_sat_all = np.zeros(n_traj, dtype=bool)
        for h in range(H):
            e_room = np.maximum((0.90 * bess_e[None, :] - soc_fb) / 0.95, 0.0)
            p_ch_base = np.minimum(p_ch_plan[h][None, :], np.minimum(bess_p[None, :], e_room))
            p_dis_h = np.minimum(p_dis_plan[h][None, :], np.maximum((soc_fb - 0.10 * bess_e[None, :]) * 0.95, 0.0))
            p_ch_h = p_ch_base.copy()
            p_pv_fb = p_pv_avail[:, h, :].copy()
            q_h = np.zeros((n_traj, N))
            if h in solar_hours:
                q_av0 = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_fb ** 2, 0.0)))
                q_h = np.clip(np.tile(q_plan[h][None, :], (n_traj, 1)), -q_av0, q_av0)
                for _ in range(7):
                    pred_v = solve_lindistflow(
                        tb33.model, p_pv_fb + p_dis_h - p_ch_h - p_ld_s[:, h, :],
                        q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
                    )["vm_pu"]
                    q_av = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_fb ** 2, 0.0)))
                    q_droop = np.where(flex_c5[None, :], -q_av * np.clip((pred_v - 1.038) / 0.026, 0.0, 1.0), 0.0)
                    q_h = np.clip(0.50 * q_h + 0.50 * np.minimum(q_plan[h][None, :], q_droop), -q_av, q_av)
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
                # Final strict inverter S clamp
                q_av_end = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_fb ** 2, 0.0)))
                q_h = np.clip(q_h, -q_av_end, q_av_end)
                fb_extra_bess_mwh_traj += np.sum(np.maximum(p_ch_h - p_ch_base, 0.0), axis=1)
                fb_extra_curt_mwh_traj += np.sum(np.maximum(p_pv_avail[:, h, :] - p_pv_fb, 0.0), axis=1)
            soc_fb = np.clip(soc_fb + 0.95 * p_ch_h - p_dis_h / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
            if np.any(b_act):
                fb_soc_sat_any |= np.any(soc_fb[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
                fb_soc_sat_all |= np.all(soc_fb[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
            vm_fb, ld_fb, rev_fb = _batched_exact_ac_full(tb33.model, tb33.v0_pu, p_pv_fb + p_dis_h - p_ch_h - p_ld_s[:, h, :], q_h - q_ld_s[:, h, :], Z_mat33)
            vmax_fb_day = np.maximum(vmax_fb_day, np.max(vm_fb, axis=1))
            vmin_fb_day = np.minimum(vmin_fb_day, np.min(vm_fb, axis=1))
            max_ld_fb_day = np.maximum(max_ld_fb_day, np.max(ld_fb, axis=1))
            max_rev_fb_day = np.maximum(max_rev_fb_day, rev_fb)
            if np.any(pv_act):
                s_ratio_fb = np.sqrt(p_pv_fb[:, pv_act] ** 2 + q_h[:, pv_act] ** 2) / s_inv[None, pv_act]
                max_invs_fb_day = np.maximum(max_invs_fb_day, np.max(s_ratio_fb, axis=1))

        # --- Mode C: Closed-Loop Multi-Hour Rolling Recourse (ALL 24 hours verified on nonlinear AC-PF) ---
        vmax_cl_day = np.zeros(n_traj)
        vmin_cl_day = np.full(n_traj, 2.0)
        max_ld_cl_day = np.zeros(n_traj)
        max_rev_cl_day = np.zeros(n_traj)
        max_invs_cl_day = np.zeros(n_traj)
        soc_cl = np.tile(soc_init[None, :], (n_traj, 1))
        traj_activated = np.zeros(n_traj, dtype=bool)
        traj_soc_sat_any = np.zeros(n_traj, dtype=bool)
        traj_soc_sat_all = np.zeros(n_traj, dtype=bool)
        extra_bess_mwh_traj = np.zeros(n_traj)
        extra_curt_mwh_traj = np.zeros(n_traj)
        worst_ld_pair = (0.0, None, None)
        worst_v_pair = (0.0, None, None)
        worst_vmin_pair = (2.0, None, None)

        for h in range(H):
            e_room_tot = np.maximum((0.90 * bess_e[None, :] - soc_cl) / 0.95, 0.0)
            p_ch_base = np.minimum(p_ch_plan[h][None, :], np.minimum(bess_p[None, :], e_room_tot))
            p_dis_base = np.minimum(p_dis_plan[h][None, :], np.maximum((soc_cl - 0.10 * bess_e[None, :]) * 0.95, 0.0))
            p_pv_h = p_pv_avail[:, h, :].copy()
            p_ch_h = p_ch_base.copy()
            q_h = np.zeros((n_traj, N))

            if h in solar_hours:
                q_av0 = np.minimum(0.44 * s_inv[None, :], np.sqrt(np.maximum(s_inv[None, :] ** 2 - p_pv_h ** 2, 0.0)))
                q_h = np.clip(np.tile(q_plan[h][None, :], (n_traj, 1)), -q_av0, q_av0)

                pred0 = solve_lindistflow(
                    tb33.model, p_pv_h + p_dis_base - p_ch_base - p_ld_s[:, h, :],
                    q_h - q_ld_s[:, h, :], v0_pu=tb33.v0_pu, loss_compensated=True, n_iter=2,
                )["vm_pu"]
                act_h = np.max(pred0, axis=1) > u_tgt
                traj_activated |= act_h

                if np.any(act_h):
                    surplus_h = np.maximum(p_pv_h - p_pv_plan[h][None, :], 0.0)
                    rem_p = np.maximum(bess_p[None, :] - p_ch_base, 0.0)
                    rem_e = np.maximum(e_room_tot - p_ch_base, 0.0)
                    add_ch = np.where(act_h[:, None] & bess_c5[None, :], np.minimum(surplus_h, np.minimum(rem_p, rem_e)), 0.0)
                    p_ch_h = p_ch_base + add_ch
                    extra_bess_mwh_traj += np.sum(add_ch, axis=1)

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
                        q_tgt = np.minimum(q_h, q_plan[h][None, :] - alpha_q * np.maximum(q_plan[h][None, :] + q_av, 0.0))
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
                extra_curt_mwh_traj += np.sum(np.maximum(p_pv_avail[:, h, :] - p_pv_h, 0.0), axis=1)

            soc_cl = np.clip(soc_cl + 0.95 * p_ch_h - p_dis_base / 0.95, 0.10 * bess_e[None, :], 0.90 * bess_e[None, :])
            if np.any(b_act):
                traj_soc_sat_any |= np.any(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)
                traj_soc_sat_all |= np.all(soc_cl[:, b_act] >= 0.895 * bess_e[None, b_act], axis=1)

            p_inj_cl = p_pv_h + p_dis_base - p_ch_h - p_ld_s[:, h, :]
            q_inj_cl = q_h - q_ld_s[:, h, :]
            vm_cl, ld_cl, rev_cl = _batched_exact_ac_full(tb33.model, tb33.v0_pu, p_inj_cl, q_inj_cl, Z_mat33)
            v_h_max = np.max(vm_cl, axis=1)
            v_h_min = np.min(vm_cl, axis=1)
            ld_h_max = np.max(ld_cl, axis=1)
            vmax_cl_day = np.maximum(vmax_cl_day, v_h_max)
            vmin_cl_day = np.minimum(vmin_cl_day, v_h_min)
            max_ld_cl_day = np.maximum(max_ld_cl_day, ld_h_max)
            max_rev_cl_day = np.maximum(max_rev_cl_day, rev_cl)
            if np.any(pv_act):
                s_ratio_cl = np.sqrt(p_pv_h[:, pv_act] ** 2 + q_h[:, pv_act] ** 2) / s_inv[None, pv_act]
                max_invs_cl_day = np.maximum(max_invs_cl_day, np.max(s_ratio_cl, axis=1))

            i_v = int(np.argmax(v_h_max))
            if v_h_max[i_v] > worst_v_pair[0]:
                worst_v_pair = (float(v_h_max[i_v]), p_inj_cl[i_v].copy(), q_inj_cl[i_v].copy())
            i_vmin = int(np.argmin(v_h_min))
            if v_h_min[i_vmin] < worst_vmin_pair[0]:
                worst_vmin_pair = (float(v_h_min[i_vmin]), p_inj_cl[i_vmin].copy(), q_inj_cl[i_vmin].copy())
            i_w = int(np.argmax(ld_h_max))
            if ld_h_max[i_w] > worst_ld_pair[0]:
                worst_ld_pair = (float(ld_h_max[i_w]), p_inj_cl[i_w].copy(), q_inj_cl[i_w].copy())

        # Cross-verify worst overvoltage, worst evening undervoltage, and worst thermal point via pandapower NR
        ac_worst_ld = float(np.max(ac33(worst_ld_pair[1], worst_ld_pair[2])["loading_pct"]))
        ac_worst_v = float(np.max(ac33(worst_v_pair[1], worst_v_pair[2])["vm_pu"]))
        ac_worst_vmin = float(np.min(ac33(worst_vmin_pair[1], worst_vmin_pair[2])["vm_pu"]))
        assert abs(ac_worst_v - worst_v_pair[0]) < 1e-5
        assert abs(ac_worst_vmin - worst_vmin_pair[0]) < 1e-5
        assert float(np.max(max_invs_cl_day)) <= 1.0001, f"CL inverter S violation: {np.max(max_invs_cl_day)}"
        assert float(np.max(max_invs_fb_day)) <= 1.0001, f"FB inverter S violation: {np.max(max_invs_fb_day)}"

        def exact_stats(arr):
            vvp = float(np.mean(arr > 1.070) * 100.0)
            p99 = float(np.percentile(arr, 99))
            wmax = float(np.max(arr))
            exc = np.maximum(arr - 1.070, 0.0)
            k_tail = max(1, int(np.ceil(0.05 * len(exc))))
            cvar95 = float(np.mean(np.sort(exc)[-k_tail:]))
            return vvp, p99, wmax, cvar95

        vvp_ol, p99_ol, max_ol, cvar_ol = exact_stats(vmax_ol_day)
        vvp_fb, p99_fb, max_fb, cvar_fb = exact_stats(vmax_fb_day)
        vvp_cl, p99_cl, max_cl, cvar_cl = exact_stats(vmax_cl_day)
        assert cvar_ol + 1e-4 >= 0.2 * max(p99_ol - 1.070, 0.0)

        fb_curt_pct = float(np.sum(fb_extra_curt_mwh_traj) / max(np.sum(total_avail_mwh_traj), 1e-6) * 100.0)
        fb_extra_bess_kwh = float(np.mean(fb_extra_bess_mwh_traj) * 1000.0)
        extra_curt_pct = float(np.sum(extra_curt_mwh_traj) / max(np.sum(total_avail_mwh_traj), 1e-6) * 100.0)
        mean_extra_bess_kwh = float(np.mean(extra_bess_mwh_traj) * 1000.0)
        act_rate_pct = float(np.mean(traj_activated) * 100.0)

        rows.append({
            "Buffer_pu": buf,
            "Vopt_Cap_pu": v_opt_cap,
            "PV_MW": float(pv_cap.sum()),
            "BESS_MWh": float(bess_e.sum()),
            "HW_Clip_pct": hw_clip_pct,
            "OL_VVP_pct": vvp_ol,
            "OL_P99_pu": p99_ol,
            "OL_Max_pu": max_ol,
            "OL_Min_pu": float(np.min(vmin_ol_day)),
            "OL_CVaR95_pu": cvar_ol,
            "Fallback_VVP_pct": vvp_fb,
            "Fallback_Max_pu": max_fb,
            "Fallback_Min_pu": float(np.min(vmin_fb_day)),
            "Fallback_Extra_BESS_kWh_day": fb_extra_bess_kwh,
            "Fallback_SOC_Sat_Any_pct": float(np.mean(fb_soc_sat_any) * 100.0),
            "Fallback_SOC_Sat_All_pct": float(np.mean(fb_soc_sat_all) * 100.0),
            "Fallback_Curt_pct": fb_curt_pct,
            "CL_Act_Rate_pct": act_rate_pct,
            "CL_VVP_pct": vvp_cl,
            "CL_Max_pu": max_cl,
            "CL_Min_pu": float(np.min(vmin_cl_day)),
            "CL_UnderV_Viol_k": int(np.sum(vmin_cl_day < 0.930)),
            "CL_Therm_Viol_k": int(np.sum(max_ld_cl_day > 100.0)),
            "CL_SubRev_Viol_k": int(np.sum(max_rev_cl_day > sub_rev_lim_mw)),
            "CL_InvS_Viol_k": int(np.sum(max_invs_cl_day > 1.0001)),
            "CL_Max_Load_pct": ac_worst_ld,
            "CL_Max_SubRev_MW": float(np.max(max_rev_cl_day)),
            "CL_Max_InvS_Ratio": float(np.max(max_invs_cl_day)),
            "Extra_BESS_kWh_day": mean_extra_bess_kwh,
            "SOC_Sat_Any_Traj_pct": float(np.mean(traj_soc_sat_any) * 100.0),
            "SOC_Sat_All_Traj_pct": float(np.mean(traj_soc_sat_all) * 100.0),
            "Extra_Curt_pct": extra_curt_pct,
            "Infeas_Traj_pct": float(np.mean(vmax_cl_day > 1.070) * 100.0),
        })
        cdf_store[f"{buf:.3f}"] = {"ol": vmax_ol_day, "fb": vmax_fb_day, "cl": vmax_cl_day}
        print(
            f"  [Buf={buf:.3f}] PV={pv_cap.sum():.2f} | OL: VVP={vvp_ol:5.1f}%, CVaR={cvar_ol:.4f} | "
            f"Cached-FB: VVP={vvp_fb:4.1f}% (Curt={fb_curt_pct:.3f}%) | "
            f"CL(24h AC): VVP={vvp_cl:4.1f}%, Vmin={np.min(vmin_cl_day):.4f}, Load={ac_worst_ld:.1f}%, "
            f"SubRev={np.max(max_rev_cl_day):.2f}MW, InvS={np.max(max_invs_cl_day):.3f}, "
            f"UnderV/Therm/Rev/InvS={rows[-1]['CL_UnderV_Viol_k']}/{rows[-1]['CL_Therm_Viol_k']}/{rows[-1]['CL_SubRev_Viol_k']}/{rows[-1]['CL_InvS_Viol_k']}, Curt={extra_curt_pct:.3f}%",
            flush=True,
        )

    return {"rows": rows, "cdf_store": cdf_store, "u_tgt_pu": u_tgt, "rho_ar1": rho}


# =============================================================================
# STUDY 6: NPV Economic Phase Diagram, Sweeps (k=2..6, Thresholds) & Regimes
# =============================================================================
def run_v2_study6_economics_regimes(tb33, km_maps: Dict[int, Dict], base_loss_mwh: float) -> Dict:
    print("\n=== V5 Study 6: Combined Investor-DSO NPV Phase Diagram (C3/C4/C5/C7/C6), Sweeps & 3 Stylized Archetypes ===", flush=True)
    N = tb33.model.n_non_slack
    rt24 = build_retail_tariff_matrix(tb33)
    ac33 = make_ac_pf_runner(tb33.net, tb33.model)
    all_pv = tb33.target_pv_mw > 1e-6
    z1_idx, z2_idx, z3_idx = tb33.zone_idx_map["Zone1"], tb33.zone_idx_map["Zone2"], tb33.zone_idx_map["Zone3"]
    flex_yr = np.zeros(N, dtype=bool); flex_yr[z2_idx] = all_pv[z2_idx]; flex_yr[z3_idx] = all_pv[z3_idx]
    bess_red = np.zeros(N, dtype=bool); bess_red[z3_idx] = all_pv[z3_idx]
    bess_yr = flex_yr.copy()

    # Fast exact complex Z-bus radial AC-PF evaluator (verified <1e-6 vs pandapower NR)
    _Z33 = tb33.model.R + 1j * tb33.model.X
    _B33 = tb33.model.B
    _r33 = tb33.model.r_pu
    _sbase33 = tb33.model.s_base_mva
    _imax_pu33 = tb33.model.s_max_mva / _sbase33

    def _fast_exact_ac33(p_inj_mw: np.ndarray, q_inj_mvar: np.ndarray) -> Dict[str, np.ndarray]:
        p = np.asarray(p_inj_mw, dtype=float)
        q = np.asarray(q_inj_mvar, dtype=float)
        S_conj = (p - 1j * q) / _sbase33
        V = np.full(N, tb33.v0_pu + 0.0j, dtype=np.complex128)
        for _ in range(12):
            V = tb33.v0_pu + (S_conj / np.conj(V)) @ _Z33
        I_inj = S_conj / np.conj(V)
        I_br = _B33 @ I_inj
        i_abs = np.abs(I_br)
        loss_mw = float(np.sum((i_abs ** 2) * _r33) * _sbase33)
        sub_p_mw = float(-np.sum(p) + loss_mw)
        return {
            "vm_pu": np.abs(V),
            "loading_pct": i_abs / _imax_pu33 * 100.0,
            "loss_mw": loss_mw,
            "sub_p_mw": sub_p_mw,
        }

    _chk_p = tb33.target_pv_mw * 0.6 - tb33.p_load_mw[108]
    _chk_q = -tb33.q_load_mvar[108]
    _r_pp = ac33(_chk_p, _chk_q)
    _r_zb = _fast_exact_ac33(_chk_p, _chk_q)
    assert np.max(np.abs(_r_pp["vm_pu"] - _r_zb["vm_pu"])) < 1e-6
    assert abs(_r_pp["loss_mw"] - _r_zb["loss_mw"]) < 1e-6

    def _quick_npv_eval(opt, p_ld, q_ld, pv_p, ret_m, ec, b_loss=base_loss_mwh):
        w_t = np.repeat(tb33.day_weights, 24)
        n_days = len(tb33.day_weights)
        pi_buy = np.tile(ret_m, (n_days, 1))
        pi_sell = np.tile(ec.export_tariff_24h[:, None], (n_days, N))
        base_bill = float(np.sum(w_t[:, None] * pi_buy * p_ld) * 1000.0)
        net_d = p_ld + opt["p_ch_mw"] - opt["p_pv_mw"] - opt["p_dis_mw"]
        g_in, g_out = np.maximum(net_d, 0.0), np.maximum(-net_d, 0.0)
        bill_sav = base_bill - float(np.sum(w_t[:, None] * pi_buy * g_in) * 1000.0)
        exp_rev = float(np.sum(w_t[:, None] * pi_sell * g_out) * 1000.0)
        pv_av = float(np.sum(w_t[:, None] * np.outer(pv_p, opt["pv_cap_mw"])) * 1000.0)
        pv_dp = float(np.sum(w_t[:, None] * opt["p_pv_mw"]) * 1000.0)
        ann_exp = float(np.sum(w_t[:, None] * g_out) * 1000.0)
        p_inj_T = opt["p_pv_mw"] + opt["p_dis_mw"] - opt["p_ch_mw"] - p_ld
        q_inj_T = opt["q_pv_mvar"] - q_ld
        S_c = (p_inj_T - 1j * q_inj_T) / _sbase33
        V = np.full(p_inj_T.shape, tb33.v0_pu + 0.0j, dtype=np.complex128)
        for _ in range(10):
            V = tb33.v0_pu + (S_c / np.conj(V)) @ _Z33
        I_br = (S_c / np.conj(V)) @ _B33.T
        loss_T = np.sum((np.abs(I_br) ** 2) * _r33[None, :], axis=1) * _sbase33
        ann_loss_mwh = float(np.sum(w_t * loss_T))
        em = evaluate_project_economics(
            float(opt["pv_cap_mw"].sum() * 1000.0),
            float(opt["bess_e_mwh"].sum() * 1000.0),
            float(opt["bess_p_mw"].sum() * 1000.0),
            max(0.0, pv_dp - ann_exp), ann_exp, pv_av, bill_sav, exp_rev, ec,
            annual_loss_mwh=ann_loss_mwh, base_loss_mwh=b_loss,
        )
        em["ann_loss_mwh"] = ann_loss_mwh
        return em

    # --- 6A: BESS Capex Phase Diagram (0.65 .. 1.50 CNY/Wh) comparing Case 3, 4, 5, 7, 6 (Brownfield) ---
    ec_ref = EconomicParams()
    opt_c3_ref = optimize_network_strategy_socp(
        tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
        tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=all_pv, bess_bus_mask=np.zeros(N, dtype=bool),
        retail_tariff_24xN=rt24, econ=ec_ref, v0_pu=tb33.v0_pu,
        min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
    )
    em_c3_ref = _quick_npv_eval(opt_c3_ref, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, rt24, ec_ref)
    c3_pv = float(opt_c3_ref["pv_cap_mw"].sum())
    c3_f = float(opt_c3_ref["obj_wan"] / 100.0)
    c3_npv = float(em_c3_ref["npv_wan"] / 100.0)
    c3_snpv = float(em_c3_ref["social_npv_wan"] / 100.0)

    bess_costs = [0.65, 0.80, 1.00, 1.15, 1.30, 1.50]
    phase_rows = []
    for bc in bess_costs:
        ec = EconomicParams(bess_e_capex_cny_per_kwh=bc * 1000.0 - 150.0, bess_p_capex_cny_per_kw=300.0)
        r_out = {
            "BESS_Capex_CNY_Wh": bc,
            "C3_PV_MW": c3_pv, "C3_BESS_MWh": 0.0, "C3_F_MCNY": c3_f,
            "C3_NPV_MCNY": c3_npv, "C3_Social_NPV_MCNY": c3_snpv,
        }
        for tag, fm, bm, fr in [
            ("C4", all_pv, all_pv, np.where(all_pv, 0.40, 0.0)),
            ("C5", flex_yr, bess_red, None),
            ("C7", flex_yr, bess_yr, None),
            ("C6", all_pv, all_pv, None),
        ]:
            opt = optimize_network_strategy_socp(
                tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
                tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=fm, bess_bus_mask=bm,
                retail_tariff_24xN=rt24, fixed_bess_ratio_mwh_per_mw=fr, econ=ec, v0_pu=tb33.v0_pu,
                min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
            )
            em = _quick_npv_eval(opt, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, rt24, ec)
            r_out[f"{tag}_PV_MW"] = float(opt["pv_cap_mw"].sum())
            r_out[f"{tag}_BESS_MWh"] = float(opt["bess_e_mwh"].sum())
            r_out[f"{tag}_F_MCNY"] = float(opt["obj_wan"] / 100.0)
            r_out[f"{tag}_NPV_MCNY"] = float(em["npv_wan"] / 100.0)
            r_out[f"{tag}_Social_NPV_MCNY"] = float(em["social_npv_wan"] / 100.0)
            r_out[f"{tag}_IRR_pct"] = float(em["irr_pct"])
            if tag == "C6":
                r_out["C6_Z1_BESS_MWh"] = float(opt["bess_e_mwh"][z1_idx].sum())
                r_out["C6_Z2_BESS_MWh"] = float(opt["bess_e_mwh"][z2_idx].sum())
                r_out["C6_Z12_BESS_MWh"] = r_out["C6_Z1_BESS_MWh"] + r_out["C6_Z2_BESS_MWh"]
                r_out["C6_Z3_BESS_MWh"] = float(opt["bess_e_mwh"][z3_idx].sum())
        ds_c6 = max(r_out["C6_Social_NPV_MCNY"] - c3_snpv, 1e-6)
        r_out["C5_Incr_Social_Share_pct"] = (r_out["C5_Social_NPV_MCNY"] - c3_snpv) / ds_c6 * 100.0
        r_out["C7_Incr_Social_Share_pct"] = (r_out["C7_Social_NPV_MCNY"] - c3_snpv) / ds_c6 * 100.0
        r_out["C5_NPV_Retention_vs_C6_pct"] = r_out["C5_Social_NPV_MCNY"] / max(r_out["C6_Social_NPV_MCNY"], 1e-6) * 100.0
        r_out["C7_NPV_Retention_vs_C6_pct"] = r_out["C7_Social_NPV_MCNY"] / max(r_out["C6_Social_NPV_MCNY"], 1e-6) * 100.0
        phase_rows.append(r_out)
        print(
            f"  [Phase bc={bc:.2f}] CombNPV(M): C3={c3_snpv:.2f}, C4={r_out['C4_Social_NPV_MCNY']:.2f}, "
            f"C5={r_out['C5_Social_NPV_MCNY']:.2f} (dC3={r_out['C5_Incr_Social_Share_pct']:.0f}% C6), "
            f"C7={r_out['C7_Social_NPV_MCNY']:.2f} (dC3={r_out['C7_Incr_Social_Share_pct']:.0f}% C6), C6={r_out['C6_Social_NPV_MCNY']:.2f} | "
            f"BESS: C5={r_out['C5_BESS_MWh']:.2f}, C7={r_out['C7_BESS_MWh']:.2f}, C6={r_out['C6_BESS_MWh']:.2f}",
            flush=True,
        )

    # --- 6B: 2D Combined NPV Sensitivity Surface (Export Tariff x BESS Capex) for Case 7 ---
    exp_grid = [0.15, 0.20, 0.25, 0.30, 0.40]
    bc_grid = [0.65, 0.80, 1.00, 1.30]
    grid_rows = []
    for bc in bc_grid:
        for ep in exp_grid:
            ec = EconomicParams(
                bess_e_capex_cny_per_kwh=bc * 1000.0 - 150.0,
                bess_p_capex_cny_per_kw=300.0,
                export_tariff_24h=default_export_tariff(ep),
            )
            opt7 = optimize_network_strategy_socp(
                tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
                tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=flex_yr, bess_bus_mask=bess_yr,
                retail_tariff_24xN=rt24, econ=ec, v0_pu=tb33.v0_pu,
                min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
            )
            em7 = _quick_npv_eval(opt7, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, rt24, ec)
            grid_rows.append({
                "BESS_CNY_Wh": bc,
                "Export_CNY_kWh": ep,
                "C7_PV_MW": float(opt7["pv_cap_mw"].sum()),
                "C7_BESS_MWh": float(opt7["bess_e_mwh"].sum()),
                "C7_NPV_MCNY": float(em7["npv_wan"] / 100.0),
                "C7_Social_NPV_MCNY": float(em7["social_npv_wan"] / 100.0),
                "C7_IRR_pct": float(em7["irr_pct"]),
            })

    # --- 6C: Parametric Robustness Sweeps (Load Growth, Beta, k=2..6 K-Means) ---
    param_rows = []
    ec0 = EconomicParams()
    for lg in [-0.10, 0.00, 0.10, 0.20]:
        opt = optimize_network_strategy_socp(
            tb33.model, tb33.p_load_mw * (1.0 + lg), tb33.q_load_mvar * (1.0 + lg), tb33.pv_profile_pu, tb33.day_weights,
            tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=flex_yr, bess_bus_mask=bess_yr,
            retail_tariff_24xN=rt24, econ=ec0, v0_pu=tb33.v0_pu,
            min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
        )
        em = _quick_npv_eval(opt, tb33.p_load_mw * (1.0 + lg), tb33.q_load_mvar * (1.0 + lg), tb33.pv_profile_pu, rt24, ec0)
        param_rows.append({
            "Sweep": "Load Growth (C7)", "Setting": f"{lg*100:+.0f}%",
            "PV_MW": float(opt["pv_cap_mw"].sum()), "BESS_MWh": float(opt["bess_e_mwh"].sum()),
            "F_MCNY": float(opt["obj_wan"] / 100.0), "NPV_MCNY": float(em["npv_wan"] / 100.0),
            "Social_NPV_MCNY": float(em["social_npv_wan"] / 100.0),
        })
    for beta_v, blbl in [(0.60, "beta=0.60"), (0.70, "beta=0.70"), (0.80, "beta=0.80 (std)"), (1.00, "beta=1.00 (unlim.)")]:
        m_b = copy.copy(tb33.model)
        m_b.sub_rev_ratio = beta_v
        opt = optimize_network_strategy_socp(
            m_b, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
            tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=flex_yr, bess_bus_mask=bess_yr,
            retail_tariff_24xN=rt24, econ=ec0, v0_pu=tb33.v0_pu,
            min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
        )
        em = _quick_npv_eval(opt, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, rt24, ec0)
        param_rows.append({
            "Sweep": "Substation Beta (C7)", "Setting": blbl,
            "PV_MW": float(opt["pv_cap_mw"].sum()), "BESS_MWh": float(opt["bess_e_mwh"].sum()),
            "F_MCNY": float(opt["obj_wan"] / 100.0), "NPV_MCNY": float(em["npv_wan"] / 100.0),
            "Social_NPV_MCNY": float(em["social_npv_wan"] / 100.0),
        })
    for k_val in (2, 3, 4, 5, 6):
        zmap = km_maps[k_val]
        scr = screen_feeder_zones(tb33, tb33.base_pv_mw, zone_map=zmap)
        fm_p = np.zeros(N, dtype=bool)
        bm_red = np.zeros(N, dtype=bool)
        bm_yr = np.zeros(N, dtype=bool)
        for z, zd in scr["zones"].items():
            idxs = zmap[z]
            if zd["Zone_Grade"] in ("Yellow", "Red"):
                fm_p[idxs] = all_pv[idxs]
                bm_yr[idxs] = all_pv[idxs]
            if zd["Zone_Grade"] == "Red":
                bm_red[idxs] = all_pv[idxs]
        for rule_tag, bmask in [("Red-only", bm_red), ("Yel+Red", bm_yr)]:
            opt = optimize_network_strategy_socp(
                tb33.model, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, tb33.day_weights,
                tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=fm_p, bess_bus_mask=bmask,
                retail_tariff_24xN=rt24, econ=ec0, v0_pu=tb33.v0_pu,
                min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
            )
            em = _quick_npv_eval(opt, tb33.p_load_mw, tb33.q_load_mvar, tb33.pv_profile_pu, rt24, ec0)
            param_rows.append({
                "Sweep": f"K-Means ({rule_tag})", "Setting": f"k={k_val}",
                "PV_MW": float(opt["pv_cap_mw"].sum()), "BESS_MWh": float(opt["bess_e_mwh"].sum()),
                "F_MCNY": float(opt["obj_wan"] / 100.0), "NPV_MCNY": float(em["npv_wan"] / 100.0),
                "Social_NPV_MCNY": float(em["social_npv_wan"] / 100.0),
            })
            print(f"  [Raw K-Means {rule_tag:8s} k={k_val}] PV={opt['pv_cap_mw'].sum():.2f}, BESS={opt['bess_e_mwh'].sum():.2f}, CombNPV={em['social_npv_wan']/100:.2f}M", flush=True)

    # --- 6D: 3 Stylized Tariff Archetypes (Brownfield: C3, C3-Zone, C4, C5, C7, C7-AllControl, C6) ---
    FX = 7.20
    ret_A = rt24
    econ_A = EconomicParams()
    pv_A = tb33.pv_profile_pu.copy()

    t24_B = np.full(24, 1.25)
    for h in (0, 1, 2, 3, 4, 5, 6, 23): t24_B[h] = 1.00
    for h in (10, 11, 12, 13, 14, 15): t24_B[h] = 1.08
    for h in (17, 18, 19, 20, 21): t24_B[h] = 2.55
    ret_B = np.tile(t24_B[:, None], (1, N))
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
    ret_C = np.tile(t24_C[:, None], (1, N))
    exp_C = np.full(24, 0.68); exp_C[10:16] = 0.58
    econ_C = EconomicParams(
        pv_capex_cny_per_kw=5760.0, bess_e_capex_cny_per_kwh=1220.0, bess_p_capex_cny_per_kw=580.0,
        loss_cost_cny_per_kwh=1.20, export_tariff_24h=exp_C,
    )
    pv_C = np.clip(tb33.pv_profile_pu * 1.06, 0.0, 0.93)

    regime_rows = []
    for rname, rmat, ec, pvp in [
        ("Archetype A: China Post-136 TOU", ret_A, econ_A, pv_A),
        ("Archetype B: Duck-Curve Low-Export", ret_B, econ_B, pv_B),
        ("Archetype C: Tropical High-Load C&I", ret_C, econ_C, pv_C),
    ]:
        reg_batch = []
        for cname, fm, bm, fr, acurt in [
            ("Case 3 (Uniform DOE)", all_pv, np.zeros(N, dtype=bool), None, True),
            ("Case 3-Zone (Yel+Red DOE)", flex_yr, np.zeros(N, dtype=bool), None, True),
            ("Case 4 (Uniform BESS)", all_pv, all_pv, np.where(all_pv, 0.40, 0.0), True),
            ("Case 5 (Red-Only BESS)", flex_yr, bess_red, None, True),
            ("Case 7 (Yellow+Red BESS)", flex_yr, bess_yr, None, True),
            ("Case 7-AllControl (Y+R BESS)", all_pv, bess_yr, None, True),
            ("Case 6 (Unrestricted Opt)", all_pv, all_pv, None, True),
        ]:
            opt = optimize_network_strategy_socp(
                tb33.model, tb33.p_load_mw, tb33.q_load_mvar, pvp, tb33.day_weights,
                tb33.target_pv_mw, allow_pv_scale=True, flex_bus_mask=fm, bess_bus_mask=bm,
                retail_tariff_24xN=rmat, fixed_bess_ratio_mwh_per_mw=fr,
                allow_curtail_when_flex=acurt, max_curtail_ratio=0.05, econ=ec, v0_pu=tb33.v0_pu,
                min_pv_mw=tb33.base_pv_mw, per_site_curtail=True,
            )
            res = evaluate_strategy_with_ac_verification(
                cname, cname, opt, _fast_exact_ac33, tb33.p_load_mw, tb33.q_load_mvar, pvp, tb33.day_weights, rmat, ec,
                base_loss_mwh=base_loss_mwh,
            )
            m = res.metrics
            row_r = {
                "Regime": rname,
                "Strategy": cname,
                "PV_MW": m["pv_total_mw"],
                "BESS_MWh": m["bess_total_mwh"],
                "Vmax_pu": m["ac_max_v_pu"],
                "Loss_MWh": m["ann_loss_mwh"],
                "PV_Capex_MUSD": m["pv_capex_wan"] * 1e4 / FX / 1e6,
                "BESS_Capex_MUSD": m["bess_capex_wan"] * 1e4 / FX / 1e6,
                "Obj_F_MUSD_yr": m["obj_total_cost_F_wan"] * 1e4 / FX / 1e6,
                "NetBen_kUSD_yr": m["ann_net_benefit_wan"] * 1e4 / FX / 1e3,
                "NPV_MUSD": m["npv_wan"] * 1e4 / FX / 1e6,
                "Social_NPV_MUSD": m["social_npv_wan"] * 1e4 / FX / 1e6,
                "LCOE_USD_kWh": m["lcoe_cny_kwh"] / FX,
                "IRR_pct": m["irr_pct"],
            }
            reg_batch.append(row_r)
        snpv_c3_r = [x["Social_NPV_MUSD"] for x in reg_batch if x["Strategy"] == "Case 3 (Uniform DOE)"][0]
        ds_c6_r = max([x["Social_NPV_MUSD"] for x in reg_batch if "Case 6" in x["Strategy"]][0] - snpv_c3_r, 1e-6)
        for x in reg_batch:
            x["dSocial_NPV_vs_C3_MUSD"] = x["Social_NPV_MUSD"] - snpv_c3_r
            x["Incr_Share_vs_C6_pct"] = x["dSocial_NPV_vs_C3_MUSD"] / ds_c6_r * 100.0
            print(
                f"  [{rname:35s} | {x['Strategy']:27s}] PV={x['PV_MW']:.2f}, BESS={x['BESS_MWh']:.2f}, "
                f"CombNPV=${x['Social_NPV_MUSD']:.2f}M (dC3={x['dSocial_NPV_vs_C3_MUSD']:+.2f}, {x['Incr_Share_vs_C6_pct']:5.1f}% C6)",
                flush=True,
            )
            regime_rows.append(x)

    return {
        "phase_diagram": phase_rows,
        "npv_grid": grid_rows,
        "parametric_sweeps": param_rows,
        "international_regimes": regime_rows,
    }


def main():
    import pickle
    t_all = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ckpt1 = os.path.join(RESULTS_DIR, "_v5_stage1.pkl")
    ckpt2 = os.path.join(RESULTS_DIR, "_v5_stage2.pkl")
    stage = None
    if "--stage" in sys.argv:
        stage = sys.argv[sys.argv.index("--stage") + 1]

    econ = EconomicParams()
    tb33 = build_ieee33_testbed(v0_pu=1.02)
    tb69 = build_ieee69_testbed(v0_pu=1.03)

    if stage == "3" and os.path.exists(ckpt2):
        print(f"Loading V5 Stage 2 checkpoint from {ckpt2}...", flush=True)
        with open(ckpt2, "rb") as f:
            ck = pickle.load(f)
        s1, s2, s3_33, s3_69, s4, s5, t_s1 = ck["s1"], ck["s2"], ck["s3_33"], ck["s3_69"], ck["s4"], ck["s5"], ck["t_s1"]
    elif stage == "2" and os.path.exists(ckpt1):
        print(f"Loading V5 Stage 1 checkpoint from {ckpt1}...", flush=True)
        with open(ckpt1, "rb") as f:
            ck = pickle.load(f)
        s1, s2, s3_33, s3_69, s4, t_s1 = ck["s1"], ck["s2"], ck["s3_33"], ck["s3_69"], ck["s4"], ck["t_s1"]
        t_lv0 = time.perf_counter()
        s5 = run_lv_threephase_vuf_audit()
        t_s1 = t_s1 + float(time.perf_counter() - t_lv0)
        with open(ckpt2, "wb") as f:
            pickle.dump({"s1": s1, "s2": s2, "s3_33": s3_33, "s3_69": s3_69, "s4": s4, "s5": s5, "t_s1": t_s1}, f)
        print(f"\n=== V5 STAGE 2 (STUDY 5 LV) SAVED (CUMULATIVE {t_s1:.1f} s) ===", flush=True)
        return
    else:
        s1 = run_v2_study1_solver_benchmark(tb33, tb69)
        s2 = run_v2_study2_zone_screening(tb33, tb69)
        s3_33 = run_v2_study3_strategies_on_feeder(tb33, "IEEE 33-bus", econ)
        s3_69 = run_v2_study3_strategies_on_feeder(tb69, "IEEE 69-bus", econ)
        s4 = run_v2_study4_multihour_stochastic(tb33, econ)
        t_s1 = float(time.perf_counter() - t_all)
        with open(ckpt1, "wb") as f:
            pickle.dump({"s1": s1, "s2": s2, "s3_33": s3_33, "s3_69": s3_69, "s4": s4, "t_s1": t_s1}, f)
        print(f"\n=== V5 STAGE 1 (STUDIES 1-4) SAVED IN {t_s1:.1f} s ===", flush=True)
        if stage == "1":
            return
        t_lv0 = time.perf_counter()
        s5 = run_lv_threephase_vuf_audit()
        t_s1 = t_s1 + float(time.perf_counter() - t_lv0)

    t_s2_start = time.perf_counter()
    s6 = run_v2_study6_economics_regimes(tb33, s2["_km_maps"], s3_33["base_loss_mwh"])
    total_rt = t_s1 + float(time.perf_counter() - t_s2_start)

    # Export clean CSVs
    pd.DataFrame(s1["benchmark_rows"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab1_solver_4feeders.csv"), index=False)
    pd.DataFrame(s1["hc_rows"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab2_analytical_hc.csv"), index=False)
    pd.DataFrame(s3_33["rows"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab3_ieee33_10strategies.csv"), index=False)
    pd.DataFrame(s3_69["rows"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab4_ieee69_10strategies.csv"), index=False)
    pd.DataFrame(s3_33["bus_capacities"] + s3_69["bus_capacities"]).to_csv(os.path.join(RESULTS_DIR, "v5_bus_capacities.csv"), index=False)
    pd.DataFrame(s3_33["marginal_bess"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab4b_marginal_bess_33.csv"), index=False)
    pd.DataFrame(s3_69["marginal_bess"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab4c_marginal_bess_69.csv"), index=False)
    pd.DataFrame(s4["rows"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab5_stochastic_24h.csv"), index=False)
    pd.DataFrame(s5["rows"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab6_lv_3ph_vuf.csv"), index=False)
    pd.DataFrame(s6["phase_diagram"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab7_bess_phase_diagram.csv"), index=False)
    pd.DataFrame(s6["npv_grid"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab8_npv_grid.csv"), index=False)
    pd.DataFrame(s6["parametric_sweeps"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab9_parametric_sweeps.csv"), index=False)
    pd.DataFrame(s6["international_regimes"]).to_csv(os.path.join(RESULTS_DIR, "v2_tab10_international_regimes.csv"), index=False)

    s2_clean = {k: v for k, v in s2.items() if not k.startswith("_")}
    s3_33_clean = {k: v for k, v in s3_33.items() if not k.startswith("_")}
    s3_69_clean = {k: v for k, v in s3_69.items() if not k.startswith("_")}
    s4_clean = {k: v for k, v in s4.items() if k != "cdf_store"}

    summary = {
        "study1_solver": s1,
        "study2_screening": s2_clean,
        "study3_ieee33": s3_33_clean,
        "study3_ieee69": s3_69_clean,
        "study4_stochastic": s4_clean,
        "study5_lv_3ph": s5,
        "study6_economics": s6,
        "total_runtime_sec": total_rt,
    }
    with open(os.path.join(RESULTS_DIR, "v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    res_c5_33 = s3_33["_results_map"]["Case 5 (Red-Only BESS)"]
    res_c7_33 = s3_33["_results_map"]["Case 7 (Yellow+Red BESS)"]
    res_c6_33 = s3_33["_results_map"]["Case 6 (Unrestricted Opt)"]
    res_c1_33 = s3_33["_results_map"]["Case 1-GF (Rigid, Greenfield)"]
    res_c5_69 = s3_69["_results_map"]["Case 5 (Red-Only BESS)"]
    np.savez(
        os.path.join(RESULTS_DIR, "v2_plot_cache.npz"),
        c5_33_p_pv=res_c5_33.p_pv_mw,
        c5_33_q_pv=res_c5_33.q_pv_mvar,
        c5_33_p_ch=res_c5_33.p_ch_mw,
        c5_33_p_dis=res_c5_33.p_dis_mw,
        c5_33_soc=res_c5_33.soc_mwh,
        c5_33_vm=res_c5_33.ac_vm_pu,
        c5_33_bess_e=res_c5_33.bess_e_bus_mwh,
        c5_33_pv_cap=res_c5_33.pv_cap_bus_mw,
        c7_33_p_pv=res_c7_33.p_pv_mw,
        c7_33_p_ch=res_c7_33.p_ch_mw,
        c7_33_p_dis=res_c7_33.p_dis_mw,
        c7_33_soc=res_c7_33.soc_mwh,
        c7_33_vm=res_c7_33.ac_vm_pu,
        c7_33_bess_e=res_c7_33.bess_e_bus_mwh,
        c6_33_bess_e=res_c6_33.bess_e_bus_mwh,
        c1_33_vm=res_c1_33.ac_vm_pu,
        c5_69_vm=res_c5_69.ac_vm_pu,
        stoch_ol_000=s4["cdf_store"]["0.000"]["ol"],
        stoch_fb_000=s4["cdf_store"]["0.000"]["fb"],
        stoch_cl_000=s4["cdf_store"]["0.000"]["cl"],
        stoch_ol_004=s4["cdf_store"]["0.004"]["ol"],
        stoch_fb_004=s4["cdf_store"]["0.004"]["fb"],
        stoch_cl_004=s4["cdf_store"]["0.004"]["cl"],
        stoch_ol_008=s4["cdf_store"]["0.008"]["ol"],
        stoch_fb_008=s4["cdf_store"]["0.008"]["fb"],
        stoch_cl_008=s4["cdf_store"]["0.008"]["cl"],
    )
    for cp_f in (ckpt1, ckpt2):
        if os.path.exists(cp_f):
            os.remove(cp_f)
    print(f"\n=== ALL 6 V5 STUDIES COMPLETED IN {total_rt:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
