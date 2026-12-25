"""
Modular Master Experiment Runner for Full Numerical Reproduction.

Usage examples:
  PYTHONPATH=src python src/run_all.py --block1
  PYTHONPATH=src python src/run_all.py --block2
  PYTHONPATH=src python src/run_all.py --block3
  PYTHONPATH=src python src/run_all.py --mc-feeder ieee33 --tariff wholesale --draws 100
  PYTHONPATH=src python src/run_all.py --mc-feeder ieee69 --tariff wholesale --draws 100
  PYTHONPATH=src python src/run_all.py --mc-feeder oberrhein --tariff wholesale --draws 100
  PYTHONPATH=src python src/run_all.py --mc-feeder ieee33 --tariff uniform_retail --draws 50
  PYTHONPATH=src python src/run_all.py --mc-feeder ieee69 --tariff uniform_retail --draws 50
  PYTHONPATH=src python src/run_all.py --mc-feeder oberrhein --tariff uniform_retail --draws 50
  PYTHONPATH=src python src/run_all.py --merge-mc
  PYTHONPATH=src python src/run_all.py --block5-stoch
  PYTHONPATH=src python src/run_all.py --block5-era5
  PYTHONPATH=src python src/run_all.py --block6
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from feeders import (
    FeederBenchmark,
    build_feeder_ieee33,
    build_feeder_ieee69,
    build_feeder_oberrhein108,
)
from zoning import (
    compute_rsc_zoning_v7,
    compute_uprosp_threshold_zoning,
    compute_kmeans_uprosp_zoning,
    compute_modularity_uprosp_zoning,
    compute_spectral_uprosp_zoning,
    compute_ubase_threshold_zoning,
    enumerate_root_connected_candidate_partitions,
    build_oberrhein_reconfig_suite,
)
from planning import (
    V7EconConfig,
    compute_brownfield_reference_v7,
    solve_v7_strategy,
    compute_primal_projection_bound,
    solve_autonomous_local_droop,
    solve_greedy_mincost_reconductoring,
    compute_telemetry_breakeven,
)
from montecarlo import run_mc_feeder_chunk, summarize_mc_results
from stochastic_and_era5 import (
    run_v7_stochastic_audit,
    build_era5_year_inputs,
    compute_brownfield_era5_year,
    evaluate_strategy_era5_year,
    paired_ci95,
)

OUT_DIR = "results"
DEFAULT_DUC_PU = 0.004  # 4 mV coupling cap: activates peeling on IEEE-33, IEEE-69, and ~60% of MC draws


def _build_all_feeders(v0_pu: float = 1.02) -> List[FeederBenchmark]:
    return [
        build_feeder_ieee33(v0_pu),
        build_feeder_ieee69(v0_pu),
        build_feeder_oberrhein108(v0_pu),
    ]


_ORACLE_CACHE = {}


def _solve_oracle_partition_worker(args: Tuple) -> Dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    idx, green_mask, tariff_mode = args
    if tariff_mode not in _ORACLE_CACHE:
        fb0 = build_feeder_ieee33(1.02)
        econ0 = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tariff_mode)
        bf0 = compute_brownfield_reference_v7(fb0, econ0)
        _ORACLE_CACHE[tariff_mode] = (fb0, econ0, bf0)
    fb, econ, bf = _ORACLE_CACHE[tariff_mode]
    m_mask = ~green_mask
    cand_m = fb.target_pv_mw > fb.base_pv_mw + 1e-6
    r = solve_v7_strategy(fb, econ, f"Oracle-{idx}", m_mask, m_mask, brownfield_ref=bf, return_arrays=False)
    return {
        "partition_id": idx,
        "tariff": tariff_mode,
        "n_green_buses": int(np.sum(green_mask)),
        "n_green_sites": int(np.sum(green_mask & cand_m)),
        "n_managed_sites": int(np.sum(m_mask & cand_m)),
        "feasible": r["feasible"],
        "pv_new_mw": r.get("pv_new_mw", float("nan")),
        "bess_mwh": r.get("bess_total_mwh", float("nan")),
        "comb_notel_mcny": r.get("comb_inc_npv_notel_mcny", float("nan")),
        "comb_inc_npv_mcny": r.get("comb_inc_npv_mcny", float("nan")),
        "qp_notel_npv_mcny": r.get("qp_notel_npv_mcny", float("nan")),
        "green_sites_key": ",".join(str(int(fb.model.bus_order[i])) for i in np.where(green_mask & cand_m)[0]),
    }


def run_block1() -> None:
    print("\n================ BLOCK 1: FEEDERS, RSC ABLATION, EXACT ORACLE & RECONFIG ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    feeders = _build_all_feeders(1.02)

    # 1A. Feeder Summary & Full Per-Bus Table (for Supplement Table S1!)
    tab2_rows = []
    bus_rows = []
    for fb in feeders:
        N = fb.model.n_non_slack
        cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
        z4 = compute_rsc_zoning_v7(fb, du_coup_max_pu=0.004, enable_peeling=True)
        z8 = compute_rsc_zoning_v7(fb, du_coup_max_pu=0.008, enable_peeling=True)
        zn = compute_rsc_zoning_v7(fb, enable_peeling=False)

        ew = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode="wholesale")
        er = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode="uniform_retail")
        bfw = compute_brownfield_reference_v7(fb, ew)
        bfr = compute_brownfield_reference_v7(fb, er)
        rw = solve_v7_strategy(fb, ew, "Opt-Zonal", z4.managed_mask, z4.managed_mask, brownfield_ref=bfw)
        rr = solve_v7_strategy(fb, er, "Opt-Zonal", z4.managed_mask, z4.managed_mask, brownfield_ref=bfr)

        tab2_rows.append({
            "feeder": fb.short_name, "vn_kv": fb.vn_kv, "n_buses": N + 1, "n_branches": N,
            "total_km": float(np.sum(fb.branch_length_km)),
            "peak_load_mw": float(np.sum(fb.p_peak_mw)),
            "sub_s_max_mva": fb.sub_s_max_mva,
            "v_band": f"[{fb.v_min_pu:.2f}, {fb.v_max_pu:.2f}]",
            "n_exist_pv_buses": int(np.sum(fb.base_pv_mw > 1e-6)),
            "exist_pv_mw": float(np.sum(fb.base_pv_mw)),
            "n_cand_sites": int(np.sum(cand)),
            "pending_pv_mw": float(np.sum(np.maximum(fb.target_pv_mw - fb.base_pv_mw, 0.0))),
            "rsc4_green_buses": int(np.sum(z4.green_mask)),
            "rsc4_green_sites": int(np.sum(z4.green_mask & cand)),
            "rsc4_managed_sites": int(np.sum(z4.managed_mask & cand)),
            "rsc4_peeled": z4.n_peeled_for_coupling,
            "rsc4_coup_mv": z4.max_interzone_coupling_pu * 1000.0,
            "rsc4_th_br": z4.n_thermal_branches,
            "rsc4_cutset_k": len(z4.cutset_roots),
            "rsc8_green_sites": int(np.sum(z8.green_mask & cand)),
            "rsc8_coup_mv": z8.max_interzone_coupling_pu * 1000.0,
            "nopeel_coup_mv": zn.max_interzone_coupling_pu * 1000.0,
            "zoning_only_ms": z4.zoning_only_ms,
            "ac_pf_plus_zoning_ms": z4.ac_pf_plus_zoning_ms,
            "qp_solve_ms_w": rw["solve_ms"],
            "qp_solve_ms_r": rr["solve_ms"],
            "total_pipeline_ms_w": z4.ac_pf_plus_zoning_ms + rw["solve_ms"],
        })

        r_diag = np.diag(fb.model.R)
        for j in range(N):
            bus_rows.append({
                "feeder": fb.short_name,
                "idx": j,
                "bus_id": int(fb.model.bus_order[j]),
                "r_ii_pu": float(r_diag[j]),
                "p_peak_mw": float(fb.p_peak_mw[j]),
                "u_base_pu": float(z4.u_base_max[j]),
                "u_prosp_pu": float(z4.u_prosp[j]),
                "u_prosp_vv_pu": float(z4.u_prosp_vv[j]),
                "ld_prosp_pct": float(z4.ld_prosp_pct[j]),
                "rsc_zone": "Exempt (G)" if z4.green_mask[j] else "Managed (M)",
                "base_pv_mw": float(fb.base_pv_mw[j]),
                "pending_pv_mw": float(max(fb.target_pv_mw[j] - fb.base_pv_mw[j], 0.0)),
                "target_pv_mw": float(fb.target_pv_mw[j]),
                "hosted_optz_w_mw": float(rw["pv_cap_mw"][j]),
                "hosted_optz_r_mw": float(rr["pv_cap_mw"][j]),
                "bess_optz_r_mwh": float(rr["bess_e_mwh"][j]),
            })

    pd.DataFrame(tab2_rows).to_csv(f"{OUT_DIR}/tab2_feeder_summary.csv", index=False)
    pd.DataFrame(bus_rows).to_csv(f"{OUT_DIR}/bus_capacities.csv", index=False)
    print(f"  Saved tab2_feeder_summary.csv & bus_capacities.csv ({len(bus_rows)} buses)", flush=True)

    # 1B. RSC Parameter & Peeling Ablation Grid: dU_m in {5, 10, 15} mV x dU_c in {2, 4, 6, 8, inf} mV
    grid_rows = []
    for tmode in ["wholesale", "uniform_retail"]:
        econ = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        for fb in feeders:
            N = fb.model.n_non_slack
            cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
            all_m = np.ones(N, dtype=bool)
            bf = compute_brownfield_reference_v7(fb, econ)
            r_all = solve_v7_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf)
            cache: Dict[bytes, Dict] = {(all_m & cand).tobytes(): r_all}

            for dum_mv in [5, 10, 15]:
                for duc_mv in [2, 4, 6, 8, 999]:
                    en_peel = (duc_mv < 900)
                    zp = compute_rsc_zoning_v7(
                        fb, du_margin_pu=dum_mv / 1000.0,
                        du_coup_max_pu=(duc_mv / 1000.0 if en_peel else 1.0),
                        enable_peeling=en_peel,
                    )
                    mkey = (zp.managed_mask & cand).tobytes()
                    if mkey not in cache:
                        cache[mkey] = solve_v7_strategy(fb, econ, "RSC-Grid", zp.managed_mask, zp.managed_mask, brownfield_ref=bf, return_arrays=False)
                    rz = cache[mkey]
                    bnd = compute_primal_projection_bound(fb, econ, r_all, zp)
                    reg_notel = r_all["comb_inc_npv_notel_mcny"] - rz["comb_inc_npv_notel_mcny"]
                    reg_qp = r_all["qp_notel_npv_mcny"] - rz["qp_notel_npv_mcny"]
                    grid_rows.append({
                        "tariff": tmode, "feeder": fb.short_name,
                        "du_m_mv": dum_mv, "du_c_mv": "inf (NoPeel)" if not en_peel else str(duc_mv),
                        "enable_peeling": en_peel,
                        "g_buses": int(np.sum(zp.green_mask)),
                        "g_sites": int(np.sum(zp.green_mask & cand)),
                        "m_sites": int(np.sum(zp.managed_mask & cand)),
                        "n_peeled": zp.n_peeled_for_coupling,
                        "max_coup_mv": zp.max_interzone_coupling_pu * 1000.0,
                        "regret_notel_mcny": reg_notel,
                        "regret_pct": 100.0 * reg_notel / max(abs(r_all["comb_inc_npv_notel_mcny"]), 1e-6),
                        "net_gain_mcny": rz["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"],
                        "regret_qp_mcny": reg_qp,
                        "primal_upper_mcny": bnd["primal_upper_bound_mcny"],
                        "prop1_pass": bool(reg_qp <= bnd["primal_upper_bound_mcny"] + 1e-4),
                        "closed_form_feas": bnd["closed_form_feasible"],
                    })
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(f"{OUT_DIR}/block1_rsc_ablation_grid.csv", index=False)
    print(f"  Saved block1_rsc_ablation_grid.csv ({len(df_grid)} rows, Prop1 pass={int(df_grid['prop1_pass'].sum())}/{len(df_grid)}) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block1_oracle() -> None:
    print("\n================ BLOCK 1C: EXACT 174-STATE IEEE-33 CONTIGUOUS ORACLE ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    fb33 = build_feeder_ieee33(1.02)
    parts = enumerate_root_connected_candidate_partitions(fb33)
    print(f"  Running Exact IEEE-33 Contiguous Oracle ({len(parts)} partitions x 2 tariffs)...", flush=True)
    ora_tasks = []
    for tmode in ["wholesale", "uniform_retail"]:
        for idx, (_, gm) in enumerate(parts):
            ora_tasks.append((idx, gm, tmode))

    ora_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_solve_oracle_partition_worker, t) for t in ora_tasks]
        done = 0
        for fut in as_completed(futs):
            ora_rows.append(fut.result())
            done += 1
            if done % 80 == 0 or done == len(ora_tasks):
                print(f"    [Oracle] {done}/{len(ora_tasks)} solved ({time.perf_counter()-t0:.1f}s)", flush=True)
    df_ora = pd.DataFrame(ora_rows).sort_values(["tariff", "comb_inc_npv_mcny"], ascending=[True, False]).reset_index(drop=True)
    df_ora.to_csv(f"{OUT_DIR}/block1_ieee33_exact_oracle.csv", index=False)

    comp_rows = []
    cand33 = fb33.target_pv_mw > fb33.base_pv_mw + 1e-6
    heur_parts = [
        ("RSC-4mV", compute_rsc_zoning_v7(fb33, du_coup_max_pu=0.004, enable_peeling=True)),
        ("RSC-8mV", compute_rsc_zoning_v7(fb33, du_coup_max_pu=0.008, enable_peeling=True)),
        ("RSC-NoPeel", compute_rsc_zoning_v7(fb33, enable_peeling=False)),
        ("Uprosp-Thresh", compute_uprosp_threshold_zoning(fb33)),
        ("kMeans-Uprosp", compute_kmeans_uprosp_zoning(fb33, k=3)),
        ("Modularity-Uprosp", compute_modularity_uprosp_zoning(fb33)),
        ("Spectral-Uprosp", compute_spectral_uprosp_zoning(fb33, k=4)),
        ("Ubase-Blind", compute_ubase_threshold_zoning(fb33)),
    ]
    for tmode in ["wholesale", "uniform_retail"]:
        sub_o = df_ora[df_ora["tariff"] == tmode]
        best_o = sub_o.iloc[0]
        econ = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        bf = compute_brownfield_reference_v7(fb33, econ)
        r_all = solve_v7_strategy(fb33, econ, "Opt-All", np.ones(32, dtype=bool), np.ones(32, dtype=bool), brownfield_ref=bf)

        comp_rows.append({
            "tariff": tmode, "method": "Exact-Oracle (174 states)",
            "g_sites": int(best_o["n_green_sites"]), "m_sites": int(best_o["n_managed_sites"]),
            "is_contiguous": True, "comb_inc_npv_mcny": float(best_o["comb_inc_npv_mcny"]),
            "gap_to_oracle_mcny": 0.0, "rank_among_174": 1,
            "net_gain_vs_all_mcny": float(best_o["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"]),
        })
        for nm, zp in heur_parts:
            rz = solve_v7_strategy(fb33, econ, nm, zp.managed_mask, zp.managed_mask, brownfield_ref=bf, return_arrays=False)
            cval = float(rz["comb_inc_npv_mcny"])
            rk = int(np.sum(sub_o["comb_inc_npv_mcny"] > cval + 1e-5)) + 1 if zp.is_green_contiguous else -1
            comp_rows.append({
                "tariff": tmode, "method": nm,
                "g_sites": int(np.sum(zp.green_mask & cand33)), "m_sites": int(np.sum(zp.managed_mask & cand33)),
                "is_contiguous": zp.is_green_contiguous, "comb_inc_npv_mcny": cval,
                "gap_to_oracle_mcny": float(best_o["comb_inc_npv_mcny"]) - cval,
                "rank_among_174": rk,
                "net_gain_vs_all_mcny": cval - r_all["comb_inc_npv_mcny"],
            })
        comp_rows.append({
            "tariff": tmode, "method": "Opt-All (No Exemption)",
            "g_sites": 0, "m_sites": int(np.sum(cand33)), "is_contiguous": True,
            "comb_inc_npv_mcny": float(r_all["comb_inc_npv_mcny"]),
            "gap_to_oracle_mcny": float(best_o["comb_inc_npv_mcny"]) - float(r_all["comb_inc_npv_mcny"]),
            "rank_among_174": int(np.sum(sub_o["comb_inc_npv_mcny"] > r_all["comb_inc_npv_mcny"] + 1e-5)) + 1,
            "net_gain_vs_all_mcny": 0.0,
        })
    df_oc = pd.DataFrame(comp_rows)
    df_oc.to_csv(f"{OUT_DIR}/block1_ieee33_oracle_comparison.csv", index=False)
    print(df_oc.to_string(index=False), flush=True)
    print(f"  Exact Oracle done in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block1_reconfig() -> None:
    print("\n================ BLOCK 1D: OBERHEIN SWITCHING RECONFIGURATION ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    rec_suite = build_oberrhein_reconfig_suite(1.02)
    base_fb, base_map = rec_suite["Base"]
    z_base = compute_rsc_zoning_v7(base_fb, du_coup_max_pu=DEFAULT_DUC_PU)
    base_g_orig = {o for o, j in base_map.items() if z_base.green_mask[j]}
    rec_rows = []
    for tmode in ["wholesale", "uniform_retail"]:
        econ = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        for cfg_name, (fbr, mpr) in rec_suite.items():
            N = fbr.model.n_non_slack
            cand = fbr.target_pv_mw > fbr.base_pv_mw + 1e-6
            zr = compute_rsc_zoning_v7(fbr, du_coup_max_pu=DEFAULT_DUC_PU)
            g_orig = {o for o, j in mpr.items() if zr.green_mask[j]}
            jacc = len(base_g_orig & g_orig) / max(len(base_g_orig | g_orig), 1)
            changed = len(base_g_orig ^ g_orig)

            static_g = np.zeros(N, dtype=bool)
            for orig, j in mpr.items():
                if orig in base_g_orig:
                    static_g[j] = True
            bf = compute_brownfield_reference_v7(fbr, econ)
            r_all = solve_v7_strategy(fbr, econ, "Opt-All", np.ones(N, dtype=bool), np.ones(N, dtype=bool), brownfield_ref=bf, return_arrays=False)
            r_reexec = solve_v7_strategy(fbr, econ, "RSC-ReExec", zr.managed_mask, zr.managed_mask, brownfield_ref=bf, return_arrays=False)
            r_static = solve_v7_strategy(fbr, econ, "RSC-StaticBase", ~static_g, ~static_g, brownfield_ref=bf, return_arrays=False)
            rec_rows.append({
                "tariff": tmode, "config": cfg_name, "topology_desc": fbr.name,
                "g_buses_reexec": int(np.sum(zr.green_mask)),
                "g_sites_reexec": int(np.sum(zr.green_mask & cand)),
                "jaccard_vs_base": jacc, "changed_buses": changed,
                "reexec_coup_mv": zr.max_interzone_coupling_pu * 1000.0,
                "opt_all_comb_mcny": r_all["comb_inc_npv_mcny"],
                "reexec_comb_mcny": r_reexec["comb_inc_npv_mcny"],
                "reexec_regret_notel_mcny": r_all["comb_inc_npv_notel_mcny"] - r_reexec["comb_inc_npv_notel_mcny"],
                "static_feasible": r_static["feasible"],
                "static_comb_mcny": r_static.get("comb_inc_npv_mcny", float("nan")),
                "static_regret_notel_mcny": r_all["comb_inc_npv_notel_mcny"] - r_static.get("comb_inc_npv_notel_mcny", float("nan")),
                "static_ac_max_v_pu": r_static.get("ac_max_v_pu", float("nan")),
            })
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(f"{OUT_DIR}/block1_oberrhein_reconfig.csv", index=False)
    print(df_rec[["tariff", "config", "g_buses_reexec", "jaccard_vs_base", "changed_buses", "reexec_regret_notel_mcny", "static_regret_notel_mcny"]].to_string(index=False), flush=True)
    print(f"  Saved block1_oberrhein_reconfig.csv ({len(df_rec)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block2(tariff_filter: str = "all") -> None:
    print(f"\n================ BLOCK 2: FIRST-LINE BASELINES ({tariff_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    rows = []

    tmodes = ["wholesale", "uniform_retail"] if tariff_filter == "all" else [tariff_filter]
    for tmode in tmodes:
        econ = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        for bld in [build_feeder_ieee33, build_feeder_ieee69, build_feeder_oberrhein108]:
            for v0 in [1.00, 1.01, 1.02, 1.03]:
                fb = bld(v0)
                N = fb.model.n_non_slack
                all_m, zero_m = np.ones(N, dtype=bool), np.zeros(N, dtype=bool)
                cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
                z = compute_rsc_zoning_v7(fb, du_coup_max_pu=DEFAULT_DUC_PU, v0_pu=v0)
                bf = compute_brownfield_reference_v7(fb, econ, v0_pu=v0)

                strats = [
                    solve_v7_strategy(fb, econ, "Rigid", zero_m, zero_m, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_v7_strategy(fb, econ, "OLTC-2step", zero_m, zero_m, allow_oltc=True, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_v7_strategy(fb, econ, "Fixed-PF95", all_m, zero_m, fixed_pf_absorbing=0.95, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_v7_strategy(fb, econ, "VoltWatt-Only", all_m, zero_m, volt_watt_only=True, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_autonomous_local_droop(fb, econ, "Local-VV", enable_voltwatt=False, v0_pu=v0, brownfield_ref=bf),
                    solve_autonomous_local_droop(fb, econ, "Local-VV+VW", enable_voltwatt=True, v0_pu=v0, brownfield_ref=bf),
                    solve_autonomous_local_droop(fb, econ, "OLTC+Local-VV", enable_voltwatt=False, allow_oltc=True, v0_pu=v0, brownfield_ref=bf),
                    solve_v7_strategy(fb, econ, "Zonal-Ctrl", z.managed_mask, zero_m, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_v7_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_v7_strategy(fb, econ, "Opt-All", all_m, all_m, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                ]
                r_oltc = strats[1]
                if r_oltc["feasible"]:
                    z_ol = compute_rsc_zoning_v7(fb, du_coup_max_pu=DEFAULT_DUC_PU, v0_pu=r_oltc["oltc_day_pu"])
                    r_ol_rsc = solve_v7_strategy(fb, econ, "OLTC+RSC-Zonal", z_ol.managed_mask, z_ol.managed_mask, allow_oltc=True, v0_pu=v0, brownfield_ref=bf, return_arrays=False)
                    r_ol_rsc["oltc_rsc_g_sites"] = int(np.sum(z_ol.green_mask & cand))
                    strats.append(r_ol_rsc)

                if abs(v0 - 1.02) < 1e-6:
                    strats.append(solve_greedy_mincost_reconductoring(fb, econ, v0_pu=v0, brownfield_ref=bf))
                    strats.append(solve_autonomous_local_droop(fb, econ, "Local-VV (NoMargin)", enable_voltwatt=False, v0_pu=v0, brownfield_ref=bf, planning_margin_pu=0.0005))

                for r in strats:
                    rows.append({
                        "tariff": tmode, "feeder": fb.short_name, "v0_pu": v0,
                        "strategy": r["strategy"], "feasible": r["feasible"],
                        "pv_new_mw": r.get("pv_new_mw", float("nan")),
                        "bess_mwh": r.get("bess_total_mwh", float("nan")),
                        "n_ctrl_sites": r.get("n_ctrl_sites", 0),
                        "curt_pct": r.get("net_curt_pct", float("nan")),
                        "recond_km": r.get("recond_km", 0.0),
                        "n_recond_seg": r.get("n_recond_segments", 0),
                        "oltc_day_pu": r.get("oltc_day_pu", v0),
                        "oltc_night_pu": r.get("oltc_night_pu", v0),
                        "inc_inv_npv_mcny": r.get("inc_inv_npv_mcny", float("nan")),
                        "dso_loss_pv_mcny": r.get("dso_loss_pv_mcny", float("nan")),
                        "dso_tel_pv_mcny": r.get("dso_tel_pv_mcny", float("nan")),
                        "dso_recond_pv_mcny": r.get("dso_recond_pv_mcny", float("nan")),
                        "dso_npv_mcny": r.get("dso_npv_mcny", float("nan")),
                        "comb_notel_mcny": r.get("comb_inc_npv_notel_mcny", float("nan")),
                        "comb_inc_npv_mcny": r.get("comb_inc_npv_mcny", float("nan")),
                        "ac_min_v_pu": r.get("ac_min_v_pu", float("nan")),
                        "ac_max_v_pu": r.get("ac_max_v_pu", float("nan")),
                        "ac_max_load_pct": r.get("ac_max_load_pct", float("nan")),
                        "max_sub_rev_mw": r.get("max_sub_rev_mw", float("nan")),
                    })
                print(f"  [Block 2] {tmode:14s} | {fb.short_name:13s} | U0={v0:.2f} done", flush=True)

    df = pd.DataFrame(rows)
    if tariff_filter != "all":
        df.to_csv(f"{OUT_DIR}/tab3_baselines_u0_{tariff_filter}.csv", index=False)
        p_w, p_r = f"{OUT_DIR}/tab3_baselines_u0_wholesale.csv", f"{OUT_DIR}/tab3_baselines_u0_uniform_retail.csv"
        if os.path.exists(p_w) and os.path.exists(p_r):
            pd.concat([pd.read_csv(p_w), pd.read_csv(p_r)], ignore_index=True).to_csv(f"{OUT_DIR}/tab3_baselines_u0.csv", index=False)
            print("  Auto-merged tab3_baselines_u0.csv!", flush=True)
    else:
        df.to_csv(f"{OUT_DIR}/tab3_baselines_u0.csv", index=False)
    print(f"  Block 2 ({tariff_filter}) done ({len(df)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block3(tariff_filter: str = "all") -> None:
    print(f"\n================ BLOCK 3: DUAL POLICY, INVESTOR EQUILIBRIUM & 3-TIER TELEMETRY ({tariff_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    feeders = _build_all_feeders(1.02)

    pol_rows = []
    eq_rows = []
    tel_rows = []

    tmodes = ["wholesale", "uniform_retail"] if tariff_filter == "all" else [tariff_filter]
    for tmode in tmodes:
        for capex in [1.30, 0.80]:
            econ = V7EconConfig(bess_allin_cny_per_wh=capex, tariff_mode=tmode)
            for fb in feeders:
                N = fb.model.n_non_slack
                all_m, zero_m = np.ones(N, dtype=bool), np.zeros(N, dtype=bool)
                z = compute_rsc_zoning_v7(fb, du_coup_max_pu=DEFAULT_DUC_PU)
                bf = compute_brownfield_reference_v7(fb, econ)

                r_rig = solve_v7_strategy(fb, econ, "Rigid", zero_m, zero_m, brownfield_ref=bf)
                r_lvv = solve_autonomous_local_droop(fb, econ, "Local-VV", enable_voltwatt=False, brownfield_ref=bf)
                r_lvw = solve_autonomous_local_droop(fb, econ, "Local-VV+VW", enable_voltwatt=True, brownfield_ref=bf)
                r_oltc = solve_v7_strategy(fb, econ, "OLTC-2step", zero_m, zero_m, allow_oltc=True, brownfield_ref=bf)
                r_oltc_lvv = solve_autonomous_local_droop(fb, econ, "OLTC+Local-VV", enable_voltwatt=False, allow_oltc=True, brownfield_ref=bf)
                r_mu = solve_v7_strategy(fb, econ, "Mand-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf)
                r_mz = solve_v7_strategy(fb, econ, "Mand-Zonal", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), brownfield_ref=bf)
                r_zc = solve_v7_strategy(fb, econ, "Zonal-Ctrl", z.managed_mask, zero_m, brownfield_ref=bf)
                r_oz = solve_v7_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, brownfield_ref=bf)
                r_all = solve_v7_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf)
                z_ol = compute_rsc_zoning_v7(fb, du_coup_max_pu=DEFAULT_DUC_PU, v0_pu=r_oltc["oltc_day_pu"])
                r_ol_rsc = solve_v7_strategy(fb, econ, "OLTC+RSC-Zonal", z_ol.managed_mask, z_ol.managed_mask, allow_oltc=True, brownfield_ref=bf)

                bnd = compute_primal_projection_bound(fb, econ, r_all, z)
                reg_qp = r_all["qp_notel_npv_mcny"] - r_oz["qp_notel_npv_mcny"]
                assert reg_qp <= bnd["primal_upper_bound_mcny"] + 1e-4, f"Prop 1 failed on {fb.short_name} {tmode} {capex}!"

                for r in [r_rig, r_lvv, r_lvw, r_oltc, r_oltc_lvv, r_mu, r_mz, r_zc, r_oz, r_ol_rsc, r_all]:
                    pol_rows.append({
                        "tariff": tmode, "capex_cny_wh": capex, "feeder": fb.short_name,
                        "strategy": r["strategy"], "feasible": r["feasible"],
                        "pv_new_mw": r["pv_new_mw"], "bess_mwh": r["bess_total_mwh"],
                        "n_ctrl_sites": r["n_ctrl_sites"], "curt_pct": r["net_curt_pct"],
                        "inc_inv_npv_mcny": r["inc_inv_npv_mcny"],
                        "dso_loss_pv_mcny": r["dso_loss_pv_mcny"],
                        "dso_tel_pv_mcny": r["dso_tel_pv_mcny"],
                        "dso_npv_mcny": r["dso_npv_mcny"],
                        "comb_notel_mcny": r["comb_inc_npv_notel_mcny"],
                        "comb_inc_npv_mcny": r["comb_inc_npv_mcny"],
                        "ac_min_v_pu": r["ac_min_v_pu"], "ac_max_v_pu": r["ac_max_v_pu"],
                        "ac_max_load_pct": r["ac_max_load_pct"],
                        "regret_qp_mcny": reg_qp if r["strategy"] == "Opt-Zonal" else float("nan"),
                        "primal_upper_mcny": bnd["primal_upper_bound_mcny"] if r["strategy"] == "Opt-Zonal" else float("nan"),
                        "dual_proxy_mcny": bnd["dual_first_order_proxy_mcny"] if r["strategy"] == "Opt-Zonal" else float("nan"),
                        "closed_form_feas": bnd["closed_form_feasible"] if r["strategy"] == "Opt-Zonal" else None,
                    })

                # 3-Tier Telemetry Break-Even Thresholds
                tel_rows.append({
                    "tariff": tmode, "capex_cny_wh": capex, "feeder": fb.short_name,
                    "n_sites_optz": r_oz["n_ctrl_sites"], "n_sites_optall": r_all["n_ctrl_sites"],
                    "ctel_optz_vs_optall_kcny": compute_telemetry_breakeven(r_oz, r_all, econ),
                    "ctel_localvv_vs_optz_kcny": compute_telemetry_breakeven(r_lvv, r_oz, econ),
                    "ctel_localvvvw_vs_optz_kcny": compute_telemetry_breakeven(r_lvw, r_oz, econ),
                    "ctel_oltclvv_vs_oltcrsc_kcny": compute_telemetry_breakeven(r_oltc_lvv, r_ol_rsc, econ),
                    "ctel_mandz_vs_mandu_kcny": compute_telemetry_breakeven(r_mz, r_mu, econ),
                })

                # Investor Best-Response Equilibrium at 1.30 CNY/Wh (Self-Interested Investor vs Social Planner!)
                if abs(capex - 1.30) < 1e-6:
                    eq_list = [
                        ("Social-Opt-Zonal", r_oz),
                        ("Inv-NoMand (Uncoord)", solve_v7_strategy(fb, econ, "Inv-NoMand", z.managed_mask, z.managed_mask, brownfield_ref=bf, investor_only=True)),
                        ("Inv-MandU (40% Floor)", solve_v7_strategy(fb, econ, "Inv-MandU", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), mandate_is_floor=True, brownfield_ref=bf, investor_only=True)),
                        ("Inv-MandZ (40% Floor)", solve_v7_strategy(fb, econ, "Inv-MandZ", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), mandate_is_floor=True, brownfield_ref=bf, investor_only=True)),
                        ("Inv-Credit150 (Zonal)", solve_v7_strategy(fb, econ, "Inv-Credit150", z.managed_mask, z.managed_mask, brownfield_ref=bf, investor_only=True, bess_credit_cny_per_kwh=np.where(z.managed_mask, 150.0, 0.0))),
                        ("Inv-Credit300 (Zonal)", solve_v7_strategy(fb, econ, "Inv-Credit300", z.managed_mask, z.managed_mask, brownfield_ref=bf, investor_only=True, bess_credit_cny_per_kwh=np.where(z.managed_mask, 300.0, 0.0))),
                    ]
                    for label, rr in eq_list:
                        eq_rows.append({
                            "tariff": tmode, "feeder": fb.short_name, "regime": label,
                            "pv_new_mw": rr["pv_new_mw"], "bess_mwh": rr["bess_total_mwh"],
                            "n_ctrl_sites": rr["n_ctrl_sites"], "curt_pct": rr["net_curt_pct"],
                            "inc_inv_npv_mcny": rr["inc_inv_npv_mcny"],
                            "dso_loss_pv_mcny": rr["dso_loss_pv_mcny"],
                            "dso_credit_pv_mcny": rr["dso_credit_pv_mcny"],
                            "dso_tel_pv_mcny": rr["dso_tel_pv_mcny"],
                            "dso_npv_mcny": rr["dso_npv_mcny"],
                            "comb_inc_npv_mcny": rr["comb_inc_npv_mcny"],
                            "ac_min_v_pu": rr["ac_min_v_pu"], "ac_max_v_pu": rr["ac_max_v_pu"],
                        })
                print(f"  [Block 3] {tmode:14s} | capex={capex:.2f} | {fb.short_name:13s} done", flush=True)

    if tariff_filter != "all":
        pd.DataFrame(pol_rows).to_csv(f"{OUT_DIR}/tab4_policy_dual_{tariff_filter}.csv", index=False)
        pd.DataFrame(eq_rows).to_csv(f"{OUT_DIR}/tab4b_investor_equilibrium_{tariff_filter}.csv", index=False)
        pd.DataFrame(tel_rows).to_csv(f"{OUT_DIR}/tab4c_telemetry_breakeven_{tariff_filter}.csv", index=False)
        for base in ["tab4_policy_dual", "tab4b_investor_equilibrium", "tab4c_telemetry_breakeven"]:
            pw, pr = f"{OUT_DIR}/{base}_wholesale.csv", f"{OUT_DIR}/{base}_uniform_retail.csv"
            if os.path.exists(pw) and os.path.exists(pr):
                pd.concat([pd.read_csv(pw), pd.read_csv(pr)], ignore_index=True).to_csv(f"{OUT_DIR}/{base}.csv", index=False)
                print(f"  Auto-merged {base}.csv!", flush=True)
    else:
        pd.DataFrame(pol_rows).to_csv(f"{OUT_DIR}/tab4_policy_dual.csv", index=False)
        pd.DataFrame(eq_rows).to_csv(f"{OUT_DIR}/tab4b_investor_equilibrium.csv", index=False)
        pd.DataFrame(tel_rows).to_csv(f"{OUT_DIR}/tab4c_telemetry_breakeven.csv", index=False)
    print(f"  Block 3 ({tariff_filter}) done in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block5_stoch() -> None:
    print("\n================ BLOCK 5A: FIXED EXACT CVaR95 STOCHASTIC AUDIT ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    fb33 = build_feeder_ieee33(1.02)
    z33 = compute_rsc_zoning_v7(fb33, du_coup_max_pu=DEFAULT_DUC_PU)

    for tmode, fname in [("uniform_retail", "tab6_stochastic_retail.csv"), ("wholesale", "tab6b_stochastic_wholesale.csv")]:
        econ = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        bf = compute_brownfield_reference_v7(fb33, econ)
        r_oz = solve_v7_strategy(fb33, econ, "Opt-Zonal", z33.managed_mask, z33.managed_mask, brownfield_ref=bf)
        df_s = run_v7_stochastic_audit(fb33, econ, r_oz, z33.managed_mask, z33.managed_mask, n_traj=1000)
        df_s["feeder"] = fb33.short_name
        df_s["tariff"] = tmode
        df_s.to_csv(f"{OUT_DIR}/{fname}", index=False)
        print(f"  Saved {fname} ({len(df_s)} rows) | BESS={r_oz['bess_total_mwh']:.2f} MWh", flush=True)
    print(f"  Block 5A done in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block5_era5(tariff_filter: str = "all") -> None:
    print(f"\n================ BLOCK 5B: PAIRED 5-YEAR REAL MEASURED ERA5 ({tariff_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    wdf = pd.read_csv(f"{OUT_DIR}/era5_weather_2019_2023.csv")
    feeders = _build_all_feeders(1.02)
    raw_rows = []

    tmodes = ["wholesale", "uniform_retail"] if tariff_filter == "all" else [tariff_filter]
    for tmode in tmodes:
        econ = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        for fb in feeders:
            N = fb.model.n_non_slack
            all_m, zero_m = np.ones(N, dtype=bool), np.zeros(N, dtype=bool)
            cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
            z = compute_rsc_zoning_v7(fb, du_coup_max_pu=DEFAULT_DUC_PU)
            bf = compute_brownfield_reference_v7(fb, econ)

            plans = [
                ("Rigid", solve_v7_strategy(fb, econ, "Rigid", zero_m, zero_m, brownfield_ref=bf), zero_m, "rigid"),
                ("Local-VV", solve_autonomous_local_droop(fb, econ, "Local-VV", enable_voltwatt=False, brownfield_ref=bf), cand, "local_vv"),
                ("Local-VV+VW", solve_autonomous_local_droop(fb, econ, "Local-VV+VW", enable_voltwatt=True, brownfield_ref=bf), cand, "local_vv_vw"),
                ("OLTC-2step", solve_v7_strategy(fb, econ, "OLTC-2step", zero_m, zero_m, allow_oltc=True, brownfield_ref=bf), zero_m, "oltc"),
                ("Mand-Zonal", solve_v7_strategy(fb, econ, "Mand-Zonal", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), brownfield_ref=bf), z.managed_mask, "zonal_doe"),
                ("Opt-Zonal", solve_v7_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, brownfield_ref=bf), z.managed_mask, "zonal_doe"),
                ("Opt-All", solve_v7_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf), all_m, "zonal_doe"),
            ]

            for yr in [2019, 2020, 2021, 2022, 2023]:
                pv_cf, pl, ql, eflh = build_era5_year_inputs(fb, wdf, yr)
                bf_y = compute_brownfield_era5_year(fb, econ, pv_cf, pl, ql)
                for sname, res_p, fmask, cmode in plans:
                    ev = evaluate_strategy_era5_year(fb, econ, res_p, pv_cf, pl, ql, fmask, cmode, bf_y)
                    raw_rows.append({
                        "tariff": tmode, "feeder": fb.short_name, "year": yr, "eflh_h": eflh,
                        "strategy": sname, "plan_comb_mcny": res_p["comb_inc_npv_mcny"],
                        "pv_new_mw": res_p["pv_new_mw"], "bess_mwh": res_p["bess_total_mwh"],
                        "n_ctrl_sites": res_p["n_ctrl_sites"],
                        **ev,
                    })
            print(f"  [ERA5 5-yr] {tmode:14s} | {fb.short_name:13s} done", flush=True)

    df_part = pd.DataFrame(raw_rows)
    if tariff_filter != "all":
        df_part.to_csv(f"{OUT_DIR}/block5_era5_5yr_raw_{tariff_filter}.csv", index=False)
        p_w, p_r = f"{OUT_DIR}/block5_era5_5yr_raw_wholesale.csv", f"{OUT_DIR}/block5_era5_5yr_raw_uniform_retail.csv"
        if not (os.path.exists(p_w) and os.path.exists(p_r)):
            print(f"  Saved ERA5 partial {tariff_filter} ({len(df_part)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
            return
        df_raw = pd.concat([pd.read_csv(p_w), pd.read_csv(p_r)], ignore_index=True)
    else:
        df_raw = df_part
    df_raw.to_csv(f"{OUT_DIR}/block5_era5_5yr_raw.csv", index=False)

    sum_rows = []
    for (tmode, feeder, sname), grp in df_raw.groupby(["tariff", "feeder", "strategy"], sort=False):
        sum_rows.append({
            "tariff": tmode, "feeder": feeder, "strategy": sname,
            "plan_comb_mcny": float(grp["plan_comb_mcny"].iloc[0]),
            "mean_comb_mcny": float(grp["comb_npv_mcny"].mean()),
            "std_comb_mcny": float(grp["comb_npv_mcny"].std(ddof=1)),
            "min_comb_mcny": float(grp["comb_npv_mcny"].min()),
            "max_comb_mcny": float(grp["comb_npv_mcny"].max()),
            "mean_inv_mcny": float(grp["inc_inv_npv_mcny"].mean()),
            "mean_dso_mcny": float(grp["dso_npv_mcny"].mean()),
            "mean_open_viol_h": float(grp["open_viol_h"].mean()),
            "max_open_viol_h": int(grp["open_viol_h"].max()),
            "mean_cl_viol_h": float(grp["cl_viol_h"].mean()),
            "max_cl_viol_h": int(grp["cl_viol_h"].max()),
            "max_cl_v_pu": float(grp["cl_max_v_pu"].max()),
            "min_cl_v_pu": float(grp["cl_min_v_pu"].min()),
            "mean_q_mvarh": float(grp["ann_q_mvarh"].mean()),
            "mean_curt_pct": float(grp["curt_pct"].mean()),
            "mean_efc_yr": float(grp["efc_yr"].mean()),
        })
    pd.DataFrame(sum_rows).to_csv(f"{OUT_DIR}/tab7_era5_5yr_summary.csv", index=False)

    diff_rows = []
    pairs = [
        ("Opt-Zonal", "Opt-All"),
        ("Opt-Zonal", "Local-VV"),
        ("Opt-Zonal", "Local-VV+VW"),
        ("Opt-Zonal", "Mand-Zonal"),
        ("Opt-Zonal", "OLTC-2step"),
    ]
    for tmode in ["wholesale", "uniform_retail"]:
        for feeder in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
            sub = df_raw[(df_raw["tariff"] == tmode) & (df_raw["feeder"] == feeder)]
            piv = sub.pivot(index="year", columns="strategy", values="comb_npv_mcny")
            for a, b in pairs:
                diffs = (piv[a] - piv[b]).to_numpy(dtype=float)
                mu, lo, hi, cnt = paired_ci95(diffs)
                diff_rows.append({
                    "tariff": tmode, "feeder": feeder, "comparison": f"{a} - {b}",
                    "mean_diff_mcny": mu, "ci95_lo_mcny": lo, "ci95_hi_mcny": hi,
                    "wins_of_5": cnt,
                })
    df_diff = pd.DataFrame(diff_rows)
    df_diff.to_csv(f"{OUT_DIR}/tab7b_era5_paired_diffs.csv", index=False)
    print(f"  Saved merged ERA5 5-year tables ({len(df_raw)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block6_capex(feeder_filter: str = "all") -> None:
    print(f"\n================ BLOCK 6A: MULTI-TARIFF BESS CAPEX CROSSOVER ({feeder_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    builders = {"ieee33": build_feeder_ieee33, "ieee69": build_feeder_ieee69, "oberrhein": build_feeder_oberrhein108}
    fkeys = ["ieee33", "ieee69", "oberrhein"] if feeder_filter == "all" else [feeder_filter]
    cap_rows = []
    capex_grid = [0.50, 0.65, 0.80, 0.95, 1.10, 1.30, 1.50]
    for fk in fkeys:
        fb = builders[fk](1.02)
        N = fb.model.n_non_slack
        all_m = np.ones(N, dtype=bool)
        z = compute_rsc_zoning_v7(fb, du_coup_max_pu=DEFAULT_DUC_PU)
        tmodes = ["wholesale", "compressed_retail", "uniform_retail"] if fb.short_name == "IEEE-33" else ["wholesale", "uniform_retail"]
        for tmode in tmodes:
            for c_wh in capex_grid:
                econ = V7EconConfig(bess_allin_cny_per_wh=c_wh, tariff_mode=tmode)
                bf = compute_brownfield_reference_v7(fb, econ)
                r_oz = solve_v7_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, brownfield_ref=bf, return_arrays=False)
                r_all = solve_v7_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf, return_arrays=False)
                r_mz = solve_v7_strategy(fb, econ, "Mand-Zonal", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), brownfield_ref=bf, return_arrays=False)
                r_mu = solve_v7_strategy(fb, econ, "Mand-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf, return_arrays=False)
                cap_rows.append({
                    "feeder": fb.short_name, "tariff": tmode, "capex_cny_wh": c_wh,
                    "optz_bess_mwh": r_oz["bess_total_mwh"], "optall_bess_mwh": r_all["bess_total_mwh"],
                    "optz_comb_mcny": r_oz["comb_inc_npv_mcny"], "optall_comb_mcny": r_all["comb_inc_npv_mcny"],
                    "optz_minus_optall_mcny": r_oz["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"],
                    "mandz_comb_mcny": r_mz["comb_inc_npv_mcny"], "mandu_comb_mcny": r_mu["comb_inc_npv_mcny"],
                    "mandz_minus_mandu_mcny": r_mz["comb_inc_npv_mcny"] - r_mu["comb_inc_npv_mcny"],
                    "ctel_optz_vs_optall_kcny": compute_telemetry_breakeven(r_oz, r_all, econ),
                })
        print(f"  [Block 6A] {fb.short_name} capex sweep done ({time.perf_counter()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(cap_rows)
    if feeder_filter != "all":
        df.to_csv(f"{OUT_DIR}/block6_capex_{feeder_filter}.csv", index=False)
        parts = [f"{OUT_DIR}/block6_capex_{k}.csv" for k in ["ieee33", "ieee69", "oberrhein"]]
        if all(os.path.exists(p) for p in parts):
            pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).to_csv(f"{OUT_DIR}/block6_capex_multitariff.csv", index=False)
            print("  Auto-merged block6_capex_multitariff.csv!", flush=True)
    else:
        df.to_csv(f"{OUT_DIR}/block6_capex_multitariff.csv", index=False)


def run_block6_ofat() -> None:
    print("\n================ BLOCK 6B: OFAT SENSITIVITY (IEEE-33) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    fb33 = build_feeder_ieee33(1.02)
    z33 = compute_rsc_zoning_v7(fb33, du_coup_max_pu=DEFAULT_DUC_PU)
    all_m = np.ones(32, dtype=bool)
    ofat_specs = [
        ("Baseline", {}),
        ("Discount r=4%", {"discount_rate": 0.04}),
        ("Discount r=8%", {"discount_rate": 0.08}),
        ("PV Capex=2500", {"pv_capex_cny_per_kw": 2500.0}),
        ("PV Capex=4000", {"pv_capex_cny_per_kw": 4000.0}),
        ("Loss Cost=0.35", {"loss_cost_cny_per_kwh": 0.35}),
        ("Loss Cost=0.75", {"loss_cost_cny_per_kwh": 0.75}),
        ("Midday Export=0.15", {"midday_export_cny": 0.15}),
        ("Midday Export=0.35", {"midday_export_cny": 0.35}),
        ("Telemetry=0 kCNY", {"telemetry_capex_kcny_per_site": 0.0, "telemetry_om_kcny_per_site_yr": 0.0}),
        ("Telemetry=15 kCNY", {"telemetry_capex_kcny_per_site": 15.0, "telemetry_om_kcny_per_site_yr": 1.5}),
        ("Telemetry=50 kCNY", {"telemetry_capex_kcny_per_site": 50.0, "telemetry_om_kcny_per_site_yr": 5.0}),
        ("Telemetry=100 kCNY", {"telemetry_capex_kcny_per_site": 100.0, "telemetry_om_kcny_per_site_yr": 10.0}),
    ]
    ofat_rows = []
    for tmode in ["wholesale", "uniform_retail"]:
        for label, kw in ofat_specs:
            econ = V7EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode, **kw)
            bf = compute_brownfield_reference_v7(fb33, econ)
            r_oz = solve_v7_strategy(fb33, econ, "Opt-Zonal", z33.managed_mask, z33.managed_mask, brownfield_ref=bf, return_arrays=False)
            r_all = solve_v7_strategy(fb33, econ, "Opt-All", all_m, all_m, brownfield_ref=bf, return_arrays=False)
            r_lvv = solve_autonomous_local_droop(fb33, econ, "Local-VV", enable_voltwatt=False, brownfield_ref=bf)
            ofat_rows.append({
                "tariff": tmode, "case": label,
                "optz_comb_mcny": r_oz["comb_inc_npv_mcny"],
                "optall_comb_mcny": r_all["comb_inc_npv_mcny"],
                "localvv_comb_mcny": r_lvv["comb_inc_npv_mcny"],
                "optz_minus_optall_mcny": r_oz["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"],
                "optz_minus_localvv_mcny": r_oz["comb_inc_npv_mcny"] - r_lvv["comb_inc_npv_mcny"],
                "optz_bess_mwh": r_oz["bess_total_mwh"],
            })
    pd.DataFrame(ofat_rows).to_csv(f"{OUT_DIR}/block6_ofat_sensitivity.csv", index=False)
    print(f"  Saved block6_ofat_sensitivity.csv ({len(ofat_rows)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_merge_mc() -> None:
    import glob
    print("\n================ MERGING MONTE CARLO CHUNKS ================", flush=True)
    for tmode, n_tag in [("wholesale", "300"), ("uniform_retail", "150")]:
        dfs = []
        for fk in ["ieee33", "ieee69", "oberrhein"]:
            matches = sorted(glob.glob(f"{OUT_DIR}/mc_{tmode}_{fk}*.csv"))
            for p in matches:
                dfs.append(pd.read_csv(p))
        if not dfs:
            continue
        full = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["feeder", "tariff", "draw_id", "method"]).sort_values(["feeder", "draw_id", "method"]).reset_index(drop=True)
        full.to_csv(f"{OUT_DIR}/mc_{n_tag}_{tmode}_raw.csv", index=False)
        summ = summarize_mc_results(full)
        summ.to_csv(f"{OUT_DIR}/tab5_mc_{n_tag}_{tmode}_summary.csv", index=False)
        p1 = full.dropna(subset=["prop1_pass"])
        print(f"  [{tmode}] Merged {len(full)} rows | Prop1 pass = {int(p1['prop1_pass'].sum())}/{len(p1)} (violations={int((~p1['prop1_pass'].astype(bool)).sum())})", flush=True)
        print(summ[["feeder", "method", "n_draws", "contig_pct", "peel_active_pct", "med_exempt_pct", "med_regret_mcny", "med_regret_pct", "med_net_gain_mcny", "med_primal_upper_mcny", "prop1_pass_cnt"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--block1", action="store_true")
    ap.add_argument("--block1-oracle", action="store_true")
    ap.add_argument("--block1-reconfig", action="store_true")
    ap.add_argument("--block2", action="store_true")
    ap.add_argument("--block3", action="store_true")
    ap.add_argument("--block5-stoch", action="store_true")
    ap.add_argument("--block5-era5", action="store_true")
    ap.add_argument("--block6", action="store_true")
    ap.add_argument("--block6-capex", type=str, default="")
    ap.add_argument("--block6-ofat", action="store_true")
    ap.add_argument("--mc-feeder", type=str, default="")
    ap.add_argument("--tariff", type=str, default="all")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--draw-start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--merge-mc", action="store_true")
    args = ap.parse_args()

    if args.block1:
        run_block1()
    if args.block1_oracle:
        run_block1_oracle()
    if args.block1_reconfig:
        run_block1_reconfig()
    if args.block2:
        run_block2(tariff_filter=args.tariff)
    if args.block3:
        run_block3(tariff_filter=args.tariff)
    if args.mc_feeder:
        t_mc = "wholesale" if args.tariff == "all" else args.tariff
        suf = f"_s{args.draw_start}" if args.draw_start > 0 or args.draws < 100 else ""
        out_p = f"{OUT_DIR}/mc_{t_mc}_{args.mc_feeder}{suf}.csv"
        run_mc_feeder_chunk(args.mc_feeder, n_draws=args.draws, tariff_mode=t_mc, n_workers=args.workers, out_csv=out_p, draw_start=args.draw_start)
    if args.merge_mc:
        run_merge_mc()
    if args.block5_stoch:
        run_block5_stoch()
    if args.block5_era5:
        run_block5_era5(tariff_filter=args.tariff)
    if args.block6:
        run_block6_capex("all")
        run_block6_ofat()
    if args.block6_capex:
        run_block6_capex(args.block6_capex)
    if args.block6_ofat:
        run_block6_ofat()
