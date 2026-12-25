"""
Modular Master Experiment Runner for Elsevier SEGAN Manuscript.

All voltage tolerances, margins, and overshoots are strictly in milli-per-unit (1 mp.u. = 1e-3 p.u.).
All 5-day planning profiles are calibrated strictly on ERA5 training years 2019-2020, leaving
2021-2023 as a strictly out-of-sample holdout set.

Modular CLI blocks:
  python src/run_all.py --block1
  python src/run_all.py --block1-oracle
  python src/run_all.py --block1-reconfig
  python src/run_all.py --block2 --tariff wholesale|uniform_retail|all
  python src/run_all.py --block3 --tariff wholesale|uniform_retail|all
  python src/run_all.py --mc-feeder ieee33|ieee69|oberrhein --tariff wholesale|uniform_retail --draws 100
  python src/run_all.py --merge-mc
  python src/run_all.py --mc-pareto
  python src/run_all.py --block5-stoch
  python src/run_all.py --block5-era5 --tariff wholesale|uniform_retail|all
  python src/run_all.py --block5-era5-lowcapex
  python src/run_all.py --block6-capex ieee33|ieee69|oberrhein|all
  python src/run_all.py --block6-ofat
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import os
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from feeders import FeederBenchmark
from era5_calibration import (
    ERA5_CSV,
    build_calibrated_feeder,
    load_era5_year_profiles,
)
from zoning import (
    compute_rsc_zoning,
    compute_uprosp_threshold_zoning,
    compute_kmeans_uprosp_zoning,
    compute_modularity_uprosp_zoning,
    compute_spectral_uprosp_zoning,
    compute_ubase_threshold_zoning,
    enumerate_root_connected_candidate_partitions,
    build_oberrhein_reconfig_suite,
)
from planning import (
    EconConfig,
    make_eu_eur_config,
    compute_brownfield_reference,
    solve_planning_strategy,
    compute_primal_projection_bound,
    solve_autonomous_local_droop,
    solve_greedy_mincost_reconductoring,
    solve_rsc_t1floor_plus_doe,
    compute_telemetry_breakeven,
)
from montecarlo import (
    run_mc_feeder_chunk,
    summarize_mc_results,
    run_mc_peeling_pareto,
)
from stochastic_and_era5 import (
    run_stochastic_audit,
    compute_brownfield_era5_year,
    evaluate_strategy_era5_year,
    paired_ci95,
)

OUT_DIR = "results"
DEFAULT_DUC_PU = 0.004  # 4 mp.u. coupling cap (50.6 V at 12.66 kV; 80.0 V at 20 kV)
FEEDER_NAMES = ("IEEE-33", "IEEE-69", "Oberrhein-108")
SITE_KEY_MAP = {"IEEE-33": "jiangsu_cn", "IEEE-69": "jiangsu_cn", "Oberrhein-108": "oberrhein_de"}


def _build_all_feeders(v0_pu: float = 1.02) -> List[FeederBenchmark]:
    return [build_calibrated_feeder(name, v0_pu=v0_pu) for name in FEEDER_NAMES]


_ORACLE_CACHE: Dict[str, Tuple] = {}


def _solve_oracle_partition_worker(args: Tuple) -> Dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    idx, green_mask, tariff_mode = args
    if tariff_mode not in _ORACLE_CACHE:
        fb0 = build_calibrated_feeder("IEEE-33", v0_pu=1.02)
        econ0 = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tariff_mode)
        bf0 = compute_brownfield_reference(fb0, econ0)
        _ORACLE_CACHE[tariff_mode] = (fb0, econ0, bf0)
    fb, econ, bf = _ORACLE_CACHE[tariff_mode]
    m_mask = ~green_mask
    cand_m = fb.target_pv_mw > fb.base_pv_mw + 1e-6
    r = solve_planning_strategy(fb, econ, f"Oracle-{idx}", m_mask, m_mask, brownfield_ref=bf, return_arrays=False)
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
    print("\n================ BLOCK 1: FEEDERS, 90-CELL RSC ABLATION & AC LINEARIZATION AUDIT ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    feeders = _build_all_feeders(1.02)

    tab2_rows = []
    bus_rows = []
    for fb in feeders:
        N = fb.model.n_non_slack
        cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
        w_t = np.repeat(fb.day_weights, 24)
        eflh = float(np.sum(w_t * fb.pv_profile_pu))

        z4 = compute_rsc_zoning(fb, du_coup_max_pu=0.004, enable_peeling=True)
        z8 = compute_rsc_zoning(fb, du_coup_max_pu=0.008, enable_peeling=True)
        zn = compute_rsc_zoning(fb, enable_peeling=False)

        ew = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode="wholesale")
        er = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode="uniform_retail")
        bfw = compute_brownfield_reference(fb, ew)
        bfr = compute_brownfield_reference(fb, er)
        rw = solve_planning_strategy(fb, ew, "Opt-Zonal", z4.managed_mask, z4.managed_mask, brownfield_ref=bfw)
        rr = solve_planning_strategy(fb, er, "Opt-Zonal", z4.managed_mask, z4.managed_mask, brownfield_ref=bfr)

        tab2_rows.append({
            "feeder": fb.short_name, "vn_kv": fb.vn_kv, "n_buses": N + 1, "n_branches": N,
            "total_km": float(np.sum(fb.branch_length_km)),
            "peak_load_mw": float(np.sum(fb.p_peak_mw)),
            "sub_s_max_mva": fb.sub_s_max_mva,
            "v_band": f"[{fb.v_min_pu:.2f}, {fb.v_max_pu:.2f}]",
            "plan_eflh_h": eflh,
            "n_exist_pv_buses": int(np.sum(fb.base_pv_mw > 1e-6)),
            "exist_pv_mw": float(np.sum(fb.base_pv_mw)),
            "n_cand_sites": int(np.sum(cand)),
            "pending_pv_mw": float(np.sum(np.maximum(fb.target_pv_mw - fb.base_pv_mw, 0.0))),
            "n_crit_hours": z4.n_crit_hours,
            "rsc4_green_buses": int(np.sum(z4.green_mask)),
            "rsc4_green_sites": int(np.sum(z4.green_mask & cand)),
            "rsc4_managed_sites": int(np.sum(z4.managed_mask & cand)),
            "rsc4_peeled": z4.n_peeled_for_coupling,
            "rsc4_coup_mpu": z4.max_interzone_coupling_pu * 1000.0,
            "rsc4_ac_lin_err_mpu": z4.ac_lin_err_pu * 1000.0,
            "rsc4_th_br": z4.n_thermal_branches,
            "rsc4_cutset_k": len(z4.cutset_roots),
            "rsc8_green_sites": int(np.sum(z8.green_mask & cand)),
            "rsc8_coup_mpu": z8.max_interzone_coupling_pu * 1000.0,
            "rsc8_ac_lin_err_mpu": z8.ac_lin_err_pu * 1000.0,
            "nopeel_coup_mpu": zn.max_interzone_coupling_pu * 1000.0,
            "zoning_only_ms": z4.zoning_only_ms,
            "ac_pf_plus_zoning_ms": z4.ac_pf_plus_zoning_ms,
            "qp_solve_ms_w": rw["solve_ms"],
            "qp_solve_ms_r": rr["solve_ms"],
            "total_pipeline_ms_w": z4.ac_pf_plus_zoning_ms + rw["solve_ms"],
            "max_bess_simul_mw_r": rr["max_bess_simul_mw"],
            "max_grid_simul_mw_r": rr["max_grid_simul_mw"],
        })

        r_diag = np.diag(fb.model.R)
        for j in range(N):
            bus_rows.append({
                "feeder": fb.short_name, "idx": j, "bus_id": int(fb.model.bus_order[j]),
                "r_ii_pu": float(r_diag[j]), "p_peak_mw": float(fb.p_peak_mw[j]),
                "u_base_pu": float(z4.u_base_max[j]), "u_prosp_pu": float(z4.u_prosp[j]),
                "u_prosp_vv_pu": float(z4.u_prosp_vv[j]), "ld_prosp_pct": float(z4.ld_prosp_pct[j]),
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

    # 1B. Full 90-cell RSC Parameter & Peeling Ablation Grid (3 feeders x 2 tariffs x 3 margins x 5 caps)
    grid_rows = []
    for tmode in ["wholesale", "uniform_retail"]:
        econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        for fb in feeders:
            N = fb.model.n_non_slack
            cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
            all_m = np.ones(N, dtype=bool)
            bf = compute_brownfield_reference(fb, econ)
            r_all = solve_planning_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf)
            cache: Dict[bytes, Dict] = {(all_m & cand).tobytes(): r_all}
            bnd_cache: Dict[bytes, Dict] = {}

            for dum_mpu in [5, 10, 15]:
                for duc_mpu in [2, 4, 6, 8, 999]:
                    en_peel = (duc_mpu < 900)
                    zp = compute_rsc_zoning(
                        fb, du_margin_pu=dum_mpu / 1000.0,
                        du_coup_max_pu=(duc_mpu / 1000.0 if en_peel else 1.0),
                        enable_peeling=en_peel,
                    )
                    mkey = (zp.managed_mask & cand).tobytes()
                    if mkey not in cache:
                        cache[mkey] = solve_planning_strategy(fb, econ, "RSC-Grid", zp.managed_mask, zp.managed_mask, brownfield_ref=bf, return_arrays=False)
                    rz = cache[mkey]
                    gkey = zp.green_mask.tobytes()
                    if gkey not in bnd_cache:
                        bnd_cache[gkey] = compute_primal_projection_bound(fb, econ, r_all, zp)
                    bnd = bnd_cache[gkey]
                    reg_notel = r_all["comb_inc_npv_notel_mcny"] - rz["comb_inc_npv_notel_mcny"]
                    reg_qp = r_all["qp_notel_npv_mcny"] - rz["qp_notel_npv_mcny"]
                    up = bnd["primal_upper_bound_mcny"]
                    grid_rows.append({
                        "tariff": tmode, "feeder": fb.short_name,
                        "du_m_mpu": dum_mpu, "du_c_mpu": "inf (NoPeel)" if not en_peel else str(duc_mpu),
                        "enable_peeling": en_peel,
                        "g_buses": int(np.sum(zp.green_mask)),
                        "g_sites": int(np.sum(zp.green_mask & cand)),
                        "m_sites": int(np.sum(zp.managed_mask & cand)),
                        "n_peeled": zp.n_peeled_for_coupling,
                        "max_coup_mpu": zp.max_interzone_coupling_pu * 1000.0,
                        "ac_lin_err_mpu": zp.ac_lin_err_pu * 1000.0,
                        "regret_notel_mcny": reg_notel,
                        "regret_pct": 100.0 * reg_notel / max(abs(r_all["comb_inc_npv_notel_mcny"]), 1e-6),
                        "net_gain_mcny": rz["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"],
                        "regret_qp_mcny": reg_qp,
                        "ac_qp_gap_mcny": abs(reg_notel - reg_qp),
                        "primal_upper_mcny": up,
                        "tightness_ratio": (up / reg_qp) if reg_qp > 1e-3 else float("nan"),
                        "prop1_pass": bool(reg_qp <= up + 1e-4),
                        "closed_form_feas": bnd["closed_form_feasible"],
                    })
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(f"{OUT_DIR}/block1_rsc_ablation_grid.csv", index=False)
    print(f"  Saved block1_rsc_ablation_grid.csv ({len(df_grid)} cells, CF-feas={int(df_grid['closed_form_feas'].sum())}/{len(df_grid)}) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block1_oracle(n_workers: int = 4) -> None:
    print("\n================ BLOCK 1C: EXACT 174-STATE IEEE-33 CONTIGUOUS ORACLE ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    fb33 = build_calibrated_feeder("IEEE-33", v0_pu=1.02)
    parts = enumerate_root_connected_candidate_partitions(fb33)
    ora_csv = f"{OUT_DIR}/block1_ieee33_exact_oracle.csv"
    ora_rows = []
    done_keys = set()
    if os.path.exists(ora_csv) and os.path.getsize(ora_csv) > 10:
        prev = pd.read_csv(ora_csv)
        ora_rows = prev.to_dict("records")
        done_keys = set((int(r["partition_id"]), str(r["tariff"])) for r in ora_rows)
        print(f"  Resuming Exact Oracle from {len(done_keys)} saved rows", flush=True)

    ora_tasks = [(idx, gm, tmode) for tmode in ["wholesale", "uniform_retail"] for idx, (_, gm) in enumerate(parts) if (idx, tmode) not in done_keys]
    print(f"  Running Exact IEEE-33 Contiguous Oracle ({len(ora_tasks)} remaining / {2*len(parts)} total, workers={n_workers})...", flush=True)

    if ora_tasks:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_solve_oracle_partition_worker, t) for t in ora_tasks]
            done = 0
            for fut in as_completed(futs):
                ora_rows.append(fut.result())
                done += 1
                if done % 40 == 0 or done == len(ora_tasks):
                    pd.DataFrame(ora_rows).sort_values(["tariff", "comb_inc_npv_mcny"], ascending=[True, False]).to_csv(ora_csv, index=False)
                    print(f"    [Oracle] {done}/{len(ora_tasks)} solved ({time.perf_counter()-t0:.1f}s)", flush=True)
    df_ora = pd.DataFrame(ora_rows).sort_values(["tariff", "comb_inc_npv_mcny"], ascending=[True, False]).reset_index(drop=True)
    df_ora.to_csv(ora_csv, index=False)

    comp_rows = []
    cand33 = fb33.target_pv_mw > fb33.base_pv_mw + 1e-6
    heur_parts = [
        ("RSC-4mp.u.", compute_rsc_zoning(fb33, du_coup_max_pu=0.004, enable_peeling=True)),
        ("RSC-8mp.u.", compute_rsc_zoning(fb33, du_coup_max_pu=0.008, enable_peeling=True)),
        ("RSC-NoPeel", compute_rsc_zoning(fb33, enable_peeling=False)),
        ("Uprosp-Thresh", compute_uprosp_threshold_zoning(fb33)),
        ("kMeans-Uprosp", compute_kmeans_uprosp_zoning(fb33, k=3)),
        ("Modularity-Uprosp", compute_modularity_uprosp_zoning(fb33)),
        ("Spectral-Uprosp", compute_spectral_uprosp_zoning(fb33, k=4)),
        ("Ubase-Blind", compute_ubase_threshold_zoning(fb33)),
    ]
    for tmode in ["wholesale", "uniform_retail"]:
        sub_o = df_ora[df_ora["tariff"] == tmode]
        best_o = sub_o.iloc[0]
        econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        bf = compute_brownfield_reference(fb33, econ)
        r_all = solve_planning_strategy(fb33, econ, "Opt-All", np.ones(32, dtype=bool), np.ones(32, dtype=bool), brownfield_ref=bf)

        comp_rows.append({
            "tariff": tmode, "method": "Exact-Oracle (174 states)",
            "g_sites": int(best_o["n_green_sites"]), "m_sites": int(best_o["n_managed_sites"]),
            "is_contiguous": True, "comb_inc_npv_mcny": float(best_o["comb_inc_npv_mcny"]),
            "gap_to_oracle_mcny": 0.0, "rank_among_174": 1,
            "net_gain_vs_all_mcny": float(best_o["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"]),
        })
        for nm, zp in heur_parts:
            rz = solve_planning_strategy(fb33, econ, nm, zp.managed_mask, zp.managed_mask, brownfield_ref=bf, return_arrays=False)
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
    print("\n================ BLOCK 1D: OBERRHEIN SWITCHING RECONFIGURATION (4 mp.u. & 8 mp.u.) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    rec_suite = build_oberrhein_reconfig_suite(1.02)
    base_fb, base_map = rec_suite["Base"]

    rec_rows = []
    solve_cache: Dict[Tuple, Dict] = {}
    for tmode in ["wholesale", "uniform_retail"]:
        econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        for cfg_name, (fbr, mpr) in rec_suite.items():
            N = fbr.model.n_non_slack
            cand = fbr.target_pv_mw > fbr.base_pv_mw + 1e-6
            bf = compute_brownfield_reference(fbr, econ)
            r_all = solve_planning_strategy(fbr, econ, "Opt-All", np.ones(N, dtype=bool), np.ones(N, dtype=bool), brownfield_ref=bf, return_arrays=False)
            for duc_mpu in [4, 8]:
                z_base = compute_rsc_zoning(base_fb, du_coup_max_pu=duc_mpu / 1000.0)
                base_g_orig = {o for o, j in base_map.items() if z_base.green_mask[j]}
                zr = compute_rsc_zoning(fbr, du_coup_max_pu=duc_mpu / 1000.0)
                g_orig = {o for o, j in mpr.items() if zr.green_mask[j]}
                jacc = len(base_g_orig & g_orig) / max(len(base_g_orig | g_orig), 1)
                changed = len(base_g_orig ^ g_orig)

                static_g = np.zeros(N, dtype=bool)
                for orig, j in mpr.items():
                    if orig in base_g_orig:
                        static_g[j] = True
                k_re = (tmode, cfg_name, (zr.managed_mask & cand).tobytes())
                if k_re not in solve_cache:
                    solve_cache[k_re] = solve_planning_strategy(fbr, econ, "RSC-ReExec", zr.managed_mask, zr.managed_mask, brownfield_ref=bf, return_arrays=False)
                r_reexec = solve_cache[k_re]
                k_st = (tmode, cfg_name, ((~static_g) & cand).tobytes())
                if k_st not in solve_cache:
                    solve_cache[k_st] = solve_planning_strategy(fbr, econ, "RSC-StaticBase", ~static_g, ~static_g, brownfield_ref=bf, return_arrays=False)
                r_static = solve_cache[k_st]
                rec_rows.append({
                    "du_c_mpu": duc_mpu, "tariff": tmode, "config": cfg_name, "topology_desc": fbr.name,
                    "g_buses_reexec": int(np.sum(zr.green_mask)),
                    "g_sites_reexec": int(np.sum(zr.green_mask & cand)),
                    "jaccard_vs_base": jacc, "changed_buses": changed,
                    "reexec_coup_mpu": zr.max_interzone_coupling_pu * 1000.0,
                    "opt_all_comb_mcny": r_all["comb_inc_npv_mcny"],
                    "reexec_comb_mcny": r_reexec["comb_inc_npv_mcny"],
                    "reexec_regret_notel_mcny": r_all["comb_inc_npv_notel_mcny"] - r_reexec["comb_inc_npv_notel_mcny"],
                    "static_feasible": r_static["feasible"],
                    "static_comb_mcny": r_static.get("comb_inc_npv_mcny", float("nan")),
                    "static_regret_notel_mcny": r_all["comb_inc_npv_notel_mcny"] - r_static.get("comb_inc_npv_notel_mcny", float("nan")),
                    "static_ac_max_v_pu": r_static.get("ac_max_v_pu", float("nan")),
                })
    df_rec = pd.DataFrame(rec_rows).sort_values(["du_c_mpu", "tariff", "config"]).reset_index(drop=True)
    df_rec.to_csv(f"{OUT_DIR}/block1_oberrhein_reconfig.csv", index=False)
    print(df_rec[["du_c_mpu", "tariff", "config", "g_buses_reexec", "jaccard_vs_base", "changed_buses", "reexec_regret_notel_mcny", "static_regret_notel_mcny"]].to_string(index=False), flush=True)
    print(f"  Saved block1_oberrhein_reconfig.csv ({len(df_rec)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block2(tariff_filter: str = "all", feeder_filter: str = "all") -> None:
    print(f"\n================ BLOCK 2: 3-TIER BASELINES, RECOND CURVE, NEW-ONLY & EUR ({tariff_filter}, {feeder_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    rows = []
    recond_curve_rows = []
    newonly_rows = []

    key_map = {"ieee33": "IEEE-33", "ieee69": "IEEE-69", "oberrhein": "Oberrhein-108"}
    fnames = list(FEEDER_NAMES) if feeder_filter == "all" else ([key_map[feeder_filter]] if feeder_filter in key_map else [])
    tmodes = ["wholesale", "uniform_retail"] if tariff_filter == "all" else [tariff_filter]

    for tmode in tmodes:
        econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        for fname in fnames:
            for v0 in [1.00, 1.01, 1.02, 1.03]:
                fb = build_calibrated_feeder(fname, v0_pu=v0)
                N = fb.model.n_non_slack
                all_m, zero_m = np.ones(N, dtype=bool), np.zeros(N, dtype=bool)
                cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
                z = compute_rsc_zoning(fb, du_coup_max_pu=DEFAULT_DUC_PU, v0_pu=v0)
                bf = compute_brownfield_reference(fb, econ, v0_pu=v0)

                strats = [
                    solve_planning_strategy(fb, econ, "Rigid", zero_m, zero_m, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_planning_strategy(fb, econ, "OLTC-2step", zero_m, zero_m, allow_oltc=True, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_planning_strategy(fb, econ, "Fixed-PF95", all_m, zero_m, fixed_pf_absorbing=0.95, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_planning_strategy(fb, econ, "VoltWatt-Only", all_m, zero_m, volt_watt_only=True, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_autonomous_local_droop(fb, econ, "Local-VV", enable_voltwatt=False, v0_pu=v0, brownfield_ref=bf),
                    solve_autonomous_local_droop(fb, econ, "Local-VV+VW", enable_voltwatt=True, v0_pu=v0, brownfield_ref=bf),
                    solve_autonomous_local_droop(fb, econ, "RSC-T0+T1", enable_voltwatt=True, v0_pu=v0, brownfield_ref=bf, flex_mask=z.managed_mask),
                    solve_autonomous_local_droop(fb, econ, "OLTC+Local-VV", enable_voltwatt=False, allow_oltc=True, v0_pu=v0, brownfield_ref=bf),
                    solve_planning_strategy(fb, econ, "Zonal-Ctrl", z.managed_mask, zero_m, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_planning_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                    solve_rsc_t1floor_plus_doe(fb, econ, z, v0_pu=v0, brownfield_ref=bf),
                    solve_planning_strategy(fb, econ, "Opt-All", all_m, all_m, v0_pu=v0, brownfield_ref=bf, return_arrays=False),
                ]
                r_oltc = strats[1]
                if r_oltc["feasible"]:
                    z_ol = compute_rsc_zoning(fb, du_coup_max_pu=DEFAULT_DUC_PU, v0_pu=r_oltc["oltc_day_pu"])
                    r_ol_rsc = solve_planning_strategy(fb, econ, "OLTC+RSC-Zonal", z_ol.managed_mask, z_ol.managed_mask, allow_oltc=True, v0_pu=v0, brownfield_ref=bf, return_arrays=False)
                    r_ol_rsc["oltc_rsc_g_sites"] = int(np.sum(z_ol.green_mask & cand))
                    strats.append(r_ol_rsc)

                if abs(v0 - 1.02) < 1e-6:
                    r_rec = solve_greedy_mincost_reconductoring(fb, econ, v0_pu=v0, brownfield_ref=bf, return_curve=True)
                    recond_curve_rows.extend(r_rec.get("recond_curve", []))
                    strats.append(r_rec)
                    strats.append(solve_autonomous_local_droop(fb, econ, "Local-VV (NoMargin)", enable_voltwatt=False, v0_pu=v0, brownfield_ref=bf, planning_margin_pu=0.0005))

                    r_oz_pcc = strats[9]
                    r_oz_new = solve_planning_strategy(fb, econ, "Opt-Zonal-NewOnly", z.managed_mask, z.managed_mask, v0_pu=v0, brownfield_ref=bf, return_arrays=False, new_pv_only_ctrl=True)
                    r_all_new = solve_planning_strategy(fb, econ, "Opt-All-NewOnly", all_m, all_m, v0_pu=v0, brownfield_ref=bf, return_arrays=False, new_pv_only_ctrl=True)
                    newonly_rows.append({
                        "tariff": tmode, "feeder": fb.short_name,
                        "optz_pcc_pv_mw": r_oz_pcc["pv_new_mw"], "optz_pcc_bess_mwh": r_oz_pcc["bess_total_mwh"],
                        "optz_pcc_comb_mcny": r_oz_pcc["comb_inc_npv_mcny"],
                        "optz_new_pv_mw": r_oz_new["pv_new_mw"], "optz_new_bess_mwh": r_oz_new["bess_total_mwh"],
                        "optz_new_comb_mcny": r_oz_new["comb_inc_npv_mcny"],
                        "delta_comb_mcny": r_oz_new["comb_inc_npv_mcny"] - r_oz_pcc["comb_inc_npv_mcny"],
                        "optall_new_comb_mcny": r_all_new["comb_inc_npv_mcny"],
                        "net_gain_newonly_mcny": r_oz_new["comb_inc_npv_mcny"] - r_all_new["comb_inc_npv_mcny"],
                    })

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
                        "max_sub_rev_mw": r.get("ac_max_sub_rev_mw", float("nan")),
                        "max_bess_simul_mw": r.get("max_bess_simul_mw", 0.0),
                        "max_grid_simul_mw": r.get("max_grid_simul_mw", 0.0),
                    })
                print(f"  [Block 2] {tmode:14s} | {fb.short_name:13s} | U0={v0:.2f} done", flush=True)

    # German EUR sensitivity on Oberrhein-108
    if feeder_filter in ("all", "eur"):
        fb_ob = build_calibrated_feeder("Oberrhein-108", v0_pu=1.02)
        N_ob = fb_ob.model.n_non_slack
        all_ob, zero_ob = np.ones(N_ob, dtype=bool), np.zeros(N_ob, dtype=bool)
        z_ob = compute_rsc_zoning(fb_ob, du_coup_max_pu=DEFAULT_DUC_PU)
        eur_rows = []
        for eu_mode in ("eu_wholesale_eur", "eu_retail_eur"):
            for bess_eur in (0.30, 0.18):
                econ_eu = make_eu_eur_config(tariff_mode=eu_mode, bess_eur_per_wh=bess_eur)
                bf_eu = compute_brownfield_reference(fb_ob, econ_eu)
                eu_strats = [
                    solve_planning_strategy(fb_ob, econ_eu, "Rigid", zero_ob, zero_ob, brownfield_ref=bf_eu, return_arrays=False),
                    solve_autonomous_local_droop(fb_ob, econ_eu, "Local-VV+VW", enable_voltwatt=True, brownfield_ref=bf_eu),
                    solve_autonomous_local_droop(fb_ob, econ_eu, "RSC-T0+T1", enable_voltwatt=True, brownfield_ref=bf_eu, flex_mask=z_ob.managed_mask),
                    solve_planning_strategy(fb_ob, econ_eu, "Mand-Uniform", all_ob, all_ob, mandate_new_ratio=np.full(N_ob, 0.40), brownfield_ref=bf_eu, return_arrays=False),
                    solve_planning_strategy(fb_ob, econ_eu, "Mand-Zonal", z_ob.managed_mask, z_ob.managed_mask, mandate_new_ratio=np.where(z_ob.managed_mask, 0.40, 0.0), brownfield_ref=bf_eu, return_arrays=False),
                    solve_planning_strategy(fb_ob, econ_eu, "Opt-Zonal", z_ob.managed_mask, z_ob.managed_mask, brownfield_ref=bf_eu, return_arrays=False),
                    solve_planning_strategy(fb_ob, econ_eu, "Opt-All", all_ob, all_ob, brownfield_ref=bf_eu, return_arrays=False),
                ]
                for r in eu_strats:
                    eur_rows.append({
                        "tariff_eu": eu_mode, "bess_eur_wh": bess_eur, "strategy": r["strategy"],
                        "pv_new_mw": r["pv_new_mw"], "bess_mwh": r["bess_total_mwh"],
                        "n_ctrl_sites": r["n_ctrl_sites"], "curt_pct": r["net_curt_pct"],
                        "inv_npv_meur": r["inc_inv_npv_mcny"], "dso_npv_meur": r["dso_npv_mcny"],
                        "comb_npv_meur": r["comb_inc_npv_mcny"],
                        "ac_max_v_pu": r["ac_max_v_pu"],
                    })
        pd.DataFrame(eur_rows).to_csv(f"{OUT_DIR}/block2_oberrhein_eur.csv", index=False)
        print(f"  Saved block2_oberrhein_eur.csv ({len(eur_rows)} rows)", flush=True)

    if rows:
        df = pd.DataFrame(rows)
        suf = f"_{feeder_filter}_{tariff_filter}" if (feeder_filter != "all" or tariff_filter != "all") else ""
        if suf:
            df.to_csv(f"{OUT_DIR}/tab3_baselines_u0{suf}.csv", index=False)
            pd.DataFrame(recond_curve_rows).to_csv(f"{OUT_DIR}/block2_recond_curve{suf}.csv", index=False)
            pd.DataFrame(newonly_rows).to_csv(f"{OUT_DIR}/block2_newonly_sensitivity{suf}.csv", index=False)
            for base in ["tab3_baselines_u0", "block2_recond_curve", "block2_newonly_sensitivity"]:
                parts = sorted(glob.glob(f"{OUT_DIR}/{base}_*.csv"))
                if parts:
                    m_df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
                    dedup_cols = [c for c in ["tariff", "feeder", "v0_pu", "strategy", "k_seg"] if c in m_df.columns]
                    if dedup_cols:
                        m_df = m_df.drop_duplicates(subset=dedup_cols, keep="last")
                    m_df.to_csv(f"{OUT_DIR}/{base}.csv", index=False)
        else:
            df.to_csv(f"{OUT_DIR}/tab3_baselines_u0.csv", index=False)
            pd.DataFrame(recond_curve_rows).to_csv(f"{OUT_DIR}/block2_recond_curve.csv", index=False)
            pd.DataFrame(newonly_rows).to_csv(f"{OUT_DIR}/block2_newonly_sensitivity.csv", index=False)
    print(f"  Block 2 ({tariff_filter}, {feeder_filter}) done ({len(rows)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block3(tariff_filter: str = "all") -> None:
    print(f"\n================ BLOCK 3: DUAL POLICY, VGNE EQUILIBRIUM & 3-TIER TELEMETRY ({tariff_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    feeders = _build_all_feeders(1.02)

    pol_rows, eq_rows, tel_rows = [], [], []
    tmodes = ["wholesale", "uniform_retail"] if tariff_filter == "all" else [tariff_filter]

    for tmode in tmodes:
        for capex in [1.30, 0.80]:
            econ = EconConfig(bess_allin_cny_per_wh=capex, tariff_mode=tmode)
            for fb in feeders:
                N = fb.model.n_non_slack
                all_m, zero_m = np.ones(N, dtype=bool), np.zeros(N, dtype=bool)
                z = compute_rsc_zoning(fb, du_coup_max_pu=DEFAULT_DUC_PU)
                bf = compute_brownfield_reference(fb, econ)

                r_rig = solve_planning_strategy(fb, econ, "Rigid", zero_m, zero_m, brownfield_ref=bf)
                r_lvv = solve_autonomous_local_droop(fb, econ, "Local-VV", enable_voltwatt=False, brownfield_ref=bf)
                r_lvw = solve_autonomous_local_droop(fb, econ, "Local-VV+VW", enable_voltwatt=True, brownfield_ref=bf)
                r_t01 = solve_autonomous_local_droop(fb, econ, "RSC-T0+T1", enable_voltwatt=True, brownfield_ref=bf, flex_mask=z.managed_mask)
                r_oltc = solve_planning_strategy(fb, econ, "OLTC-2step", zero_m, zero_m, allow_oltc=True, brownfield_ref=bf)
                r_oltc_lvv = solve_autonomous_local_droop(fb, econ, "OLTC+Local-VV", enable_voltwatt=False, allow_oltc=True, brownfield_ref=bf)
                r_mu = solve_planning_strategy(fb, econ, "Mand-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf)
                r_mz = solve_planning_strategy(fb, econ, "Mand-Zonal", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), brownfield_ref=bf)
                r_zc = solve_planning_strategy(fb, econ, "Zonal-Ctrl", z.managed_mask, zero_m, brownfield_ref=bf)
                r_oz = solve_planning_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, brownfield_ref=bf)
                r_t1f = solve_rsc_t1floor_plus_doe(fb, econ, z, brownfield_ref=bf)
                r_all = solve_planning_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf)
                z_ol = compute_rsc_zoning(fb, du_coup_max_pu=DEFAULT_DUC_PU, v0_pu=r_oltc["oltc_day_pu"])
                r_ol_rsc = solve_planning_strategy(fb, econ, "OLTC+RSC-Zonal", z_ol.managed_mask, z_ol.managed_mask, allow_oltc=True, brownfield_ref=bf)

                bnd = compute_primal_projection_bound(fb, econ, r_all, z)
                reg_qp = r_all["qp_notel_npv_mcny"] - r_oz["qp_notel_npv_mcny"]
                reg_ac = r_all["comb_inc_npv_notel_mcny"] - r_oz["comb_inc_npv_notel_mcny"]
                assert reg_qp <= bnd["primal_upper_bound_mcny"] + 1e-4, f"Prop 1 failed on {fb.short_name} {tmode} {capex}!"

                for r in [r_rig, r_lvv, r_lvw, r_t01, r_oltc, r_oltc_lvv, r_mu, r_mz, r_zc, r_oz, r_t1f, r_ol_rsc, r_all]:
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
                        "max_bess_simul_mw": r.get("max_bess_simul_mw", 0.0),
                        "max_grid_simul_mw": r.get("max_grid_simul_mw", 0.0),
                        "regret_ac_mcny": reg_ac if r["strategy"] == "Opt-Zonal" else float("nan"),
                        "regret_qp_mcny": reg_qp if r["strategy"] == "Opt-Zonal" else float("nan"),
                        "ac_qp_gap_mcny": abs(reg_ac - reg_qp) if r["strategy"] == "Opt-Zonal" else float("nan"),
                        "primal_upper_mcny": bnd["primal_upper_bound_mcny"] if r["strategy"] == "Opt-Zonal" else float("nan"),
                        "tightness_ratio": (bnd["primal_upper_bound_mcny"] / reg_qp) if (r["strategy"] == "Opt-Zonal" and reg_qp > 1e-3) else float("nan"),
                        "closed_form_feas": bnd["closed_form_feasible"] if r["strategy"] == "Opt-Zonal" else None,
                    })

                tel_rows.append({
                    "tariff": tmode, "capex_cny_wh": capex, "feeder": fb.short_name,
                    "n_sites_optz": r_oz["n_ctrl_sites"], "n_sites_optall": r_all["n_ctrl_sites"],
                    "ctel_optz_vs_optall_kcny": compute_telemetry_breakeven(r_oz, r_all, econ),
                    "ctel_localvv_vs_optz_kcny": compute_telemetry_breakeven(r_lvv, r_oz, econ),
                    "ctel_localvvvw_vs_optz_kcny": compute_telemetry_breakeven(r_lvw, r_oz, econ),
                    "ctel_rsct01_vs_optz_kcny": compute_telemetry_breakeven(r_t01, r_oz, econ),
                    "ctel_oltclvv_vs_oltcrsc_kcny": compute_telemetry_breakeven(r_oltc_lvv, r_ol_rsc, econ),
                    "ctel_mandz_vs_mandu_kcny": compute_telemetry_breakeven(r_mz, r_mu, econ),
                })

                # Investor Variational Generalized Nash Equilibrium (VGNE) under uniform shadow-price congestion rationing
                if abs(capex - 1.30) < 1e-6:
                    eq_list = [
                        ("Social-Opt-Zonal", r_oz),
                        ("VGNE-NoMand", solve_planning_strategy(fb, econ, "VGNE-NoMand", z.managed_mask, z.managed_mask, brownfield_ref=bf, investor_only=True)),
                        ("VGNE-MandU (40% Floor)", solve_planning_strategy(fb, econ, "VGNE-MandU", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), mandate_is_floor=True, brownfield_ref=bf, investor_only=True)),
                        ("VGNE-MandZ (40% Floor)", solve_planning_strategy(fb, econ, "VGNE-MandZ", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), mandate_is_floor=True, brownfield_ref=bf, investor_only=True)),
                        ("VGNE-Credit150 (Zonal)", solve_planning_strategy(fb, econ, "VGNE-Credit150", z.managed_mask, z.managed_mask, brownfield_ref=bf, investor_only=True, bess_credit_cny_per_kwh=np.where(z.managed_mask, 150.0, 0.0))),
                        ("VGNE-Credit300 (Zonal)", solve_planning_strategy(fb, econ, "VGNE-Credit300", z.managed_mask, z.managed_mask, brownfield_ref=bf, investor_only=True, bess_credit_cny_per_kwh=np.where(z.managed_mask, 300.0, 0.0))),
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
        pd.DataFrame(eq_rows).to_csv(f"{OUT_DIR}/tab4b_vgne_equilibrium_{tariff_filter}.csv", index=False)
        pd.DataFrame(tel_rows).to_csv(f"{OUT_DIR}/tab4c_telemetry_breakeven_{tariff_filter}.csv", index=False)
        for base in ["tab4_policy_dual", "tab4b_vgne_equilibrium", "tab4c_telemetry_breakeven"]:
            pw, pr = f"{OUT_DIR}/{base}_wholesale.csv", f"{OUT_DIR}/{base}_uniform_retail.csv"
            if os.path.exists(pw) and os.path.exists(pr):
                pd.concat([pd.read_csv(pw), pd.read_csv(pr)], ignore_index=True).to_csv(f"{OUT_DIR}/{base}.csv", index=False)
                print(f"  Auto-merged {base}.csv!", flush=True)
    else:
        pd.DataFrame(pol_rows).to_csv(f"{OUT_DIR}/tab4_policy_dual.csv", index=False)
        pd.DataFrame(eq_rows).to_csv(f"{OUT_DIR}/tab4b_vgne_equilibrium.csv", index=False)
        pd.DataFrame(tel_rows).to_csv(f"{OUT_DIR}/tab4c_telemetry_breakeven.csv", index=False)
    print(f"  Block 3 ({tariff_filter}) done in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block5_stoch(tariff_filter: str = "all") -> None:
    print(f"\n================ BLOCK 5A: UNCLAMPED FCST-DOE & HYBRID STOCHASTIC AUDIT ({tariff_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    fb33 = build_calibrated_feeder("IEEE-33", v0_pu=1.02)
    z33 = compute_rsc_zoning(fb33, du_coup_max_pu=DEFAULT_DUC_PU)

    pairs = [("uniform_retail", "tab6_stochastic_retail.csv"), ("wholesale", "tab6b_stochastic_wholesale.csv")]
    if tariff_filter != "all":
        pairs = [p for p in pairs if p[0] == tariff_filter]
    for tmode, fname in pairs:
        econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode)
        bf = compute_brownfield_reference(fb33, econ)
        r_oz = solve_planning_strategy(fb33, econ, "Opt-Zonal", z33.managed_mask, z33.managed_mask, brownfield_ref=bf)
        df_s = run_stochastic_audit(fb33, econ, r_oz, z33.managed_mask, z33.managed_mask, n_traj=1000)
        df_s["feeder"] = fb33.short_name
        df_s["tariff"] = tmode
        df_s.to_csv(f"{OUT_DIR}/{fname}", index=False)
        print(f"  Saved {fname} ({len(df_s)} rows) | BESS={r_oz['bess_total_mwh']:.2f} MWh | max_fp_resid={df_s['max_fp_resid_pu'].max():.2e}", flush=True)
    print(f"  Block 5A done in {time.perf_counter()-t0:.1f}s", flush=True)


def _summarize_era5_slice(df_raw: pd.DataFrame, years: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sub_all = df_raw[df_raw["year"].isin(years)].copy()
    sum_rows = []
    for (tmode, feeder, sname), grp in sub_all.groupby(["tariff", "feeder", "strategy"], sort=False):
        sum_rows.append({
            "tariff": tmode, "feeder": feeder, "strategy": sname,
            "n_years": len(grp),
            "plan_comb_mcny": float(grp["plan_comb_mcny"].iloc[0]),
            "mean_comb_mcny": float(grp["comb_npv_mcny"].mean()),
            "std_comb_mcny": float(grp["comb_npv_mcny"].std(ddof=1)) if len(grp) > 1 else 0.0,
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

    diff_rows = []
    pairs = [
        ("Opt-Zonal", "Opt-All"),
        ("Opt-Zonal", "Local-VV"),
        ("Opt-Zonal", "Local-VV+VW"),
        ("RSC-T1Floor+DOE", "Local-VV+VW"),
        ("RSC-T0+T1", "Local-VV+VW"),
        ("OLTC+RSC-Zonal", "OLTC+Local-VV"),
        ("Opt-Zonal", "Mand-Zonal"),
        ("Opt-Zonal", "OLTC-2step"),
    ]
    for tmode in sub_all["tariff"].unique():
        for feeder in FEEDER_NAMES:
            sub = sub_all[(sub_all["tariff"] == tmode) & (sub_all["feeder"] == feeder)]
            if len(sub) == 0:
                continue
            piv = sub.pivot(index="year", columns="strategy", values="comb_npv_mcny")
            for a, b in pairs:
                if a not in piv.columns or b not in piv.columns:
                    continue
                diffs = (piv[a] - piv[b]).to_numpy(dtype=float)
                mu, lo, hi, cnt = paired_ci95(diffs)
                diff_rows.append({
                    "tariff": tmode, "feeder": feeder, "comparison": f"{a} - {b}",
                    "n_years": len(diffs),
                    "mean_diff_mcny": mu, "ci95_lo_mcny": lo, "ci95_hi_mcny": hi,
                    "wins": cnt,
                })
    return pd.DataFrame(sum_rows), pd.DataFrame(diff_rows)


def run_block5_era5(tariff_filter: str = "all", bess_capex: float = 1.30) -> None:
    tag = "lowcapex" if bess_capex < 1.0 else "base"
    print(f"\n================ BLOCK 5B: PAIRED 5-YEAR ERA5 ({tariff_filter}, capex={bess_capex:.2f}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    wdf = pd.read_csv(ERA5_CSV)
    feeders = _build_all_feeders(1.02)
    raw_rows = []

    tmodes = ["wholesale", "uniform_retail"] if tariff_filter == "all" else [tariff_filter]
    for tmode in tmodes:
        econ = EconConfig(bess_allin_cny_per_wh=bess_capex, tariff_mode=tmode)
        for fb in feeders:
            N = fb.model.n_non_slack
            all_m, zero_m = np.ones(N, dtype=bool), np.zeros(N, dtype=bool)
            cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
            z = compute_rsc_zoning(fb, du_coup_max_pu=DEFAULT_DUC_PU)
            bf = compute_brownfield_reference(fb, econ)

            r_oltc = solve_planning_strategy(fb, econ, "OLTC-2step", zero_m, zero_m, allow_oltc=True, brownfield_ref=bf)
            z_ol = compute_rsc_zoning(fb, du_coup_max_pu=DEFAULT_DUC_PU, v0_pu=r_oltc["oltc_day_pu"])

            plans = [
                ("Rigid", solve_planning_strategy(fb, econ, "Rigid", zero_m, zero_m, brownfield_ref=bf), zero_m, "rigid", None),
                ("Local-VV", solve_autonomous_local_droop(fb, econ, "Local-VV", enable_voltwatt=False, brownfield_ref=bf), cand, "local_vv", None),
                ("Local-VV+VW", solve_autonomous_local_droop(fb, econ, "Local-VV+VW", enable_voltwatt=True, brownfield_ref=bf), cand, "local_vv_vw", None),
                ("RSC-T0+T1", solve_autonomous_local_droop(fb, econ, "RSC-T0+T1", enable_voltwatt=True, brownfield_ref=bf, flex_mask=z.managed_mask), z.managed_mask, "local_vv_vw", None),
                ("OLTC-2step", r_oltc, zero_m, "oltc", None),
                ("OLTC+Local-VV", solve_autonomous_local_droop(fb, econ, "OLTC+Local-VV", enable_voltwatt=False, allow_oltc=True, brownfield_ref=bf), cand, "local_vv", None),
                ("Mand-Zonal", solve_planning_strategy(fb, econ, "Mand-Zonal", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), brownfield_ref=bf), z.managed_mask, "hybrid_doe", None),
                ("Opt-Zonal", solve_planning_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, brownfield_ref=bf), z.managed_mask, "hybrid_doe", None),
                ("RSC-T1Floor+DOE", solve_rsc_t1floor_plus_doe(fb, econ, z, brownfield_ref=bf), z.managed_mask, "hybrid_doe", z.green_mask),
                ("OLTC+RSC-Zonal", solve_planning_strategy(fb, econ, "OLTC+RSC-Zonal", z_ol.managed_mask, z_ol.managed_mask, allow_oltc=True, brownfield_ref=bf), z_ol.managed_mask, "hybrid_doe", None),
                ("Opt-All", solve_planning_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf), all_m, "hybrid_doe", None),
            ]

            site_key = SITE_KEY_MAP[fb.short_name]
            for yr in [2019, 2020, 2021, 2022, 2023]:
                pv_cf, pl, ql, eflh = load_era5_year_profiles(fb, wdf, site_key, yr)
                bf_y = compute_brownfield_era5_year(fb, econ, pv_cf, pl, ql)
                for sname, res_p, fmask, cmode, gmask in plans:
                    if not res_p["feasible"]:
                        continue
                    ev = evaluate_strategy_era5_year(
                        fb, econ, res_p, pv_cf, pl, ql, fmask, cmode, bf_y,
                        green_droop_mask=gmask, year_seed=202600 + yr,
                    )
                    raw_rows.append({
                        "tariff": tmode, "capex_cny_wh": bess_capex, "feeder": fb.short_name,
                        "year": yr, "split": "train_19_20" if yr <= 2020 else "oos_21_23",
                        "eflh_h": eflh, "strategy": sname,
                        "plan_comb_mcny": res_p["comb_inc_npv_mcny"],
                        "pv_new_mw": res_p["pv_new_mw"], "bess_mwh": res_p["bess_total_mwh"],
                        "n_ctrl_sites": res_p["n_ctrl_sites"],
                        **ev,
                    })
            print(f"  [ERA5 5-yr {tag}] {tmode:14s} | {fb.short_name:13s} done", flush=True)

    df_part = pd.DataFrame(raw_rows)
    if tag == "lowcapex":
        if tariff_filter != "all":
            df_part.to_csv(f"{OUT_DIR}/block5_era5_lowcapex_raw_{tariff_filter}.csv", index=False)
            pw, pr = f"{OUT_DIR}/block5_era5_lowcapex_raw_wholesale.csv", f"{OUT_DIR}/block5_era5_lowcapex_raw_uniform_retail.csv"
            if not (os.path.exists(pw) and os.path.exists(pr)):
                print(f"  Saved low-capex ERA5 partial {tariff_filter} ({len(df_part)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
                return
            df_lc = pd.concat([pd.read_csv(pw), pd.read_csv(pr)], ignore_index=True)
        else:
            df_lc = df_part
        df_lc.to_csv(f"{OUT_DIR}/block5_era5_lowcapex_raw.csv", index=False)
        s5, d5 = _summarize_era5_slice(df_lc, [2019, 2020, 2021, 2022, 2023])
        s3, d3 = _summarize_era5_slice(df_lc, [2021, 2022, 2023])
        s5.to_csv(f"{OUT_DIR}/tab7e_era5_lowcapex_5yr_summary.csv", index=False)
        d5.to_csv(f"{OUT_DIR}/tab7f_era5_lowcapex_5yr_diffs.csv", index=False)
        s3.to_csv(f"{OUT_DIR}/tab7g_era5_lowcapex_oos_summary.csv", index=False)
        print(f"  Saved merged low-capex ERA5 tables ({len(df_lc)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
        return

    if tariff_filter != "all":
        df_part.to_csv(f"{OUT_DIR}/block5_era5_5yr_raw_{tariff_filter}.csv", index=False)
        pw, pr = f"{OUT_DIR}/block5_era5_5yr_raw_wholesale.csv", f"{OUT_DIR}/block5_era5_5yr_raw_uniform_retail.csv"
        if not (os.path.exists(pw) and os.path.exists(pr)):
            print(f"  Saved ERA5 partial {tariff_filter} ({len(df_part)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
            return
        df_raw = pd.concat([pd.read_csv(pw), pd.read_csv(pr)], ignore_index=True)
    else:
        df_raw = df_part

    df_raw.to_csv(f"{OUT_DIR}/block5_era5_5yr_raw.csv", index=False)
    s5, d5 = _summarize_era5_slice(df_raw, [2019, 2020, 2021, 2022, 2023])
    s3, d3 = _summarize_era5_slice(df_raw, [2021, 2022, 2023])
    s5.to_csv(f"{OUT_DIR}/tab7_era5_5yr_summary.csv", index=False)
    d5.to_csv(f"{OUT_DIR}/tab7b_era5_paired_diffs.csv", index=False)
    s3.to_csv(f"{OUT_DIR}/tab7c_era5_oos_2021_2023.csv", index=False)
    d3.to_csv(f"{OUT_DIR}/tab7d_era5_oos_paired_diffs.csv", index=False)
    print(f"  Saved merged ERA5 5-yr & OOS (2021-2023) tables ({len(df_raw)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_block6_capex(feeder_filter: str = "all") -> None:
    print(f"\n================ BLOCK 6A: MULTI-TARIFF BESS CAPEX CROSSOVER ({feeder_filter}) ================", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    key_to_name = {"ieee33": "IEEE-33", "ieee69": "IEEE-69", "oberrhein": "Oberrhein-108"}
    fkeys = ["ieee33", "ieee69", "oberrhein"] if feeder_filter == "all" else [feeder_filter]
    cap_rows = []
    capex_grid = [0.50, 0.65, 0.80, 0.95, 1.10, 1.30, 1.50]

    for fk in fkeys:
        fb = build_calibrated_feeder(key_to_name[fk], v0_pu=1.02)
        N = fb.model.n_non_slack
        all_m = np.ones(N, dtype=bool)
        z = compute_rsc_zoning(fb, du_coup_max_pu=DEFAULT_DUC_PU)
        tmodes = ["wholesale", "compressed_retail", "uniform_retail"] if fb.short_name == "IEEE-33" else ["wholesale", "uniform_retail"]
        for tmode in tmodes:
            for c_wh in capex_grid:
                econ = EconConfig(bess_allin_cny_per_wh=c_wh, tariff_mode=tmode)
                bf = compute_brownfield_reference(fb, econ)
                r_oz = solve_planning_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, brownfield_ref=bf, return_arrays=False)
                r_all = solve_planning_strategy(fb, econ, "Opt-All", all_m, all_m, brownfield_ref=bf, return_arrays=False)
                r_mz = solve_planning_strategy(fb, econ, "Mand-Zonal", z.managed_mask, z.managed_mask, mandate_new_ratio=np.where(z.managed_mask, 0.40, 0.0), brownfield_ref=bf, return_arrays=False)
                r_mu = solve_planning_strategy(fb, econ, "Mand-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), brownfield_ref=bf, return_arrays=False)
                r_lvw = solve_autonomous_local_droop(fb, econ, "Local-VV+VW", enable_voltwatt=True, brownfield_ref=bf)
                cap_rows.append({
                    "feeder": fb.short_name, "tariff": tmode, "capex_cny_wh": c_wh,
                    "optz_bess_mwh": r_oz["bess_total_mwh"], "optall_bess_mwh": r_all["bess_total_mwh"],
                    "optz_comb_mcny": r_oz["comb_inc_npv_mcny"], "optall_comb_mcny": r_all["comb_inc_npv_mcny"],
                    "localvvvw_comb_mcny": r_lvw["comb_inc_npv_mcny"],
                    "optz_minus_optall_mcny": r_oz["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"],
                    "optz_minus_localvvvw_mcny": r_oz["comb_inc_npv_mcny"] - r_lvw["comb_inc_npv_mcny"],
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
    fb33 = build_calibrated_feeder("IEEE-33", v0_pu=1.02)
    z33 = compute_rsc_zoning(fb33, du_coup_max_pu=DEFAULT_DUC_PU)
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
            econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tmode, **kw)
            bf = compute_brownfield_reference(fb33, econ)
            r_oz = solve_planning_strategy(fb33, econ, "Opt-Zonal", z33.managed_mask, z33.managed_mask, brownfield_ref=bf, return_arrays=False)
            r_all = solve_planning_strategy(fb33, econ, "Opt-All", all_m, all_m, brownfield_ref=bf, return_arrays=False)
            r_lvv = solve_autonomous_local_droop(fb33, econ, "Local-VV", enable_voltwatt=False, brownfield_ref=bf)
            r_lvw = solve_autonomous_local_droop(fb33, econ, "Local-VV+VW", enable_voltwatt=True, brownfield_ref=bf)
            ofat_rows.append({
                "tariff": tmode, "case": label,
                "optz_comb_mcny": r_oz["comb_inc_npv_mcny"],
                "optall_comb_mcny": r_all["comb_inc_npv_mcny"],
                "localvv_comb_mcny": r_lvv["comb_inc_npv_mcny"],
                "localvvvw_comb_mcny": r_lvw["comb_inc_npv_mcny"],
                "optz_minus_optall_mcny": r_oz["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"],
                "optz_minus_localvv_mcny": r_oz["comb_inc_npv_mcny"] - r_lvv["comb_inc_npv_mcny"],
                "optz_minus_localvvvw_mcny": r_oz["comb_inc_npv_mcny"] - r_lvw["comb_inc_npv_mcny"],
                "optz_bess_mwh": r_oz["bess_total_mwh"],
            })
    pd.DataFrame(ofat_rows).to_csv(f"{OUT_DIR}/block6_ofat_sensitivity.csv", index=False)
    print(f"  Saved block6_ofat_sensitivity.csv ({len(ofat_rows)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_merge_mc() -> None:
    print("\n================ MERGING MONTE CARLO CHUNKS ================", flush=True)
    for tmode, n_tag in [("wholesale", "300"), ("uniform_retail", "150")]:
        dfs = []
        for fk in ["ieee33", "ieee69", "oberrhein"]:
            for p in sorted(glob.glob(f"{OUT_DIR}/mc_{tmode}_{fk}*.csv")):
                dfs.append(pd.read_csv(p))
        if not dfs:
            continue
        full = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["feeder", "tariff", "draw_id", "method"]).sort_values(["feeder", "draw_id", "method"]).reset_index(drop=True)
        full.to_csv(f"{OUT_DIR}/mc_{n_tag}_{tmode}_raw.csv", index=False)
        summ = summarize_mc_results(full)
        summ.to_csv(f"{OUT_DIR}/tab5_mc_{n_tag}_{tmode}_summary.csv", index=False)
        p1 = full.dropna(subset=["prop1_pass"])
        print(f"  [{tmode}] Merged {len(full)} rows | CF-feas={100*p1['closed_form_feas'].mean():.1f}% | Prop1 sanity={int(p1['prop1_pass'].sum())}/{len(p1)}", flush=True)
        print(summ[["feeder", "method", "n_feas", "n_base_feas", "med_net_gain_mcny", "p5_net_gain_mcny", "cvar5_net_gain_mcny", "closed_form_pct", "med_tightness_ratio"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--block1", action="store_true")
    ap.add_argument("--block1-oracle", action="store_true")
    ap.add_argument("--block1-reconfig", action="store_true")
    ap.add_argument("--block2", action="store_true")
    ap.add_argument("--block3", action="store_true")
    ap.add_argument("--block5-stoch", action="store_true")
    ap.add_argument("--block5-era5", action="store_true")
    ap.add_argument("--block5-era5-lowcapex", action="store_true")
    ap.add_argument("--block6", action="store_true")
    ap.add_argument("--block6-capex", type=str, default="")
    ap.add_argument("--block6-ofat", action="store_true")
    ap.add_argument("--mc-feeder", type=str, default="")
    ap.add_argument("--feeder", type=str, default="all")
    ap.add_argument("--mc-pareto", action="store_true")
    ap.add_argument("--tariff", type=str, default="all")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--draw-start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--merge-mc", action="store_true")
    args = ap.parse_args()

    if args.block1:
        run_block1()
    if args.block1_oracle:
        run_block1_oracle(n_workers=args.workers)
    if args.block1_reconfig:
        run_block1_reconfig()
    if args.block2:
        run_block2(tariff_filter=args.tariff, feeder_filter=args.feeder)
    if args.block3:
        run_block3(tariff_filter=args.tariff)
    if args.mc_feeder:
        t_mc = "wholesale" if args.tariff == "all" else args.tariff
        suf = f"_s{args.draw_start}" if args.draw_start > 0 or args.draws < 100 else ""
        out_p = f"{OUT_DIR}/mc_{t_mc}_{args.mc_feeder}{suf}.csv"
        run_mc_feeder_chunk(args.mc_feeder, n_draws=args.draws, tariff_mode=t_mc, n_workers=args.workers, out_csv=out_p, draw_start=args.draw_start)
    if args.merge_mc:
        run_merge_mc()
    if args.mc_pareto:
        run_mc_peeling_pareto(n_draws_per_feeder=50, tariff_mode="wholesale", n_workers=args.workers, out_csv=f"{OUT_DIR}/block4b_mc_peeling_pareto.csv", feeder_filter=args.feeder)
    if args.block5_stoch:
        run_block5_stoch(tariff_filter=args.tariff)
    if args.block5_era5:
        run_block5_era5(tariff_filter=args.tariff, bess_capex=1.30)
    if args.block5_era5_lowcapex:
        run_block5_era5(tariff_filter=args.tariff, bess_capex=0.80)
    if args.block6:
        run_block6_capex("all")
        run_block6_ofat()
    if args.block6_capex:
        run_block6_capex(args.block6_capex)
    if args.block6_ofat:
        run_block6_ofat()
