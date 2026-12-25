"""
Randomized Brownfield & Queue-Aware Monte Carlo Benchmark (300 Wholesale + 150 Retail Draws)
and Multi-Feeder Coupling-Cap Peeling Pareto Sweep.

All voltage tolerances and coupling metrics are strictly in milli-per-unit (1 mp.u. = 1e-3 p.u.).
Reports exact feasibility denominators (n_feas / n_base_feas), post-telemetry tail risk
(P5 NetGain and CVaR5 NetGain), Proposition 1 closed-form feasibility rate, upper-bound
tightness ratio (R_bar / R_QP), and exact AC-vs-QP regret discrepancy |R_AC - R_QP|.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from feeders import FeederBenchmark
from era5_calibration import build_calibrated_feeder
from zoning import (
    ZoningPartition,
    compute_rsc_zoning,
    compute_uprosp_threshold_zoning,
    compute_kmeans_uprosp_zoning,
    compute_modularity_uprosp_zoning,
    compute_spectral_uprosp_zoning,
    compute_ubase_threshold_zoning,
)
from planning import (
    EconConfig,
    compute_brownfield_reference,
    solve_planning_strategy,
    compute_primal_projection_bound,
)


def sample_brownfield_queue_draw(
    fb: FeederBenchmark, draw_id: int, feeder_idx: int
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Deterministic randomized brownfield & pending PV queue generator:
      - Seed = 70000 + 1000 * feeder_idx + draw_id
      - Brownfield PV: global multiplier U(0.65, 1.35) * bus-level lognormal exp(N(0, 0.25^2))
        clipped to [0.40, 2.20] on existing PV buses (aggregate capped at 1.45x reference).
      - Pending applicant sites rotate across uniform, trunk-biased, and tail-biased spatial
        regimes with aggregate pending demand scaled in [0.65x, 1.65x] of reference queue.
    """
    rng = np.random.default_rng(70000 + 1000 * feeder_idx + draw_id)
    N = fb.model.n_non_slack
    r_diag = np.diag(fb.model.R)
    r_norm = (r_diag - r_diag.min()) / max(r_diag.max() - r_diag.min(), 1e-9)

    g_mult = float(rng.uniform(0.65, 1.35))
    b_noise = np.clip(np.exp(rng.normal(0.0, 0.25, size=N)), 0.40, 2.20)
    base_pv = fb.base_pv_mw * g_mult * b_noise
    ref_base_sum = max(float(np.sum(fb.base_pv_mw)), 1e-6)
    if float(np.sum(base_pv)) > 1.45 * ref_base_sum:
        base_pv *= (1.45 * ref_base_sum) / float(np.sum(base_pv))

    regime_idx = draw_id % 3
    if regime_idx == 0:
        regime = "uniform"
        weights = np.ones(N, dtype=float)
    elif regime_idx == 1:
        regime = "trunk_biased"
        weights = 0.30 + 1.40 * (1.0 - r_norm)
    else:
        regime = "tail_biased"
        weights = 0.25 + 1.50 * r_norm
    probs = weights / np.sum(weights)

    if N <= 40:
        n_cand = int(rng.integers(10, 19))
        lo_mw, hi_mw = 0.14, 0.56
    elif N <= 80:
        n_cand = int(rng.integers(12, 23))
        lo_mw, hi_mw = 0.12, 0.48
    else:
        n_cand = int(rng.integers(18, 33))
        lo_mw, hi_mw = 0.35, 1.45

    chosen = rng.choice(N, size=min(n_cand, N), replace=False, p=probs)
    pend_pv = np.zeros(N, dtype=float)
    pend_pv[chosen] = rng.uniform(lo_mw, hi_mw, size=len(chosen))

    ref_pend_sum = float(np.sum(np.maximum(fb.target_pv_mw - fb.base_pv_mw, 0.0)))
    cur_sum = float(np.sum(pend_pv))
    target_scale = float(rng.uniform(0.65, 1.65)) * ref_pend_sum
    if cur_sum > 1e-9:
        pend_pv *= target_scale / cur_sum

    target_pv = base_pv + pend_pv
    return base_pv, target_pv, regime


_MC_FEEDER_CACHE: Dict[str, FeederBenchmark] = {}
_KEY_TO_NAME = {"ieee33": "IEEE-33", "ieee69": "IEEE-69", "oberrhein": "Oberrhein-108"}


def _eval_single_draw(args: Tuple) -> List[Dict]:
    feeder_key, feeder_idx, draw_id, tariff_mode, bess_capex = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    if feeder_key not in _MC_FEEDER_CACHE:
        _MC_FEEDER_CACHE[feeder_key] = build_calibrated_feeder(_KEY_TO_NAME[feeder_key], v0_pu=1.02)
    fb = _MC_FEEDER_CACHE[feeder_key]
    econ = EconConfig(bess_allin_cny_per_wh=bess_capex, tariff_mode=tariff_mode)
    N = fb.model.n_non_slack
    all_m = np.ones(N, dtype=bool)

    base_pv, target_pv, regime = sample_brownfield_queue_draw(fb, draw_id, feeder_idx)
    cand_m = target_pv > base_pv + 1e-6
    n_cand = int(np.sum(cand_m))

    bf_ref = compute_brownfield_reference(fb, econ, base_pv_mw=base_pv)
    r_all = solve_planning_strategy(
        fb, econ, "Opt-All", all_m, all_m,
        base_pv_mw=base_pv, target_pv_mw=target_pv,
        brownfield_ref=bf_ref, allow_infeasible=True,
    )
    if not r_all["feasible"]:
        return []

    partitions: List[Tuple[str, ZoningPartition]] = [
        ("RSC-4mp.u.", compute_rsc_zoning(fb, base_pv, target_pv, du_coup_max_pu=0.004, enable_peeling=True)),
        ("RSC-8mp.u.", compute_rsc_zoning(fb, base_pv, target_pv, du_coup_max_pu=0.008, enable_peeling=True)),
        ("RSC-NoPeel", compute_rsc_zoning(fb, base_pv, target_pv, enable_peeling=False)),
        ("Uprosp-Thresh", compute_uprosp_threshold_zoning(fb, base_pv, target_pv)),
        ("kMeans-Uprosp", compute_kmeans_uprosp_zoning(fb, k=3, base_pv_mw=base_pv, target_pv_mw=target_pv)),
        ("Modularity-Uprosp", compute_modularity_uprosp_zoning(fb, base_pv, target_pv)),
        ("Spectral-Uprosp", compute_spectral_uprosp_zoning(fb, k=4, base_pv_mw=base_pv, target_pv_mw=target_pv)),
        ("Ubase-Blind", compute_ubase_threshold_zoning(fb, base_pv, target_pv)),
    ]

    solve_cache: Dict[bytes, Dict] = {cand_m.tobytes(): r_all}
    bnd_cache: Dict[bytes, Dict] = {}
    rows: List[Dict] = []

    for label, zp in partitions:
        eff_m = zp.managed_mask & cand_m
        mkey = eff_m.tobytes()
        if mkey not in solve_cache:
            solve_cache[mkey] = solve_planning_strategy(
                fb, econ, label, zp.managed_mask, zp.managed_mask,
                base_pv_mw=base_pv, target_pv_mw=target_pv,
                brownfield_ref=bf_ref, allow_infeasible=True,
                return_arrays=False,
            )
        rz = solve_cache[mkey]
        if not rz["feasible"]:
            rows.append({
                "feeder": fb.short_name, "tariff": tariff_mode, "draw_id": draw_id,
                "regime": regime, "method": label, "feasible": False,
                "n_cand": n_cand, "n_green_sites": int(np.sum(zp.green_mask & cand_m)),
                "n_managed_sites": int(np.sum(eff_m)),
                "exempt_pct": 100.0 * float(np.sum(zp.green_mask & cand_m)) / max(n_cand, 1),
                "is_contiguous": zp.is_green_contiguous,
                "n_peeled": zp.n_peeled_for_coupling,
                "max_coup_mpu": zp.max_interzone_coupling_pu * 1000.0,
                "n_th_br": zp.n_thermal_branches,
                "zoning_ms": zp.ac_pf_plus_zoning_ms,
                "opt_all_notel_mcny": r_all["comb_inc_npv_notel_mcny"],
                "opt_all_comb_mcny": r_all["comb_inc_npv_mcny"],
            })
            continue

        reg_notel = r_all["comb_inc_npv_notel_mcny"] - rz["comb_inc_npv_notel_mcny"]
        reg_pct = 100.0 * reg_notel / max(abs(r_all["comb_inc_npv_notel_mcny"]), 1e-6)
        net_gain = rz["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"]
        reg_qp = r_all["qp_notel_npv_mcny"] - rz["qp_notel_npv_mcny"]
        ac_qp_gap = abs(reg_notel - reg_qp)

        primal_up = float("nan")
        dual_proxy = float("nan")
        prop1_pass = None
        cf_feas = None
        lemma1_err = float("nan")
        tightness = float("nan")
        if label in ("RSC-4mp.u.", "RSC-8mp.u.", "RSC-NoPeel") and zp.is_green_contiguous:
            gkey = zp.green_mask.tobytes()
            if gkey not in bnd_cache:
                bnd_cache[gkey] = compute_primal_projection_bound(
                    fb, econ, r_all, zp, base_pv_mw=base_pv, target_pv_mw=target_pv
                )
            bnd = bnd_cache[gkey]
            primal_up = bnd["primal_upper_bound_mcny"]
            dual_proxy = bnd["dual_first_order_proxy_mcny"]
            prop1_pass = bool(reg_qp <= primal_up + 1e-4)
            cf_feas = bool(bnd["closed_form_feasible"])
            lemma1_err = bnd["lemma1_max_err"]
            if reg_qp > 1e-3:
                tightness = primal_up / reg_qp

        rows.append({
            "feeder": fb.short_name,
            "tariff": tariff_mode,
            "draw_id": draw_id,
            "regime": regime,
            "method": label,
            "feasible": True,
            "n_cand": n_cand,
            "n_green_sites": int(np.sum(zp.green_mask & cand_m)),
            "n_managed_sites": int(np.sum(eff_m)),
            "exempt_pct": 100.0 * float(np.sum(zp.green_mask & cand_m)) / max(n_cand, 1),
            "is_contiguous": zp.is_green_contiguous,
            "n_peeled": zp.n_peeled_for_coupling,
            "max_coup_mpu": zp.max_interzone_coupling_pu * 1000.0,
            "n_th_br": zp.n_thermal_branches,
            "zoning_ms": zp.ac_pf_plus_zoning_ms,
            "solve_ms": rz["solve_ms"],
            "pv_new_mw": rz["pv_new_mw"],
            "bess_mwh": rz["bess_total_mwh"],
            "opt_all_notel_mcny": r_all["comb_inc_npv_notel_mcny"],
            "opt_all_comb_mcny": r_all["comb_inc_npv_mcny"],
            "zonal_notel_mcny": rz["comb_inc_npv_notel_mcny"],
            "zonal_comb_mcny": rz["comb_inc_npv_mcny"],
            "regret_notel_mcny": reg_notel,
            "regret_pct": reg_pct,
            "net_gain_mcny": net_gain,
            "regret_qp_mcny": reg_qp,
            "ac_qp_gap_mcny": ac_qp_gap,
            "primal_upper_mcny": primal_up,
            "tightness_ratio": tightness,
            "dual_proxy_mcny": dual_proxy,
            "prop1_pass": prop1_pass,
            "closed_form_feas": cf_feas,
            "lemma1_err": lemma1_err,
            "ac_max_v_pu": rz["ac_max_v_pu"],
            "ac_min_v_pu": rz["ac_min_v_pu"],
            "ac_max_load_pct": rz["ac_max_load_pct"],
            "max_bess_simul_mw": rz["max_bess_simul_mw"],
            "max_grid_simul_mw": rz["max_grid_simul_mw"],
        })
    return rows


def run_mc_feeder_chunk(
    feeder_key: str,
    n_draws: int = 100,
    tariff_mode: str = "wholesale",
    bess_capex: float = 1.30,
    n_workers: int = 4,
    out_csv: str = "",
    draw_start: int = 0,
) -> pd.DataFrame:
    fidx_map = {"ieee33": 0, "ieee69": 1, "oberrhein": 2}
    fidx = fidx_map[feeder_key]
    all_rows: List[Dict] = []
    done_ids = set()
    if out_csv and os.path.exists(out_csv) and os.path.getsize(out_csv) > 10:
        prev_df = pd.read_csv(out_csv)
        all_rows = prev_df.to_dict("records")
        done_ids = set(int(x) for x in prev_df["draw_id"].unique())
        print(f"  [MC {feeder_key}/{tariff_mode}] Resuming from {len(done_ids)} saved draws in {out_csv}", flush=True)

    target_ids = [d for d in range(draw_start, draw_start + n_draws) if d not in done_ids]
    tasks = [(feeder_key, fidx, d, tariff_mode, bess_capex) for d in target_ids]
    t0 = time.perf_counter()
    if tasks:
        if out_csv:
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_eval_single_draw, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                all_rows.extend(fut.result())
                done += 1
                if out_csv and (done % 2 == 0 or done == len(tasks)):
                    tmp_df = pd.DataFrame(all_rows).sort_values(["draw_id", "method"]).reset_index(drop=True)
                    tmp_df.to_csv(out_csv, index=False)
                if done % 4 == 0 or done == len(tasks):
                    print(f"  [MC {feeder_key}/{tariff_mode} {draw_start}..{draw_start+n_draws-1}] {done}/{len(tasks)} new draws done ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows).sort_values(["draw_id", "method"]).reset_index(drop=True)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def _cvar5_low(vals: np.ndarray) -> float:
    """Mean of the worst (lowest) 5% tail of NetGain after telemetry costs."""
    if len(vals) == 0:
        return float("nan")
    s = np.sort(vals)
    k = max(1, int(np.ceil(0.05 * len(s))))
    return float(np.mean(s[:k]))


def summarize_mc_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate feeder x method summary table with:
      - Exact feasibility denominators (n_feas / n_base_feas)
      - Post-telemetry NetGain median, IQR, P5, and CVaR5 (tail-risk insurance proof!)
      - Non-tautological Proposition 1 closed-form feasibility %, tightness ratio, & AC-QP gap
    """
    rows = []
    method_order = [
        "RSC-4mp.u.", "RSC-8mp.u.", "RSC-NoPeel", "Uprosp-Thresh",
        "kMeans-Uprosp", "Modularity-Uprosp", "Spectral-Uprosp", "Ubase-Blind",
    ]
    for feeder in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        df_f = df[df["feeder"] == feeder]
        if len(df_f) == 0:
            continue
        for m in method_order:
            sub = df_f[df_f["method"] == m]
            if len(sub) == 0:
                continue
            feas = sub[sub["feasible"] == True]
            p1_sub = feas.dropna(subset=["prop1_pass"])
            t_sub = p1_sub["tightness_ratio"].dropna()
            ng_vals = feas["net_gain_mcny"].to_numpy(dtype=float) if len(feas) else np.array([], dtype=float)
            rows.append({
                "feeder": feeder,
                "method": m,
                "n_base_feas": int(len(sub)),
                "n_feas": int(len(feas)),
                "feas_pct": 100.0 * len(feas) / max(len(sub), 1),
                "contig_pct": 100.0 * float(sub["is_contiguous"].mean()),
                "peel_active_pct": 100.0 * float((sub["n_peeled"] > 0).mean()),
                "med_exempt_pct": float(feas["exempt_pct"].median()) if len(feas) else float("nan"),
                "med_coup_mpu": float(feas["max_coup_mpu"].median()) if len(feas) else float("nan"),
                "p95_coup_mpu": float(feas["max_coup_mpu"].quantile(0.95)) if len(feas) else float("nan"),
                "med_opt_all_notel_mcny": float(feas["opt_all_notel_mcny"].median()) if len(feas) else float("nan"),
                "med_regret_mcny": float(feas["regret_notel_mcny"].median()) if len(feas) else float("nan"),
                "p95_regret_mcny": float(feas["regret_notel_mcny"].quantile(0.95)) if len(feas) else float("nan"),
                "med_regret_pct": float(feas["regret_pct"].median()) if len(feas) else float("nan"),
                "p95_regret_pct": float(feas["regret_pct"].quantile(0.95)) if len(feas) else float("nan"),
                "med_net_gain_mcny": float(np.median(ng_vals)) if len(ng_vals) else float("nan"),
                "iqr_net_gain_lo": float(np.quantile(ng_vals, 0.25)) if len(ng_vals) else float("nan"),
                "iqr_net_gain_hi": float(np.quantile(ng_vals, 0.75)) if len(ng_vals) else float("nan"),
                "p5_net_gain_mcny": float(np.quantile(ng_vals, 0.05)) if len(ng_vals) else float("nan"),
                "cvar5_net_gain_mcny": _cvar5_low(ng_vals),
                "win_vs_all_pct": 100.0 * float(np.mean(ng_vals > 0)) if len(ng_vals) else float("nan"),
                "med_regret_qp_mcny": float(feas["regret_qp_mcny"].median()) if len(feas) else float("nan"),
                "med_ac_qp_gap_mcny": float(feas["ac_qp_gap_mcny"].median()) if len(feas) else float("nan"),
                "p95_ac_qp_gap_mcny": float(feas["ac_qp_gap_mcny"].quantile(0.95)) if len(feas) else float("nan"),
                "med_primal_upper_mcny": float(p1_sub["primal_upper_mcny"].median()) if len(p1_sub) else float("nan"),
                "p95_primal_upper_mcny": float(p1_sub["primal_upper_mcny"].quantile(0.95)) if len(p1_sub) else float("nan"),
                "med_tightness_ratio": float(t_sub.median()) if len(t_sub) else float("nan"),
                "iqr_tightness_lo": float(t_sub.quantile(0.25)) if len(t_sub) else float("nan"),
                "iqr_tightness_hi": float(t_sub.quantile(0.75)) if len(t_sub) else float("nan"),
                "prop1_pass_cnt": int(p1_sub["prop1_pass"].sum()) if len(p1_sub) else 0,
                "prop1_total_cnt": int(len(p1_sub)),
                "closed_form_pct": 100.0 * float(p1_sub["closed_form_feas"].mean()) if len(p1_sub) else float("nan"),
                "med_zoning_ms": float(sub["zoning_ms"].median()),
            })
    return pd.DataFrame(rows)


_MC_PRECOMP_DF: Dict[str, pd.DataFrame] = {}


def _eval_peeling_pareto_draw(args: Tuple) -> List[Dict]:
    """Evaluate coupling cap sweep du_c^max in {2, 4, 6, 8, 12, inf} mp.u. on one MC draw (reusing precomputed 300-draw QPs)."""
    feeder_key, feeder_idx, draw_id, tariff_mode = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    if feeder_key not in _MC_FEEDER_CACHE:
        _MC_FEEDER_CACHE[feeder_key] = build_calibrated_feeder(_KEY_TO_NAME[feeder_key], v0_pu=1.02)
    fb = _MC_FEEDER_CACHE[feeder_key]
    econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tariff_mode)
    N = fb.model.n_non_slack
    all_m = np.ones(N, dtype=bool)

    base_pv, target_pv, _ = sample_brownfield_queue_draw(fb, draw_id, feeder_idx)
    cand_m = target_pv > base_pv + 1e-6
    n_cand = int(np.sum(cand_m))

    # Warm-seed exact precomputed solutions for Opt-All, RSC-4, RSC-8, RSC-NoPeel from mc_300_wholesale_raw.csv
    precomp_metrics: Dict[bytes, Dict] = {}
    opt_all_notel = None
    opt_all_comb = None
    pre_path = "results/mc_300_wholesale_raw.csv"
    if tariff_mode == "wholesale" and os.path.exists(pre_path):
        if pre_path not in _MC_PRECOMP_DF:
            _MC_PRECOMP_DF[pre_path] = pd.read_csv(pre_path)
        sub_pre = _MC_PRECOMP_DF[pre_path]
        sub_pre = sub_pre[(sub_pre["feeder"] == fb.short_name) & (sub_pre["draw_id"] == draw_id)]
        if len(sub_pre) > 0:
            opt_all_notel = float(sub_pre["opt_all_notel_mcny"].iloc[0])
            opt_all_comb = float(sub_pre["opt_all_comb_mcny"].iloc[0])
            precomp_metrics[cand_m.tobytes()] = {"feasible": True, "regret_mcny": 0.0, "net_gain_mcny": 0.0}
            for mname, cap_v, pl_v in [("RSC-4mp.u.", 0.004, True), ("RSC-8mp.u.", 0.008, True), ("RSC-NoPeel", 1.0, False)]:
                mm = sub_pre[sub_pre["method"] == mname]
                if len(mm) > 0:
                    z_pre = compute_rsc_zoning(fb, base_pv, target_pv, du_coup_max_pu=cap_v, enable_peeling=pl_v)
                    mk = (z_pre.managed_mask & cand_m).tobytes()
                    r0 = mm.iloc[0]
                    precomp_metrics[mk] = {
                        "feasible": bool(r0["feasible"]),
                        "regret_mcny": float(r0["regret_notel_mcny"]) if bool(r0["feasible"]) else float("nan"),
                        "net_gain_mcny": float(r0["net_gain_mcny"]) if bool(r0["feasible"]) else float("nan"),
                    }

    bf_ref = None
    if opt_all_notel is None:
        bf_ref = compute_brownfield_reference(fb, econ, base_pv_mw=base_pv)
        r_all = solve_planning_strategy(
            fb, econ, "Opt-All", all_m, all_m,
            base_pv_mw=base_pv, target_pv_mw=target_pv,
            brownfield_ref=bf_ref, allow_infeasible=True, return_arrays=False,
        )
        if not r_all["feasible"]:
            return []
        opt_all_notel = float(r_all["comb_inc_npv_notel_mcny"])
        opt_all_comb = float(r_all["comb_inc_npv_mcny"])
        precomp_metrics[cand_m.tobytes()] = {"feasible": True, "regret_mcny": 0.0, "net_gain_mcny": 0.0}

    caps = [(2.0, True), (4.0, True), (6.0, True), (8.0, True), (12.0, True), (999.0, False)]
    rows = []
    for cap_mpu, peel in caps:
        zp = compute_rsc_zoning(
            fb, base_pv, target_pv,
            du_coup_max_pu=cap_mpu / 1000.0, enable_peeling=peel,
        )
        eff_m = zp.managed_mask & cand_m
        mkey = eff_m.tobytes()
        if mkey not in precomp_metrics:
            if bf_ref is None:
                bf_ref = compute_brownfield_reference(fb, econ, base_pv_mw=base_pv)
            rz = solve_planning_strategy(
                fb, econ, f"RSC-{cap_mpu}", zp.managed_mask, zp.managed_mask,
                base_pv_mw=base_pv, target_pv_mw=target_pv,
                brownfield_ref=bf_ref, allow_infeasible=True, return_arrays=False,
            )
            precomp_metrics[mkey] = {
                "feasible": bool(rz["feasible"]),
                "regret_mcny": (opt_all_notel - rz["comb_inc_npv_notel_mcny"]) if rz["feasible"] else float("nan"),
                "net_gain_mcny": (rz["comb_inc_npv_mcny"] - opt_all_comb) if rz["feasible"] else float("nan"),
            }
        pm = precomp_metrics[mkey]
        rows.append({
            "feeder": fb.short_name,
            "draw_id": draw_id,
            "cap_label": "No-Peel" if not peel else f"{int(cap_mpu)} mp.u.",
            "cap_mpu": cap_mpu,
            "feasible": pm["feasible"],
            "exempt_pct": 100.0 * float(np.sum(zp.green_mask & cand_m)) / max(n_cand, 1),
            "regret_mcny": pm["regret_mcny"],
            "net_gain_mcny": pm["net_gain_mcny"],
        })
    return rows


def run_mc_peeling_pareto(
    n_draws_per_feeder: int = 50,
    tariff_mode: str = "wholesale",
    n_workers: int = 4,
    out_csv: str = "",
    feeder_filter: str = "all",
) -> pd.DataFrame:
    """Multi-feeder MC sweep of coupling cap Delta U_c^max in {2, 4, 6, 8, 12, No-Peel} for Fig. 6b."""
    fidx_map = {"ieee33": 0, "ieee69": 1, "oberrhein": 2}
    fkeys = ["ieee33", "ieee69", "oberrhein"] if feeder_filter == "all" else [feeder_filter]
    raw_csv = out_csv.replace(".csv", f"_raw_{feeder_filter}.csv") if (out_csv and feeder_filter != "all") else (out_csv.replace(".csv", "_raw.csv") if out_csv else "")

    all_rows: List[Dict] = []
    done_pairs = set()
    if raw_csv and os.path.exists(raw_csv) and os.path.getsize(raw_csv) > 10:
        prev = pd.read_csv(raw_csv)
        all_rows = prev.to_dict("records")
        done_pairs = set((str(r["feeder"]), int(r["draw_id"])) for r in all_rows)
        print(f"  [MC Peeling Pareto/{feeder_filter}] Resuming from {len(done_pairs)} saved draws", flush=True)

    tasks = []
    for fkey in fkeys:
        fname = _KEY_TO_NAME[fkey]
        for d in range(n_draws_per_feeder):
            if (fname, d) not in done_pairs:
                tasks.append((fkey, fidx_map[fkey], d, tariff_mode))
    t0 = time.perf_counter()
    if tasks:
        if raw_csv:
            os.makedirs(os.path.dirname(raw_csv), exist_ok=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_eval_peeling_pareto_draw, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                all_rows.extend(fut.result())
                done += 1
                if raw_csv and (done % 5 == 0 or done == len(tasks)):
                    pd.DataFrame(all_rows).to_csv(raw_csv, index=False)
                if done % 10 == 0 or done == len(tasks):
                    print(f"  [MC Peeling Pareto/{feeder_filter}] {done}/{len(tasks)} draws done ({time.perf_counter()-t0:.1f}s)", flush=True)

    if feeder_filter != "all":
        import glob as _glob
        base_dir = os.path.dirname(out_csv) if out_csv else "results"
        parts = sorted(_glob.glob(f"{base_dir}/block4b_mc_peeling_pareto_raw_*.csv"))
        raw = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(subset=["feeder", "draw_id", "cap_label"])
    else:
        raw = pd.DataFrame(all_rows)

    agg_rows = []
    cap_order = ["2 mp.u.", "4 mp.u.", "6 mp.u.", "8 mp.u.", "12 mp.u.", "No-Peel"]
    for feeder in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        for clab in cap_order:
            sub = raw[(raw["feeder"] == feeder) & (raw["cap_label"] == clab)]
            if len(sub) == 0:
                continue
            feas = sub[sub["feasible"] == True]
            ng = feas["net_gain_mcny"].to_numpy(dtype=float)
            agg_rows.append({
                "feeder": feeder,
                "cap_label": clab,
                "cap_mpu": float(sub["cap_mpu"].iloc[0]),
                "n_base_feas": int(len(sub)),
                "n_feas": int(len(feas)),
                "feas_pct": 100.0 * len(feas) / len(sub),
                "med_exempt_pct": float(feas["exempt_pct"].median()),
                "med_regret_mcny": float(feas["regret_mcny"].median()),
                "p95_regret_mcny": float(feas["regret_mcny"].quantile(0.95)),
                "med_net_gain_mcny": float(np.median(ng)),
                "p5_net_gain_mcny": float(np.quantile(ng, 0.05)),
                "cvar5_net_gain_mcny": _cvar5_low(ng),
            })
    out_df = pd.DataFrame(agg_rows)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        out_df.to_csv(out_csv, index=False)
    return out_df
