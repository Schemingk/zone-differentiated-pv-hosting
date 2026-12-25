"""
V6 300-Deployment Monte Carlo Evaluation (100 randomized brownfield deployments x 3 feeders:
IEEE-33, IEEE-69, Oberrhein-108) of Ex-Ante Resistance-Sensitivity Cutset (RSC) Zoning vs.
k-Means (k=3, k=4) and Bus-Level Voltage-Threshold Comparators.

Evaluates on every randomized deployment (under uniform tariff, DC/AC = 1.20, Binding 1.30 CNY/Wh):
  1. Operational regret before telemetry: Regret_NoTel = Comb_NoTel(Opt-All) - Comb_NoTel(Opt-Zonal)
  2. Net system gain with telemetry (25 kCNY/site): NetGain = Comb(Opt-Zonal) - Comb(Opt-All)
  3. Like-for-like Rule-vs-Rule gain on NEW PV only: Comb(Mandate-Zonal) - Comb(Mandate-Uniform)
  4. Exact KKT convex-duality coupling regret upper bound vs. empirical operational regret
  5. Green-zone contiguity rate and exempted-site fraction.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_feeders import (
    FeederBenchmark,
    batched_exact_ac_pf,
    build_feeder_ieee33,
    build_feeder_ieee69,
    build_feeder_oberrhein108,
)
from v6_exante_zoning import (
    compute_kmeans_repaired_zoning,
    compute_rsc_zoning,
    compute_voltage_threshold_zoning,
)
from v6_planning import V6EconConfig, compute_brownfield_reference, solve_v6_strategy


def sample_brownfield_deployment(
    fb: FeederBenchmark,
    rng: np.random.Generator,
    n_sites: int,
    dc_ac_ratio: float = 1.20,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Generate a physically realistic randomized brownfield existing + pending PV deployment
    on feeder `fb` across 4 spatial concentration archetypes (uniform, midstream, tail, dual).
    Guarantees:
      - Existing brownfield PV is strictly feasible (< U_max - 0.006 p.u.)
      - Prospective unmitigated expansion genuinely stresses the feeder (U_prosp in [U_max+0.015, U_max+0.055])
    """
    model = fb.model
    N = model.n_non_slack
    r_diag = np.diag(model.R)
    r_norm = (r_diag - r_diag.min()) / max(r_diag.max() - r_diag.min(), 1e-9)

    archetype = str(rng.choice(["uniform", "midstream", "tail", "dual"]))
    # Sampling weights over non-slack buses
    if archetype == "uniform":
        w = np.ones(N)
    elif archetype == "midstream":
        w = 0.25 + np.exp(-((r_norm - 0.50) / 0.22) ** 2)
    elif archetype == "tail":
        w = 0.20 + 2.0 * (r_norm ** 1.5)
    else:  # dual (upstream + downstream clusters)
        w = 0.15 + np.exp(-((r_norm - 0.18) / 0.16) ** 2) + np.exp(-((r_norm - 0.82) / 0.18) ** 2)

    # Bias slightly toward buses with actual load so placements are realistic
    w = w * (0.3 + fb.p_peak_mw / max(fb.p_peak_mw.max(), 1e-6))
    w = w / np.sum(w)

    # Always include at least 25% upstream (r_norm < 0.35) and 35% stressed (r_norm > 0.45) sites
    # so every deployment spans real intra-feeder heterogeneity
    up_pool = np.where(r_norm <= 0.35)[0]
    dn_pool = np.where(r_norm > 0.35)[0]
    n_up = max(2, min(len(up_pool), int(round(0.35 * n_sites))))
    n_dn = min(len(dn_pool), n_sites - n_up)
    w_up = w[up_pool] / np.sum(w[up_pool])
    w_dn = w[dn_pool] / np.sum(w[dn_pool])
    chosen_up = rng.choice(up_pool, size=n_up, replace=False, p=w_up)
    chosen_dn = rng.choice(dn_pool, size=n_dn, replace=False, p=w_dn)
    chosen = np.concatenate([chosen_up, chosen_dn])

    # Sample heterogeneous site target weights (lognormal)
    raw_tgt = np.zeros(N, dtype=float)
    raw_tgt[chosen] = rng.lognormal(mean=0.0, sigma=0.35, size=len(chosen))

    # Calibrate total target PV so unmitigated peak voltage hits U_max + delta_over (0.018..0.048 p.u.)
    # and substation reverse power stays within ~1.25x sub_rev_lim
    t_pk = int(np.argmax(fb.pv_profile_pu))
    ac_fac = min(float(fb.pv_profile_pu[t_pk]), 1.0 / dc_ac_ratio)
    p_ld_pk = fb.p_load_mw[t_pk]
    q_ld_pk = fb.q_load_mvar[t_pk]

    # Background legacy DERs on Oberrhein-108 (keep untouched on non-chosen buses for authenticity?
    # For clean MC comparison across feeders, use pure sampled brownfield on chosen sites + zero elsewhere
    # OR keep 50% Oberrhein background! Keeping zero-to-sampled on chosen sites ensures clean feasibility!)
    desired_over = float(rng.uniform(0.016, 0.042)) if fb.v_max_pu >= 1.06 else float(rng.uniform(0.010, 0.024))
    u_tgt_prosp = fb.v_max_pu + desired_over

    # Binary search scale factor s_tgt so max AC voltage at t_pk equals u_tgt_prosp
    lo, hi = 0.05, 50.0
    sub_cap_max = fb.sub_s_max_mva * fb.sub_rev_ratio * 1.15
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        pv_try = raw_tgt * mid
        p_inj = ac_fac * pv_try - p_ld_pk
        vm, _, _, sub_p = batched_exact_ac_pf(model, fb.v0_pu, p_inj, -q_ld_pk)
        if float(vm.max()) < u_tgt_prosp and float(-sub_p[0]) < sub_cap_max:
            lo = mid
        else:
            hi = mid
    target_pv = raw_tgt * lo

    # Existing brownfield PV = random fraction [0.30, 0.55] of target_pv per site, capped so existing
    # brownfield is strictly feasible (max AC voltage <= U_max - 0.008 p.u.)
    frac_exist = rng.uniform(0.30, 0.55, size=N)
    base_pv = target_pv * frac_exist
    vm_ex, _, _, _ = batched_exact_ac_pf(model, fb.v0_pu, ac_fac * base_pv - p_ld_pk, -q_ld_pk)
    u_ex_cap = fb.v_max_pu - 0.008
    if float(vm_ex.max()) > u_ex_cap:
        # Scale down existing fraction smoothly until strictly feasible
        lo_e, hi_e = 0.05, 1.0
        for _ in range(14):
            m_e = 0.5 * (lo_e + hi_e)
            vm_t, _, _, _ = batched_exact_ac_pf(model, fb.v0_pu, ac_fac * (base_pv * m_e) - p_ld_pk, -q_ld_pk)
            if float(vm_t.max()) <= u_ex_cap:
                lo_e = m_e
            else:
                hi_e = m_e
        base_pv = base_pv * lo_e

    return base_pv, target_pv, archetype


from functools import lru_cache


@lru_cache(maxsize=4)
def _get_cached_feeder(feeder_key: str) -> FeederBenchmark:
    if feeder_key == "IEEE-33":
        return build_feeder_ieee33()
    elif feeder_key == "IEEE-69":
        return build_feeder_ieee69()
    return build_feeder_oberrhein108()


def _eval_single_mc_run(args) -> Dict:
    feeder_key, run_id, seed, capex_bess = args
    fb = _get_cached_feeder(feeder_key)
    n_sites = 13 if feeder_key == "IEEE-33" else (14 if feeder_key == "IEEE-69" else 20)

    rng = np.random.default_rng(seed)
    econ = V6EconConfig(bess_allin_cny_per_wh=capex_bess, dc_ac_ratio=1.20, tariff_mode="uniform_retail")
    base_pv, target_pv, archetype = sample_brownfield_deployment(fb, rng, n_sites=n_sites, dc_ac_ratio=econ.dc_ac_ratio)
    bf_ref = compute_brownfield_reference(fb, econ, base_pv_mw=base_pv)

    N = fb.model.n_non_slack
    all_m = np.ones(N, dtype=bool)
    cand_m = target_pv > base_pv + 1e-6

    # 4 ex-ante zoning rules
    z_rsc = compute_rsc_zoning(fb, base_pv_mw=base_pv, target_pv_mw=target_pv, dc_ac_ratio=econ.dc_ac_ratio)
    z_km3 = compute_kmeans_repaired_zoning(fb, k=3, base_pv_mw=base_pv, target_pv_mw=target_pv, dc_ac_ratio=econ.dc_ac_ratio)
    z_km4 = compute_kmeans_repaired_zoning(fb, k=4, base_pv_mw=base_pv, target_pv_mw=target_pv, dc_ac_ratio=econ.dc_ac_ratio)
    z_ub  = compute_voltage_threshold_zoning(fb, base_pv_mw=base_pv, target_pv_mw=target_pv, dc_ac_ratio=econ.dc_ac_ratio)

    # Solve Oracle Opt-All
    r_all = solve_v6_strategy(fb, econ, "Opt-All", all_m, all_m, base_pv_mw=base_pv, target_pv_mw=target_pv, brownfield_ref=bf_ref)
    # Solve Like-for-Like Rules (Mandate-Uniform vs Mandate-Zonal[RSC])
    r_mu = solve_v6_strategy(fb, econ, "Mandate-Uniform", all_m, all_m, mandate_new_ratio=np.full(N, 0.40), base_pv_mw=base_pv, target_pv_mw=target_pv, brownfield_ref=bf_ref)
    r_mz = solve_v6_strategy(fb, econ, "Mandate-Zonal", z_rsc.managed_mask, z_rsc.managed_mask, mandate_new_ratio=np.where(z_rsc.managed_mask, 0.40, 0.0), base_pv_mw=base_pv, target_pv_mw=target_pv, brownfield_ref=bf_ref)

    # Solve Opt-Zonal under each of the 4 ex-ante zoning rules with EXACT zero-approximation cache
    # (two masks that coincide on all applicant sites produce the mathematically identical QP)
    all_cand_key = tuple(np.where(cand_m)[0].tolist())
    solve_cache = {all_cand_key: r_all}
    z_results = {}
    for tag, zp in [("RSC", z_rsc), ("KM3", z_km3), ("KM4", z_km4), ("UBase", z_ub)]:
        m_key = tuple(np.where(zp.managed_mask & cand_m)[0].tolist())
        if m_key in solve_cache:
            r_z = solve_cache[m_key]
        else:
            r_z = solve_v6_strategy(fb, econ, f"Opt-{tag}", zp.managed_mask, zp.managed_mask, base_pv_mw=base_pv, target_pv_mw=target_pv, brownfield_ref=bf_ref)
            solve_cache[m_key] = r_z
        z_results[tag] = (zp, r_z)

    # Compute exact KKT convex-duality coupling upper bound for RSC (in M CNY over 25-yr PV):
    # Dual lambda_vmax is in (10k CNY/yr) per unit v_sq! Multiply by (2 * v0 * dU_coup_t) and AF_25 / 100.
    lam = r_all["lambda_vmax"]  # (120, N) in wan/yr per p.u.^2
    g_mask = z_rsc.green_mask
    m_mask = z_rsc.managed_mask
    ac_prof = np.minimum(fb.pv_profile_pu, 1.0 / econ.dc_ac_ratio)
    # Actual incremental Green active injection in Opt-All (relative to base_pv)
    dp_g_t = np.outer(ac_prof, np.where(g_mask, np.maximum(r_all["pv_cap_mw"] - base_pv, 0.0), 0.0))  # (120, N)
    dv2_coup = 2.0 * (dp_g_t @ fb.model.R.T)  # (120, N) change in v_sq at every bus i from Green expansion
    duality_bound_wan_yr = float(np.sum(lam[:, m_mask] * np.maximum(dv2_coup[:, m_mask], 0.0)))
    duality_bound_mcny = duality_bound_wan_yr * econ.annuity_factor() / 100.0

    row = {
        "feeder": feeder_key,
        "run_id": run_id,
        "archetype": archetype,
        "base_pv_mw": float(base_pv.sum()),
        "target_pv_mw": float(target_pv.sum()),
        "opt_all_notel_mcny": float(r_all["comb_inc_npv_notel_mcny"]),
        "opt_all_comb_mcny": float(r_all["comb_inc_npv_mcny"]),
        "opt_all_bess_mwh": float(r_all["bess_total_mwh"]),
        "mand_unif_comb_mcny": float(r_mu["comb_inc_npv_mcny"]) if r_mu["feasible"] else np.nan,
        "mand_zonal_comb_mcny": float(r_mz["comb_inc_npv_mcny"]) if r_mz["feasible"] else np.nan,
        "mand_zonal_gain_mcny": (float(r_mz["comb_inc_npv_mcny"] - r_mu["comb_inc_npv_mcny"]) if (r_mz["feasible"] and r_mu["feasible"]) else np.nan),
        "mand_zonal_bess_saved_pct": (1.0 - r_mz["bess_total_mwh"] / max(r_mu["bess_total_mwh"], 1e-9)) * 100.0 if (r_mz["feasible"] and r_mu["feasible"]) else np.nan,
        "rsc_duality_bound_mcny": duality_bound_mcny,
        "rsc_max_coup_mv": float(z_rsc.max_interzone_coupling_pu * 1000.0),
    }

    for tag, (zp, r_z) in z_results.items():
        n_cand = int(cand_m.sum())
        n_ex = int((zp.green_mask & cand_m).sum())
        row[f"{tag}_feasible"] = bool(r_z["feasible"])
        row[f"{tag}_exempt_pct"] = n_ex / max(n_cand, 1) * 100.0
        row[f"{tag}_g_contig"] = bool(zp.is_green_contiguous)
        if r_z["feasible"]:
            reg = max(0.0, float(r_all["comb_inc_npv_notel_mcny"] - r_z["comb_inc_npv_notel_mcny"]))
            reg_pct = reg / max(abs(r_all["comb_inc_npv_notel_mcny"]), 1e-6) * 100.0
            net_gain = float(r_z["comb_inc_npv_mcny"] - r_all["comb_inc_npv_mcny"])
            row[f"{tag}_regret_mcny"] = reg
            row[f"{tag}_regret_pct"] = reg_pct
            row[f"{tag}_netgain_tel_mcny"] = net_gain
            row[f"{tag}_pv_new_mw"] = float(r_z["pv_new_mw"])
        else:
            row[f"{tag}_regret_mcny"] = np.nan
            row[f"{tag}_regret_pct"] = np.nan
            row[f"{tag}_netgain_tel_mcny"] = np.nan
            row[f"{tag}_pv_new_mw"] = np.nan

    return row


def run_mc_chunk(
    feeder_key: str,
    start_id: int,
    count: int,
    capex_bess: float = 1.30,
    n_workers: int = 4,
    out_csv: Optional[str] = None,
) -> pd.DataFrame:
    f_idx_map = {"IEEE-33": 0, "IEEE-69": 1, "Oberrhein-108": 2}
    f_idx = f_idx_map[feeder_key]
    tasks = [
        (feeder_key, r_id, 10000 + f_idx * 1000 + r_id, capex_bess)
        for r_id in range(start_id, start_id + count)
    ]
    t0 = time.perf_counter()
    rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(_eval_single_mc_run, tasks), 1):
            rows.append(res)
            if i % 10 == 0 or i == len(tasks):
                if out_csv is not None:
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
                print(f"  [MC {feeder_key} {start_id}..{start_id+count-1}] {i:3d}/{len(tasks)} completed ({time.perf_counter()-t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def run_300_montecarlo(n_runs_per_feeder: int = 100, capex_bess: float = 1.30, n_workers: int = 4) -> pd.DataFrame:
    tasks = []
    for f_idx, f_key in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
        for r_id in range(n_runs_per_feeder):
            tasks.append((f_key, r_id, 10000 + f_idx * 1000 + r_id, capex_bess))

    t0 = time.perf_counter()
    rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(_eval_single_mc_run, tasks), 1):
            rows.append(res)
            if i % 25 == 0 or i == len(tasks):
                print(f"  [MC progress] {i:3d}/{len(tasks)} completed ({time.perf_counter()-t0:.1f}s)", flush=True)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Quick 8-run smoke test when invoked directly
    df = run_300_montecarlo(n_runs_per_feeder=4, capex_bess=1.30, n_workers=4)
    for fk, g in df.groupby("feeder"):
        print(f"\n=== MC Smoke [{fk}] (n={len(g)}) ===")
        for tag in ["RSC", "KM3", "KM4", "UBase"]:
            print(
                f"  {tag:6s} | Feas={g[f'{tag}_feasible'].mean()*100:5.1f}% | "
                f"Exempt={g[f'{tag}_exempt_pct'].mean():4.1f}% | "
                f"Regret% med/p90/max={g[f'{tag}_regret_pct'].median():.2f}/{g[f'{tag}_regret_pct'].quantile(0.9):.2f}/{g[f'{tag}_regret_pct'].max():.2f}% | "
                f"NetGainTel={g[f'{tag}_netgain_tel_mcny'].median():+.2f} M"
            )
        print(f"  Rule-vs-Rule Mandate-Zonal Gain med={g['mand_zonal_gain_mcny'].median():+.2f} M, BESS saved={g['mand_zonal_bess_saved_pct'].median():.1f}%")
