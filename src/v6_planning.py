"""
V6 Techno-Economic Planning, First-Line DSO Baselines, Stakeholder Accounting,
and 8,760-Hour Operational Verification Engine.

Directly addresses all P0 & F1/F3/F4 pre-submission requirements:
  1. Realistic DC/AC = 1.20 inverter sizing (S_inv = C_PV / 1.20) with separate logging
     of physical DC/AC inverter clipping vs. discretionary DOE network curtailment.
  2. Like-for-like regulatory instruments (mandates strictly on NEW PV capacity only,
     never retroactively on existing brownfield PV):
       - Rigid-NoCtrl          : Unity PF, no curtailment, no BESS, fixed U0
       - OLTC-Opt              : Substation 2-step diurnal OLTC U0(t) in [0.97, 1.03], no inverter ctrl
       - Fixed-PF95            : Passive fixed cos(phi) = 0.95 absorbing on all PV (no comm, no BESS)
       - VoltWatt-Only         : Local active curtailment only (Q=0, <=5% per site, no BESS)
       - Reconductoring        : Wires upgrade on bottleneck lines + Rigid-NoCtrl
       - Flex-All / Flex-Zonal : Optimal Volt-Var + DOE (<=5%/site), zero BESS (All vs. Stressed-Only)
       - Mandate-Uniform       : Rule A — 20%/2h (0.40 MWh/MW) BESS strictly on NEW PV across all zones
       - Mandate-Zonal         : Rule B — 20%/2h (0.40 MWh/MW) BESS strictly on NEW PV in stressed zones
       - Opt-Zonal-AllCtrl     : Optimal BESS in stressed zones + all-bus inverter control
       - Opt-Zonal-ZonalCtrl   : Optimal BESS + control restricted to stressed zones (Green exempt)
       - Opt-All               : Unrestricted voluntary / system-optimal BESS & control across all buses
  3. Clean stakeholder accounting:
       - Uniform feeder-wide TOU retail tariff as primary baseline (eliminates zone-tariff artifact),
         plus optional zone-differentiated tariff and wholesale-only resource valuation modes.
       - Separate Incremental Investor NPV & Incremental IRR (strictly on new capex above brownfield).
       - Separate DSO NPV (25-yr active loss savings minus telemetry/DOE capex+O&M minus reconductoring).
       - Exact telemetry break-even capex c_tel* (kCNY/site) where Green-zone exemption pays off.
  4. Exact extraction of voltage dual multipliers (for convex-duality coupling regret bound)
     and calibrated 8,760-hour continuous-SOC annual AC-PF operational verification.
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
import cvxpy as cp

from economics import EconomicParams, crf, default_tou_retail_tariff, default_export_tariff, zone_retail_tariffs_24h
from fast_hc import RadialDistFlowModel
from v6_feeders import FeederBenchmark, batched_exact_ac_pf, generate_annual_8760_profiles


@dataclass
class V6EconConfig:
    pv_capex_cny_per_kw: float = 3200.0        # CNY/kW_dc
    bess_allin_cny_per_wh: float = 0.80        # All-in 2h turnkey (0.80 low-capex vs 1.30 binding-mandate)
    bess_duration_h: float = 2.0               # E/P duration (1h, 2h, 4h)
    project_life_yr: int = 25
    bess_life_yr: int = 12
    bess_replacement_ratio: float = 0.70
    discount_rate: float = 0.06
    pv_om_rate: float = 0.015
    bess_om_rate: float = 0.020
    pv_annual_degradation: float = 0.005
    loss_cost_cny_per_kwh: float = 0.55
    bess_wear_cny_per_kwh: float = 0.02
    # DSO Telemetry / RTU / DOE communication lifecycle cost per controlled PV site
    telemetry_capex_kcny_per_site: float = 25.0   # 25 kCNY/site RTU + DOE gateway
    telemetry_om_kcny_per_site_yr: float = 2.5    # 2.5 kCNY/site/yr cellular/SCADA O&M
    # Reconductoring unit cost (kCNY/km, 30-yr life annualized to 25-yr horizon)
    recond_kcny_per_km_12kv: float = 450.0
    recond_kcny_per_km_20kv: float = 650.0
    # Inverter & curtailment specs
    dc_ac_ratio: float = 1.20
    q_max_ratio: float = 0.44
    max_curtail_ratio: float = 0.05
    # Tariff mode: "uniform_retail", "zone_retail", or "wholesale"
    tariff_mode: str = "uniform_retail"
    midday_export_cny: float = 0.25

    def bess_e_p_capex(self) -> Tuple[float, float]:
        """Split all-in CNY/Wh into energy block (CNY/kWh) and power block (CNY/kW) preserving all-in."""
        # Standard split: 81.25% energy block + 18.75% PCS power block at 2h duration
        allin_kwh = self.bess_allin_cny_per_wh * 1000.0
        # Keep PCS share proportional: e_cost + p_cost / duration = allin_kwh
        p_cost = 0.1875 * allin_kwh * 2.0  # e.g. 300 CNY/kW at 0.80 CNY/Wh
        e_cost = max(allin_kwh - p_cost / self.bess_duration_h, 0.50 * allin_kwh)
        return float(e_cost), float(p_cost)

    def bess_pv_mult(self) -> float:
        return 1.0 + self.bess_replacement_ratio / ((1.0 + self.discount_rate) ** self.bess_life_yr)

    def annuity_factor(self) -> float:
        return float(sum((1.0 + self.discount_rate) ** (-y) for y in range(1, self.project_life_yr + 1)))

    def annualized_pv_cny_per_kw(self) -> float:
        return self.pv_capex_cny_per_kw * (crf(self.discount_rate, self.project_life_yr) + self.pv_om_rate)

    def annualized_bess_cny_per_kwh_allin(self) -> float:
        e_c, p_c = self.bess_e_p_capex()
        c_eff = e_c + p_c / self.bess_duration_h
        return c_eff * (self.bess_pv_mult() * crf(self.discount_rate, self.project_life_yr) + self.bess_om_rate)

    def telemetry_pv_kcny_per_site(self) -> float:
        return self.telemetry_capex_kcny_per_site + self.telemetry_om_kcny_per_site_yr * self.annuity_factor()

    def build_tariffs_TN(self, fb: FeederBenchmark) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pi_buy_TN, pi_sell_TN) of shape (120, N) in CNY/kWh."""
        n_days = len(fb.day_weights)
        N = fb.model.n_non_slack
        if self.tariff_mode == "uniform_retail":
            rt = default_tou_retail_tariff()
            pi_buy = np.tile(rt[:, None], (n_days, N))
            pi_sell = np.tile(default_export_tariff(self.midday_export_cny)[:, None], (n_days, N))
        elif self.tariff_mode == "zone_retail":
            zt = zone_retail_tariffs_24h()
            t24 = np.zeros((24, N), dtype=float)
            cls_names = ["Zone1", "Zone2", "Zone3"]
            for j in range(N):
                t24[:, j] = zt[cls_names[int(fb.load_class_idx[j])]]
            pi_buy = np.tile(t24, (n_days, 1))
            pi_sell = np.minimum(np.tile(default_export_tariff(self.midday_export_cny)[:, None], (n_days, N)), pi_buy - 0.04)
        elif self.tariff_mode == "wholesale":
            # Feeder-level marginal wholesale generation cost (zero retail volumetric transfer!)
            # Night valley 0.30, midday solar depression 0.25, flat 0.42, morning/evening peak 0.68
            wh = np.full(24, 0.42, dtype=float)
            for h in (0, 1, 2, 3, 4, 5, 6, 23):
                wh[h] = 0.30
            for h in (10, 11, 12, 13, 14, 15):
                wh[h] = self.midday_export_cny
            for h in (8, 9, 17, 18, 19, 20, 21):
                wh[h] = 0.68
            pi_buy = np.tile(wh[:, None], (n_days, N))
            pi_sell = np.tile(np.minimum(wh, wh - 0.02)[:, None], (n_days, N))
        else:
            raise ValueError(f"Unknown tariff_mode: {self.tariff_mode}")
        return pi_buy, pi_sell


def _build_sparse_tree_matrix(model: RadialDistFlowModel) -> Tuple[sp.csc_matrix, np.ndarray]:
    """Exact sparse radial incidence matrix M = B^{-1} (<= 2N nonzeros) and root-indicator vector."""
    N = model.n_non_slack
    rows_m, cols_m, vals_m = [], [], []
    is_root_child = np.zeros(N, dtype=float)
    for i in range(N):
        rows_m.append(i); cols_m.append(i); vals_m.append(1.0)
        pidx = int(model.parent_idx[i])
        if pidx >= 0:
            rows_m.append(pidx); cols_m.append(i); vals_m.append(-1.0)
        else:
            is_root_child[i] = 1.0
    M_sp = sp.csc_matrix((vals_m, (rows_m, cols_m)), shape=(N, N))
    return M_sp, is_root_child


def compute_brownfield_reference(
    fb: FeederBenchmark,
    econ: V6EconConfig,
    v0_pu: Optional[float] = None,
    base_pv_mw: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Evaluate the existing brownfield network (existing PV only, zero new capex, unity PF,
    physical DC/AC clipping) to serve as the exact counterfactual reference for incremental
    investor NPV/IRR and incremental DSO loss savings.
    """
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    w_t = np.repeat(fb.day_weights, 24)
    pi_buy, pi_sell = econ.build_tariffs_TN(fb)

    s_inv = base_pv / econ.dc_ac_ratio
    p_pv_ac = np.minimum(np.outer(fb.pv_profile_pu, base_pv), s_inv[None, :])
    vm, ld, loss_mw, sub_p = batched_exact_ac_pf(
        fb.model, v0, p_pv_ac - fb.p_load_mw, -fb.q_load_mvar
    )

    base_no_pv_bill = float(np.sum(w_t[:, None] * pi_buy * fb.p_load_mw) * 1000.0)
    net_dem = fb.p_load_mw - p_pv_ac
    g_in = np.maximum(net_dem, 0.0)
    g_out = np.maximum(-net_dem, 0.0)
    exist_bill_saving = base_no_pv_bill - float(np.sum(w_t[:, None] * pi_buy * g_in) * 1000.0)
    exist_export_rev = float(np.sum(w_t[:, None] * pi_sell * g_out) * 1000.0)
    exist_loss_mwh = float(np.sum(w_t * loss_mw))
    # Also compute zero-PV baseline loss for reference
    _, _, loss_zero_mw, _ = batched_exact_ac_pf(fb.model, v0, -fb.p_load_mw, -fb.q_load_mvar)
    zero_pv_loss_mwh = float(np.sum(w_t * loss_zero_mw))

    return {
        "exist_pv_mw": float(np.sum(base_pv)),
        "exist_yr1_rev_cny": exist_bill_saving + exist_export_rev,
        "exist_bill_saving_cny": exist_bill_saving,
        "exist_export_rev_cny": exist_export_rev,
        "exist_loss_mwh": exist_loss_mwh,
        "zero_pv_loss_mwh": zero_pv_loss_mwh,
        "exist_ac_max_v_pu": float(np.max(vm)),
        "exist_ac_min_v_pu": float(np.min(vm)),
        "exist_ac_max_load_pct": float(np.max(ld)),
        "base_no_pv_bill_cny": base_no_pv_bill,
    }


def solve_v6_strategy(
    fb: FeederBenchmark,
    econ: V6EconConfig,
    strategy_name: str,
    flex_bus_mask: np.ndarray,
    bess_bus_mask: np.ndarray,
    mandate_new_ratio: Optional[np.ndarray] = None,  # (N,) MWh per MW of NEW PV only!
    allow_oltc: bool = False,
    fixed_pf_absorbing: Optional[float] = None,      # e.g. 0.95 -> Q = -tan(acos(0.95))*P, no curt
    volt_watt_only: bool = False,                    # Q = 0, allow active curtailment <= 5%
    recond_branch_mask: Optional[np.ndarray] = None, # (N,) bool: branches upgraded (0.5x Z, 2x Smax)
    v0_pu: Optional[float] = None,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    brownfield_ref: Optional[Dict[str, float]] = None,
    allow_infeasible: bool = True,
    oltc_bounds: Tuple[float, float] = (0.97, 1.03),
    max_bess_hours_per_pv: float = 2.0,
) -> Dict:
    """
    Solve a V6 convex QP strategy with exact AC-PF verification, dual multiplier extraction,
    and full Stakeholder (Incremental Investor vs. DSO) DCF accounting.
    """
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    bf_ref = compute_brownfield_reference(fb, econ, v0_pu=v0, base_pv_mw=base_pv) if brownfield_ref is None else brownfield_ref

    # Optional reconductored network model copy (0.5x R, X and 2.0x S_max on upgraded branches)
    model = fb.model
    recond_km = 0.0
    recond_capex_wan = 0.0
    if recond_branch_mask is not None and np.any(recond_branch_mask):
        import copy as _cp
        model = _cp.deepcopy(fb.model)
        upg = np.asarray(recond_branch_mask, dtype=bool)
        model.r_pu = np.where(upg, 0.5 * model.r_pu, model.r_pu)
        model.x_pu = np.where(upg, 0.5 * model.x_pu, model.x_pu)
        model.s_max_mva = np.where(upg, 2.0 * model.s_max_mva, model.s_max_mva)
        model.R = model.B.T @ np.diag(model.r_pu) @ model.B
        model.X = model.B.T @ np.diag(model.x_pu) @ model.B
        recond_km = float(np.sum(fb.branch_length_km[upg]))
        unit_kcny = econ.recond_kcny_per_km_20kv if fb.vn_kv >= 18.0 else econ.recond_kcny_per_km_12kv
        recond_capex_wan = (recond_km * unit_kcny) / 10.0  # 10k CNY = wan

    T, N = fb.p_load_mw.shape
    n_days = len(fb.day_weights)
    w_t = np.repeat(fb.day_weights, 24)
    pi_buy, pi_sell = econ.build_tariffs_TN(fb)

    # Applicant buses with pending new PV expansion vs. unchanged legacy background DERs
    pv_idx = np.where(target_pv > base_pv + 1e-6)[0]
    bg_mask = (base_pv > 1e-6) & (target_pv <= base_pv + 1e-6)
    n_pv = len(pv_idx)
    S_pv = sp.csc_matrix((np.ones(n_pv), (pv_idx, np.arange(n_pv))), shape=(N, n_pv))

    # Fixed rigid AC injection of unchanged legacy background DERs (zero new capex, zero new telemetry)
    inv_ac_ratio = 1.0 / econ.dc_ac_ratio
    ac_prof = np.minimum(fb.pv_profile_pu, inv_ac_ratio)
    p_bg_ac = np.outer(ac_prof, np.where(bg_mask, base_pv, 0.0))  # (T, N)

    pv_cap_sub = cp.Variable(n_pv, nonneg=True)
    p_pv_sub = cp.Variable((T, n_pv), nonneg=True)
    q_pv_sub = cp.Variable((T, n_pv))
    # Only applicant PV buses can change export/import; non-applicant buses are fixed background!
    p_grid_in_sub = cp.Variable((T, n_pv), nonneg=True)
    p_grid_out_sub = cp.Variable((T, n_pv), nonneg=True)

    # Determine BESS active buses (strictly among expansion applicant buses!)
    cand_new_mask = target_pv > base_pv + 1e-6
    if mandate_new_ratio is not None:
        bess_idx = np.where((mandate_new_ratio > 1e-6) & cand_new_mask)[0]
    else:
        bess_idx = np.where(bess_bus_mask & cand_new_mask)[0]
    n_bess = len(bess_idx)
    has_bess = n_bess > 0

    constraints = [
        pv_cap_sub <= target_pv[pv_idx],
        pv_cap_sub >= base_pv[pv_idx],  # Brownfield monotonicity: existing PV cannot be demolished
    ]

    # Realistic DC/AC = 1.20 inverter nameplate & physical AC availability
    pv_ac_avail_sub = cp.outer(ac_prof, pv_cap_sub)
    s_inv_sub = inv_ac_ratio * pv_cap_sub
    constraints.append(p_pv_sub <= pv_ac_avail_sub)

    day_mask = (fb.pv_profile_pu > 1e-4).astype(float)
    night_t = np.where(fb.pv_profile_pu <= 1e-4)[0]
    if len(night_t) > 0:
        constraints.append(q_pv_sub[night_t, :] == 0.0)

    # Inverter mode logic
    if fixed_pf_absorbing is not None:
        # Passive fixed absorbing power factor (e.g. 0.95) across ALL PV sites, zero curtailment!
        pf = float(fixed_pf_absorbing)
        tan_phi = float(np.tan(np.arccos(pf)))
        # Physical AC active cap under fixed PF = min(gamma_dc, pf / dc_ac_ratio)
        ac_pf_prof = np.minimum(fb.pv_profile_pu, pf * inv_ac_ratio)
        constraints.append(p_pv_sub == cp.outer(ac_pf_prof, pv_cap_sub))
        constraints.append(q_pv_sub == -tan_phi * p_pv_sub)
        n_ctrl_sites = 0
    elif volt_watt_only:
        # Active curtailment only (Q = 0) on flex_bus_mask, rigid elsewhere
        flex_sub = flex_bus_mask[pv_idx]
        rigid_pos = np.where(~flex_sub)[0]
        flex_pos = np.where(flex_sub)[0]
        constraints.append(q_pv_sub == 0.0)
        if len(rigid_pos) > 0:
            constraints.append(p_pv_sub[:, rigid_pos] == pv_ac_avail_sub[:, rigid_pos])
        if len(flex_pos) > 0:
            avail_site = w_t @ pv_ac_avail_sub[:, flex_pos]
            disp_site = w_t @ p_pv_sub[:, flex_pos]
            constraints.append(disp_site >= (1.0 - econ.max_curtail_ratio) * avail_site)
        n_ctrl_sites = 0  # Autonomous local Volt-Watt droop needs no central DOE telemetry
    else:
        flex_sub = flex_bus_mask[pv_idx]
        rigid_pos = np.where(~flex_sub)[0]
        flex_pos = np.where(flex_sub)[0]
        if len(rigid_pos) > 0:
            constraints.append(p_pv_sub[:, rigid_pos] == pv_ac_avail_sub[:, rigid_pos])
            constraints.append(q_pv_sub[:, rigid_pos] == 0.0)
        if len(flex_pos) > 0:
            day_t = np.where(fb.pv_profile_pu > 1e-4)[0]
            s_inv_flex_d = cp.outer(np.ones(len(day_t)), s_inv_sub[flex_pos])
            q_fl = q_pv_sub[day_t, :][:, flex_pos]
            p_fl = p_pv_sub[day_t, :][:, flex_pos]
            constraints.append(q_fl <= econ.q_max_ratio * s_inv_flex_d)
            constraints.append(q_fl >= -econ.q_max_ratio * s_inv_flex_d)
            # Strictly inner vertex-exact 2-chord secant approximation of P^2 + Q^2 <= S_inv^2
            # passing through (1, 0), (sqrt(1-0.22^2), +-0.22), (sqrt(1-0.44^2), +-0.44):
            # EXACT P = 1.000*S_inv at Q = 0 (zero artificial clipping bias vs rigid inverters!)
            # and strictly inner (P^2 + Q^2 <= S_inv^2) everywhere on |Q| <= 0.44*S_inv.
            c1 = float(np.sqrt(1.0 - 0.22 ** 2))
            c2 = float(np.sqrt(1.0 - 0.44 ** 2))
            k1 = (1.0 - c1) / 0.22                # 0.111364
            k2 = (c1 - c2) / 0.22                 # 0.352282
            b2 = c1 + k2 * 0.22                   # 1.053002
            constraints.append(p_fl + k1 * q_fl <= s_inv_flex_d)
            constraints.append(p_fl - k1 * q_fl <= s_inv_flex_d)
            constraints.append(p_fl + k2 * q_fl <= b2 * s_inv_flex_d)
            constraints.append(p_fl - k2 * q_fl <= b2 * s_inv_flex_d)
            # Per-site annual discretionary curtailment <= max_curtail_ratio of AC-available energy
            avail_site = w_t @ pv_ac_avail_sub[:, flex_pos]
            disp_site = w_t @ p_pv_sub[:, flex_pos]
            constraints.append(disp_site >= (1.0 - econ.max_curtail_ratio) * avail_site)
        n_ctrl_sites = int(len(flex_pos))

    # BESS sizing & multi-day dispatch
    bess_c_rate = 1.0 / econ.bess_duration_h
    bess_eta = 0.95
    bess_soc_min, bess_soc_max, bess_soc_init = 0.10, 0.90, 0.25

    if has_bess:
        pv_pos_map = {int(b): k for k, b in enumerate(pv_idx)}
        bess_in_pv_pos = np.array([pv_pos_map[int(b)] for b in bess_idx], dtype=int)
        S_bess_to_pv = sp.csc_matrix((np.ones(n_bess), (bess_in_pv_pos, np.arange(n_bess))), shape=(n_pv, n_bess))

        if mandate_new_ratio is not None:
            # STRICTLY ON NEW PV CAPACITY ONLY (C_PV - C_exist), ZERO RETROACTIVE MANDATE!
            ratios_sub = mandate_new_ratio[bess_idx]
            new_pv_sub = pv_cap_sub[bess_in_pv_pos] - base_pv[bess_idx]
            bess_e_sub = cp.multiply(ratios_sub, new_pv_sub)
        else:
            bess_e_sub = cp.Variable(n_bess, nonneg=True)
            constraints.append(bess_e_sub <= max_bess_hours_per_pv * pv_cap_sub[bess_in_pv_pos])
        bess_p_sub = bess_c_rate * bess_e_sub

        p_ch_sub = cp.Variable((T, n_bess), nonneg=True)
        p_dis_sub = cp.Variable((T, n_bess), nonneg=True)
        soc_sub = cp.Variable((T, n_bess), nonneg=True)

        ones_T = np.ones((T, 1))
        constraints.append(p_ch_sub <= ones_T @ cp.reshape(bess_p_sub, (1, n_bess), order="C"))
        constraints.append(p_dis_sub <= ones_T @ cp.reshape(bess_p_sub, (1, n_bess), order="C"))
        constraints.append(soc_sub >= ones_T @ cp.reshape(bess_soc_min * bess_e_sub, (1, n_bess), order="C"))
        constraints.append(soc_sub <= ones_T @ cp.reshape(bess_soc_max * bess_e_sub, (1, n_bess), order="C"))
        # PV-coupled charging (shaves local midday PV injection)
        constraints.append(p_ch_sub <= p_pv_sub[:, bess_in_pv_pos])

        t_start = np.arange(0, T, 24)
        t_end = t_start + 23
        t_step = np.concatenate([np.arange(d * 24 + 1, (d + 1) * 24) for d in range(n_days)])
        t_prev = t_step - 1

        init_mat = np.ones((n_days, 1)) @ cp.reshape(bess_soc_init * bess_e_sub, (1, n_bess), order="C")
        constraints.append(
            soc_sub[t_start, :] == init_mat + bess_eta * p_ch_sub[t_start, :] - (1.0 / bess_eta) * p_dis_sub[t_start, :]
        )
        constraints.append(
            soc_sub[t_step, :] == soc_sub[t_prev, :] + bess_eta * p_ch_sub[t_step, :] - (1.0 / bess_eta) * p_dis_sub[t_step, :]
        )
        constraints.append(soc_sub[t_end, :] == init_mat)

        p_ch_on_pv = p_ch_sub @ S_bess_to_pv.T
        p_dis_on_pv = p_dis_sub @ S_bess_to_pv.T
    else:
        p_ch_on_pv = 0.0
        p_dis_on_pv = 0.0

    # Nodal active balance on PV buses only (non-PV buses have fixed net injection = -p_load!)
    constraints.append(p_grid_in_sub - p_grid_out_sub == fb.p_load_mw[:, pv_idx] + p_ch_on_pv - p_pv_sub - p_dis_on_pv)
    constraints.append(p_grid_out_sub <= p_pv_sub + p_dis_on_pv)

    # Lift net injections to full (T, N): non-applicant buses carry fixed (-p_load + p_bg_ac)
    p_load_nonpv = fb.p_load_mw.copy()
    p_load_nonpv[:, pv_idx] = 0.0
    p_net = (p_grid_out_sub - p_grid_in_sub) @ S_pv.T + p_bg_ac - p_load_nonpv
    q_net = (q_pv_sub @ S_pv.T) - fb.q_load_mvar

    # Sparse exact LinDistFlow network physics
    M_sp, is_root_child = _build_sparse_tree_matrix(model)
    P_br = cp.Variable((T, N))
    Q_br = cp.Variable((T, N))
    v_sq = cp.Variable((T, N))

    if allow_oltc:
        # 2-step diurnal OLTC per day: daytime (h 8..16) tap vs off-peak tap (max 2 ops/day!)
        v0_day_sq = cp.Variable(n_days)
        v0_ngt_sq = cp.Variable(n_days)
        constraints.append(v0_day_sq >= oltc_bounds[0] ** 2)
        constraints.append(v0_day_sq <= oltc_bounds[1] ** 2)
        constraints.append(v0_ngt_sq >= oltc_bounds[0] ** 2)
        constraints.append(v0_ngt_sq <= oltc_bounds[1] ** 2)
        # Map (n_days,) -> (T,) via sparse indicator matrices
        rows_d, cols_d, rows_n, cols_n = [], [], [], []
        for d in range(n_days):
            for h in range(24):
                t = d * 24 + h
                if 8 <= h <= 16:
                    rows_d.append(t); cols_d.append(d)
                else:
                    rows_n.append(t); cols_n.append(d)
        S_day = sp.csc_matrix((np.ones(len(rows_d)), (rows_d, cols_d)), shape=(T, n_days))
        S_ngt = sp.csc_matrix((np.ones(len(rows_n)), (rows_n, cols_n)), shape=(T, n_days))
        v0_sq_T = S_day @ v0_day_sq + S_ngt @ v0_ngt_sq
        root_rhs_mat = cp.outer(v0_sq_T, is_root_child)
    else:
        v0_sq_T = None
        root_rhs_mat = np.outer(np.full(T, v0 ** 2), is_root_child)

    v_max_ldf = fb.v_max_pu - fb.v_ldf_buffer_pu
    v_min_ldf = fb.v_min_pu + 0.002

    constraints.append(P_br @ M_sp.T == -p_net)
    constraints.append(Q_br @ M_sp.T == -q_net)
    constraints.append(
        v_sq @ M_sp == root_rhs_mat
        - 2.0 * (cp.multiply(model.r_pu[None, :], P_br) + cp.multiply(model.x_pu[None, :], Q_br))
    )
    c_vmin = (v_sq >= v_min_ldf ** 2)
    c_vmax = (v_sq <= v_max_ldf ** 2)
    constraints.append(c_vmin)
    constraints.append(c_vmax)

    # Inscribed regular 8-gon thermal constraints (strictly inner: cos(pi/8) = 0.9239, scaled
    # with 0.98 * S_max; applied across all branches where prospective peak loading > 25%,
    # plus exact box bounds on remaining lightly loaded branches -> 10x faster on 108-bus!)
    t_pk = int(np.argmax(fb.pv_profile_pu))
    p_prosp_pk = np.minimum(fb.pv_profile_pu[t_pk] * target_pv, target_pv / econ.dc_ac_ratio)
    br_p_max = np.maximum(np.abs(model.B @ (p_prosp_pk - fb.p_load_mw[t_pk])), np.abs(model.B @ fb.p_peak_mw))
    hot_br = np.where((br_p_max / np.maximum(model.s_max_mva, 1e-9)) > 0.25)[0]
    s_box = model.s_max_mva[None, :] * 0.98
    constraints.extend([P_br <= s_box, -P_br <= s_box, Q_br <= s_box, -Q_br <= s_box])
    if len(hot_br) > 0:
        s_in8 = model.s_max_mva[None, hot_br] * 0.98 * float(np.cos(np.pi / 8.0))
        inv_s2 = float(np.sqrt(0.5))
        Pb_h = P_br[:, hot_br]
        Qb_h = Q_br[:, hot_br]
        constraints.extend([
            inv_s2 * (Pb_h + Qb_h) <= s_in8,
            inv_s2 * (Pb_h - Qb_h) <= s_in8,
            inv_s2 * (-Pb_h + Qb_h) <= s_in8,
            inv_s2 * (-Pb_h - Qb_h) <= s_in8,
        ])

    # Substation reverse power limit (97% safety margin for AC losses)
    sub_rev_lim = fb.sub_rev_ratio * fb.sub_s_max_mva * 0.97
    constraints.append(cp.sum(p_net, axis=1) <= sub_rev_lim)

    # Objective: Minimize total annualized incremental system cost (10k CNY/yr)
    ann_pv_wan = cp.sum(pv_cap_sub - base_pv[pv_idx]) * (econ.annualized_pv_cny_per_kw() * 1000.0 / 1e4)
    if has_bess:
        ann_bess_wan = cp.sum(bess_e_sub) * (econ.annualized_bess_cny_per_kwh_allin() * 1000.0 / 1e4)
        bess_wear_wan = cp.sum(cp.multiply(w_t[:, None], p_ch_sub + p_dis_sub)) * (econ.bess_wear_cny_per_kwh * 1000.0 / 1e4)
    else:
        ann_bess_wan = 0.0
        bess_wear_wan = 0.0

    bill_in_wan = cp.sum(cp.multiply(w_t[:, None] * pi_buy[:, pv_idx], p_grid_in_sub)) * 0.1
    rev_out_wan = cp.sum(cp.multiply(w_t[:, None] * pi_sell[:, pv_idx], p_grid_out_sub)) * 0.1
    w_loss = (w_t[:, None] * (model.r_pu[None, :] / (v0 ** 2))) * (econ.loss_cost_cny_per_kwh * 0.1)
    loss_cost_wan = cp.sum(cp.multiply(w_loss, cp.square(P_br) + cp.square(Q_br)))

    total_obj = ann_pv_wan + ann_bess_wan + bess_wear_wan + bill_in_wan - rev_out_wan + loss_cost_wan
    prob = cp.Problem(cp.Minimize(total_obj), constraints)

    t0 = time.perf_counter()
    solved = False
    for sname in [cp.CLARABEL, cp.SCS]:
        try:
            if sname == cp.CLARABEL:
                prob.solve(solver=sname, verbose=False, tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-6)
            else:
                prob.solve(solver=sname, verbose=False)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                solved = True
                break
            if sname == cp.CLARABEL and prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                break
        except Exception:
            continue
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if not solved:
        if allow_infeasible:
            return {
                "strategy": strategy_name,
                "feeder": fb.short_name,
                "feasible": False,
                "status": str(prob.status),
                "solve_ms": solve_ms,
                "v0_pu": v0,
                "n_ctrl_sites": n_ctrl_sites,
            }
        raise RuntimeError(f"{strategy_name} on {fb.short_name} failed: {prob.status}")

    # Extract primal & dual solutions (including unchanged legacy background DERs)
    pv_cap_full = np.where(bg_mask, base_pv, 0.0)
    pv_cap_full[pv_idx] = np.maximum(np.asarray(pv_cap_sub.value, dtype=float), 0.0)
    new_pv_full = np.maximum(pv_cap_full - base_pv, 0.0)

    p_pv_out = p_bg_ac.copy()
    q_pv_out = np.zeros((T, N), dtype=float)
    p_pv_out[:, pv_idx] = np.maximum(np.asarray(p_pv_sub.value, dtype=float), 0.0)
    q_pv_out[:, pv_idx] = np.asarray(q_pv_sub.value, dtype=float)

    bess_e_full = np.zeros(N, dtype=float)
    bess_p_full = np.zeros(N, dtype=float)
    p_ch_out = np.zeros((T, N), dtype=float)
    p_dis_out = np.zeros((T, N), dtype=float)
    soc_out = np.zeros((T, N), dtype=float)
    if has_bess:
        bess_e_full[bess_idx] = np.maximum(np.asarray(bess_e_sub.value, dtype=float), 0.0)
        bess_p_full[bess_idx] = np.maximum(np.asarray(bess_p_sub.value, dtype=float), 0.0)
        p_ch_out[:, bess_idx] = np.maximum(np.asarray(p_ch_sub.value, dtype=float), 0.0)
        p_dis_out[:, bess_idx] = np.maximum(np.asarray(p_dis_sub.value, dtype=float), 0.0)
        soc_out[:, bess_idx] = np.maximum(np.asarray(soc_sub.value, dtype=float), 0.0)

    v0_vec = np.sqrt(np.maximum(np.asarray(v0_sq_T.value, dtype=float), 0.5)) if allow_oltc else np.full(T, v0)
    lambda_vmax = np.zeros((T, N), dtype=float)
    if c_vmax.dual_value is not None:
        lambda_vmax = np.maximum(np.asarray(c_vmax.dual_value, dtype=float), 0.0)

    # Exact nonlinear AC power flow verification across all 120 hours
    p_inj = p_pv_out + p_dis_out - p_ch_out - fb.p_load_mw
    q_inj = q_pv_out - fb.q_load_mvar
    ac_vm, ac_ld, ac_loss_mw, ac_sub_p = batched_exact_ac_pf(model, v0, p_inj, q_inj, v0_vec=v0_vec)

    # Separate DC/AC inverter clipping vs discretionary network curtailment
    pv_dc_avail = np.outer(fb.pv_profile_pu, pv_cap_full)
    pv_ac_avail = np.minimum(pv_dc_avail, (pv_cap_full / econ.dc_ac_ratio)[None, :])
    ann_dc_mwh = float(np.sum(w_t[:, None] * pv_dc_avail))
    ann_ac_avail_mwh = float(np.sum(w_t[:, None] * pv_ac_avail))
    ann_pv_disp_mwh = float(np.sum(w_t[:, None] * p_pv_out))
    dc_clip_pct = max(0.0, ann_dc_mwh - ann_ac_avail_mwh) / max(ann_dc_mwh, 1e-9) * 100.0
    net_curt_pct = max(0.0, ann_ac_avail_mwh - ann_pv_disp_mwh) / max(ann_ac_avail_mwh, 1e-9) * 100.0

    # Incremental Stakeholder Economics (strictly above brownfield existing PV!)
    net_dem = fb.p_load_mw + p_ch_out - p_pv_out - p_dis_out
    g_in = np.maximum(net_dem, 0.0)
    g_out = np.maximum(-net_dem, 0.0)
    yr1_bill_sav_cny = bf_ref["base_no_pv_bill_cny"] - float(np.sum(w_t[:, None] * pi_buy * g_in) * 1000.0)
    yr1_export_cny = float(np.sum(w_t[:, None] * pi_sell * g_out) * 1000.0)
    yr1_total_rev_cny = yr1_bill_sav_cny + yr1_export_cny
    yr1_inc_rev_cny = yr1_total_rev_cny - bf_ref["exist_yr1_rev_cny"]

    # Incremental investor capex (new PV + new BESS ONLY; zero sunk existing PV capex!)
    new_pv_kw = float(np.sum(new_pv_full) * 1000.0)
    bess_kwh = float(np.sum(bess_e_full) * 1000.0)
    bess_kw = float(np.sum(bess_p_full) * 1000.0)
    e_c, p_c = econ.bess_e_p_capex()
    inc_pv_capex = new_pv_kw * econ.pv_capex_cny_per_kw
    bess_capex = bess_kwh * e_c + bess_kw * p_c
    inc_capex = inc_pv_capex + bess_capex
    inc_om_yr = inc_pv_capex * econ.pv_om_rate + bess_capex * econ.bess_om_rate
    bess_wear_yr = float(np.sum(w_t[:, None] * (p_ch_out + p_dis_out)) * 1000.0 * econ.bess_wear_cny_per_kwh)

    # 25-year Incremental Investor DCF
    N_yr = econ.project_life_yr
    cf = np.zeros(N_yr + 1, dtype=float)
    cf[0] = -inc_capex
    for y in range(1, N_yr + 1):
        deg = (1.0 - econ.pv_annual_degradation) ** (y - 1)
        rev_y = yr1_inc_rev_cny * deg
        cost_y = inc_om_yr + bess_wear_yr
        if bess_capex > 0 and y == econ.bess_life_yr:
            cost_y += bess_capex * econ.bess_replacement_ratio
        cf[y] = rev_y - cost_y
    yrs = np.arange(N_yr + 1)
    inc_inv_npv_mcny = float(np.sum(cf / ((1.0 + econ.discount_rate) ** yrs)) / 1e6)

    # True Incremental Investor IRR (only meaningful when inc_capex > 0)
    inc_irr_pct = float("nan")
    if inc_capex > 1e3:
        def _npv_r(r):
            return float(np.sum(cf / ((1.0 + r) ** yrs)))
        try:
            if _npv_r(-0.5) * _npv_r(3.0) < 0:
                inc_irr_pct = float(brentq(_npv_r, -0.5, 3.0) * 100.0)
        except ValueError:
            inc_irr_pct = float("nan")

    # Separate DSO Account (25-yr PV in M CNY):
    #   + Incremental active-loss savings vs brownfield existing baseline
    #   - Telemetry / RTU / DOE hardware + O&M on controlled PV sites
    #   - Reconductoring capex (if any)
    ann_loss_mwh = float(np.sum(w_t * ac_loss_mw))
    ann_loss_sav_cny = (bf_ref["exist_loss_mwh"] - ann_loss_mwh) * 1000.0 * econ.loss_cost_cny_per_kwh
    af25 = econ.annuity_factor()
    dso_loss_pv_mcny = (ann_loss_sav_cny * af25) / 1e6
    dso_tel_pv_mcny = (n_ctrl_sites * econ.telemetry_pv_kcny_per_site() * 1000.0) / 1e6
    dso_recond_pv_mcny = (recond_capex_wan * 1e4) / 1e6
    dso_npv_mcny = dso_loss_pv_mcny - dso_tel_pv_mcny - dso_recond_pv_mcny

    # Combined System Incremental NPV (Investor + DSO, strictly excluding retail transfer double-count disclosure)
    # Also log volumetric bill transfer memo (yr1 incremental bill savings paid by utility customers)
    inc_bill_transfer_yr1_mcny = (yr1_bill_sav_cny - bf_ref["exist_bill_saving_cny"]) / 1e6
    comb_inc_npv_mcny = inc_inv_npv_mcny + dso_npv_mcny
    comb_inc_npv_notel_mcny = inc_inv_npv_mcny + dso_loss_pv_mcny - dso_recond_pv_mcny

    # Equivalent full cycles/yr of installed BESS
    ann_bess_dis_mwh = float(np.sum(w_t[:, None] * p_dis_out))
    bess_efc_yr = ann_bess_dis_mwh / max(float(np.sum(bess_e_full)), 1e-9) if bess_kwh > 1.0 else 0.0

    return {
        "strategy": strategy_name,
        "feeder": fb.short_name,
        "feasible": True,
        "status": str(prob.status),
        "solve_ms": solve_ms,
        "v0_pu": v0,
        "oltc_v0_min": float(np.min(v0_vec)),
        "oltc_v0_max": float(np.max(v0_vec)),
        "pv_total_mw": float(np.sum(pv_cap_full)),
        "pv_new_mw": float(np.sum(new_pv_full)),
        "bess_total_mwh": float(np.sum(bess_e_full)),
        "bess_total_mw": float(np.sum(bess_p_full)),
        "bess_efc_yr": bess_efc_yr,
        "n_ctrl_sites": n_ctrl_sites,
        "recond_km": recond_km,
        "dc_clip_pct": dc_clip_pct,
        "net_curt_pct": net_curt_pct,
        "ac_max_v_pu": float(np.max(ac_vm)),
        "ac_min_v_pu": float(np.min(ac_vm)),
        "ac_max_load_pct": float(np.max(ac_ld)),
        "ac_max_sub_rev_mw": float(max(0.0, -np.min(ac_sub_p))),
        "ann_loss_mwh": ann_loss_mwh,
        "inc_capex_mcny": inc_capex / 1e6,
        "inc_inv_npv_mcny": inc_inv_npv_mcny,
        "inc_irr_pct": inc_irr_pct,
        "dso_loss_pv_mcny": dso_loss_pv_mcny,
        "dso_tel_pv_mcny": dso_tel_pv_mcny,
        "dso_recond_pv_mcny": dso_recond_pv_mcny,
        "dso_npv_mcny": dso_npv_mcny,
        "comb_inc_npv_mcny": comb_inc_npv_mcny,
        "comb_inc_npv_notel_mcny": comb_inc_npv_notel_mcny,
        "inc_bill_transfer_yr1_mcny": inc_bill_transfer_yr1_mcny,
        # Arrays for downstream audits & plots
        "pv_cap_mw": pv_cap_full,
        "bess_e_mwh": bess_e_full,
        "bess_p_mw": bess_p_full,
        "p_pv_mw": p_pv_out,
        "q_pv_mvar": q_pv_out,
        "p_ch_mw": p_ch_out,
        "p_dis_mw": p_dis_out,
        "soc_mwh": soc_out,
        "v0_vec": v0_vec,
        "lambda_vmax": lambda_vmax,
    }


def compute_telemetry_breakeven_kcny(
    res_zonal: Dict,
    res_all: Dict,
    econ: V6EconConfig,
) -> float:
    """
    Exact per-site telemetry capex c_tel* (kCNY/site, assuming O&M = 10%/yr of capex) at which
    exempting Green-zone sites becomes strictly net-positive for Combined Incremental NPV:
      Delta_NPV_notel(All - Zonal) = Delta_n_sites * c_tel* * (1 + 0.10 * AF_25) / 1000.
    Returns 0.0 if Zonal already equals/beats All before telemetry savings.
    """
    dn_sites = int(res_all["n_ctrl_sites"] - res_zonal["n_ctrl_sites"])
    if dn_sites <= 0:
        return float("nan")
    npv_gap_kcny = (res_all["comb_inc_npv_notel_mcny"] - res_zonal["comb_inc_npv_notel_mcny"]) * 1000.0
    if npv_gap_kcny <= 0.0:
        return 0.0
    pv_factor = 1.0 + 0.10 * econ.annuity_factor()
    return float(npv_gap_kcny / (dn_sites * pv_factor))


def compute_reconductoring_mask(
    fb: FeederBenchmark,
    econ: V6EconConfig,
    v0_pu: Optional[float] = None,
) -> np.ndarray:
    """
    Identify the minimal contiguous trunk/lateral branch set whose upgrade (0.5x Z, 2x S_max)
    brings unmitigated full target PV below U_max and 98% thermal loading (wires baseline).
    """
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    t_pk = int(np.argmax(fb.pv_profile_pu))
    s_inv = fb.target_pv_mw / econ.dc_ac_ratio
    p_pv_pk = np.minimum(fb.pv_profile_pu[t_pk] * fb.target_pv_mw, s_inv)
    p_net = p_pv_pk - fb.p_load_mw[t_pk]
    q_net = -fb.q_load_mvar[t_pk]

    model = fb.model
    N = model.n_non_slack
    r_cur = model.r_pu.copy()
    x_cur = model.x_pu.copy()
    s_cur = model.s_max_mva.copy()
    upg = np.zeros(N, dtype=bool)

    P_br = -(model.B @ p_net)
    Q_br = -(model.B @ q_net)
    S_br = np.sqrt(P_br ** 2 + Q_br ** 2)

    # First upgrade any thermally overloaded branch
    for j in range(N):
        if S_br[j] > 0.96 * s_cur[j]:
            upg[j] = True
            r_cur[j] *= 0.5; x_cur[j] *= 0.5; s_cur[j] *= 2.0

    # Then greedily upgrade branches contributing largest voltage rise onto the worst bus
    for _ in range(N):
        R_cur = model.B.T @ np.diag(r_cur) @ model.B
        X_cur = model.B.T @ np.diag(x_cur) @ model.B
        v2 = v0 ** 2 + 2.0 * (R_cur @ p_net + X_cur @ q_net)
        vm = np.sqrt(np.maximum(v2, 0.1))
        if float(np.max(vm)) <= fb.v_max_pu - fb.v_ldf_buffer_pu:
            break
        worst_bus = int(np.argmax(vm))
        # Branches on path to worst_bus that have reverse power (P_br < 0 -> voltage rise!) and not yet upgraded
        on_path = np.where((model.B[:, worst_bus] > 0.5) & (~upg))[0]
        if len(on_path) == 0:
            break
        # Pick branch with largest voltage-rise contribution per km upgraded: (-r * P_br) / length_km
        contrib = np.maximum(-r_cur[on_path] * P_br[on_path], 0.0) / np.maximum(fb.branch_length_km[on_path], 0.05)
        pick = on_path[int(np.argmax(contrib))]
        upg[pick] = True
        r_cur[pick] *= 0.5; x_cur[pick] *= 0.5; s_cur[pick] *= 2.0

    return upg


def verify_8760h_operation(
    fb: FeederBenchmark,
    econ: V6EconConfig,
    plan_res: Dict,
    flex_bus_mask: np.ndarray,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Full 8,760-hour (365 consecutive days, continuous live SOC) operational validation of a
    5-day-planned design (fixed pv_cap, bess_e, bess_p) on exact nonlinear AC power flow!

    Operating policy at each hour t in 0..8759:
      1. BESS TOU dispatch (PV-coupled charging during low-price midday PV surplus hours,
         discharging during high-price evening/morning peak hours) respecting continuous live SOC.
      2. Voltage-aware reactive absorption (Volt-Var) + extra BESS charging + minimal DOE
         active curtailment on flex_bus_mask whenever exact AC-PF detects U > U_max - 0.002.
      3. Full exact batched nonlinear AC-PF verification across ALL 8,760 hours!
    """
    pv_8760, pl_8760, ql_8760 = generate_annual_8760_profiles(fb, seed=seed)
    N = fb.model.n_non_slack
    H = 8760
    pv_cap = plan_res["pv_cap_mw"]
    bess_e = plan_res["bess_e_mwh"]
    bess_p = plan_res["bess_p_mw"]
    s_inv = pv_cap / econ.dc_ac_ratio
    eta = 0.95
    soc_min = 0.10 * bess_e
    soc_max = 0.90 * bess_e
    b_act = bess_e > 1e-6

    # Build 24-h tariffs repeated for 365 days
    pi_buy_120, pi_sell_120 = econ.build_tariffs_TN(fb)
    pi_buy_24 = pi_buy_120[:24, :]
    pi_sell_24 = pi_sell_120[:24, :]
    pi_buy_8760 = np.tile(pi_buy_24, (365, 1))
    pi_sell_8760 = np.tile(pi_sell_24, (365, 1))

    # Available AC PV (with DC/AC clipping)
    pv_dc = np.outer(pv_8760, pv_cap)
    pv_ac = np.minimum(pv_dc, s_inv[None, :])

    # Continuous-SOC hourly dispatch across 8,760 hours
    p_pv = pv_ac.copy()
    q_pv = np.zeros((H, N), dtype=float)
    p_ch = np.zeros((H, N), dtype=float)
    p_dis = np.zeros((H, N), dtype=float)
    soc = np.zeros((H, N), dtype=float)

    soc_cur = 0.25 * bess_e
    # Price threshold for discharging (evening peak >= 0.88 or wholesale >= 0.60)
    peak_hr_mask = pi_buy_24[:, 0] >= (0.85 if econ.tariff_mode != "wholesale" else 0.60)
    midday_hr_mask = np.isin(np.arange(24), [10, 11, 12, 13, 14, 15])

    flex_idx = np.where(flex_bus_mask & (pv_cap > 1e-6))[0]
    R_mat = fb.model.R
    X_mat = fb.model.X
    v0 = fb.v0_pu
    v_tgt = fb.v_max_pu - 0.0020

    # Pre-pass: fast greedy TOU continuous-SOC schedule
    for t in range(H):
        h = t % 24
        if np.any(b_act):
            if midday_hr_mask[h]:
                # Charge from local PV surplus (up to power & headroom)
                headroom = np.maximum((soc_max - soc_cur) / eta, 0.0)
                surplus = np.maximum(pv_ac[t] - pl_8760[t], 0.0)
                # Prefer charging surplus first, then remaining PV up to full afternoon target
                ch_des = np.where(surplus > 1e-5, surplus, 0.5 * pv_ac[t])
                ch_t = np.minimum(np.minimum(ch_des, bess_p), np.minimum(headroom, pv_ac[t]))
                p_ch[t] = ch_t
                soc_cur = np.clip(soc_cur + eta * ch_t, soc_min, soc_max)
            elif peak_hr_mask[h]:
                avail_e = np.maximum((soc_cur - soc_min) * eta, 0.0)
                # Discharge to serve local load at peak retail tariff (avoiding low-price export)
                dis_des = np.minimum(pl_8760[t], bess_p) if econ.tariff_mode != "wholesale" else bess_p
                dis_t = np.minimum(dis_des, avail_e)
                p_dis[t] = dis_t
                soc_cur = np.clip(soc_cur - dis_t / eta, soc_min, soc_max)
        soc[t] = soc_cur

    # First exact batched AC-PF pass across ALL 8,760 hours (<0.5 s!)
    vm_init, ld_init, _, _ = batched_exact_ac_pf(
        fb.model, v0, p_pv + p_dis - p_ch - pl_8760, q_pv - ql_8760
    )

    # Corrective real-time flexible control on any hour exceeding v_tgt (using Volt-Var -> extra BESS -> DOE)
    viol_hours = np.where(np.max(vm_init, axis=1) > v_tgt)[0]
    for t in viol_hours:
        if len(flex_idx) == 0:
            continue
        # Step 1: Proactive Volt-Var Q absorption on flex buses proportional to local voltage excess
        vm_t = vm_init[t].copy()
        for _ in range(4):
            exc = float(np.max(vm_t) - v_tgt)
            if exc <= 0.0:
                break
            worst_i = int(np.argmax(vm_t))
            # Absorb Q on flex buses first
            q_lim = econ.q_max_ratio * s_inv[flex_idx]
            sens_q = np.maximum(X_mat[worst_i, flex_idx], 0.0)
            if np.sum(sens_q) > 1e-9:
                # Proportional Q reduction
                dq = -np.minimum(q_lim + q_pv[t, flex_idx], (exc * v0 * 1.15) * sens_q / max(np.sum(sens_q ** 2), 1e-9))
                q_pv[t, flex_idx] = np.clip(q_pv[t, flex_idx] + dq, -q_lim, 0.0)
                # Enforce inverter S_inv circle: p_pv <= sqrt(S_inv^2 - q_pv^2)
                p_cap_s = np.sqrt(np.maximum(s_inv[flex_idx] ** 2 - q_pv[t, flex_idx] ** 2, 0.0))
                p_pv[t, flex_idx] = np.minimum(p_pv[t, flex_idx], p_cap_s)
            vm_t_arr, _, _, _ = batched_exact_ac_pf(
                fb.model, v0, p_pv[t] + p_dis[t] - p_ch[t] - pl_8760[t], q_pv[t] - ql_8760[t]
            )
            vm_t = vm_t_arr[0]
            exc = float(np.max(vm_t) - v_tgt)
            if exc <= 0.0:
                break
            # Step 2: Minimal DOE active curtailment on flex buses (sensitivity-weighted)
            worst_i = int(np.argmax(vm_t))
            sens_p = np.maximum(R_mat[worst_i, flex_idx], 0.0)
            if np.sum(sens_p) > 1e-9:
                dp = np.minimum(p_pv[t, flex_idx], (exc * v0 * 1.05) * sens_p / max(np.sum(sens_p ** 2), 1e-9))
                p_pv[t, flex_idx] = np.maximum(p_pv[t, flex_idx] - dp, 0.0)
            vm_t_arr, _, _, _ = batched_exact_ac_pf(
                fb.model, v0, p_pv[t] + p_dis[t] - p_ch[t] - pl_8760[t], q_pv[t] - ql_8760[t]
            )
            vm_t = vm_t_arr[0]

    # Final exact AC-PF verification across ALL 8,760 hours!
    vm_f, ld_f, loss_f, sub_f = batched_exact_ac_pf(
        fb.model, v0, p_pv + p_dis - p_ch - pl_8760, q_pv - ql_8760
    )

    # Compute 8,760-h financial & operational metrics
    base_no_pv_bill = float(np.sum(pi_buy_8760 * pl_8760) * 1000.0)
    net_dem = pl_8760 + p_ch - p_pv - p_dis
    g_in = np.maximum(net_dem, 0.0)
    g_out = np.maximum(-net_dem, 0.0)
    yr1_rev_8760_mcny = (base_no_pv_bill - float(np.sum(pi_buy_8760 * g_in) * 1000.0) + float(np.sum(pi_sell_8760 * g_out) * 1000.0)) / 1e6

    # Compare against 5-day planning yr1 total rev
    w_t = np.repeat(fb.day_weights, 24)
    net_dem_5d = fb.p_load_mw + plan_res["p_ch_mw"] - plan_res["p_pv_mw"] - plan_res["p_dis_mw"]
    yr1_rev_5d_mcny = (
        float(np.sum(w_t[:, None] * pi_buy_120 * fb.p_load_mw) * 1000.0)
        - float(np.sum(w_t[:, None] * pi_buy_120 * np.maximum(net_dem_5d, 0.0)) * 1000.0)
        + float(np.sum(w_t[:, None] * pi_sell_120 * np.maximum(-net_dem_5d, 0.0)) * 1000.0)
    ) / 1e6

    ann_ac_avail_8760 = float(np.sum(pv_ac))
    ann_disp_8760 = float(np.sum(p_pv))
    curt_8760_pct = max(0.0, ann_ac_avail_8760 - ann_disp_8760) / max(ann_ac_avail_8760, 1e-9) * 100.0
    efc_8760 = float(np.sum(p_dis)) / max(float(np.sum(bess_e)), 1e-9) if np.sum(bess_e) > 1e-6 else 0.0
    n_viol_h = int(np.sum(np.max(vm_f, axis=1) > fb.v_max_pu + 1e-6))

    return {
        "n_hours": H,
        "ac_max_v_8760_pu": float(np.max(vm_f)),
        "ac_min_v_8760_pu": float(np.min(vm_f)),
        "ac_max_load_8760_pct": float(np.max(ld_f)),
        "viol_hours_8760": n_viol_h,
        "curt_8760_pct": curt_8760_pct,
        "efc_8760_yr": efc_8760,
        "efc_5day_yr": float(plan_res["bess_efc_yr"]),
        "yr1_rev_8760_mcny": yr1_rev_8760_mcny,
        "yr1_rev_5day_mcny": yr1_rev_5d_mcny,
        "rev_diff_pct": (yr1_rev_8760_mcny - yr1_rev_5d_mcny) / max(yr1_rev_5d_mcny, 1e-9) * 100.0,
        "ann_loss_8760_mwh": float(np.sum(loss_f)),
        "soc_daily_p50_end": float(np.median(soc[23::24, b_act] / bess_e[b_act]) * 100.0) if np.any(b_act) else 0.0,
        "soc_trace_8760_avg_pct": np.mean(soc[:, b_act] / bess_e[b_act], axis=1) * 100.0 if np.any(b_act) else np.zeros(H),
    }
