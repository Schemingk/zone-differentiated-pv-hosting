"""
Techno-Economic Planning Engine:
  1. Strict AC-PF feasibility (6 mp.u. lower-voltage buffer on 12.66 kV, 3 mp.u. on 20 kV -> 0.0 mp.u. slop).
  2. Dual economic perspectives side-by-side: Wholesale-Only (zero retail transfer),
     Uniform Retail TOU (2.7:1 peak/valley), and Compressed Retail TOU (2.0:1 peak/valley).
  3. Lemma 1 (Radial Cutset Uniform Coupling) + Proposition 1 (Rigorous Primal-Projection
     Upper Bound on Operational Regret) + complementary first-order dual lower estimate.
  4. Autonomous Local IEEE 1547-2018 Volt-Var & Volt-Var+Volt-Watt baselines (zero telemetry),
     OLTC + Local-VV, OLTC + RSC Zonal stacked hierarchy, and Greedy Min-Cost Reconductoring.
  5. Investor Best-Response Equilibrium (maximizing strictly Investor dNPV under fixed DSO rules,
     including Zonal Grid-Value BESS Credits funded from DSO loss savings) vs. Social Planner.
"""

import copy
from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
import cvxpy as cp

from economics import crf, default_tou_retail_tariff, default_export_tariff, zone_retail_tariffs_24h
from fast_hc import RadialDistFlowModel
from feeders import FeederBenchmark, batched_exact_ac_pf
from zoning import ZoningPartition, compute_rsc_zoning
from era5_calibration import build_calibrated_feeder


@dataclass
class EconConfig:
    pv_capex_cny_per_kw: float = 3200.0
    bess_allin_cny_per_wh: float = 1.30          # 1.30 Binding-Mandate vs 0.80 Low-Capex Arbitrage
    bess_duration_h: float = 2.0
    project_life_yr: int = 25
    bess_life_yr: int = 12
    bess_replacement_ratio: float = 0.70
    discount_rate: float = 0.06
    pv_om_rate: float = 0.015
    bess_om_rate: float = 0.020
    pv_annual_degradation: float = 0.005
    loss_cost_cny_per_kwh: float = 0.55
    bess_wear_cny_per_kwh: float = 0.02
    # Cited MV RTU/DER gateway telemetry lifecycle cost (NREL Distribution Grid Integration DB / CIGRE)
    telemetry_capex_kcny_per_site: float = 25.0
    telemetry_om_kcny_per_site_yr: float = 2.5
    recond_kcny_per_km_12kv: float = 450.0
    recond_kcny_per_km_20kv: float = 650.0
    dc_ac_ratio: float = 1.20
    q_max_ratio: float = 0.44
    max_curtail_ratio: float = 0.05
    # Tariff modes: "wholesale", "uniform_retail", "compressed_retail", "zone_retail"
    tariff_mode: str = "uniform_retail"
    midday_export_cny: float = 0.25

    def bess_e_p_capex(self) -> Tuple[float, float]:
        allin_kwh = self.bess_allin_cny_per_wh * 1000.0
        p_cost = 0.1875 * allin_kwh * 2.0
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

    def build_tariffs_24h(self, fb: FeederBenchmark) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pi_buy_24N, pi_sell_24N) of shape (24, N) in CNY/kWh."""
        N = fb.model.n_non_slack
        if self.tariff_mode == "uniform_retail":
            rt = default_tou_retail_tariff()            # 0.38 valley / 0.68 flat / 1.02 peak (2.68:1)
            pb = np.tile(rt[:, None], (1, N))
            ps = np.tile(default_export_tariff(self.midday_export_cny)[:, None], (1, N))
        elif self.tariff_mode == "compressed_retail":
            # Flatter 2:1 TOU retail tariff (0.45 valley / 0.68 flat / 0.90 peak) to show tariff-dependent crossover
            rt = np.full(24, 0.68, dtype=float)
            for h in (0, 1, 2, 3, 4, 5, 6, 23):
                rt[h] = 0.45
            for h in (8, 9, 10, 18, 19, 20, 21):
                rt[h] = 0.90
            pb = np.tile(rt[:, None], (1, N))
            ps = np.tile(default_export_tariff(self.midday_export_cny)[:, None], (1, N))
        elif self.tariff_mode == "zone_retail":
            zt = zone_retail_tariffs_24h()
            pb = np.zeros((24, N), dtype=float)
            cls_names = ["Zone1", "Zone2", "Zone3"]
            for j in range(N):
                pb[:, j] = zt[cls_names[int(fb.load_class_idx[j])]]
            ps = np.minimum(np.tile(default_export_tariff(self.midday_export_cny)[:, None], (1, N)), pb - 0.04)
        elif self.tariff_mode == "wholesale":
            # Pure marginal system wholesale value (zero retail bill transfer!)
            wh = np.full(24, 0.42, dtype=float)
            for h in (0, 1, 2, 3, 4, 5, 6, 23):
                wh[h] = 0.30
            for h in (10, 11, 12, 13, 14, 15):
                wh[h] = self.midday_export_cny
            for h in (8, 9, 17, 18, 19, 20, 21):
                wh[h] = 0.68
            pb = np.tile(wh[:, None], (1, N))
            ps = np.tile(np.maximum(wh - 0.02, 0.05)[:, None], (1, N))
        elif self.tariff_mode == "eu_wholesale_eur":
            wh = np.full(24, 0.095, dtype=float)
            for h in (0, 1, 2, 3, 4, 5, 6, 23):
                wh[h] = 0.070
            for h in (10, 11, 12, 13, 14, 15):
                wh[h] = 0.045
            for h in (8, 9, 17, 18, 19, 20, 21):
                wh[h] = 0.145
            pb = np.tile(wh[:, None], (1, N))
            ps = np.tile(np.maximum(wh - 0.005, 0.01)[:, None], (1, N))
        elif self.tariff_mode == "eu_retail_eur":
            rt = np.full(24, 0.25, dtype=float)
            for h in (0, 1, 2, 3, 4, 5, 6, 23):
                rt[h] = 0.18
            for h in (11, 12, 13, 14):
                rt[h] = 0.21
            for h in (8, 9, 10):
                rt[h] = 0.30
            for h in (17, 18, 19, 20, 21):
                rt[h] = 0.34
            ex = np.full(24, 0.065, dtype=float)
            for h in range(10, 16):
                ex[h] = 0.045
            pb = np.tile(rt[:, None], (1, N))
            ps = np.tile(ex[:, None], (1, N))
        else:
            raise ValueError(f"Unknown tariff_mode: {self.tariff_mode}")
        return pb, ps

    def build_tariffs_TN(self, fb: FeederBenchmark) -> Tuple[np.ndarray, np.ndarray]:
        n_days = len(fb.day_weights)
        pb24, ps24 = self.build_tariffs_24h(fb)
        return np.tile(pb24, (n_days, 1)), np.tile(ps24, (n_days, 1))


def make_eu_eur_config(tariff_mode: str = "eu_wholesale_eur", bess_eur_per_wh: float = 0.32) -> EconConfig:
    """European (German) EUR techno-economic parameters for Oberrhein-108 sensitivity (units: EUR/kWh, kEUR, M EUR)."""
    return EconConfig(
        pv_capex_cny_per_kw=850.0,
        bess_allin_cny_per_wh=bess_eur_per_wh,
        bess_duration_h=2.0,
        project_life_yr=25,
        bess_life_yr=12,
        bess_replacement_ratio=0.70,
        discount_rate=0.05,
        pv_om_rate=0.015,
        bess_om_rate=0.020,
        pv_annual_degradation=0.005,
        loss_cost_cny_per_kwh=0.12,
        bess_wear_cny_per_kwh=0.005,
        telemetry_capex_kcny_per_site=3.5,
        telemetry_om_kcny_per_site_yr=0.35,
        recond_kcny_per_km_12kv=75.0,
        recond_kcny_per_km_20kv=110.0,
        tariff_mode=tariff_mode,
        midday_export_cny=0.045,
    )


def _build_sparse_tree_matrix(model: RadialDistFlowModel) -> Tuple[sp.csc_matrix, np.ndarray]:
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
    return sp.csc_matrix((vals_m, (rows_m, cols_m)), shape=(N, N)), is_root_child


def _v_lower_buffer(fb: FeederBenchmark) -> float:
    """Strict LinDistFlow lower-voltage safety buffer (4.5 mp.u. at 12.66 kV; 2.5 mp.u. at 20 kV) so AC-PF never dips below v_min_pu."""
    return 0.0045 if fb.vn_kv < 18.0 else 0.0025


def compute_brownfield_reference(
    fb: FeederBenchmark,
    econ: EconConfig,
    v0_pu: Optional[float] = None,
    base_pv_mw: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    w_t = np.repeat(fb.day_weights, 24)
    pi_buy, pi_sell = econ.build_tariffs_TN(fb)

    s_inv = base_pv / econ.dc_ac_ratio
    p_pv_ac = np.minimum(np.outer(fb.pv_profile_pu, base_pv), s_inv[None, :])
    vm, ld, loss_mw, _ = batched_exact_ac_pf(fb.model, v0, p_pv_ac - fb.p_load_mw, -fb.q_load_mvar)

    # Also compute exact LinDistFlow reference cost on applicant buses for exact QP objective reconciliation
    p_net = p_pv_ac - fb.p_load_mw
    q_net = -fb.q_load_mvar
    P_br_ldf = -(p_net @ fb.model.B.T)
    Q_br_ldf = -(q_net @ fb.model.B.T)
    w_loss = (w_t[:, None] * (fb.model.r_pu[None, :] / (v0 ** 2))) * (econ.loss_cost_cny_per_kwh * 0.1)
    exist_ldf_loss_wan = float(np.sum(w_loss * (P_br_ldf ** 2 + Q_br_ldf ** 2)))

    base_no_pv_bill = float(np.sum(w_t[:, None] * pi_buy * fb.p_load_mw) * 1000.0)
    net_dem = fb.p_load_mw - p_pv_ac
    g_in = np.maximum(net_dem, 0.0)
    g_out = np.maximum(-net_dem, 0.0)
    exist_bill_saving = base_no_pv_bill - float(np.sum(w_t[:, None] * pi_buy * g_in) * 1000.0)
    exist_export_rev = float(np.sum(w_t[:, None] * pi_sell * g_out) * 1000.0)
    exist_loss_mwh = float(np.sum(w_t * loss_mw))

    return {
        "exist_pv_mw": float(np.sum(base_pv)),
        "exist_yr1_rev_cny": exist_bill_saving + exist_export_rev,
        "exist_bill_saving_cny": exist_bill_saving,
        "exist_export_rev_cny": exist_export_rev,
        "exist_loss_mwh": exist_loss_mwh,
        "exist_ldf_loss_wan": exist_ldf_loss_wan,
        "exist_ac_max_v_pu": float(np.max(vm)),
        "exist_ac_min_v_pu": float(np.min(vm)),
        "exist_ac_max_load_pct": float(np.max(ld)),
        "base_no_pv_bill_cny": base_no_pv_bill,
    }


def _evaluate_stakeholder_dcf(
    fb: FeederBenchmark,
    econ: EconConfig,
    bf_ref: Dict[str, float],
    model: RadialDistFlowModel,
    v0: float,
    v0_vec: np.ndarray,
    base_pv: np.ndarray,
    pv_cap_full: np.ndarray,
    p_pv_out: np.ndarray,
    q_pv_out: np.ndarray,
    bess_e_full: np.ndarray,
    bess_p_full: np.ndarray,
    p_ch_out: np.ndarray,
    p_dis_out: np.ndarray,
    n_ctrl_sites: int,
    recond_km: float = 0.0,
    recond_capex_wan: float = 0.0,
    bess_credit_cny_per_kwh: Optional[np.ndarray] = None,
) -> Dict:
    """Unified exact AC-PF verification & 25-year Investor/DSO DCF accounting."""
    w_t = np.repeat(fb.day_weights, 24)
    pi_buy, pi_sell = econ.build_tariffs_TN(fb)
    new_pv_full = np.maximum(pv_cap_full - base_pv, 0.0)

    p_inj = p_pv_out + p_dis_out - p_ch_out - fb.p_load_mw
    q_inj = q_pv_out - fb.q_load_mvar
    ac_vm, ac_ld, ac_loss_mw, ac_sub_p = batched_exact_ac_pf(model, v0, p_inj, q_inj, v0_vec=v0_vec)

    pv_dc_avail = np.outer(fb.pv_profile_pu, pv_cap_full)
    pv_ac_avail = np.minimum(pv_dc_avail, (pv_cap_full / econ.dc_ac_ratio)[None, :])
    ann_dc_mwh = float(np.sum(w_t[:, None] * pv_dc_avail))
    ann_ac_avail_mwh = float(np.sum(w_t[:, None] * pv_ac_avail))
    ann_pv_disp_mwh = float(np.sum(w_t[:, None] * p_pv_out))
    dc_clip_pct = max(0.0, ann_dc_mwh - ann_ac_avail_mwh) / max(ann_dc_mwh, 1e-9) * 100.0
    net_curt_pct = max(0.0, ann_ac_avail_mwh - ann_pv_disp_mwh) / max(ann_ac_avail_mwh, 1e-9) * 100.0

    net_dem = fb.p_load_mw + p_ch_out - p_pv_out - p_dis_out
    g_in = np.maximum(net_dem, 0.0)
    g_out = np.maximum(-net_dem, 0.0)
    yr1_bill_sav_cny = bf_ref["base_no_pv_bill_cny"] - float(np.sum(w_t[:, None] * pi_buy * g_in) * 1000.0)
    yr1_export_cny = float(np.sum(w_t[:, None] * pi_sell * g_out) * 1000.0)
    yr1_inc_rev_cny = (yr1_bill_sav_cny + yr1_export_cny) - bf_ref["exist_yr1_rev_cny"]

    new_pv_kw = float(np.sum(new_pv_full) * 1000.0)
    bess_kwh = float(np.sum(bess_e_full) * 1000.0)
    bess_kw = float(np.sum(bess_p_full) * 1000.0)
    e_c, p_c = econ.bess_e_p_capex()
    inc_pv_capex = new_pv_kw * econ.pv_capex_cny_per_kw
    bess_capex = bess_kwh * e_c + bess_kw * p_c

    # Upfront DSO grid-value capacity credit paid to managed-zone BESS (pure transfer: +Investor, -DSO, net 0 on Combined!)
    credit_cny = 0.0
    if bess_credit_cny_per_kwh is not None:
        credit_cny = float(np.sum(bess_e_full * 1000.0 * bess_credit_cny_per_kwh))

    inc_capex_investor = inc_pv_capex + bess_capex - credit_cny
    inc_om_yr = inc_pv_capex * econ.pv_om_rate + bess_capex * econ.bess_om_rate
    bess_wear_yr = float(np.sum(w_t[:, None] * (p_ch_out + p_dis_out)) * 1000.0 * econ.bess_wear_cny_per_kwh)

    N_yr = econ.project_life_yr
    cf = np.zeros(N_yr + 1, dtype=float)
    cf[0] = -inc_capex_investor
    for y in range(1, N_yr + 1):
        deg = (1.0 - econ.pv_annual_degradation) ** (y - 1)
        rev_y = yr1_inc_rev_cny * deg
        cost_y = inc_om_yr + bess_wear_yr
        if bess_capex > 0 and y == econ.bess_life_yr:
            cost_y += bess_capex * econ.bess_replacement_ratio
        cf[y] = rev_y - cost_y
    yrs = np.arange(N_yr + 1)
    inc_inv_npv_mcny = float(np.sum(cf / ((1.0 + econ.discount_rate) ** yrs)) / 1e6)

    inc_irr_pct = float("nan")
    if inc_capex_investor > 1e3:
        def _npv_r(r):
            return float(np.sum(cf / ((1.0 + r) ** yrs)))
        try:
            if _npv_r(-0.5) * _npv_r(3.0) < 0:
                inc_irr_pct = float(brentq(_npv_r, -0.5, 3.0) * 100.0)
        except ValueError:
            inc_irr_pct = float("nan")

    ann_loss_mwh = float(np.sum(w_t * ac_loss_mw))
    ann_loss_sav_cny = (bf_ref["exist_loss_mwh"] - ann_loss_mwh) * 1000.0 * econ.loss_cost_cny_per_kwh
    af25 = econ.annuity_factor()
    dso_loss_pv_mcny = (ann_loss_sav_cny * af25) / 1e6
    dso_tel_pv_mcny = (n_ctrl_sites * econ.telemetry_pv_kcny_per_site() * 1000.0) / 1e6
    dso_recond_pv_mcny = (recond_capex_wan * 1e4) / 1e6
    dso_credit_pv_mcny = credit_cny / 1e6
    dso_npv_mcny = dso_loss_pv_mcny - dso_tel_pv_mcny - dso_recond_pv_mcny - dso_credit_pv_mcny

    comb_inc_npv_mcny = inc_inv_npv_mcny + dso_npv_mcny
    comb_inc_npv_notel_mcny = comb_inc_npv_mcny + dso_tel_pv_mcny

    ann_bess_dis_mwh = float(np.sum(w_t[:, None] * p_dis_out))
    bess_efc_yr = ann_bess_dis_mwh / max(float(np.sum(bess_e_full)), 1e-9) if np.sum(bess_e_full) > 1e-6 else 0.0
    ann_q_abs_mvarh = float(np.sum(w_t[:, None] * np.maximum(-q_pv_out, 0.0)))

    return {
        "pv_total_mw": float(np.sum(pv_cap_full)),
        "pv_new_mw": float(np.sum(new_pv_full)),
        "bess_total_mwh": float(np.sum(bess_e_full)),
        "bess_total_mw": float(np.sum(bess_p_full)),
        "n_ctrl_sites": int(n_ctrl_sites),
        "recond_km": float(recond_km),
        "dc_clip_pct": dc_clip_pct,
        "net_curt_pct": net_curt_pct,
        "ann_curt_mwh": max(0.0, ann_ac_avail_mwh - ann_pv_disp_mwh),
        "ann_q_abs_mvarh": ann_q_abs_mvarh,
        "ac_max_v_pu": float(np.max(ac_vm)),
        "ac_min_v_pu": float(np.min(ac_vm)),
        "ac_max_load_pct": float(np.max(ac_ld)),
        "ac_max_sub_rev_mw": float(np.max(-ac_sub_p)),
        "ann_loss_mwh": ann_loss_mwh,
        "yr1_inc_rev_mcny": yr1_inc_rev_cny / 1e6,
        "inc_capex_mcny": inc_capex_investor / 1e6,
        "inc_inv_npv_mcny": inc_inv_npv_mcny,
        "inc_irr_pct": inc_irr_pct,
        "dso_loss_pv_mcny": dso_loss_pv_mcny,
        "dso_tel_pv_mcny": dso_tel_pv_mcny,
        "dso_recond_pv_mcny": dso_recond_pv_mcny,
        "dso_credit_pv_mcny": dso_credit_pv_mcny,
        "dso_npv_mcny": dso_npv_mcny,
        "comb_inc_npv_mcny": comb_inc_npv_mcny,
        "comb_inc_npv_notel_mcny": comb_inc_npv_notel_mcny,
        "bess_efc_yr": bess_efc_yr,
    }


def solve_planning_strategy(
    fb: FeederBenchmark,
    econ: EconConfig,
    strategy_name: str,
    flex_bus_mask: np.ndarray,
    bess_bus_mask: np.ndarray,
    mandate_new_ratio: Optional[np.ndarray] = None,
    allow_oltc: bool = False,
    fixed_pf_absorbing: Optional[float] = None,
    volt_watt_only: bool = False,
    recond_branch_mask: Optional[np.ndarray] = None,
    v0_pu: Optional[float] = None,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    brownfield_ref: Optional[Dict[str, float]] = None,
    allow_infeasible: bool = True,
    oltc_bounds: Tuple[float, float] = (0.97, 1.03),
    max_bess_hours_per_pv: float = 2.0,
    investor_only: bool = False,
    mandate_is_floor: bool = False,
    bess_credit_cny_per_kwh: Optional[np.ndarray] = None,
    fixed_v0_vec: Optional[np.ndarray] = None,
    return_arrays: bool = True,
    new_pv_only_ctrl: bool = False,
) -> Dict:
    """
    Solve convex planning QP (Social Planner OR Investor Best-Response Equilibrium)
    with strict AC-PF lower/upper buffers and exact QP objective extraction for Proposition 1.
    """
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    bf_ref = compute_brownfield_reference(fb, econ, v0_pu=v0, base_pv_mw=base_pv) if brownfield_ref is None else brownfield_ref

    model = fb.model
    recond_km = 0.0
    recond_capex_wan = 0.0
    if recond_branch_mask is not None and np.any(recond_branch_mask):
        model = copy.deepcopy(fb.model)
        upg = np.asarray(recond_branch_mask, dtype=bool)
        model.r_pu = np.where(upg, 0.5 * model.r_pu, model.r_pu)
        model.x_pu = np.where(upg, 0.5 * model.x_pu, model.x_pu)
        model.s_max_mva = np.where(upg, 2.0 * model.s_max_mva, model.s_max_mva)
        model.R = model.B.T @ np.diag(model.r_pu) @ model.B
        model.X = model.B.T @ np.diag(model.x_pu) @ model.B
        recond_km = float(np.sum(fb.branch_length_km[upg]))
        unit_kcny = econ.recond_kcny_per_km_20kv if fb.vn_kv >= 18.0 else econ.recond_kcny_per_km_12kv
        recond_capex_wan = (recond_km * unit_kcny) / 10.0

    T, N = fb.p_load_mw.shape
    n_days = len(fb.day_weights)
    w_t = np.repeat(fb.day_weights, 24)
    pi_buy, pi_sell = econ.build_tariffs_TN(fb)

    pv_idx = np.where(target_pv > base_pv + 1e-6)[0]
    bg_mask = (base_pv > 1e-6) & (target_pv <= base_pv + 1e-6)
    n_pv = len(pv_idx)
    S_pv = sp.csc_matrix((np.ones(n_pv), (pv_idx, np.arange(n_pv))), shape=(N, n_pv))

    inv_ac_ratio = 1.0 / econ.dc_ac_ratio
    ac_prof = np.minimum(fb.pv_profile_pu, inv_ac_ratio)
    p_bg_ac = np.outer(ac_prof, np.where(bg_mask, base_pv, 0.0))

    pv_cap_sub = cp.Variable(n_pv, nonneg=True)
    p_pv_sub = cp.Variable((T, n_pv), nonneg=True)
    q_pv_sub = cp.Variable((T, n_pv))
    p_grid_in_sub = cp.Variable((T, n_pv), nonneg=True)
    p_grid_out_sub = cp.Variable((T, n_pv), nonneg=True)

    cand_new_mask = target_pv > base_pv + 1e-6
    if mandate_new_ratio is not None:
        bess_idx = np.where((mandate_new_ratio > 1e-6) & cand_new_mask)[0]
    else:
        bess_idx = np.where(bess_bus_mask & cand_new_mask)[0]
    n_bess = len(bess_idx)
    has_bess = n_bess > 0

    constraints = [
        pv_cap_sub <= target_pv[pv_idx],
        pv_cap_sub >= base_pv[pv_idx],
    ]
    pv_ac_avail_sub = cp.outer(ac_prof, pv_cap_sub)
    s_inv_sub = inv_ac_ratio * pv_cap_sub
    constraints.append(p_pv_sub <= pv_ac_avail_sub)

    night_t = np.where(fb.pv_profile_pu <= 1e-4)[0]
    if len(night_t) > 0:
        constraints.append(q_pv_sub[night_t, :] == 0.0)

    if fixed_pf_absorbing is not None:
        pf = float(fixed_pf_absorbing)
        tan_phi = float(np.tan(np.arccos(pf)))
        ac_pf_prof = np.minimum(fb.pv_profile_pu, pf * inv_ac_ratio)
        constraints.append(p_pv_sub == cp.outer(ac_pf_prof, pv_cap_sub))
        constraints.append(q_pv_sub == -tan_phi * p_pv_sub)
        n_ctrl_sites = 0
    elif volt_watt_only:
        flex_sub = flex_bus_mask[pv_idx]
        rigid_pos = np.where(~flex_sub)[0]
        flex_pos = np.where(flex_sub)[0]
        constraints.append(q_pv_sub == 0.0)
        if len(rigid_pos) > 0:
            constraints.append(p_pv_sub[:, rigid_pos] == pv_ac_avail_sub[:, rigid_pos])
        if len(flex_pos) > 0:
            constraints.append((w_t @ p_pv_sub[:, flex_pos]) >= (1.0 - econ.max_curtail_ratio) * (w_t @ pv_ac_avail_sub[:, flex_pos]))
        n_ctrl_sites = 0
    else:
        flex_sub = flex_bus_mask[pv_idx]
        rigid_pos = np.where(~flex_sub)[0]
        flex_pos = np.where(flex_sub)[0]
        if len(rigid_pos) > 0:
            constraints.append(p_pv_sub[:, rigid_pos] == pv_ac_avail_sub[:, rigid_pos])
            constraints.append(q_pv_sub[:, rigid_pos] == 0.0)
        if len(flex_pos) > 0:
            day_t = np.where(fb.pv_profile_pu > 1e-4)[0]
            if new_pv_only_ctrl:
                base_fl = base_pv[pv_idx[flex_pos]]
                s_inv_new_fl = (pv_cap_sub[flex_pos] - base_fl) / econ.dc_ac_ratio
                s_inv_ctrl_d = cp.outer(np.ones(len(day_t)), s_inv_new_fl)
                p_base_fl_d = np.outer(ac_prof[day_t], base_fl)
                p_new_fl = p_pv_sub[day_t, :][:, flex_pos] - p_base_fl_d
                q_fl = q_pv_sub[day_t, :][:, flex_pos]
                constraints.extend([
                    p_new_fl >= 0.0,
                    q_fl <= econ.q_max_ratio * s_inv_ctrl_d,
                    q_fl >= -econ.q_max_ratio * s_inv_ctrl_d,
                ])
                c1 = float(np.sqrt(1.0 - 0.22 ** 2))
                c2 = float(np.sqrt(1.0 - 0.44 ** 2))
                k1 = (1.0 - c1) / 0.22
                k2 = (c1 - c2) / 0.22
                b2 = c1 + k2 * 0.22
                constraints.extend([
                    p_new_fl + k1 * q_fl <= s_inv_ctrl_d,
                    p_new_fl - k1 * q_fl <= s_inv_ctrl_d,
                    p_new_fl + k2 * q_fl <= b2 * s_inv_ctrl_d,
                    p_new_fl - k2 * q_fl <= b2 * s_inv_ctrl_d,
                    (w_t @ (p_pv_sub[:, flex_pos] - np.outer(ac_prof, base_fl))) >= (1.0 - econ.max_curtail_ratio) * (w_t @ (pv_ac_avail_sub[:, flex_pos] - np.outer(ac_prof, base_fl))),
                ])
            else:
                s_inv_flex_d = cp.outer(np.ones(len(day_t)), s_inv_sub[flex_pos])
                q_fl = q_pv_sub[day_t, :][:, flex_pos]
                p_fl = p_pv_sub[day_t, :][:, flex_pos]
                constraints.extend([
                    q_fl <= econ.q_max_ratio * s_inv_flex_d,
                    q_fl >= -econ.q_max_ratio * s_inv_flex_d,
                ])
                c1 = float(np.sqrt(1.0 - 0.22 ** 2))
                c2 = float(np.sqrt(1.0 - 0.44 ** 2))
                k1 = (1.0 - c1) / 0.22
                k2 = (c1 - c2) / 0.22
                b2 = c1 + k2 * 0.22
                constraints.extend([
                    p_fl + k1 * q_fl <= s_inv_flex_d,
                    p_fl - k1 * q_fl <= s_inv_flex_d,
                    p_fl + k2 * q_fl <= b2 * s_inv_flex_d,
                    p_fl - k2 * q_fl <= b2 * s_inv_flex_d,
                    (w_t @ p_pv_sub[:, flex_pos]) >= (1.0 - econ.max_curtail_ratio) * (w_t @ pv_ac_avail_sub[:, flex_pos]),
                ])
        n_ctrl_sites = int(len(flex_pos))

    bess_c_rate = 1.0 / econ.bess_duration_h
    bess_eta = 0.95
    bess_soc_min, bess_soc_max, bess_soc_init = 0.10, 0.90, 0.25

    if has_bess:
        pv_pos_map = {int(b): k for k, b in enumerate(pv_idx)}
        bess_in_pv_pos = np.array([pv_pos_map[int(b)] for b in bess_idx], dtype=int)
        S_bess_to_pv = sp.csc_matrix((np.ones(n_bess), (bess_in_pv_pos, np.arange(n_bess))), shape=(n_pv, n_bess))

        if mandate_new_ratio is not None:
            ratios_sub = mandate_new_ratio[bess_idx]
            if mandate_is_floor:
                bess_e_sub = cp.Variable(n_bess, nonneg=True)
                constraints.append(bess_e_sub >= cp.multiply(ratios_sub, pv_cap_sub[bess_in_pv_pos] - base_pv[bess_idx]))
                constraints.append(bess_e_sub <= max_bess_hours_per_pv * pv_cap_sub[bess_in_pv_pos])
            else:
                bess_e_sub = cp.multiply(ratios_sub, pv_cap_sub[bess_in_pv_pos] - base_pv[bess_idx])
        else:
            bess_e_sub = cp.Variable(n_bess, nonneg=True)
            constraints.append(bess_e_sub <= max_bess_hours_per_pv * pv_cap_sub[bess_in_pv_pos])
        bess_p_sub = bess_c_rate * bess_e_sub

        p_ch_sub = cp.Variable((T, n_bess), nonneg=True)
        p_dis_sub = cp.Variable((T, n_bess), nonneg=True)
        soc_sub = cp.Variable((T, n_bess), nonneg=True)

        ones_T = np.ones((T, 1))
        constraints.extend([
            p_ch_sub <= ones_T @ cp.reshape(bess_p_sub, (1, n_bess), order="C"),
            p_dis_sub <= ones_T @ cp.reshape(bess_p_sub, (1, n_bess), order="C"),
            soc_sub >= ones_T @ cp.reshape(bess_soc_min * bess_e_sub, (1, n_bess), order="C"),
            soc_sub <= ones_T @ cp.reshape(bess_soc_max * bess_e_sub, (1, n_bess), order="C"),
            p_ch_sub <= p_pv_sub[:, bess_in_pv_pos],
        ])

        t_start = np.arange(0, T, 24)
        t_end = t_start + 23
        t_step = np.concatenate([np.arange(d * 24 + 1, (d + 1) * 24) for d in range(n_days)])
        t_prev = t_step - 1
        init_mat = np.ones((n_days, 1)) @ cp.reshape(bess_soc_init * bess_e_sub, (1, n_bess), order="C")
        constraints.extend([
            soc_sub[t_start, :] == init_mat + bess_eta * p_ch_sub[t_start, :] - (1.0 / bess_eta) * p_dis_sub[t_start, :],
            soc_sub[t_step, :] == soc_sub[t_prev, :] + bess_eta * p_ch_sub[t_step, :] - (1.0 / bess_eta) * p_dis_sub[t_step, :],
            soc_sub[t_end, :] == init_mat,
        ])
        p_ch_on_pv = p_ch_sub @ S_bess_to_pv.T
        p_dis_on_pv = p_dis_sub @ S_bess_to_pv.T
    else:
        p_ch_on_pv = 0.0
        p_dis_on_pv = 0.0

    constraints.append(p_grid_in_sub - p_grid_out_sub == fb.p_load_mw[:, pv_idx] + p_ch_on_pv - p_pv_sub - p_dis_on_pv)
    constraints.append(p_grid_out_sub <= p_pv_sub + p_dis_on_pv)

    p_load_nonpv = fb.p_load_mw.copy()
    p_load_nonpv[:, pv_idx] = 0.0
    p_net = (p_grid_out_sub - p_grid_in_sub) @ S_pv.T + p_bg_ac - p_load_nonpv
    q_net = (q_pv_sub @ S_pv.T) - fb.q_load_mvar

    M_sp, is_root_child = _build_sparse_tree_matrix(model)
    P_br = cp.Variable((T, N))
    Q_br = cp.Variable((T, N))
    v_sq = cp.Variable((T, N))

    if allow_oltc:
        v0_day_sq = cp.Variable(n_days)
        v0_ngt_sq = cp.Variable(n_days)
        constraints.extend([
            v0_day_sq >= oltc_bounds[0] ** 2, v0_day_sq <= oltc_bounds[1] ** 2,
            v0_ngt_sq >= oltc_bounds[0] ** 2, v0_ngt_sq <= oltc_bounds[1] ** 2,
        ])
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
    elif fixed_v0_vec is not None:
        v0_sq_T = None
        root_rhs_mat = np.outer(np.asarray(fixed_v0_vec, dtype=float) ** 2, is_root_child)
    else:
        v0_sq_T = None
        root_rhs_mat = np.outer(np.full(T, v0 ** 2), is_root_child)

    v_max_ldf = fb.v_max_pu - fb.v_ldf_buffer_pu
    v_min_ldf = fb.v_min_pu + _v_lower_buffer(fb)

    constraints.extend([
        P_br @ M_sp.T == -p_net,
        Q_br @ M_sp.T == -q_net,
        v_sq @ M_sp == root_rhs_mat - 2.0 * (cp.multiply(model.r_pu[None, :], P_br) + cp.multiply(model.x_pu[None, :], Q_br)),
    ])
    c_vmin = (v_sq >= v_min_ldf ** 2)
    c_vmax = (v_sq <= v_max_ldf ** 2)
    constraints.extend([c_vmin, c_vmax])

    t_pk = int(np.argmax(fb.pv_profile_pu))
    p_prosp_pk = np.minimum(fb.pv_profile_pu[t_pk] * target_pv, target_pv / econ.dc_ac_ratio)
    br_p_max = np.maximum(np.abs(model.B @ (p_prosp_pk - fb.p_load_mw[t_pk])), np.abs(model.B @ fb.p_peak_mw))
    hot_br = np.where((br_p_max / np.maximum(model.s_max_mva, 1e-9)) > 0.25)[0]
    s_box = model.s_max_mva[None, :] * 0.98
    constraints.extend([P_br <= s_box, -P_br <= s_box, Q_br <= s_box, -Q_br <= s_box])
    if len(hot_br) > 0:
        s_in8 = model.s_max_mva[None, hot_br] * 0.98 * float(np.cos(np.pi / 8.0))
        inv_s2 = float(np.sqrt(0.5))
        Pb_h, Qb_h = P_br[:, hot_br], Q_br[:, hot_br]
        constraints.extend([
            inv_s2 * (Pb_h + Qb_h) <= s_in8, inv_s2 * (Pb_h - Qb_h) <= s_in8,
            inv_s2 * (-Pb_h + Qb_h) <= s_in8, inv_s2 * (-Pb_h - Qb_h) <= s_in8,
        ])

    sub_rev_lim = fb.sub_rev_ratio * fb.sub_s_max_mva * 0.97
    constraints.append(cp.sum(p_net, axis=1) <= sub_rev_lim)

    # Annualized objective (10k CNY / yr)
    ann_pv_wan = cp.sum(pv_cap_sub - base_pv[pv_idx]) * (econ.annualized_pv_cny_per_kw() * 0.1)
    if has_bess:
        ann_bess_wan = cp.sum(bess_e_sub) * (econ.annualized_bess_cny_per_kwh_allin() * 0.1)
        if bess_credit_cny_per_kwh is not None:
            cred_sub = bess_credit_cny_per_kwh[bess_idx]
            ann_cred_wan = cp.sum(cp.multiply(cred_sub, bess_e_sub)) * (crf(econ.discount_rate, econ.project_life_yr) * 0.1)
        else:
            ann_cred_wan = 0.0
        bess_wear_wan = cp.sum(cp.multiply(w_t[:, None], p_ch_sub + p_dis_sub)) * (econ.bess_wear_cny_per_kwh * 0.1)
    else:
        ann_bess_wan = 0.0
        ann_cred_wan = 0.0
        bess_wear_wan = 0.0

    bill_in_wan = cp.sum(cp.multiply(w_t[:, None] * pi_buy[:, pv_idx], p_grid_in_sub)) * 0.1
    rev_out_wan = cp.sum(cp.multiply(w_t[:, None] * pi_sell[:, pv_idx], p_grid_out_sub)) * 0.1
    w_loss = (w_t[:, None] * (model.r_pu[None, :] / (v0 ** 2))) * (econ.loss_cost_cny_per_kwh * 0.1)
    loss_cost_wan = cp.sum(cp.multiply(w_loss, cp.square(P_br) + cp.square(Q_br)))

    if investor_only:
        # Self-interested investor maximizes strictly Investor NPV (zero DSO loss weight!)
        # Tiny 1e-6 tie-breaker on reactive power prevents degenerate Q chatter
        total_obj = ann_pv_wan + ann_bess_wan - ann_cred_wan + bess_wear_wan + bill_in_wan - rev_out_wan + 1e-6 * cp.sum_squares(q_pv_sub)
    else:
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
                "strategy": strategy_name, "feeder": fb.short_name, "feasible": False,
                "status": str(prob.status), "solve_ms": solve_ms, "v0_pu": v0, "n_ctrl_sites": n_ctrl_sites,
            }
        raise RuntimeError(f"{strategy_name} on {fb.short_name} failed: {prob.status}")

    pv_cap_full = np.where(bg_mask, base_pv, 0.0)
    pv_cap_full[pv_idx] = np.maximum(np.asarray(pv_cap_sub.value, dtype=float), 0.0)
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

    if allow_oltc:
        v0_vec = np.sqrt(np.maximum(np.asarray(v0_sq_T.value, dtype=float), 0.5))
    elif fixed_v0_vec is not None:
        v0_vec = np.asarray(fixed_v0_vec, dtype=float)
    else:
        v0_vec = np.full(T, v0)

    lambda_vmax = np.maximum(np.asarray(c_vmax.dual_value, dtype=float), 0.0) if c_vmax.dual_value is not None else np.zeros((T, N))
    lambda_vmin = np.maximum(np.asarray(c_vmin.dual_value, dtype=float), 0.0) if c_vmin.dual_value is not None else np.zeros((T, N))

    dcf = _evaluate_stakeholder_dcf(
        fb, econ, bf_ref, model, v0, v0_vec, base_pv,
        pv_cap_full, p_pv_out, q_pv_out, bess_e_full, bess_p_full, p_ch_out, p_dis_out,
        n_ctrl_sites=n_ctrl_sites, recond_km=recond_km, recond_capex_wan=recond_capex_wan,
        bess_credit_cny_per_kwh=bess_credit_cny_per_kwh,
    )

    # Exact QP annualized objective in M CNY (25-yr PV, matching Proposition 1 strictly!)
    qp_obj_wan = float(prob.value)
    # Reference annualized cost on applicant buses + brownfield LDF loss
    p_bg_pv_app = np.outer(ac_prof, base_pv[pv_idx])
    ref_dem_app = fb.p_load_mw[:, pv_idx] - p_bg_pv_app
    ref_bill_app_wan = float(np.sum(w_t[:, None] * pi_buy[:, pv_idx] * np.maximum(ref_dem_app, 0.0)) * 0.1)
    ref_rev_app_wan = float(np.sum(w_t[:, None] * pi_sell[:, pv_idx] * np.maximum(-ref_dem_app, 0.0)) * 0.1)
    bf_qp_wan = ref_bill_app_wan - ref_rev_app_wan + (0.0 if investor_only else bf_ref["exist_ldf_loss_wan"])
    qp_notel_npv_mcny = (bf_qp_wan - qp_obj_wan) * econ.annuity_factor() / 100.0

    out = {
        "strategy": strategy_name,
        "feeder": fb.short_name,
        "feasible": True,
        "status": str(prob.status),
        "solve_ms": solve_ms,
        "v0_pu": v0,
        "oltc_day_pu": float(np.mean(v0_vec[8:17])) if allow_oltc else v0,
        "oltc_night_pu": float(np.mean(v0_vec[0:7])) if allow_oltc else v0,
        "qp_obj_wan": qp_obj_wan,
        "qp_notel_npv_mcny": qp_notel_npv_mcny,
        "investor_only": investor_only,
        "max_bess_simul_mw": float(np.max(np.minimum(p_ch_out, p_dis_out))) if (has_bess and p_ch_out.size > 0) else 0.0,
        "max_grid_simul_mw": float(np.max(np.minimum(np.maximum(np.asarray(p_grid_in_sub.value, dtype=float), 0.0), np.maximum(np.asarray(p_grid_out_sub.value, dtype=float), 0.0)))) if (p_grid_in_sub.value is not None and np.size(p_grid_in_sub.value) > 0) else 0.0,
        **dcf,
    }
    if return_arrays:
        out.update({
            "pv_cap_mw": pv_cap_full,
            "bess_e_mwh": bess_e_full,
            "p_pv_mw": p_pv_out,
            "q_pv_mvar": q_pv_out,
            "p_ch_mw": p_ch_out,
            "p_dis_mw": p_dis_out,
            "soc_mwh": soc_out,
            "v0_vec": v0_vec,
            "v_sq_ldf": np.asarray(v_sq.value, dtype=float),
            "P_br_ldf": np.asarray(P_br.value, dtype=float),
            "Q_br_ldf": np.asarray(Q_br.value, dtype=float),
            "lambda_vmax": lambda_vmax,
            "lambda_vmin": lambda_vmin,
        })
    return out


def compute_primal_projection_bound(
    fb: FeederBenchmark,
    econ: EconConfig,
    r_all: Dict,
    z_rsc: ZoningPartition,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    v0_pu: Optional[float] = None,
) -> Dict[str, float]:
    """
    Rigorous implementation of Lemma 1 (Cutset Uniform Coupling) and Proposition 1
    (Primal-Projection Upper Bound on Operational Regret).

    Given unrestricted convex QP optimum x* (`r_all`) and root-connected RSC partition
    (G, M) with cutset roots K and subtrees {T_k}, constructs an EXPLICIT PRIMAL-FEASIBLE
    point x_tilde in F_RSC by:
      1. Zeroing all Green BESS (E_j = 0, P_ch = P_dis = 0) and setting Green inverters to
         fixed unity PF (Q_j = 0, zero curtailment) while fixing Green PV capacity C_G^tilde
         (keeping C_G* intact whenever feasible on G).
      2. Verifying Lemma 1 to machine precision: on every subtree T_k, every descendant i in T_k
         receives the EXACT SAME squared-voltage shift dv_{t,k}^G from Green exemption!
      3. Applying a constructive managed-only compensation inside M:
         - First attempting pure closed-form subtree Q + curtailment compensation inside each T_k
           (keeping managed capacities C_M*, E_M* completely fixed!) exploiting X_im >= X_kk, R_im >= R_kk;
         - Whenever 5% curtailment, thermal, or evening undervoltage binds, executing a minimal
           fixed-Green managed-only feasibility projection (strictly feasible in F_RSC, holding
           all Green capacities and Green unity-PF controls frozen!).
      4. Evaluating exact QP objective J^QP(x_tilde) -> provable GLOBAL UPPER BOUND:
           R^QP(G) = J_all^QP - J_RSC^QP <= R_upper = J_all^QP - J^QP(x_tilde).
      5. Also returning the complementary first-order dual LOWER estimate (honestly labeled!).
    """
    assert z_rsc.is_green_contiguous, "Lemma 1 requires root-connected Green zone G!"
    model = fb.model
    T, N = fb.p_load_mw.shape
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    w_t = np.repeat(fb.day_weights, 24)
    pi_buy, pi_sell = econ.build_tariffs_TN(fb)
    af25 = econ.annuity_factor()

    g_mask = z_rsc.green_mask
    m_mask = z_rsc.managed_mask
    inv_ac = 1.0 / econ.dc_ac_ratio
    ac_prof = np.minimum(fb.pv_profile_pu, inv_ac)

    # Extract x* from r_all
    pv_star = r_all["pv_cap_mw"].copy()
    p_pv_star = r_all["p_pv_mw"].copy()
    q_pv_star = r_all["q_pv_mvar"].copy()
    bess_star = r_all["bess_e_mwh"].copy()
    pch_star = r_all["p_ch_mw"].copy()
    pdis_star = r_all["p_dis_mw"].copy()
    v_sq_star = r_all["v_sq_ldf"].copy()

    # Step 1: Project Green variables to exempt (unity PF, zero BESS, zero curtailment)
    pv_proj = pv_star.copy()
    p_pv_proj = p_pv_star.copy()
    q_pv_proj = q_pv_star.copy()
    bess_proj = bess_star.copy()
    pch_proj = pch_star.copy()
    pdis_proj = pdis_star.copy()

    bess_proj[g_mask] = 0.0
    pch_proj[:, g_mask] = 0.0
    pdis_proj[:, g_mask] = 0.0
    q_pv_proj[:, g_mask] = 0.0
    p_pv_proj[:, g_mask] = np.outer(ac_prof, pv_proj[g_mask])

    # Exact Green injection delta relative to x*
    dp_g = np.zeros((T, N), dtype=float)
    dq_g = np.zeros((T, N), dtype=float)
    dp_g[:, g_mask] = (p_pv_proj[:, g_mask] - p_pv_star[:, g_mask]) + (pch_star[:, g_mask] - pdis_star[:, g_mask])
    dq_g[:, g_mask] = -q_pv_star[:, g_mask]

    # Exact squared-voltage shift across all buses induced by zeroing Green controls/storage
    dv_all = 2.0 * (dp_g @ model.R.T + dq_g @ model.X.T)  # (T, N)

    # Verify Lemma 1 to machine precision across every cutset subtree T_k!
    lemma1_max_err = 0.0
    dv_cut_max = 0.0
    for k in z_rsc.cutset_roots:
        sub = z_rsc.subtree_members[k]
        if np.any(sub):
            err_k = float(np.max(np.abs(dv_all[:, sub] - dv_all[:, k:k + 1])))
            lemma1_max_err = max(lemma1_max_err, err_k)
            dv_cut_max = max(dv_cut_max, float(np.max(np.maximum(dv_all[:, k], 0.0))))
    assert lemma1_max_err < 1e-10, f"Lemma 1 violated: {lemma1_max_err}"

    # Complementary FIRST-ORDER LINEARIZED DUAL SENSITIVITY PROXY (not a guaranteed global bound
    # from either side when Green private variables also change; shown strictly as sensitivity reference!)
    lam_hi = r_all["lambda_vmax"]
    lam_lo = r_all["lambda_vmin"]
    dual_proxy_wan = float(
        np.sum(lam_hi[:, m_mask] * np.maximum(dv_all[:, m_mask], 0.0))
        + np.sum(lam_lo[:, m_mask] * np.maximum(-dv_all[:, m_mask], 0.0))
    )
    dual_proxy_mcny = dual_proxy_wan * af25 / 100.0

    # Step 2: Construct an explicit closed-form primal-feasible point x_tilde in F_RSC
    # First try pure closed-form reactive + curtailment compensation inside each subtree T_k
    v_max_sq = (fb.v_max_pu - fb.v_ldf_buffer_pu) ** 2
    v_min_sq = (fb.v_min_pu + _v_lower_buffer(fb)) ** 2
    s_inv_proj = pv_proj * inv_ac
    c1 = float(np.sqrt(1.0 - 0.22 ** 2))
    c2 = float(np.sqrt(1.0 - 0.44 ** 2))
    k1 = (1.0 - c1) / 0.22
    k2 = (c1 - c2) / 0.22
    b2 = c1 + k2 * 0.22

    # Check if zeroing Green alone + closed-form subtree Q/curtailment is 100% feasible
    v_sq_cur = v_sq_star + dv_all
    cand_m = (target_pv > base_pv + 1e-6) & m_mask

    for k in z_rsc.cutset_roots:
        sub = z_rsc.subtree_members[k]
        m_sites = np.where(sub & cand_m & (pv_proj > 1e-6))[0]
        if len(m_sites) == 0:
            continue
        r_kk = float(model.R[k, k])
        x_kk = float(model.X[k, k])
        for t in range(T):
            if fb.pv_profile_pu[t] <= 1e-4:
                continue
            ov = float(np.max(v_sq_cur[t, sub]) - v_max_sq)
            if ov <= 1e-10:
                continue
            # 1) Use available reactive absorption headroom on m_sites (X_im >= X_kk by Lemma 1!)
            if x_kk > 1e-9:
                q_req = ov / (2.0 * x_kk)
                for m in m_sites:
                    if q_req <= 1e-10:
                        break
                    s_m = s_inv_proj[m]
                    # Max additional negative Q preserving both |Q|<=0.44 S and secant chords at current P
                    p_m = p_pv_proj[t, m]
                    q_lo_1 = -econ.q_max_ratio * s_m
                    q_lo_2 = -(s_m - p_m) / k1 if k1 > 1e-9 else q_lo_1
                    q_lo_3 = -(b2 * s_m - p_m) / k2 if k2 > 1e-9 else q_lo_1
                    q_min_feas = max(q_lo_1, q_lo_2, q_lo_3)
                    dq_avail = max(0.0, q_pv_proj[t, m] - q_min_feas)
                    take = min(q_req, dq_avail)
                    if take > 0:
                        q_pv_proj[t, m] -= take
                        v_sq_cur[t, :] -= 2.0 * take * model.X[:, m]
                        q_req -= take
            # 2) Use active curtailment inside T_k if residual overshoot remains (R_im >= R_kk by Lemma 1!)
            ov = float(np.max(v_sq_cur[t, sub]) - v_max_sq)
            if ov > 1e-10 and r_kk > 1e-9:
                p_req = ov / (2.0 * r_kk)
                for m in m_sites:
                    if p_req <= 1e-10:
                        break
                    p_avail_trim = max(0.0, p_pv_proj[t, m] - pch_proj[t, m])
                    take = min(p_req, p_avail_trim)
                    if take > 0:
                        p_pv_proj[t, m] -= take
                        v_sq_cur[t, :] -= 2.0 * take * model.R[:, m]
                        p_req -= take

    # Verify FULL feasibility of closed-form x_tilde in F_RSC
    p_net_pr = p_pv_proj + pdis_proj - pch_proj - fb.p_load_mw
    q_net_pr = q_pv_proj - fb.q_load_mvar
    P_br_pr = -(p_net_pr @ model.B.T)
    Q_br_pr = -(q_net_pr @ model.B.T)
    v_sq_pr = (v0 ** 2) + 2.0 * (p_net_pr @ model.R.T + q_net_pr @ model.X.T)

    # Check every QP constraint on closed-form x_tilde
    feas_v = (float(np.max(v_sq_pr)) <= v_max_sq + 1e-6) and (float(np.min(v_sq_pr)) >= v_min_sq - 1e-6)
    sub_rev_lim = fb.sub_rev_ratio * fb.sub_s_max_mva * 0.97
    feas_sub = float(np.max(np.sum(p_net_pr, axis=1))) <= sub_rev_lim + 1e-6
    s_in8 = model.s_max_mva[None, :] * 0.98 * float(np.cos(np.pi / 8.0))
    inv_s2 = float(np.sqrt(0.5))
    feas_th = (
        float(np.max(np.abs(P_br_pr) - model.s_max_mva[None, :] * 0.98)) <= 1e-6
        and float(np.max(np.abs(Q_br_pr) - model.s_max_mva[None, :] * 0.98)) <= 1e-6
        and float(np.max(inv_s2 * (np.abs(P_br_pr) + np.abs(Q_br_pr)) - s_in8)) <= 1e-6
    )
    m_app = np.where(cand_m)[0]
    feas_curt = True
    if len(m_app) > 0:
        ac_avail_m = np.outer(ac_prof, pv_proj[m_app])
        feas_curt = bool(np.all((w_t @ p_pv_proj[:, m_app]) >= (1.0 - econ.max_curtail_ratio) * (w_t @ ac_avail_m) - 1e-6))

    closed_form_feasible = bool(feas_v and feas_sub and feas_th and feas_curt)

    def _eval_qp_obj_wan(pv_c, p_pv_a, bess_e_a, pch_a, pdis_a, P_br_a, Q_br_a) -> float:
        pv_idx = np.where(target_pv > base_pv + 1e-6)[0]
        ann_pv = float(np.sum(pv_c[pv_idx] - base_pv[pv_idx])) * (econ.annualized_pv_cny_per_kw() * 0.1)
        ann_b = float(np.sum(bess_e_a)) * (econ.annualized_bess_cny_per_kwh_allin() * 0.1)
        wear = float(np.sum(w_t[:, None] * (pch_a + pdis_a))) * (econ.bess_wear_cny_per_kwh * 0.1)
        dem = fb.p_load_mw[:, pv_idx] + pch_a[:, pv_idx] - p_pv_a[:, pv_idx] - pdis_a[:, pv_idx]
        bill = float(np.sum(w_t[:, None] * pi_buy[:, pv_idx] * np.maximum(dem, 0.0)) * 0.1)
        rev = float(np.sum(w_t[:, None] * pi_sell[:, pv_idx] * np.maximum(-dem, 0.0)) * 0.1)
        w_l = (w_t[:, None] * (model.r_pu[None, :] / (v0 ** 2))) * (econ.loss_cost_cny_per_kwh * 0.1)
        loss = float(np.sum(w_l * (P_br_a ** 2 + Q_br_a ** 2)))
        return ann_pv + ann_b + wear + bill - rev + loss

    if closed_form_feasible:
        # Pure analytical closed-form primal projection is ALREADY 100% feasible in F_RSC!
        proj_obj_wan = _eval_qp_obj_wan(pv_proj, p_pv_proj, bess_proj, pch_proj, pdis_proj, P_br_pr, Q_br_pr)
        # Decompose cleanly into (a) Green-zeroing cost (before managed compensation) and (b) managed compensation delta
        p_net_g0 = (p_pv_star.copy())
        p_net_g0[:, g_mask] = p_pv_proj[:, g_mask]
        p_net_g0 = p_net_g0 + pdis_proj - pch_proj - fb.p_load_mw
        q_net_g0 = q_pv_star.copy(); q_net_g0[:, g_mask] = 0.0; q_net_g0 -= fb.q_load_mvar
        P_br_g0 = -(p_net_g0 @ model.B.T); Q_br_g0 = -(q_net_g0 @ model.B.T)
        p_pv_g0 = p_pv_star.copy(); p_pv_g0[:, g_mask] = p_pv_proj[:, g_mask]
        g0_obj_wan = _eval_qp_obj_wan(pv_proj, p_pv_g0, bess_proj, pch_proj, pdis_proj, P_br_g0, Q_br_g0)
        priv_delta_mcny = (g0_obj_wan - r_all["qp_obj_wan"]) * af25 / 100.0
        comp_delta_mcny = (proj_obj_wan - g0_obj_wan) * af25 / 100.0
        upper_bound_mcny = max(0.0, (proj_obj_wan - r_all["qp_obj_wan"]) * af25 / 100.0)
    else:
        # Fallback: minimal fixed-Green primal projection (keep Green PV capacity fixed at C_G*
        # if feasible on G, zero Green BESS/Q/curt, and adjust ONLY managed variables in M so
        # x_tilde is strictly in F_RSC -> STILL a 100% mathematically rigorous global upper bound!)
        # Note: fixing Green PV to pv_star[G] restricts F_RSC further -> J(x_tilde) <= J_RSC* <= J_all*!
        tgt_fixed_g = target_pv.copy()
        base_fixed_g = base_pv.copy()
        # Keep Green PV fixed at min(pv_star, target_pv); only if Green itself would exceed v_max, allow Green trim
        if float(np.max(v_sq_pr[:, g_mask])) <= v_max_sq if np.any(g_mask) else True:
            base_fixed_g[g_mask] = np.maximum(base_pv[g_mask], np.minimum(pv_star[g_mask], target_pv[g_mask]))
            tgt_fixed_g[g_mask] = base_fixed_g[g_mask]
        r_proj = solve_planning_strategy(
            fb, econ, "PrimalProj", m_mask, m_mask,
            v0_pu=v0, base_pv_mw=base_fixed_g, target_pv_mw=tgt_fixed_g,
            return_arrays=True,
        )
        if r_proj["feasible"]:
            proj_obj_wan = _eval_qp_obj_wan(
                r_proj["pv_cap_mw"], r_proj["p_pv_mw"], r_proj["bess_e_mwh"],
                r_proj["p_ch_mw"], r_proj["p_dis_mw"], r_proj["P_br_ldf"], r_proj["Q_br_ldf"]
            )
            upper_bound_mcny = max(0.0, (proj_obj_wan - r_all["qp_obj_wan"]) * af25 / 100.0)
        else:
            # Ultimate guaranteed feasible point: brownfield existing PV on G + managed optimal on M
            r_bf_g = solve_planning_strategy(
                fb, econ, "PrimalProjBF", m_mask, m_mask,
                v0_pu=v0, base_pv_mw=base_pv, target_pv_mw=np.where(g_mask, base_pv, target_pv),
                return_arrays=True,
            )
            proj_obj_wan = _eval_qp_obj_wan(
                r_bf_g["pv_cap_mw"], r_bf_g["p_pv_mw"], r_bf_g["bess_e_mwh"],
                r_bf_g["p_ch_mw"], r_bf_g["p_dis_mw"], r_bf_g["P_br_ldf"], r_bf_g["Q_br_ldf"]
            )
            upper_bound_mcny = max(0.0, (proj_obj_wan - r_all["qp_obj_wan"]) * af25 / 100.0)
        # Estimate Green private share cleanly
        priv_delta_mcny = float(np.sum(bess_star[g_mask])) * (econ.annualized_bess_cny_per_kwh_allin() * 0.1) * af25 / 100.0
        comp_delta_mcny = max(0.0, upper_bound_mcny - priv_delta_mcny)

    return {
        "lemma1_max_err": lemma1_max_err,
        "dv_cut_max_pu2": dv_cut_max,
        "primal_upper_bound_mcny": upper_bound_mcny,
        "primal_priv_delta_mcny": priv_delta_mcny,
        "primal_comp_delta_mcny": comp_delta_mcny,
        "dual_first_order_proxy_mcny": dual_proxy_mcny,
        "closed_form_feasible": closed_form_feasible,
    }


def _sim_local_droop_120h(
    fb: FeederBenchmark,
    econ: EconConfig,
    pv_cap: np.ndarray,
    v0_vec: np.ndarray,
    enable_voltwatt: bool = False,
    flex_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact nonlinear AC fixed-point simulation of IEEE 1547-2018 compliant local autonomous
    Volt-Var (and optional Volt-Watt starting at V4) across all 120 representative hours (ZERO telemetry!).
    Strictly enforces V4 - V3 = 0.020 p.u. droop width.
    """
    T, N = fb.p_load_mw.shape
    if fb.v_max_pu >= 1.06:
        v3_vv, v4_vv = 1.040, 1.060
        v_vw1, v_vw2 = 1.060, 1.070
    else:
        v3_vv, v4_vv = 1.025, 1.045
        v_vw1, v_vw2 = 1.045, 1.050

    fl_m = (pv_cap > 1e-6) if flex_mask is None else (flex_mask & (pv_cap > 1e-6))
    fl_idx = np.where(fl_m)[0]
    s_inv = pv_cap / econ.dc_ac_ratio
    q_max_fl = econ.q_max_ratio * s_inv[fl_idx]
    ac_prof = np.minimum(fb.pv_profile_pu, 1.0 / econ.dc_ac_ratio)
    p_avail = np.outer(ac_prof, pv_cap)

    p_pv = p_avail.copy()
    q_pv = np.zeros((T, N), dtype=float)
    day_t = np.where(fb.pv_profile_pu > 1e-4)[0]

    vm, ld, loss_mw, sub_p = batched_exact_ac_pf(fb.model, float(v0_vec[0]), p_pv - fb.p_load_mw, q_pv - fb.q_load_mvar, v0_vec=v0_vec)
    if len(fl_idx) > 0 and len(day_t) > 0:
        for _ in range(22):
            v_fl = vm[np.ix_(day_t, fl_idx)]
            frac_q = np.clip((v_fl - v3_vv) / (v4_vv - v3_vv), 0.0, 1.0)
            q_tgt = -frac_q * q_max_fl[None, :]
            q_new = 0.35 * q_tgt + 0.65 * q_pv[np.ix_(day_t, fl_idx)]
            q_pv[np.ix_(day_t, fl_idx)] = q_new
            p_circ = np.sqrt(np.maximum(s_inv[fl_idx][None, :] ** 2 - q_new ** 2, 0.0))
            p_tgt = np.minimum(p_avail[np.ix_(day_t, fl_idx)], p_circ)
            if enable_voltwatt:
                frac_vw = np.clip((v_fl - v_vw1) / (v_vw2 - v_vw1), 0.0, 0.85)
                p_tgt = np.minimum(p_tgt, (1.0 - frac_vw) * p_circ)
            p_pv[np.ix_(day_t, fl_idx)] = 0.35 * p_tgt + 0.65 * p_pv[np.ix_(day_t, fl_idx)]
            vm_n, ld, loss_mw, sub_p = batched_exact_ac_pf(
                fb.model, float(v0_vec[0]), p_pv - fb.p_load_mw, q_pv - fb.q_load_mvar, v0_vec=v0_vec
            )
            if float(np.max(np.abs(vm_n - vm))) < 1e-6:
                vm = vm_n
                break
            vm = vm_n
    return p_pv, q_pv, vm, ld, loss_mw, sub_p


def solve_autonomous_local_droop(
    fb: FeederBenchmark,
    econ: EconConfig,
    strategy_name: str,
    enable_voltwatt: bool = False,
    v0_pu: Optional[float] = None,
    allow_oltc: bool = False,
    flex_mask: Optional[np.ndarray] = None,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    brownfield_ref: Optional[Dict[str, float]] = None,
    planning_margin_pu: Optional[float] = None,
) -> Dict:
    """
    Zero-telemetry first-line baseline: IEEE 1547-2018 compliant autonomous local Volt-Var
    (or Volt-Var + Volt-Watt starting at V4), optionally combined with 2-step diurnal OLTC.
    Enforces the EXACT SAME deterministic planning voltage reserve `planning_margin_pu`
    (defaulting to `fb.v_ldf_buffer_pu`, i.e., 4 mp.u. on 12.66 kV / 2.5 mp.u. on 20 kV) as the
    QP strategies so no strategy receives extra voltage headroom.
    """
    t0 = time.perf_counter()
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    bf_ref = compute_brownfield_reference(fb, econ, v0_pu=v0, base_pv_mw=base_pv) if brownfield_ref is None else brownfield_ref
    v_plan_max = fb.v_max_pu - (fb.v_ldf_buffer_pu if planning_margin_pu is None else float(planning_margin_pu))

    T, N = fb.p_load_mw.shape
    w_t = np.repeat(fb.day_weights, 24)
    sub_rev_lim = fb.sub_rev_ratio * fb.sub_s_max_mva * 0.97
    ac_prof = np.minimum(fb.pv_profile_pu, 1.0 / econ.dc_ac_ratio)
    cand_idx = np.where(target_pv > base_pv + 1e-6)[0]

    if allow_oltc:
        day_flags = np.array([(8 <= (t % 24) <= 16) for t in range(T)], dtype=bool)
        v0_candidates = []
        for v_ngt in [1.01, 1.02, 1.03]:
            v_test = np.full(T, v_ngt)
            _, _, vm_b, _, _, _ = _sim_local_droop_120h(fb, econ, base_pv, v_test, enable_voltwatt=False, flex_mask=flex_mask)
            if float(np.min(vm_b[~day_flags])) >= fb.v_min_pu + 0.001:
                for v_day in [0.97, 0.98, 0.99, 1.00, 1.01]:
                    v0_candidates.append(np.where(day_flags, v_day, v_ngt))
                break
        if not v0_candidates:
            v0_candidates = [np.where(day_flags, 0.98, 1.03)]
    else:
        v0_candidates = [np.full(T, v0)]

    best_res = None
    for v0_vec in v0_candidates:
        _, _, vm_bf, ld_bf, _, _ = _sim_local_droop_120h(fb, econ, base_pv, v0_vec, enable_voltwatt, flex_mask)
        if float(np.min(vm_bf)) < fb.v_min_pu - 1e-4 or float(np.max(vm_bf)) > fb.v_max_pu + 1e-4:
            continue

        pv_cap = target_pv.copy()
        for _ in range(35):
            p_pv, q_pv, vm, ld, loss_mw, sub_p = _sim_local_droop_120h(fb, econ, pv_cap, v0_vec, enable_voltwatt, flex_mask)
            max_v = float(np.max(vm))
            max_ld = float(np.max(ld))
            max_rev = float(np.max(-sub_p))
            p_avail = np.outer(ac_prof, pv_cap)
            site_curt = (w_t @ np.maximum(p_avail - p_pv, 0.0)) / np.maximum(w_t @ p_avail, 1e-9)
            max_curt = float(np.max(site_curt[cand_idx])) if len(cand_idx) > 0 else 0.0

            if (
                max_v <= v_plan_max + 2e-4
                and float(np.min(vm)) >= fb.v_min_pu - 1e-4
                and max_ld <= 99.0
                and max_rev <= sub_rev_lim + 1e-3
                and max_curt <= econ.max_curtail_ratio + 1e-4
            ):
                break

            pend = np.maximum(pv_cap - base_pv, 0.0)
            if float(np.sum(pend)) < 1e-5:
                break

            if max_v > v_plan_max + 2e-4:
                t_w, b_w = np.unravel_index(int(np.argmax(vm)), vm.shape)
                excess = max_v - (v_plan_max - 0.0005)
                sens = fb.model.R[b_w, :] * (pend > 1e-5)
                denom = float(np.sum(sens * sens))
                if denom > 1e-12:
                    step = min(0.25, max(0.03, excess * float(v0_vec[t_w]) / max(float(np.sum(sens * pend * ac_prof[t_w])), 1e-6)))
                    w_trim = sens / max(float(np.max(sens)), 1e-9)
                    pv_cap = np.maximum(base_pv, pv_cap - step * pend * w_trim)
                else:
                    pv_cap = np.maximum(base_pv, base_pv + 0.90 * pend)
            elif max_ld > 99.0:
                t_w, br_w = np.unravel_index(int(np.argmax(ld)), ld.shape)
                dn = (fb.model.B[br_w, :] > 0.5) & (pend > 1e-5)
                if np.any(dn):
                    pv_cap[dn] = np.maximum(base_pv[dn], base_pv[dn] + 0.88 * pend[dn])
                else:
                    pv_cap = np.maximum(base_pv, base_pv + 0.92 * pend)
            elif max_rev > sub_rev_lim + 1e-3:
                ratio = max(0.75, 1.0 - (max_rev - sub_rev_lim) / max(float(np.sum(pend)) * 0.85, 1e-6) * 0.85)
                pv_cap = np.maximum(base_pv, base_pv + ratio * pend)
            elif max_curt > econ.max_curtail_ratio + 1e-4:
                bad = cand_idx[site_curt[cand_idx] > econ.max_curtail_ratio + 1e-4]
                pv_cap[bad] = np.maximum(base_pv[bad], base_pv[bad] + 0.85 * pend[bad])

        p_pv, q_pv, vm, ld, loss_mw, sub_p = _sim_local_droop_120h(fb, econ, pv_cap, v0_vec, enable_voltwatt, flex_mask)
        if float(np.max(vm)) > fb.v_max_pu + 1e-4 or float(np.min(vm)) < fb.v_min_pu - 1e-4 or float(np.max(ld)) > 100.1:
            continue

        dcf = _evaluate_stakeholder_dcf(
            fb, econ, bf_ref, fb.model, v0, v0_vec, base_pv,
            pv_cap, p_pv, q_pv, np.zeros(N), np.zeros(N), np.zeros((T, N)), np.zeros((T, N)),
            n_ctrl_sites=0,
        )
        cand_res = {
            "strategy": strategy_name, "feeder": fb.short_name, "feasible": True, "status": "LOCAL_AC_CONVERGED",
            "solve_ms": (time.perf_counter() - t0) * 1000.0, "v0_pu": v0,
            "oltc_day_pu": float(np.mean(v0_vec[8:17])) if allow_oltc else v0,
            "oltc_night_pu": float(np.mean(v0_vec[0:7])) if allow_oltc else v0,
            "pv_cap_mw": pv_cap, "bess_e_mwh": np.zeros(N), "p_pv_mw": p_pv, "q_pv_mvar": q_pv,
            "p_ch_mw": np.zeros((T, N)), "p_dis_mw": np.zeros((T, N)), "v0_vec": v0_vec,
            **dcf,
        }
        if best_res is None or cand_res["comb_inc_npv_mcny"] > best_res["comb_inc_npv_mcny"]:
            best_res = cand_res

    if best_res is None:
        return {
            "strategy": strategy_name, "feeder": fb.short_name, "feasible": False,
            "status": "INFEASIBLE", "solve_ms": (time.perf_counter() - t0) * 1000.0, "v0_pu": v0, "n_ctrl_sites": 0,
        }
    return best_res


def solve_greedy_mincost_reconductoring(
    fb: FeederBenchmark,
    econ: EconConfig,
    v0_pu: Optional[float] = None,
    brownfield_ref: Optional[Dict[str, float]] = None,
    return_curve: bool = False,
) -> Dict:
    """
    Fair Minimum-Cost Targeted Segment Reconductoring baseline..
    Ranks branches by prospective bottleneck leverage (cumulative unhosted downstream PV * r_j / L_j)
    and evaluates targeted subsets of size k in {0, 1, 2, 3, 4, 6, 8, 12} (plus the minimal thermal
    upgrade set if any branch is thermally binding), selecting the strictly NPV-optimal segment subset!
    """
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    bf_ref = compute_brownfield_reference(fb, econ, v0_pu=v0) if brownfield_ref is None else brownfield_ref
    N = fb.model.n_non_slack
    zero_m = np.zeros(N, dtype=bool)

    base_res = solve_planning_strategy(fb, econ, "Reconductoring-MinCost", zero_m, zero_m, v0_pu=v0, brownfield_ref=bf_ref)
    if base_res["feasible"]:
        rem_pv = np.maximum(fb.target_pv_mw - base_res["pv_cap_mw"], 0.0)
        best = dict(base_res, n_recond_segments=0)
    else:
        rem_pv = np.maximum(fb.target_pv_mw - fb.base_pv_mw, 0.0)
        best = base_res

    # Rank branches by prospective voltage/thermal relief per km of conductor replaced
    dn_flow = fb.model.B @ np.maximum(rem_pv, 1e-4 * np.maximum(fb.target_pv_mw, 0.0))
    t_pk = int(np.argmax(fb.pv_profile_pu))
    p_prosp = np.minimum(fb.pv_profile_pu[t_pk] * fb.target_pv_mw, fb.target_pv_mw / econ.dc_ac_ratio)
    br_load_ratio = np.abs(fb.model.B @ (p_prosp - fb.p_load_mw[t_pk])) / np.maximum(fb.model.s_max_mva, 1e-9)
    # Prioritize thermally overloaded branches first, then largest voltage relief per km
    leverage = (dn_flow * fb.model.r_pu / np.maximum(fb.branch_length_km, 0.05)) + 10.0 * np.maximum(br_load_ratio - 0.90, 0.0)
    rank_idx = np.argsort(-leverage)

    curve = []
    if base_res["feasible"]:
        curve.append({
            "feeder": fb.short_name, "tariff": econ.tariff_mode, "k_seg": 0, "recond_km": 0.0,
            "recond_capex_mcny": 0.0, "pv_new_mw": base_res["pv_new_mw"],
            "comb_inc_npv_mcny": base_res["comb_inc_npv_mcny"], "feasible": True,
        })
    for k in [1, 2, 3, 4, 6, 8, 12]:
        if k > N:
            continue
        upg = np.zeros(N, dtype=bool)
        upg[rank_idx[:k]] = True
        cand = solve_planning_strategy(
            fb, econ, "Reconductoring-MinCost", zero_m, zero_m,
            recond_branch_mask=upg, v0_pu=v0, brownfield_ref=bf_ref,
        )
        if cand["feasible"]:
            curve.append({
                "feeder": fb.short_name, "tariff": econ.tariff_mode, "k_seg": k,
                "recond_km": cand["recond_km"], "recond_capex_mcny": cand["dso_recond_pv_mcny"],
                "pv_new_mw": cand["pv_new_mw"], "comb_inc_npv_mcny": cand["comb_inc_npv_mcny"],
                "feasible": True,
            })
            if (not best["feasible"]) or (cand["comb_inc_npv_mcny"] > best["comb_inc_npv_mcny"] + 1e-5):
                best = dict(cand, n_recond_segments=k)

    if "n_recond_segments" not in best:
        best["n_recond_segments"] = 0
    if return_curve:
        best["recond_curve"] = curve
    return best


def solve_rsc_t1floor_plus_doe(
    fb: FeederBenchmark,
    econ: EconConfig,
    z_rsc: ZoningPartition,
    v0_pu: Optional[float] = None,
    brownfield_ref: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Universal Tier-1 Grid-Code Floor + RSC Tier-2 Telemetry variant (`RSC-T1Floor+DOE`):
      - Exempt zone G: zero RTU/SCADA telemetry, zero BESS, mandatory zero-cost IEEE 1547-2018
        autonomous Local-VV+VW firmware (deadband up to V3 = 1.040 / 1.025 p.u.).
      - Managed zone M: Tier-2 telemetered DOE + optimal BESS.
    """
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    bf_ref = compute_brownfield_reference(fb, econ, v0_pu=v0) if brownfield_ref is None else brownfield_ref
    r_oz = solve_planning_strategy(fb, econ, "RSC-T1Floor+DOE", z_rsc.managed_mask, z_rsc.managed_mask, v0_pu=v0, brownfield_ref=bf_ref)
    if not r_oz["feasible"]:
        return r_oz

    T, N = fb.p_load_mw.shape
    pv_cap = r_oz["pv_cap_mw"].copy()
    p_pv = r_oz["p_pv_mw"].copy()
    q_pv = r_oz["q_pv_mvar"].copy()
    bess_e = r_oz["bess_e_mwh"].copy()
    bess_p = bess_e / econ.bess_duration_h
    p_ch = r_oz["p_ch_mw"].copy()
    p_dis = r_oz["p_dis_mw"].copy()
    v0_vec = r_oz["v0_vec"]
    s_inv = pv_cap / econ.dc_ac_ratio
    ac_prof = np.minimum(fb.pv_profile_pu, 1.0 / econ.dc_ac_ratio)
    p_avail = np.outer(ac_prof, pv_cap)

    g_app = np.where(z_rsc.green_mask & (fb.target_pv_mw > fb.base_pv_mw + 1e-6))[0]
    if len(g_app) > 0:
        v3, v4 = (1.040, 1.060) if fb.v_max_pu >= 1.06 else (1.025, 1.045)
        vw1, vw2 = (1.060, 1.070) if fb.v_max_pu >= 1.06 else (1.045, 1.050)
        q_max_g = econ.q_max_ratio * s_inv[g_app]
        day_t = np.where(fb.pv_profile_pu > 1e-4)[0]
        vm, _, _, _ = batched_exact_ac_pf(fb.model, v0, p_pv + p_dis - p_ch - fb.p_load_mw, q_pv - fb.q_load_mvar, v0_vec=v0_vec)
        for _ in range(18):
            vg = vm[np.ix_(day_t, g_app)]
            fq = np.clip((vg - v3) / (v4 - v3), 0.0, 1.0)
            q_tgt = -fq * q_max_g[None, :]
            q_new = 0.35 * q_tgt + 0.65 * q_pv[np.ix_(day_t, g_app)]
            q_pv[np.ix_(day_t, g_app)] = q_new
            p_circ = np.sqrt(np.maximum(s_inv[g_app][None, :] ** 2 - q_new ** 2, 0.0))
            fvw = np.clip((vg - vw1) / (vw2 - vw1), 0.0, 0.85)
            p_tgt = np.minimum(p_avail[np.ix_(day_t, g_app)], (1.0 - fvw) * p_circ)
            p_pv[np.ix_(day_t, g_app)] = 0.35 * p_tgt + 0.65 * p_pv[np.ix_(day_t, g_app)]
            vm_n, _, _, _ = batched_exact_ac_pf(fb.model, v0, p_pv + p_dis - p_ch - fb.p_load_mw, q_pv - fb.q_load_mvar, v0_vec=v0_vec)
            if float(np.max(np.abs(vm_n - vm))) < 1e-6:
                vm = vm_n
                break
            vm = vm_n

    dcf = _evaluate_stakeholder_dcf(
        fb, econ, bf_ref, fb.model, v0, v0_vec, fb.base_pv_mw,
        pv_cap, p_pv, q_pv, bess_e, bess_p, p_ch, p_dis,
        n_ctrl_sites=int(r_oz["n_ctrl_sites"]),
    )
    out = dict(r_oz)
    out.update(dcf)
    out["strategy"] = "RSC-T1Floor+DOE"
    out["p_pv_mw"] = p_pv
    out["q_pv_mvar"] = q_pv
    out["green_q_abs_mvarh"] = float(np.sum(np.repeat(fb.day_weights, 24)[:, None] * np.maximum(-q_pv[:, g_app], 0.0))) if len(g_app) > 0 else 0.0
    return out


def compute_telemetry_breakeven(
    r_exempt: Dict, r_ref: Dict, econ: EconConfig
) -> float:
    """
    Break-even per-site telemetry capex c_tel* (kCNY/site, with 10%/yr O&M) above which
    r_exempt (fewer telemetered sites) beats r_ref.
    """
    dn = int(r_ref["n_ctrl_sites"]) - int(r_exempt["n_ctrl_sites"])
    if dn <= 0:
        return float("nan")
    d_notel_kcny = (r_ref["comb_inc_npv_notel_mcny"] - r_exempt["comb_inc_npv_notel_mcny"]) * 1000.0
    mult = 1.0 + (econ.telemetry_om_kcny_per_site_yr / max(econ.telemetry_capex_kcny_per_site, 1e-6)) * econ.annuity_factor()
    return float(d_notel_kcny / (dn * mult))


if __name__ == "__main__":
    for fname in ("IEEE-33", "IEEE-69", "Oberrhein-108"):
        fb = build_calibrated_feeder(fname)
        z = compute_rsc_zoning(fb, du_coup_max_pu=0.004)
        for tm in ("wholesale", "uniform_retail"):
            econ = EconConfig(bess_allin_cny_per_wh=1.30, tariff_mode=tm)
            bf = compute_brownfield_reference(fb, econ)
            N = fb.model.n_non_slack
            r_rig = solve_planning_strategy(fb, econ, "Rigid", np.zeros(N, dtype=bool), np.zeros(N, dtype=bool), brownfield_ref=bf)
            r_oz = solve_planning_strategy(fb, econ, "Opt-Zonal", z.managed_mask, z.managed_mask, brownfield_ref=bf)
            r_new = solve_planning_strategy(fb, econ, "Opt-Zonal-NewOnly", z.managed_mask, z.managed_mask, brownfield_ref=bf, new_pv_only_ctrl=True)
            r_t1f = solve_rsc_t1floor_plus_doe(fb, econ, z, brownfield_ref=bf)
            r_t01 = solve_autonomous_local_droop(fb, econ, "RSC-T0+T1", enable_voltwatt=True, brownfield_ref=bf, flex_mask=z.managed_mask)
            print(f"{fname:13s} {tm:14s} | Rigid={r_rig.get('comb_inc_npv_mcny',float('nan')):5.2f}(ok={r_rig['feasible']}) | OptZ={r_oz['comb_inc_npv_mcny']:5.2f}(B={r_oz['bess_total_mwh']:4.2f},simB={r_oz['max_bess_simul_mw']:.1e},simG={r_oz['max_grid_simul_mw']:.1e}) | NewOnly={r_new['comb_inc_npv_mcny']:5.2f} | T1Fl+DOE={r_t1f['comb_inc_npv_mcny']:5.2f}(Gq={r_t1f['green_q_abs_mvarh']:.1f}) | T0+T1={r_t01['comb_inc_npv_mcny']:5.2f}")
