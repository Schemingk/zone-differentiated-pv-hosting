"""
Differentiated Grid-Connection Optimization & Control Strategies (Cases 1 to 5).

Vectorized convex QP/SOCP formulation with exact sparse radial incidence constraints
and independent nonlinear Newton-Raphson AC power flow verification (pandapower).

Implements:
  - Case 1: Rigid Firm Connection (Unity PF, no curtailment, no BESS)
  - Case 2: Inverter Volt-Var Control (reactive power only, no curtailment, no BESS)
  - Case 3: Uniform Flexible Interconnection (Volt-Var + DOE active curtailment <= 5%)
  - Case 4: Uniform Mandatory BESS (20% power x 2h = 0.40 MWh/MW on all PV buses)
  - Case 5 (Proposed): Red/Yellow/Green Differentiated Grid-Connection Strategy
      * Green Zone: Rigid firm connection (no extra hardware or curtailment)
      * Yellow Zone: Flexible DOE + Volt-Var control (zero BESS capex)
      * Red Zone: PV-coupled BESS + Flexible Inverter Techno-Economic Co-Optimization
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import scipy.sparse as sp
import cvxpy as cp

from fast_hc import RadialDistFlowModel
from economics import EconomicParams, evaluate_project_economics


@dataclass
class StrategyResult:
    case_name: str
    case_name_cn: str
    pv_cap_bus_mw: np.ndarray        # (N,) hosted PV rated capacity at each non-slack bus (MW)
    bess_e_bus_mwh: np.ndarray       # (N,) installed BESS energy capacity (MWh)
    bess_p_bus_mw: np.ndarray        # (N,) installed BESS power capacity (MW)
    p_pv_mw: np.ndarray              # (T, N) dispatched PV active power (MW)
    q_pv_mvar: np.ndarray            # (T, N) dispatched PV reactive power (Mvar)
    p_ch_mw: np.ndarray              # (T, N) BESS charging power (MW)
    p_dis_mw: np.ndarray             # (T, N) BESS discharging power (MW)
    soc_mwh: np.ndarray              # (T, N) BESS energy trajectory (MWh)
    ac_vm_pu: np.ndarray             # (T, N) exact AC-PF nodal voltages (p.u.)
    ac_loading_pct: np.ndarray       # (T, N) exact AC-PF branch loading (%)
    ac_loss_mw: np.ndarray           # (T,) exact AC-PF active losses (MW)
    ac_sub_p_mw: np.ndarray          # (T,) exact AC-PF substation active power (MW; <0 = reverse)
    metrics: Dict[str, float]


def _build_sparse_tree_matrix(model: RadialDistFlowModel, v0_pu: float) -> Tuple[sp.csc_matrix, np.ndarray]:
    """Exact sparse radial incidence matrix M = B^{-1} (<= 2N nonzeros)."""
    N = model.n_non_slack
    rows_m, cols_m, vals_m = [], [], []
    root_rhs = np.zeros(N, dtype=float)
    for i in range(N):
        rows_m.append(i); cols_m.append(i); vals_m.append(1.0)
        pidx = int(model.parent_idx[i])
        if pidx >= 0:
            rows_m.append(pidx); cols_m.append(i); vals_m.append(-1.0)
        else:
            root_rhs[i] = v0_pu ** 2
    M_sp = sp.csc_matrix((vals_m, (rows_m, cols_m)), shape=(N, N))
    return M_sp, root_rhs


def optimize_network_strategy_socp(
    model: RadialDistFlowModel,
    p_load_mw: np.ndarray,             # (T, N) positive = load
    q_load_mvar: np.ndarray,           # (T, N)
    pv_profile_pu: np.ndarray,         # (T,)
    day_weights: np.ndarray,           # (n_days,) sum = 365
    target_pv_mw: np.ndarray,          # (N,) desired PV capacity at each bus (MW)
    allow_pv_scale: bool,              # True -> optimize hosted PV <= target_pv_mw
    flex_bus_mask: np.ndarray,         # (N,) bool: buses allowed Volt-Var / curtailment
    bess_bus_mask: np.ndarray,         # (N,) bool: buses allowed optimal BESS
    retail_tariff_24xN: Optional[np.ndarray] = None,  # (24, N) zone-differentiated retail tariff
    fixed_bess_ratio_mwh_per_mw: Optional[np.ndarray] = None,
    econ: EconomicParams = EconomicParams(),
    v0_pu: float = 1.02,
    v_min_pu: float = 0.93,
    v_max_pu: float = 1.066,           # 0.004 p.u. buffer so exact AC-PF <= 1.070 p.u.
    inv_oversize: float = 1.10,
    q_max_ratio: float = 0.44,
    max_curtail_ratio: Optional[float] = 0.05,
    bess_eta: float = 0.95,
    bess_soc_min: float = 0.10,
    bess_soc_max: float = 0.90,
    bess_soc_init: float = 0.25,
    bess_c_rate: float = 0.50,         # 2-hour LFP BESS (P_max = 0.5 * E_max)
    max_bess_hours_per_pv: float = 2.0,
    pv_coupled_bess: bool = True,      # BESS charges from local PV output (no speculative grid arbitrage)
    allow_curtail_when_flex: bool = True,
    pv_hosting_incentive_wan_per_mw: float = 0.0,
    min_pv_mw: Optional[np.ndarray] = None,
    per_site_curtail: bool = True,
    allow_infeasible: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Fully vectorized sparse convex QP co-optimization of PV hosting, flexible inverter
    Volt-Var/DOE control, and PV-coupled distributed BESS sizing & multi-day dispatch.
    """
    T, N = p_load_mw.shape
    n_days = len(day_weights)
    assert T == n_days * 24

    w_t = np.repeat(day_weights, 24)  # (T,)
    if retail_tariff_24xN is None:
        pi_buy_TN = np.tile(econ.retail_tariff_24h[:, None], (n_days, N))
    else:
        pi_buy_TN = np.tile(retail_tariff_24xN, (n_days, 1))
    pi_sell_TN = np.minimum(np.tile(econ.export_tariff_24h[:, None], (n_days, N)), pi_buy_TN - 0.04)

    pv_idx = np.where(target_pv_mw > 1e-6)[0]
    n_pv = len(pv_idx)

    # Sparse lift matrix S_pv: (N, n_pv) mapping PV-bus vector -> full N-bus vector
    S_pv = sp.csc_matrix((np.ones(n_pv), (pv_idx, np.arange(n_pv))), shape=(N, n_pv))

    if allow_pv_scale:
        pv_cap_sub = cp.Variable(n_pv, nonneg=True)
    else:
        pv_cap_sub = target_pv_mw[pv_idx].copy()

    p_pv_sub = cp.Variable((T, n_pv), nonneg=True)
    q_pv_sub = cp.Variable((T, n_pv))
    p_grid_in = cp.Variable((T, N), nonneg=True)
    p_grid_out = cp.Variable((T, N), nonneg=True)

    # Active BESS subset
    if fixed_bess_ratio_mwh_per_mw is not None:
        bess_idx = np.where((fixed_bess_ratio_mwh_per_mw > 1e-6) & (target_pv_mw > 1e-6))[0]
    else:
        bess_idx = np.where(bess_bus_mask & (target_pv_mw > 1e-6))[0]
    n_bess = len(bess_idx)
    has_bess = n_bess > 0

    constraints = []

    if allow_pv_scale:
        constraints.append(pv_cap_sub <= target_pv_mw[pv_idx])
        if min_pv_mw is not None:
            constraints.append(pv_cap_sub >= min_pv_mw[pv_idx])

    # PV availability (T, n_pv)
    pv_avail_sub = cp.outer(pv_profile_pu, pv_cap_sub) if allow_pv_scale else np.outer(pv_profile_pu, pv_cap_sub)
    constraints.append(p_pv_sub <= pv_avail_sub)

    # Vectorized flex vs rigid inverter constraints on pv_idx
    flex_sub = flex_bus_mask[pv_idx]
    rigid_sub_pos = np.where(~flex_sub)[0]
    flex_sub_pos = np.where(flex_sub)[0]

    if len(rigid_sub_pos) > 0:
        constraints.append(p_pv_sub[:, rigid_sub_pos] == pv_avail_sub[:, rigid_sub_pos])
        constraints.append(q_pv_sub[:, rigid_sub_pos] == 0.0)

    if len(flex_sub_pos) > 0:
        if not allow_curtail_when_flex:
            constraints.append(p_pv_sub[:, flex_sub_pos] == pv_avail_sub[:, flex_sub_pos])
        # Daytime inverter active mask (standard IEEE 1547 inverters provide Volt-Var during solar hours)
        day_mask = (pv_profile_pu > 1e-4).astype(float)
        night_t = np.where(pv_profile_pu <= 1e-4)[0]
        if len(night_t) > 0:
            constraints.append(q_pv_sub[night_t, :] == 0.0)
        s_inv_flex = (
            cp.outer(day_mask, inv_oversize * pv_cap_sub[flex_sub_pos])
            if allow_pv_scale
            else np.outer(day_mask, inv_oversize * pv_cap_sub[flex_sub_pos])
        )
        q_fl = q_pv_sub[:, flex_sub_pos]
        p_fl = p_pv_sub[:, flex_sub_pos]
        constraints.append(q_fl <= q_max_ratio * s_inv_flex)
        constraints.append(q_fl >= -q_max_ratio * s_inv_flex)
        # Strictly inscribed regular 12-gon inner approximation of P^2 + Q^2 <= S_inv^2
        # Facets at angles k*pi/6 with RHS cos(pi/12)*S_inv => vertex radius = 1.0000*S_inv (strictly inner!)
        r_in12 = np.cos(np.pi / 12.0)  # 0.9659258...
        constraints.append(p_fl <= r_in12 * s_inv_flex)
        c6, s6 = np.cos(np.pi / 6.0), np.sin(np.pi / 6.0)
        constraints.append(c6 * p_fl + s6 * q_fl <= r_in12 * s_inv_flex)
        constraints.append(c6 * p_fl - s6 * q_fl <= r_in12 * s_inv_flex)
        c3, s3 = np.cos(np.pi / 3.0), np.sin(np.pi / 3.0)
        constraints.append(c3 * p_fl + s3 * q_fl <= r_in12 * s_inv_flex)
        constraints.append(c3 * p_fl - s3 * q_fl <= r_in12 * s_inv_flex)

    # Annual curtailment cap (per-site matching Eq. (A.3) verbatim, or aggregate if per_site_curtail=False)
    if max_curtail_ratio is not None and len(flex_sub_pos) > 0 and allow_curtail_when_flex:
        if per_site_curtail:
            avail_site = w_t @ pv_avail_sub[:, flex_sub_pos]
            disp_site = w_t @ p_pv_sub[:, flex_sub_pos]
            constraints.append(disp_site >= (1.0 - max_curtail_ratio) * avail_site)
        else:
            total_avail_ann = cp.sum(cp.multiply(w_t[:, None], pv_avail_sub))
            total_disp_ann = cp.sum(cp.multiply(w_t[:, None], p_pv_sub))
            constraints.append(total_disp_ann >= (1.0 - max_curtail_ratio) * total_avail_ann)

    # BESS variables & fully vectorized 24h cyclic constraints (only on n_bess buses!)
    if has_bess:
        S_bess = sp.csc_matrix((np.ones(n_bess), (bess_idx, np.arange(n_bess))), shape=(N, n_bess))
        # Map bess_idx into pv_idx positions
        pv_pos_map = {int(b): k for k, b in enumerate(pv_idx)}
        bess_in_pv_pos = np.array([pv_pos_map[int(b)] for b in bess_idx], dtype=int)

        if fixed_bess_ratio_mwh_per_mw is not None:
            ratios_sub = fixed_bess_ratio_mwh_per_mw[bess_idx]
            bess_e_sub = cp.multiply(ratios_sub, pv_cap_sub[bess_in_pv_pos])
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

        # PV-coupled charging: BESS charges only from local PV generation (shaves midday PV peak)
        if pv_coupled_bess:
            constraints.append(p_ch_sub <= p_pv_sub[:, bess_in_pv_pos])

        # Vectorized daily cyclic SOC dynamics across all n_days simultaneously!
        t_start = np.arange(0, T, 24)        # [0, 24, 48, 72, 96]
        t_end = t_start + 23                 # [23, 47, 71, 95, 119]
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

        p_ch_full = p_ch_sub @ S_bess.T
        p_dis_full = p_dis_sub @ S_bess.T
    else:
        p_ch_full = 0.0
        p_dis_full = 0.0

    # Lift PV to full (T, N)
    p_pv_full = p_pv_sub @ S_pv.T
    q_pv_full = q_pv_sub @ S_pv.T

    # Nodal active power balance: grid_in - grid_out = load + p_ch - p_pv - p_dis
    constraints.append(p_grid_in - p_grid_out == p_load_mw + p_ch_full - p_pv_full - p_dis_full)
    # Physical guard: exported power cannot exceed local PV generation + BESS discharge
    constraints.append(p_grid_out <= p_pv_full + p_dis_full)

    p_net = p_grid_out - p_grid_in
    q_net = q_pv_full - q_load_mvar

    # Sparse exact LinDistFlow network physics
    M_sp, root_rhs = _build_sparse_tree_matrix(model, v0_pu)
    P_br = cp.Variable((T, N))
    Q_br = cp.Variable((T, N))
    v_sq = cp.Variable((T, N))

    constraints.append(P_br @ M_sp.T == -p_net)
    constraints.append(Q_br @ M_sp.T == -q_net)
    constraints.append(
        v_sq @ M_sp == np.outer(np.ones(T), root_rhs)
        - 2.0 * (cp.multiply(model.r_pu[None, :], P_br) + cp.multiply(model.x_pu[None, :], Q_br))
    )
    constraints.append(v_sq >= v_min_pu ** 2)
    constraints.append(v_sq <= v_max_pu ** 2)

    # Strictly inscribed regular 12-gon inner approximation of P_br^2 + Q_br^2 <= (0.98*S_max)^2
    # Vertex radius = 0.98*S_max (strictly inner at all angles, zero outer exceedance)
    s_in12 = model.s_max_mva[None, :] * 0.98 * np.cos(np.pi / 12.0)
    c6, s6 = np.cos(np.pi / 6.0), np.sin(np.pi / 6.0)
    c3, s3 = np.cos(np.pi / 3.0), np.sin(np.pi / 3.0)
    constraints.append(P_br <= s_in12)
    constraints.append(-P_br <= s_in12)
    constraints.append(Q_br <= s_in12)
    constraints.append(-Q_br <= s_in12)
    constraints.append(c6 * P_br + s6 * Q_br <= s_in12)
    constraints.append(c6 * P_br - s6 * Q_br <= s_in12)
    constraints.append(-c6 * P_br + s6 * Q_br <= s_in12)
    constraints.append(-c6 * P_br - s6 * Q_br <= s_in12)
    constraints.append(c3 * P_br + s3 * Q_br <= s_in12)
    constraints.append(c3 * P_br - s3 * Q_br <= s_in12)
    constraints.append(-c3 * P_br + s3 * Q_br <= s_in12)
    constraints.append(-c3 * P_br - s3 * Q_br <= s_in12)

    # Substation reverse loading limit (informed by DL/T 2041-2025 Clause 6.4 beta)
    sub_rev_lim = model.sub_rev_ratio * model.sub_s_max_mva * 0.97
    constraints.append(cp.sum(p_net, axis=1) <= sub_rev_lim)

    # Objective: Minimize Total Annualized System Cost F (10k CNY/yr)
    ann_pv_cost_wan = cp.sum(pv_cap_sub) * (econ.annualized_pv_cost_per_kw() * 1000.0 / 1e4)
    if has_bess:
        ann_bess_cost_wan = (
            cp.sum(bess_e_sub) * (econ.annualized_bess_e_cost_per_kwh() * 1000.0 / 1e4)
            + cp.sum(bess_p_sub) * (econ.annualized_bess_p_cost_per_kw() * 1000.0 / 1e4)
        )
        bess_wear_wan = cp.sum(cp.multiply(w_t[:, None], p_ch_sub + p_dis_sub)) * (0.02 * 1000.0 / 1e4)
    else:
        ann_bess_cost_wan = 0.0
        bess_wear_wan = 0.0

    bill_in_wan = cp.sum(cp.multiply(w_t[:, None] * pi_buy_TN, p_grid_in)) * 0.1
    rev_out_wan = cp.sum(cp.multiply(w_t[:, None] * pi_sell_TN, p_grid_out)) * 0.1

    w_loss = (w_t[:, None] * (model.r_pu[None, :] / (v0_pu ** 2))) * (econ.loss_cost_cny_per_kwh * 0.1)
    loss_cost_wan = cp.sum(cp.multiply(w_loss, cp.square(P_br) + cp.square(Q_br)))

    # Optional green/carbon credit incentive per MW hosted PV
    pv_credit_wan = cp.sum(pv_cap_sub) * pv_hosting_incentive_wan_per_mw

    total_obj = (
        ann_pv_cost_wan + ann_bess_cost_wan + bess_wear_wan
        + bill_in_wan - rev_out_wan + loss_cost_wan - pv_credit_wan
    )

    import time as _time
    prob = cp.Problem(cp.Minimize(total_obj), constraints)
    solved = False
    t_s0 = _time.perf_counter()
    for solver_name in [cp.CLARABEL, cp.SCS]:
        try:
            prob.solve(solver=solver_name, verbose=False)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                solved = True
                break
            if solver_name == cp.CLARABEL and prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                break
        except Exception:
            continue
    solve_time_ms = (_time.perf_counter() - t_s0) * 1000.0

    if not solved:
        if allow_infeasible:
            return {"status": str(prob.status), "feasible": False, "solve_time_ms": solve_time_ms}
        raise RuntimeError(f"Optimization failed with status {prob.status}")

    n_vars = int(sum(v.size for v in prob.variables()))
    n_constraints = int(sum(c.size for c in prob.constraints))

    # Reconstruct full N-bus arrays
    pv_cap_full = np.zeros(N, dtype=float)
    pv_cap_full[pv_idx] = np.maximum(np.asarray(pv_cap_sub.value if allow_pv_scale else pv_cap_sub, dtype=float), 0.0)

    p_pv_out = np.zeros((T, N), dtype=float)
    q_pv_out = np.zeros((T, N), dtype=float)
    p_pv_out[:, pv_idx] = np.maximum(np.asarray(p_pv_sub.value, dtype=float), 0.0)
    q_pv_out[:, pv_idx] = np.asarray(q_pv_sub.value, dtype=float)

    p_in_val = np.maximum(np.asarray(p_grid_in.value, dtype=float), 0.0)
    p_out_val = np.maximum(np.asarray(p_grid_out.value, dtype=float), 0.0)
    max_grid_simult = float(np.max(p_in_val * p_out_val))

    # Per-site annual curtailment rate (%)
    avail_bus = np.sum(w_t[:, None] * np.outer(pv_profile_pu, pv_cap_full), axis=0)
    disp_bus = np.sum(w_t[:, None] * p_pv_out, axis=0)
    site_curt_pct = np.where(avail_bus > 1e-6, np.maximum(0.0, avail_bus - disp_bus) / np.maximum(avail_bus, 1e-9) * 100.0, 0.0)
    max_site_curt_pct = float(np.max(site_curt_pct))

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

    return {
        "status": prob.status,
        "feasible": True,
        "obj_wan": float(prob.value),
        "solve_time_ms": float(solve_time_ms),
        "n_vars": n_vars,
        "n_constraints": n_constraints,
        "max_grid_simult": max_grid_simult,
        "max_site_curt_pct": max_site_curt_pct,
        "pv_cap_mw": pv_cap_full,
        "bess_e_mwh": bess_e_full,
        "bess_p_mw": bess_p_full,
        "p_pv_mw": p_pv_out,
        "q_pv_mvar": q_pv_out,
        "p_ch_mw": p_ch_out,
        "p_dis_mw": p_dis_out,
        "soc_mwh": soc_out,
    }


def evaluate_strategy_with_ac_verification(
    case_name: str,
    case_name_cn: str,
    opt_res: Dict[str, np.ndarray],
    run_ac_pf_fn,
    p_load_mw: np.ndarray,
    q_load_mvar: np.ndarray,
    pv_profile_pu: np.ndarray,
    day_weights: np.ndarray,
    retail_tariff_24xN: Optional[np.ndarray] = None,
    econ: EconomicParams = EconomicParams(),
    base_loss_mwh: float = 0.0,
) -> StrategyResult:
    """
    Independently verify optimal dispatch on nonlinear AC power flow (pandapower)
    and compute all technical & 25-year economic metrics (Investor NPV & Social NPV).
    """
    T, N = p_load_mw.shape
    n_days = len(day_weights)
    w_t = np.repeat(day_weights, 24)
    if retail_tariff_24xN is None:
        pi_buy_TN = np.tile(econ.retail_tariff_24h[:, None], (n_days, N))
    else:
        pi_buy_TN = np.tile(retail_tariff_24xN, (n_days, 1))
    pi_sell_TN = np.tile(econ.export_tariff_24h[:, None], (n_days, N))

    pv_cap_mw = opt_res["pv_cap_mw"]
    bess_e_mwh = opt_res["bess_e_mwh"]
    bess_p_mw = opt_res["bess_p_mw"]
    p_pv_mw = opt_res["p_pv_mw"]
    q_pv_mvar = opt_res["q_pv_mvar"]
    p_ch_mw = opt_res["p_ch_mw"]
    p_dis_mw = opt_res["p_dis_mw"]
    soc_mwh = opt_res["soc_mwh"]

    ac_vm = np.zeros((T, N), dtype=float)
    ac_load = np.zeros((T, N), dtype=float)
    ac_loss = np.zeros(T, dtype=float)
    ac_sub_p = np.zeros(T, dtype=float)

    for t in range(T):
        p_inj = p_pv_mw[t] + p_dis_mw[t] - p_ch_mw[t] - p_load_mw[t]
        q_inj = q_pv_mvar[t] - q_load_mvar[t]
        r = run_ac_pf_fn(p_inj, q_inj)
        ac_vm[t] = r["vm_pu"]
        ac_load[t] = r["loading_pct"]
        ac_loss[t] = r["loss_mw"]
        ac_sub_p[t] = r["sub_p_mw"]

    base_bill_cny = float(np.sum(w_t[:, None] * pi_buy_TN * p_load_mw) * 1000.0)
    net_demand_mw = p_load_mw + p_ch_mw - p_pv_mw - p_dis_mw
    grid_in_mw = np.maximum(net_demand_mw, 0.0)
    grid_out_mw = np.maximum(-net_demand_mw, 0.0)

    new_buy_bill_cny = float(np.sum(w_t[:, None] * pi_buy_TN * grid_in_mw) * 1000.0)
    export_rev_cny = float(np.sum(w_t[:, None] * pi_sell_TN * grid_out_mw) * 1000.0)
    bill_saving_cny = base_bill_cny - new_buy_bill_cny

    pv_avail_mw = np.outer(pv_profile_pu, pv_cap_mw)
    ann_pv_avail_kwh = float(np.sum(w_t[:, None] * pv_avail_mw) * 1000.0)
    ann_pv_disp_kwh = float(np.sum(w_t[:, None] * p_pv_mw) * 1000.0)
    ann_exported_kwh = float(np.sum(w_t[:, None] * grid_out_mw) * 1000.0)
    ann_self_consumed_kwh = max(0.0, ann_pv_disp_kwh - ann_exported_kwh)

    avail_bus = np.sum(w_t[:, None] * pv_avail_mw, axis=0)
    disp_bus = np.sum(w_t[:, None] * p_pv_mw, axis=0)
    site_curt_pct = np.where(
        avail_bus > 1e-6,
        np.maximum(0.0, avail_bus - disp_bus) / np.maximum(avail_bus, 1e-9) * 100.0,
        0.0,
    )
    max_site_curt_pct = float(np.max(site_curt_pct))

    ann_loss_mwh = float(np.sum(w_t * ac_loss))
    ann_load_mwh = float(np.sum(w_t[:, None] * p_load_mw))
    loss_rate_pct = ann_loss_mwh / max(ann_load_mwh, 1e-6) * 100.0
    max_rev_sub_mw = float(max(0.0, -np.min(ac_sub_p)))
    max_simult_ch_dis = float(np.max(p_ch_mw * p_dis_mw))

    econ_metrics = evaluate_project_economics(
        pv_kw=float(np.sum(pv_cap_mw) * 1000.0),
        bess_kwh=float(np.sum(bess_e_mwh) * 1000.0),
        bess_kw=float(np.sum(bess_p_mw) * 1000.0),
        annual_self_consumed_kwh=ann_self_consumed_kwh,
        annual_exported_kwh=ann_exported_kwh,
        annual_pv_available_kwh=ann_pv_avail_kwh,
        annual_bill_saving_cny=bill_saving_cny,
        annual_export_revenue_cny=export_rev_cny,
        params=econ,
        annual_loss_mwh=ann_loss_mwh,
        base_loss_mwh=base_loss_mwh,
    )

    metrics = {
        **econ_metrics,
        "obj_total_cost_F_wan": float(opt_res.get("obj_wan", np.nan)),
        "solve_time_ms": float(opt_res.get("solve_time_ms", np.nan)),
        "n_vars": int(opt_res.get("n_vars", 0)),
        "n_constraints": int(opt_res.get("n_constraints", 0)),
        "max_grid_simult": float(opt_res.get("max_grid_simult", 0.0)),
        "max_site_curt_pct": max_site_curt_pct,
        "pv_total_mw": float(np.sum(pv_cap_mw)),
        "bess_total_mwh": float(np.sum(bess_e_mwh)),
        "bess_total_mw": float(np.sum(bess_p_mw)),
        "ac_max_v_pu": float(np.max(ac_vm)),
        "ac_min_v_pu": float(np.min(ac_vm)),
        "ac_max_loading_pct": float(np.max(ac_load)),
        "ac_max_sub_rev_mw": max_rev_sub_mw,
        "ann_loss_mwh": ann_loss_mwh,
        "loss_rate_pct": loss_rate_pct,
        "max_simult_ch_dis": max_simult_ch_dis,
    }

    return StrategyResult(
        case_name=case_name,
        case_name_cn=case_name_cn,
        pv_cap_bus_mw=pv_cap_mw,
        bess_e_bus_mwh=bess_e_mwh,
        bess_p_bus_mw=bess_p_mw,
        p_pv_mw=p_pv_mw,
        q_pv_mvar=q_pv_mvar,
        p_ch_mw=p_ch_mw,
        p_dis_mw=p_dis_mw,
        soc_mwh=soc_mwh,
        ac_vm_pu=ac_vm,
        ac_loading_pct=ac_load,
        ac_loss_mw=ac_loss,
        ac_sub_p_mw=ac_sub_p,
        metrics=metrics,
    )
