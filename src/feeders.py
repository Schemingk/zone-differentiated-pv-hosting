"""
V6 Three-Feeder Radial Distribution Benchmark Suite & 8,760-Hour Profile Generator.

Feeders:
  1. IEEE-33 (12.66 kV, 33 buses, 32 branches, Baran & Wu 1989)
     - 6.3 MVA substation, U_lim = [0.93, 1.07] p.u. (GB/T 12325 MV limit), default U0 = 1.02 p.u.
  2. IEEE-69 (12.66 kV, 69 buses, 68 branches, MATPOWER case69 / Baran & Wu 1989)
     - 6.3 MVA substation, U_lim = [0.93, 1.07] p.u., default U0 = 1.02 p.u.
  3. Oberrhein-108 (20 kV, 108 buses, 107 radial branches, pandapower mv_oberrhein Sub. 319)
     - Real German 20 kV open-ring MV network operated radially (2 main feeders, 63.8 km,
       unmodified utility impedances & conductor ampacities, 86 loads = 33.79 MW,
       93 brownfield DER sites = 12.17 MW), 25 MVA 110/20 kV substation (20 MW reverse cap),
       U_lim = [0.95, 1.05] p.u. (VDE-AR-N 4110 / EN 50160 MV operational planning band),
       default U0 = 1.02 p.u.

Also provides:
  - Matched 5-representative-day planning profiles (120 h, ~1,300 h/yr PV EFLH)
  - Calibrated 8,760-hour full-year hourly irradiance & load time series (Markov cloud states
    + seasonal solar geometry + weekday/weekend load variation) for full-year validation
  - Batched exact nonlinear AC power flow (fixed-point DistFlow + pandapower NR cross-check)
"""

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.networks as pn

from fast_hc import RadialDistFlowModel, build_radial_distflow
from network_model import (
    build_five_day_profiles,
    create_modified_ieee33,
    make_ac_pf_runner,
    ZONE_BUSES_1IDX,
)
from ieee69_model import create_modified_ieee69, ZONE69_BUSES_1IDX


@dataclass
class FeederBenchmark:
    name: str
    short_name: str
    vn_kv: float
    net: pp.pandapowerNet
    model: RadialDistFlowModel
    v0_pu: float
    v_min_pu: float
    v_max_pu: float
    v_ldf_buffer_pu: float            # LinDistFlow upper safety buffer so AC-PF <= v_max_pu
    sub_s_max_mva: float
    sub_rev_ratio: float
    season_names: List[str]
    day_weights: np.ndarray           # (5,) sum = 365
    p_load_mw: np.ndarray             # (120, N)
    q_load_mvar: np.ndarray           # (120, N)
    p_peak_mw: np.ndarray             # (N,) peak load per bus
    q_peak_mvar: np.ndarray           # (N,) peak Q load per bus
    load_class_idx: np.ndarray        # (N,) 0=industrial, 1=mixed, 2=residential
    pv_profile_pu: np.ndarray         # (120,) normalized DC PV availability
    base_pv_mw: np.ndarray            # (N,) existing brownfield PV capacity (MW_dc)
    target_pv_mw: np.ndarray          # (N,) total target PV capacity incl. pending (MW_dc)
    candidate_mask: np.ndarray        # (N,) bool: candidate PV buses
    branch_length_km: np.ndarray      # (N,) branch length in km (for reconductoring cost)
    # Reference geographical/topological zones (for comparison only; RSC computes ex-ante!)
    ref_zone_map: Dict[str, np.ndarray]


def batched_exact_ac_pf(
    model: RadialDistFlowModel,
    v0_pu: float,
    p_inj_mw: np.ndarray,
    q_inj_mvar: np.ndarray,
    v0_vec: Optional[np.ndarray] = None,
    max_iter: int = 12,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized exact backward-forward sweep nonlinear AC power flow for radial trees.
    Inputs:
        p_inj_mw, q_inj_mvar: shape (T, N) net injections (+ = generation, - = load)
        v0_vec: optional (T,) time-varying substation setpoint (e.g. OLTC); defaults to v0_pu.
    Returns:
        vm_pu: (T, N) nodal voltage magnitudes (p.u.)
        loading_pct: (T, N) branch thermal loading (%)
        loss_mw: (T,) total active line losses (MW)
        sub_p_mw: (T,) substation active import (MW; negative = reverse flow)
    """
    p_inj = np.atleast_2d(np.asarray(p_inj_mw, dtype=float))
    q_inj = np.atleast_2d(np.asarray(q_inj_mvar, dtype=float))
    T, N = p_inj.shape
    v0_arr = np.full(T, v0_pu, dtype=float) if v0_vec is None else np.asarray(v0_vec, dtype=float)

    # Complex impedances in p.u. on s_base_mva = 1.0
    Z_mat = model.R + 1j * model.X
    B = model.B  # (N, N) path incidence: P_br = B^T @ (-p_inj)
    r_br = model.r_pu
    x_br = model.x_pu
    z_br = r_br + 1j * x_br
    s_max = model.s_max_mva

    V = np.repeat(v0_arr[:, None], N, axis=1).astype(np.complex128)
    for _ in range(max_iter):
        # Nodal injected current: I_bus = conj(S_inj / V)
        I_bus = np.conj((p_inj + 1j * q_inj) / V)
        # Branch current flowing from parent to child: I_br[:, i] = -sum_{j downstream of i} I_bus[:, j]
        I_br = -(I_bus @ B.T)
        # Voltage drop from slack to bus j: V_new[:, j] = v0 - sum_{i on path 0->j} I_br[:, i] * z_br[i]
        V_new = v0_arr[:, None] - (I_br * z_br[None, :]) @ B
        if float(np.max(np.abs(V_new - V))) < tol:
            V = V_new
            break
        V = V_new

    vm_pu = np.abs(V)
    # Sending-end complex power of each branch: S_send = V_parent * conj(I_br)
    # Branch current magnitude in MVA-equivalent on 1 MVA base: |I_br| * |V_parent|
    parent_idx = model.parent_idx
    V_par = np.empty_like(V)
    for j in range(N):
        p = int(parent_idx[j])
        V_par[:, j] = v0_arr if p < 0 else V[:, p]

    # Exact branch current loading (%) = |I_br| / I_max_pu * 100
    # Note s_max_mva = sqrt(3) * V_nom_kV * I_max_kA = I_max_pu on 1 MVA base!
    i_mag_pu = np.abs(I_br)
    loading_pct = (i_mag_pu / np.maximum(s_max[None, :], 1e-9)) * 100.0
    loss_mw = np.sum((i_mag_pu ** 2) * r_br[None, :], axis=1)
    # Substation active power = total load - total gen + losses = -sum(p_inj) + loss_mw
    sub_p_mw = -np.sum(p_inj, axis=1) + loss_mw
    return vm_pu, loading_pct, loss_mw, sub_p_mw


def build_feeder_ieee33(v0_pu: float = 1.02) -> FeederBenchmark:
    net, model = create_modified_ieee33(v0_pu=v0_pu)
    season_names, _, day_weights, pv_profile_pu, zone_load_profiles = build_five_day_profiles()
    T, N = len(pv_profile_pu), model.n_non_slack

    # Reference topological zones (for baseline comparison against ex-ante RSC)
    ref_zone_map: Dict[str, np.ndarray] = {}
    bus_zone: Dict[int, str] = {}
    for z, buses_1idx in ZONE_BUSES_1IDX.items():
        idxs = np.array([model.bus_to_idx[b - 1] for b in buses_1idx], dtype=int)
        ref_zone_map[z] = idxs
        for b in buses_1idx:
            bus_zone[b - 1] = z

    p_peak = np.zeros(N, dtype=float)
    q_peak = np.zeros(N, dtype=float)
    for _, row in net.load.iterrows():
        b = int(row["bus"])
        if b in model.bus_to_idx:
            idx = model.bus_to_idx[b]
            p_peak[idx] += float(row["p_mw"])
            q_peak[idx] += float(row["q_mvar"])

    cls_map = {"Zone1": 0, "Zone2": 1, "Zone3": 2}
    load_class_idx = np.zeros(N, dtype=int)
    p_load_mw = np.zeros((T, N), dtype=float)
    q_load_mvar = np.zeros((T, N), dtype=float)
    for idx, b in enumerate(model.bus_order):
        z = bus_zone[b]
        load_class_idx[idx] = cls_map[z]
        prof = zone_load_profiles[z]
        p_load_mw[:, idx] = p_peak[idx] * prof
        q_load_mvar[:, idx] = q_peak[idx] * prof

    # Approximate branch lengths from resistance (LGJ-150 ~0.21, LGJ-95 ~0.33, LGJ-50 ~0.63 Ohm/km)
    z_base = (12.66 ** 2) / 1.0
    r_ohm = model.r_pu * z_base
    r_per_km = np.where(model.s_max_mva >= 7.0, 0.21, np.where(model.s_max_mva >= 4.5, 0.33, 0.63))
    branch_length_km = np.clip(r_ohm / r_per_km, 0.15, 3.5)

    # Brownfield existing PV (3.85 MW_dc -> feasible baseline <1.070 p.u. at U0=1.02)
    # and expanded applications (8.20 MW_dc -> 4.35 MW_dc pending new PV)
    base_pv_dict = {
        4: 0.35, 21: 0.30, 24: 0.45, 25: 0.45,
        8: 0.25, 10: 0.25, 29: 0.25, 31: 0.30, 32: 0.25,
        14: 0.25, 16: 0.25, 17: 0.25, 18: 0.25,
    }
    target_pv_dict = {
        4: 0.70, 21: 0.55, 24: 0.85, 25: 0.85,
        8: 0.50, 10: 0.50, 29: 0.55, 31: 0.60, 32: 0.50,
        14: 0.65, 16: 0.65, 17: 0.65, 18: 0.65,
    }
    base_pv_mw = np.zeros(N, dtype=float)
    target_pv_mw = np.zeros(N, dtype=float)
    for b1, c in base_pv_dict.items():
        base_pv_mw[model.bus_to_idx[b1 - 1]] = c
    for b1, c in target_pv_dict.items():
        target_pv_mw[model.bus_to_idx[b1 - 1]] = c

    return FeederBenchmark(
        name="IEEE 33-Bus (12.66 kV)",
        short_name="IEEE-33",
        vn_kv=12.66,
        net=net,
        model=model,
        v0_pu=v0_pu,
        v_min_pu=0.93,
        v_max_pu=1.07,
        v_ldf_buffer_pu=0.004,
        sub_s_max_mva=6.3,
        sub_rev_ratio=0.80,
        season_names=season_names,
        day_weights=day_weights,
        p_load_mw=p_load_mw,
        q_load_mvar=q_load_mvar,
        p_peak_mw=p_peak,
        q_peak_mvar=q_peak,
        load_class_idx=load_class_idx,
        pv_profile_pu=pv_profile_pu,
        base_pv_mw=base_pv_mw,
        target_pv_mw=target_pv_mw,
        candidate_mask=target_pv_mw > 1e-6,
        branch_length_km=branch_length_km,
        ref_zone_map=ref_zone_map,
    )


def build_feeder_ieee69(v0_pu: float = 1.02) -> FeederBenchmark:
    net, model = create_modified_ieee69(v0_pu=v0_pu)
    season_names, _, day_weights, pv_profile_pu, zone_load_profiles = build_five_day_profiles()
    T, N = len(pv_profile_pu), model.n_non_slack

    ref_zone_map: Dict[str, np.ndarray] = {}
    bus_zone: Dict[int, str] = {}
    for z, buses_1idx in ZONE69_BUSES_1IDX.items():
        idxs = np.array([model.bus_to_idx[b - 1] for b in buses_1idx], dtype=int)
        ref_zone_map[z] = idxs
        for b in buses_1idx:
            bus_zone[b - 1] = z

    p_peak = np.zeros(N, dtype=float)
    q_peak = np.zeros(N, dtype=float)
    for _, row in net.load.iterrows():
        b = int(row["bus"])
        if b in model.bus_to_idx:
            idx = model.bus_to_idx[b]
            p_peak[idx] += float(row["p_mw"])
            q_peak[idx] += float(row["q_mvar"])

    cls_map = {"Zone1": 0, "Zone2": 1, "Zone3": 2}
    load_class_idx = np.zeros(N, dtype=int)
    p_load_mw = np.zeros((T, N), dtype=float)
    q_load_mvar = np.zeros((T, N), dtype=float)
    for idx, b in enumerate(model.bus_order):
        z = bus_zone[b]
        load_class_idx[idx] = cls_map[z]
        prof = zone_load_profiles[z]
        p_load_mw[:, idx] = p_peak[idx] * prof
        q_load_mvar[:, idx] = q_peak[idx] * prof

    z_base = (12.66 ** 2) / 1.0
    r_ohm = model.r_pu * z_base
    r_per_km = np.where(model.s_max_mva >= 7.0, 0.21, np.where(model.s_max_mva >= 4.8, 0.33, 0.63))
    branch_length_km = np.clip(r_ohm / r_per_km, 0.08, 3.5)

    # Brownfield existing PV (4.55 MW_dc) and expanded applications (8.20 MW_dc)
    base_pv_dict = {
        7: 0.35, 39: 0.30, 49: 0.50, 50: 0.50,
        12: 0.25, 17: 0.25, 21: 0.30, 24: 0.20, 27: 0.20,
        59: 0.25, 61: 0.45, 62: 0.30, 64: 0.35, 65: 0.35,
    }
    target_pv_dict = {
        7: 0.60, 39: 0.50, 49: 0.80, 50: 0.80,
        12: 0.50, 17: 0.55, 21: 0.60, 24: 0.45, 27: 0.40,
        59: 0.45, 61: 0.75, 62: 0.55, 64: 0.65, 65: 0.60,
    }
    base_pv_mw = np.zeros(N, dtype=float)
    target_pv_mw = np.zeros(N, dtype=float)
    for b1, c in base_pv_dict.items():
        base_pv_mw[model.bus_to_idx[b1 - 1]] = c
    for b1, c in target_pv_dict.items():
        target_pv_mw[model.bus_to_idx[b1 - 1]] = c

    return FeederBenchmark(
        name="IEEE 69-Bus (12.66 kV)",
        short_name="IEEE-69",
        vn_kv=12.66,
        net=net,
        model=model,
        v0_pu=v0_pu,
        v_min_pu=0.93,
        v_max_pu=1.07,
        v_ldf_buffer_pu=0.004,
        sub_s_max_mva=6.3,
        sub_rev_ratio=0.80,
        season_names=season_names,
        day_weights=day_weights,
        p_load_mw=p_load_mw,
        q_load_mvar=q_load_mvar,
        p_peak_mw=p_peak,
        q_peak_mvar=q_peak,
        load_class_idx=load_class_idx,
        pv_profile_pu=pv_profile_pu,
        base_pv_mw=base_pv_mw,
        target_pv_mw=target_pv_mw,
        candidate_mask=target_pv_mw > 1e-6,
        branch_length_km=branch_length_km,
        ref_zone_map=ref_zone_map,
    )


def build_feeder_oberrhein108(
    v0_pu: float = 1.02,
    v_max_pu: float = 1.05,
    v_min_pu: float = 0.95,
    target_scale: float = 3.2,
    existing_scale: float = 1.2,
) -> FeederBenchmark:
    """
    Build the realistic 108-bus 20 kV radial MV distribution network from pandapower's
    official `mv_oberrhein` benchmark (Substation 319, 25 MVA 110/20 kV transformer,
    two radial feeders totaling 63.8 km of unmodified utility cables/lines, 86 loads,
    and 93 brownfield distributed generation buses).

    Uses VDE-AR-N 4110 / EN 50160 MV operational planning band [0.95, 1.05] p.u. by default
    (with 1.07 p.u. also supported via parameter).
    """
    net_raw = pn.mv_oberrhein()
    closed_lines = set(net_raw.line[net_raw.line.in_service].index)
    for _, sw in net_raw.switch[net_raw.switch.et == "l"].iterrows():
        if not sw.closed:
            closed_lines.discard(sw.element)

    G = nx.Graph()
    for idx in closed_lines:
        row = net_raw.line.loc[idx]
        G.add_edge(int(row.from_bus), int(row.to_bus), line_idx=int(idx))
    comp = max(nx.connected_components(G), key=len)
    root = 319

    net = pp.create_empty_network(sn_mva=1.0)
    bmap: Dict[int, int] = {root: pp.create_bus(net, vn_kv=20.0, name="Sub_319")}
    pp.create_ext_grid(net, bus=bmap[root], vm_pu=v0_pu)
    for b in sorted(comp):
        if b != root:
            bmap[b] = pp.create_bus(net, vn_kv=20.0, name=f"Bus_{b}")

    orig_from_new = {v: k for k, v in bmap.items()}
    line_len_by_edge: Dict[Tuple[int, int], float] = {}
    for u, v, d in G.subgraph(comp).edges(data=True):
        row = net_raw.line.loc[d["line_idx"]]
        nu, nv = bmap[u], bmap[v]
        l_km = float(row.length_km)
        pp.create_line_from_parameters(
            net,
            from_bus=nu,
            to_bus=nv,
            length_km=l_km,
            r_ohm_per_km=float(row.r_ohm_per_km),
            x_ohm_per_km=float(row.x_ohm_per_km),
            c_nf_per_km=0.0,
            max_i_ka=float(row.max_i_ka),
        )
        line_len_by_edge[(min(nu, nv), max(nu, nv))] = l_km

    # Aggregate raw loads per bus (scaled to realistic diversity factor 0.65 so 25 MVA sub isn't overloaded)
    load_diversity = 0.65
    for b in sorted(comp):
        if b == root:
            continue
        ld = net_raw.load[net_raw.load.bus == b]
        if len(ld) > 0:
            pp.create_load(
                net,
                bus=bmap[b],
                p_mw=float(ld.p_mw.sum()) * load_diversity,
                q_mvar=float(ld.q_mvar.sum()) * load_diversity,
            )

    model = build_radial_distflow(net, sub_s_max_mva=25.0, sub_rev_ratio=0.80, s_base_mva=1.0)
    season_names, _, day_weights, pv_profile_pu, zone_load_profiles = build_five_day_profiles()
    T, N = len(pv_profile_pu), model.n_non_slack

    # Exact branch lengths aligned to model.bus_order
    branch_length_km = np.zeros(N, dtype=float)
    for j in range(N):
        nb = model.bus_order[j]
        pidx = int(model.parent_idx[j])
        pb = model.slack_bus if pidx < 0 else model.bus_order[pidx]
        branch_length_km[j] = line_len_by_edge[(min(nb, pb), max(nb, pb))]

    # Peak loads and brownfield sgens aligned to model.bus_order
    p_peak = np.zeros(N, dtype=float)
    q_peak = np.zeros(N, dtype=float)
    raw_sgen = np.zeros(N, dtype=float)
    for j, nb in enumerate(model.bus_order):
        orig = orig_from_new[nb]
        ld = net_raw.load[net_raw.load.bus == orig]
        if len(ld) > 0:
            p_peak[j] = float(ld.p_mw.sum()) * load_diversity
            q_peak[j] = float(ld.q_mvar.sum()) * load_diversity
        sg = net_raw.sgen[net_raw.sgen.bus == orig]
        if len(sg) > 0:
            raw_sgen[j] = float(sg.p_mw.sum())

    # Stratify load classes & reference zones cleanly by electrical stiffness R_jj terciles
    r_diag = np.diag(model.R)
    q33, q67 = np.percentile(r_diag, [33.3, 66.7])
    z1_idx = np.where(r_diag <= q33)[0]
    z2_idx = np.where((r_diag > q33) & (r_diag <= q67))[0]
    z3_idx = np.where(r_diag > q67)[0]
    ref_zone_map = {"Zone1": z1_idx, "Zone2": z2_idx, "Zone3": z3_idx}

    load_class_idx = np.zeros(N, dtype=int)
    p_load_mw = np.zeros((T, N), dtype=float)
    q_load_mvar = np.zeros((T, N), dtype=float)
    for j in range(N):
        if r_diag[j] <= q33:
            z = "Zone1"; load_class_idx[j] = 0
        elif r_diag[j] <= q67:
            z = "Zone2"; load_class_idx[j] = 1
        else:
            z = "Zone3"; load_class_idx[j] = 2
        prof = zone_load_profiles[z]
        p_load_mw[:, j] = p_peak[j] * prof
        q_load_mvar[:, j] = q_peak[j] * prof

    # Keep all 93 authentic mv_oberrhein existing DERs intact as brownfield background (12.17 MW),
    # and place pending MV commercial/utility expansion applications on 24 representative buses
    # (8 per electrical-stiffness tercile, selecting largest existing DER/load hubs in each tercile)
    # totaling ~24 MW of pending new MV PV (realistic 0.6-1.6 MW per MV interconnection request).
    base_pv_mw = raw_sgen.copy()  # Exact unmodified 12.17 MW existing DERs across 93 buses
    target_pv_mw = base_pv_mw.copy()
    cand_mask = np.zeros(N, dtype=bool)
    for z_idx in (z1_idx, z2_idx, z3_idx):
        # Pick top 8 buses in each stiffness tercile by (existing DER + load)
        score = raw_sgen[z_idx] + 0.5 * p_peak[z_idx]
        top8 = z_idx[np.argsort(score)[-8:]]
        cand_mask[top8] = True
        # Add realistic pending MV PV expansion proportional to site capacity (~1.0 MW avg -> ~24 MW total)
        pend = np.clip(0.55 + 1.25 * raw_sgen[top8], 0.65, 1.50) * (target_scale / 3.2)
        target_pv_mw[top8] += pend

    return FeederBenchmark(
        name="Oberrhein 108-Bus (20 kV)",
        short_name="Oberrhein-108",
        vn_kv=20.0,
        net=net,
        model=model,
        v0_pu=v0_pu,
        v_min_pu=v_min_pu,
        v_max_pu=v_max_pu,
        v_ldf_buffer_pu=0.0025,
        sub_s_max_mva=25.0,
        sub_rev_ratio=0.80,
        season_names=season_names,
        day_weights=day_weights,
        p_load_mw=p_load_mw,
        q_load_mvar=q_load_mvar,
        p_peak_mw=p_peak,
        q_peak_mvar=q_peak,
        load_class_idx=load_class_idx,
        pv_profile_pu=pv_profile_pu,
        base_pv_mw=base_pv_mw,
        target_pv_mw=target_pv_mw,
        candidate_mask=cand_mask,
        branch_length_km=branch_length_km,
        ref_zone_map=ref_zone_map,
    )


def generate_annual_8760_profiles(
    fb: FeederBenchmark,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a calibrated 8,760-hour (365 days x 24 h) annual operating time series:
      - Solar geometry (seasonal sunrise/sunset & clear-sky envelope for ~31 deg N eastern China)
      - 3-state Markov chain for daily cloud regime (Clear / Partly Cloudy / Overcast) plus
        hourly AR(1) cloud-transient fluctuations, calibrated so annual PV EFLH matches the
        5-representative-day planning model (~1,300 h/yr) within +/- 1.5%.
      - Seasonal + weekday/weekend + AR(1) hourly load fluctuations per load class.
    Returns:
      pv_8760: (8760,) normalized DC PV output [0, 0.96]
      p_load_8760: (8760, N) MW
      q_load_8760: (8760, N) Mvar
    """
    rng = np.random.default_rng(seed)
    _, _, day_weights, pv_120, zone_ld_120 = build_five_day_profiles()
    target_eflh = float(np.sum(np.repeat(day_weights, 24) * pv_120))  # ~1,303 h/yr

    # Base diurnal shapes from build_five_day_profiles (Day 1 = Summer scale 1.0 for Z1/Z2)
    ind_24 = zone_ld_120["Zone1"][24:48]
    mix_24 = zone_ld_120["Zone2"][24:48]
    res_24 = zone_ld_120["Zone3"][24:48] / 0.94

    # 3-state daily weather Markov chain: 0=Clear, 1=PartlyCloudy, 2=Overcast
    P_tr = np.array([
        [0.58, 0.30, 0.12],
        [0.28, 0.44, 0.28],
        [0.16, 0.34, 0.50],
    ])
    clearness_mean = [0.91, 0.62, 0.26]
    clearness_std = [0.04, 0.11, 0.08]

    pv_8760 = np.zeros(8760, dtype=float)
    class_mult_8760 = np.zeros((3, 8760), dtype=float)

    state = 0
    hours = np.arange(24, dtype=float)
    for d in range(365):
        if d > 0:
            state = int(rng.choice(3, p=P_tr[state]))
        # Day-of-year seasonal angle (peak summer around day 172)
        cos_s = np.cos(2.0 * np.pi * (d - 172) / 365.0)
        sr = 6.2 - 0.8 * cos_s
        ss = 18.0 + 0.9 * cos_s
        peak_cs = 0.86 + 0.10 * cos_s  # Clear-sky seasonal peak 0.76..0.96

        # Hourly AR(1) cloud modulation around daily regime
        kt_d = np.clip(rng.normal(clearness_mean[state], clearness_std[state]), 0.12, 1.00)
        eps = np.zeros(24)
        for h in range(1, 24):
            eps[h] = 0.70 * eps[h - 1] + rng.normal(0.0, 0.06 if state == 1 else 0.025)

        g = np.zeros(24, dtype=float)
        mask = (hours >= sr) & (hours <= ss)
        phase = np.pi * (hours[mask] - sr) / (ss - sr)
        g[mask] = np.clip(peak_cs * kt_d * (1.0 + eps[mask]) * (np.sin(phase) ** 1.45), 0.0, 0.96)
        pv_8760[d * 24:(d + 1) * 24] = g

        # Load seasonality (dual summer/winter heating-cooling peaks) + weekend dip
        is_wknd = (d % 7) in (5, 6)
        s_dual = 0.92 + 0.08 * np.cos(4.0 * np.pi * (d - 195) / 365.0)
        # On clear mild spring/autumn holiday days, lower midday load (reproduces light-load stress)
        is_light = (state == 0) and ((60 <= d <= 135) or (250 <= d <= 305)) and is_wknd
        ld_noise = np.clip(1.0 + rng.normal(0.0, 0.03, size=24), 0.88, 1.12)
        wk_ind = 0.84 if is_wknd else 1.00
        wk_mix = 0.91 if is_wknd else 1.00
        wk_res = 0.96 if is_wknd else 1.00
        light_f = 0.85 if is_light else 1.00

        sl = slice(d * 24, (d + 1) * 24)
        class_mult_8760[0, sl] = ind_24 * s_dual * wk_ind * light_f * ld_noise
        class_mult_8760[1, sl] = mix_24 * s_dual * wk_mix * light_f * ld_noise
        class_mult_8760[2, sl] = res_24 * s_dual * wk_res * (0.82 if is_light else 1.00) * ld_noise

    # Calibrate overall PV clearness scale so annual EFLH matches 5-day planning model exactly
    raw_eflh = float(np.sum(pv_8760))
    if raw_eflh > 1e-6:
        pv_8760 = np.clip(pv_8760 * (target_eflh / raw_eflh), 0.0, 0.96)

    N = fb.model.n_non_slack
    p_load_8760 = np.zeros((8760, N), dtype=float)
    q_load_8760 = np.zeros((8760, N), dtype=float)
    for j in range(N):
        c = int(fb.load_class_idx[j])
        p_load_8760[:, j] = fb.p_peak_mw[j] * class_mult_8760[c]
        q_load_8760[:, j] = fb.q_peak_mvar[j] * class_mult_8760[c]

    return pv_8760, p_load_8760, q_load_8760


if __name__ == "__main__":
    for builder in [build_feeder_ieee33, build_feeder_ieee69, build_feeder_oberrhein108]:
        fb = builder()
        # Cross-check batched_exact_ac_pf against pandapower NR on Day 4 noon (t=108)
        t_chk = 108
        p_inj = fb.pv_profile_pu[t_chk] * fb.base_pv_mw - fb.p_load_mw[t_chk]
        q_inj = -fb.q_load_mvar[t_chk]
        vm_b, ld_b, loss_b, sub_b = batched_exact_ac_pf(fb.model, fb.v0_pu, p_inj, q_inj)
        nr_fn = make_ac_pf_runner(fb.net, fb.model)
        r_nr = nr_fn(p_inj, q_inj)
        v_diff = float(np.max(np.abs(vm_b[0] - r_nr["vm_pu"])))
        l_diff = float(np.max(np.abs(ld_b[0] - r_nr["loading_pct"])))

        # Also check target PV unmitigated peak voltage
        p_inj_tgt = fb.pv_profile_pu[t_chk] * fb.target_pv_mw - fb.p_load_mw[t_chk]
        vm_t, ld_t, _, sub_t = batched_exact_ac_pf(fb.model, fb.v0_pu, p_inj_tgt, q_inj)
        # Evening peak min voltage (t=43, Summer h=19)
        vm_ev, _, _, _ = batched_exact_ac_pf(fb.model, fb.v0_pu, -fb.p_load_mw[43], -fb.q_load_mvar[43])

        pv8760, pl8760, _ = generate_annual_8760_profiles(fb)
        print(
            f"[{fb.short_name:13s}] N={fb.model.n_non_slack:3d} | BasePV={fb.base_pv_mw.sum():5.2f} MW -> "
            f"TgtPV={fb.target_pv_mw.sum():5.2f} MW | Ulim=[{fb.v_min_pu:.2f},{fb.v_max_pu:.2f}] | "
            f"BaseUmax={vm_b.max():.4f} | TgtUmax={vm_t.max():.4f} | TgtLoad={ld_t.max():5.1f}% | "
            f"TgtSubRev={max(0,-sub_t[0]):5.2f}/{fb.sub_s_max_mva*fb.sub_rev_ratio:.1f} MW | "
            f"EvUmin={vm_ev.min():.4f} | NR_err(V)={v_diff:.2e}, NR_err(Ld)={l_diff:.2e} | "
            f"8760_EFLH={pv8760.sum():.0f} h"
        )
