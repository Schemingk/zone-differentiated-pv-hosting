"""
Official MATPOWER IEEE 69-Bus Radial Distribution Network (Baran & Wu, 1989)
Three-Zone Multi-Season Testbed Builder.

Source: MATPOWER official data/case69.m (M. E. Baran and F. F. Wu,
"Optimal capacitor placement on radial distribution systems," IEEE Trans.
Power Delivery, vol. 4, no. 1, pp. 725-734, Jan. 1989).

Verified against canonical baseline at U0 = 1.00 p.u.:
  - Total Load = 3.802 MW + j2.695 Mvar
  - Base AC-PF Loss = 225.0 kW
  - Minimum Bus Voltage = 0.9092 p.u. at Bus 65

Three physically distinct zones for cross-feeder generalization validation:
  - Zone 1 (Green, Upstream Main Trunk & Short Laterals): Buses 2-10, 28-52
  - Zone 2 (Yellow, Midstream Upper Main Lateral):        Buses 11-27, 66-69
  - Zone 3 (Red, Weak High-Impedance Heavy Lateral):      Buses 53-65 (Bus 61-65 bottleneck)
"""

import os
import re
from typing import Dict, List, Tuple
import numpy as np
import pandapower as pp

from fast_hc import RadialDistFlowModel, build_radial_distflow
from network_model import TestbedBundle, build_five_day_profiles


ZONE69_BUSES_1IDX: Dict[str, List[int]] = {
    "Zone1": list(range(2, 11)) + list(range(28, 53)),
    "Zone2": list(range(11, 28)) + [66, 67, 68, 69],
    "Zone3": list(range(53, 66)),
}


def _parse_matpower_case69(m_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse bus (kW, kvar) and branch (Ohm) matrices from official MATPOWER case69.m."""
    with open(m_path, "r", encoding="utf-8") as f:
        text = f.read()

    bus_match = re.search(r"mpc\.bus\s*=\s*\[(.*?)\];", text, re.S)
    br_match = re.search(r"mpc\.branch\s*=\s*\[(.*?)\];", text, re.S)
    assert bus_match and br_match, "Failed to parse mpc.bus / mpc.branch from matpower_case69.m"

    def parse_block(block: str) -> np.ndarray:
        rows = []
        for raw_line in block.splitlines():
            line = raw_line.split("%")[0].strip().rstrip(";").strip()
            if not line:
                continue
            vals = [float(x) for x in line.split()]
            rows.append(vals)
        return np.array(rows, dtype=float)

    bus_mat = parse_block(bus_match.group(1))
    br_mat = parse_block(br_match.group(1))
    return bus_mat, br_mat


def create_modified_ieee69(v0_pu: float = 1.03) -> Tuple[pp.pandapowerNet, RadialDistFlowModel]:
    """
    Build official IEEE 69-bus 12.66 kV radial network in pandapower with realistic
    conductor ampacity tiers (LGJ-150 trunk / LGJ-95 sub-trunk / LGJ-50 lateral)
    and 6.3 MVA substation transformer (80% reverse power limit).
    """
    m_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matpower_case69.m")
    bus_mat, br_mat = _parse_matpower_case69(m_path)

    net = pp.create_empty_network(sn_mva=1.0)
    vn_kv = 12.66
    for i in range(len(bus_mat)):
        bus_id_1idx = int(bus_mat[i, 0])
        pp.create_bus(net, vn_kv=vn_kv, name=f"Bus_{bus_id_1idx}")

    pp.create_ext_grid(net, bus=0, vm_pu=v0_pu)

    for i in range(len(bus_mat)):
        pd_mw = float(bus_mat[i, 2]) / 1000.0
        qd_mvar = float(bus_mat[i, 3]) / 1000.0
        if abs(pd_mw) > 1e-9 or abs(qd_mvar) > 1e-9:
            pp.create_load(net, bus=int(bus_mat[i, 0]) - 1, p_mw=pd_mw, q_mvar=qd_mvar)

    # Trunk vs sub-trunk vs lateral conductor thermal ratings
    trunk_to_buses = {2, 3, 4, 5, 6, 7, 8, 9, 47, 48, 49, 50}
    sub_trunk_to_buses = {10, 11, 12, 13, 14, 15, 53, 54, 55, 56, 57, 58, 59, 60, 61}
    for row in br_mat:
        fb = int(row[0]) - 1
        tb = int(row[1]) - 1
        r_ohm = float(row[2])
        x_ohm = float(row[3])
        tb_1idx = tb + 1
        if tb_1idx in trunk_to_buses:
            max_i = 0.35
        elif tb_1idx in sub_trunk_to_buses:
            max_i = 0.24
        else:
            max_i = 0.16
        pp.create_line_from_parameters(
            net,
            from_bus=fb,
            to_bus=tb,
            length_km=1.0,
            r_ohm_per_km=r_ohm,
            x_ohm_per_km=x_ohm,
            c_nf_per_km=0.0,
            max_i_ka=max_i,
        )

    model = build_radial_distflow(net, sub_s_max_mva=6.3, sub_rev_ratio=0.80, s_base_mva=1.0)
    return net, model


def build_ieee69_testbed(v0_pu: float = 1.03) -> TestbedBundle:
    """
    Assemble complete IEEE 69-bus 3-zone 5-representative-day benchmark
    for cross-feeder generalization validation.
    """
    net, model = create_modified_ieee69(v0_pu=v0_pu)
    season_names, season_names_cn, day_weights, pv_profile_pu, zone_load_profiles = build_five_day_profiles()

    T = len(pv_profile_pu)
    N = model.n_non_slack  # 68

    bus_zone: Dict[int, str] = {}
    zone_idx_map: Dict[str, np.ndarray] = {}
    zone_branch_map: Dict[str, np.ndarray] = {}
    for z, buses_1idx in ZONE69_BUSES_1IDX.items():
        idxs = np.array([model.bus_to_idx[b - 1] for b in buses_1idx], dtype=int)
        zone_idx_map[z] = idxs
        zone_branch_map[z] = idxs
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

    p_load_mw = np.zeros((T, N), dtype=float)
    q_load_mvar = np.zeros((T, N), dtype=float)
    for idx, b in enumerate(model.bus_order):
        z = bus_zone[b]
        prof = zone_load_profiles[z]
        p_load_mw[:, idx] = p_peak[idx] * prof
        q_load_mvar[:, idx] = q_peak[idx] * prof

    # Candidate distributed PV buses spanning all 3 zones (14 representative sites)
    candidate_pv_buses_1idx = [7, 39, 49, 50, 12, 17, 21, 24, 27, 59, 61, 62, 64, 65]

    # Scenario A: Existing Baseline PV (~4.55 MW -> Clear Green / Yellow / Red stratification)
    base_pv_dict = {
        7: 0.35, 39: 0.30, 49: 0.50, 50: 0.50,             # Zone 1: 1.65 MW (Green)
        12: 0.25, 17: 0.25, 21: 0.30, 24: 0.20, 27: 0.20,  # Zone 2: 1.20 MW (Yellow)
        59: 0.25, 61: 0.45, 62: 0.30, 64: 0.35, 65: 0.35,  # Zone 3: 1.70 MW (Red)
    }
    base_pv_mw = np.zeros(N, dtype=float)
    for b1, cap in base_pv_dict.items():
        base_pv_mw[model.bus_to_idx[b1 - 1]] = cap

    # Scenario B: Expanded Target PV Applications (8.20 MW across 3 zones)
    target_pv_dict = {
        7: 0.60, 39: 0.50, 49: 0.80, 50: 0.80,             # Zone 1: 2.70 MW
        12: 0.50, 17: 0.55, 21: 0.60, 24: 0.45, 27: 0.40,  # Zone 2: 2.50 MW
        59: 0.45, 61: 0.75, 62: 0.55, 64: 0.65, 65: 0.60,  # Zone 3: 3.00 MW
    }
    target_pv_mw = np.zeros(N, dtype=float)
    for b1, cap in target_pv_dict.items():
        target_pv_mw[model.bus_to_idx[b1 - 1]] = cap

    return TestbedBundle(
        net=net,
        model=model,
        v0_pu=v0_pu,
        season_names=season_names,
        season_names_cn=season_names_cn,
        day_weights=day_weights,
        p_load_mw=p_load_mw,
        q_load_mvar=q_load_mvar,
        pv_profile_pu=pv_profile_pu,
        zone_idx_map=zone_idx_map,
        zone_branch_map=zone_branch_map,
        candidate_pv_buses_1idx=candidate_pv_buses_1idx,
        base_pv_mw=base_pv_mw,
        target_pv_mw=target_pv_mw,
    )
