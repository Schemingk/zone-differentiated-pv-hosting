"""
IEEE 33-Bus Three-Zone Multi-Season Distribution Network Testbed & 115-Bus Scalability Feeder.

Standard benchmark: Baran & Wu (1989) IEEE 33-bus radial distribution network (12.66 kV)
from pandapower.networks.case33bw(), augmented with:
  - Realistic engineering conductor thermal ratings (LGJ-150 trunk / LGJ-95 sub-trunk / LGJ-50 lateral)
  - 6.3 MVA substation transformer with DL/T 2041-2025 80% reverse power limit
  - Three physically distinct zones:
      * Zone 1 (Green, Upstream Industrial/High-Load): Buses 2-5, 19-25 (1-indexed)
      * Zone 2 (Yellow, Midstream Commercial/Mixed):   Buses 6-11, 26-33 (1-indexed)
      * Zone 3 (Red, Downstream Rural/Residential):    Buses 12-18 (1-indexed)
  - Five representative 24-hour operating days (T = 120 hours, summing to 365 days):
      * 4 seasonal typical-weather days (Spring 88d, Summer 90d, Autumn 89d, Winter 88d)
      * 1 extreme clear-sky high-PV / light-load security day (10d/yr, peak PV = 0.92 p.u.)
    Yielding realistic ~1,300 h/yr annual PV equivalent full-load hours (central/eastern China)
    while strictly enforcing worst-case clear-sky overvoltage & reverse thermal constraints.
"""

import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandapower as pp
import pandapower.networks as pn

from fast_hc import RadialDistFlowModel, build_radial_distflow


ZONE_BUSES_1IDX: Dict[str, List[int]] = {
    "Zone1": [2, 3, 4, 5, 19, 20, 21, 22, 23, 24, 25],
    "Zone2": [6, 7, 8, 9, 10, 11, 26, 27, 28, 29, 30, 31, 32, 33],
    "Zone3": [12, 13, 14, 15, 16, 17, 18],
}

ZONE_LABELS_CN: Dict[str, str] = {
    "Zone1": "Zone 1 (Upstream Industrial High-Load)",
    "Zone2": "Zone 2 (Midstream Commercial/Mixed)",
    "Zone3": "Zone 3 (Downstream Rural Light-Load)",
}

ZONE_LABELS_EN: Dict[str, str] = {
    "Zone1": "Zone 1 (Upstream Industrial)",
    "Zone2": "Zone 2 (Midstream Mixed)",
    "Zone3": "Zone 3 (Downstream Rural)",
}


@dataclass
class TestbedBundle:
    net: pp.pandapowerNet
    model: RadialDistFlowModel
    v0_pu: float
    season_names: List[str]
    season_names_cn: List[str]
    day_weights: np.ndarray        # (5,) = [88, 90, 89, 88, 10], sum = 365
    p_load_mw: np.ndarray          # (120, N) positive = load consumption
    q_load_mvar: np.ndarray        # (120, N) positive = inductive load
    pv_profile_pu: np.ndarray      # (120,) normalized PV generation [0, 1]
    zone_idx_map: Dict[str, np.ndarray]
    zone_branch_map: Dict[str, np.ndarray]
    candidate_pv_buses_1idx: List[int]
    base_pv_mw: np.ndarray         # (N,) existing baseline PV -> clear Green/Yellow/Red grading
    target_pv_mw: np.ndarray       # (N,) expanded target PV applications across all 3 zones


def create_modified_ieee33(v0_pu: float = 1.02) -> Tuple[pp.pandapowerNet, RadialDistFlowModel]:
    """Build standard IEEE 33-bus network with realistic engineering thermal ratings."""
    net = pn.case33bw()
    net.ext_grid.loc[0, "vm_pu"] = v0_pu

    # Realistic 10/12.66 kV conductor ratings (LGJ-150 / LGJ-95 / LGJ-50)
    for idx, row in net.line.iterrows():
        if not row["in_service"]:
            continue
        tb = int(row["to_bus"]) + 1
        if tb in (2, 3, 4, 5, 6):
            net.line.loc[idx, "max_i_ka"] = 0.35
        elif tb in (7, 8, 9, 10, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30):
            net.line.loc[idx, "max_i_ka"] = 0.22
        else:
            net.line.loc[idx, "max_i_ka"] = 0.14

    model = build_radial_distflow(net, sub_s_max_mva=6.3, sub_rev_ratio=0.80, s_base_mva=1.0)
    return net, model


def create_scalability_radial_network(v0_pu: float = 1.02) -> Tuple[pp.pandapowerNet, RadialDistFlowModel]:
    """
    Create a 115-bus radial distribution scalability feeder derived from pandapower's
    official Kerber Dorfnetz benchmark (LV subtree below the MV/LV substation busbar).
    """
    kn = pn.create_kerber_dorfnetz()
    # Identify the LV busbar (to_bus of the single transformer) and keep the pure radial line network
    lv_slack = int(kn.trafo["lv_bus"].iloc[0])
    hv_bus = int(kn.trafo["hv_bus"].iloc[0])

    net = pp.create_empty_network(sn_mva=1.0)
    bus_map: Dict[int, int] = {}
    # Create slack first as bus 0
    vn_kv = float(kn.bus.loc[lv_slack, "vn_kv"])
    bus_map[lv_slack] = pp.create_bus(net, vn_kv=vn_kv, name="LV_Slack")
    pp.create_ext_grid(net, bus=bus_map[lv_slack], vm_pu=v0_pu)

    for b in kn.bus.index:
        if b in (lv_slack, hv_bus):
            continue
        bus_map[b] = pp.create_bus(net, vn_kv=float(kn.bus.loc[b, "vn_kv"]))

    for _, row in kn.line.iterrows():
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

    for _, row in kn.load.iterrows():
        b = int(row["bus"])
        if b in bus_map:
            pp.create_load(net, bus=bus_map[b], p_mw=float(row["p_mw"]), q_mvar=float(row["q_mvar"]))

    model = build_radial_distflow(net, sub_s_max_mva=0.63, sub_rev_ratio=0.80, s_base_mva=1.0)
    return net, model


def build_five_day_profiles() -> Tuple[List[str], List[str], np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Build 5 representative 24-hour operating days (T = 120 hours, 365 days/year):
      0: Spring typical (88 d)
      1: Summer typical (90 d)
      2: Autumn typical (89 d)
      3: Winter typical (88 d)
      4: Extreme clear-sky peak-PV / light-load security day (10 d)
    Calibrated to ~1,300 h/yr PV EFLH (central/eastern China) with 0.92 p.u. extreme peak.
    """
    season_names = ["Spring", "Summer", "Autumn", "Winter", "SunnyPeak"]
    season_names_cn = ["Spring", "Summer", "Autumn", "Winter", "SunnyPeak"]
    day_weights = np.array([70.0, 65.0, 85.0, 85.0, 60.0])  # Sum = 365 days (60 clear-sky peak days/yr)

    hours = np.arange(24, dtype=float)
    pv_specs = [
        (0.48, 6.0, 18.5),  # Spring typical
        (0.56, 5.5, 19.0),  # Summer typical
        (0.44, 6.2, 18.0),  # Autumn typical
        (0.34, 7.0, 17.0),  # Winter typical
        (0.90, 5.5, 19.0),  # Clear-sky sunny peak days (60 d/yr -> drives security & curtailment)
    ]
    pv_days = []
    for peak, sr, ss in pv_specs:
        g = np.zeros(24, dtype=float)
        mask = (hours >= sr) & (hours <= ss)
        phase = np.pi * (hours[mask] - sr) / (ss - sr)
        g[mask] = peak * (np.sin(phase) ** 1.45)
        pv_days.append(g)
    pv_profile_pu = np.concatenate(pv_days)

    # Differentiated diurnal load profiles (per-unit of bus peak load)
    ind_24 = np.array([
        0.52, 0.50, 0.48, 0.48, 0.50, 0.54, 0.62, 0.74,
        0.88, 0.96, 1.00, 0.98, 0.92, 0.94, 0.98, 0.96,
        0.90, 0.82, 0.74, 0.68, 0.64, 0.60, 0.56, 0.54,
    ])
    mix_24 = np.array([
        0.46, 0.42, 0.40, 0.39, 0.41, 0.45, 0.52, 0.64,
        0.76, 0.84, 0.86, 0.80, 0.72, 0.74, 0.80, 0.84,
        0.88, 0.94, 1.00, 0.98, 0.92, 0.82, 0.68, 0.54,
    ])
    res_24 = np.array([
        0.38, 0.34, 0.32, 0.31, 0.32, 0.36, 0.48, 0.58,
        0.52, 0.44, 0.38, 0.34, 0.32, 0.33, 0.36, 0.42,
        0.54, 0.76, 0.96, 1.00, 0.94, 0.82, 0.64, 0.48,
    ])

    # Seasonal load multipliers (Day 4 = clear-sky spring/holiday light-load peak-PV day)
    season_load_mult = {
        "Zone1": [0.92, 1.00, 0.94, 0.90, 0.82],
        "Zone2": [0.86, 1.00, 0.90, 0.92, 0.76],
        "Zone3": [0.80, 0.94, 0.82, 0.96, 0.68],
    }
    base_curves = {"Zone1": ind_24, "Zone2": mix_24, "Zone3": res_24}
    zone_load_profiles: Dict[str, np.ndarray] = {}
    for z in ("Zone1", "Zone2", "Zone3"):
        zone_load_profiles[z] = np.concatenate([m * base_curves[z] for m in season_load_mult[z]])

    return season_names, season_names_cn, day_weights, pv_profile_pu, zone_load_profiles


def make_ac_pf_runner(net: pp.pandapowerNet, model: RadialDistFlowModel):
    """Create a reusable exact nonlinear Newton-Raphson AC power flow runner."""
    work_net = copy.deepcopy(net)
    work_net.load.drop(work_net.load.index, inplace=True)
    work_net.sgen.drop(work_net.sgen.index, inplace=True)
    for b in model.bus_order:
        pp.create_load(work_net, bus=b, p_mw=0.0, q_mvar=0.0)

    bus_order_arr = np.array(model.bus_order, dtype=int)
    line_idx_arr = model.line_indices

    def run_ac_pf(p_inj_mw: np.ndarray, q_inj_mvar: np.ndarray) -> Dict[str, np.ndarray]:
        work_net.load["p_mw"] = -np.asarray(p_inj_mw, dtype=float)
        work_net.load["q_mvar"] = -np.asarray(q_inj_mvar, dtype=float)
        pp.runpp(work_net, algorithm="nr", numba=False, calculate_voltage_angles=True, enforce_q_lims=False)
        vm_pu = work_net.res_bus.loc[bus_order_arr, "vm_pu"].to_numpy(dtype=float)
        loading_pct = work_net.res_line.loc[line_idx_arr, "loading_percent"].to_numpy(dtype=float)
        loss_mw = float(work_net.res_line.loc[line_idx_arr, "pl_mw"].sum())
        sub_p_mw = float(work_net.res_ext_grid.loc[0, "p_mw"])
        return {
            "vm_pu": vm_pu,
            "loading_pct": loading_pct,
            "loss_mw": loss_mw,
            "sub_p_mw": sub_p_mw,
        }

    return run_ac_pf


def build_ieee33_testbed(v0_pu: float = 1.02) -> TestbedBundle:
    """Assemble the complete IEEE 33-bus 3-zone 5-representative-day benchmark."""
    net, model = create_modified_ieee33(v0_pu=v0_pu)
    season_names, season_names_cn, day_weights, pv_profile_pu, zone_load_profiles = build_five_day_profiles()

    T = len(pv_profile_pu)  # 120
    N = model.n_non_slack   # 32

    bus_zone: Dict[int, str] = {}
    zone_idx_map: Dict[str, np.ndarray] = {}
    zone_branch_map: Dict[str, np.ndarray] = {}
    for z, buses_1idx in ZONE_BUSES_1IDX.items():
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

    candidate_pv_buses_1idx = [4, 21, 24, 25, 8, 10, 29, 31, 32, 14, 16, 17, 18]

    # Scenario A (Baseline / Current-state PV = 4.95 MW -> Green / Yellow / Red!)
    base_pv_dict = {
        4: 0.35, 21: 0.25, 24: 0.45, 25: 0.45,          # Zone 1: 1.50 MW (Green)
        8: 0.35, 10: 0.40, 29: 0.40, 31: 0.40, 32: 0.45, # Zone 2: 2.00 MW (Yellow)
        14: 0.30, 16: 0.35, 17: 0.40, 18: 0.40,          # Zone 3: 1.45 MW (Red)
    }
    base_pv_mw = np.zeros(N, dtype=float)
    for b1, cap in base_pv_dict.items():
        base_pv_mw[model.bus_to_idx[b1 - 1]] = cap

    # Scenario B (Expanded Target PV Applications = 8.40 MW across all 3 zones)
    #   Zone 1 (Green):  2.60 MW (Industrial rooftops -> 100% rigid connection!)
    #   Zone 2 (Yellow): 3.40 MW (Commercial/mixed rooftops -> needs Flexible DOE!)
    #   Zone 3 (Red):    2.40 MW (Rural rooftops -> needs PV-BESS-Flex co-optimization!)
    target_pv_dict = {
        4: 0.60, 21: 0.50, 24: 0.75, 25: 0.75,          # Zone 1: 2.60 MW
        8: 0.60, 10: 0.70, 29: 0.70, 31: 0.70, 32: 0.70, # Zone 2: 3.40 MW
        14: 0.50, 16: 0.60, 17: 0.65, 18: 0.65,          # Zone 3: 2.40 MW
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
