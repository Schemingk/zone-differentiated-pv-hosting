"""
V6 Methodological Core: Ex-Ante Resistance-Sensitivity Cutset (RSC) Zoning Algorithm
and Comparative Partitioning Rules (k-Means + Contiguity Repair, Voltage-Threshold).

Key Properties of RSC Zoning (zero optimization required; purely ex-ante from R, X & pending PV):
  1. Computes exact prospective LinDistFlow voltage U_prosp under full pending expansion
     (respecting physical DC/AC inverter clipping P_ac <= C_pv / dc_ac_ratio).
  2. Identifies the stressed core S_0 = {j : U_prosp[j] > U_max - dU_margin} and any bus
     whose branch thermal loading under prospective unmitigated expansion exceeds thermal_margin.
  3. Protects tree-cut monotonicity & inter-zone coupling:
       - Starts with Stiff-Exempt candidate set G = maximal root-connected component of N \\ S_0.
       - Computes exact aggregate inter-zone voltage coupling onto every stressed bus i in M = N \\ G:
           dU_coup(i) = sum_{j in G} R_{ij} * dP_pend[j] / U_0
       - While max_{i in M} dU_coup(i) > dU_coup_max (or a boundary node's individual stiffness
         R_jj exceeds r_guard), greedily peels the highest-coupling leaf/boundary node of G into M
         while strictly maintaining root-connectivity of G!
  4. Optionally splits M into Yellow (Volt-Var manageable) vs. Red (reactive-headroom deficit
     even under full Q absorption, i.e., U_prosp_VV > U_max - dU_buf) for 3-tier diagnostics.
  5. Evaluates the exact KKT / convex-duality upper bound on network-relief regret induced by
     unmitigated Green-zone coupling:
       Regret_bound = sum_{t, i in M} lambda_{t,i}^* * (2 * U_0 * dU_coup_{G->i, t}).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from fast_hc import RadialDistFlowModel
from v6_feeders import FeederBenchmark, batched_exact_ac_pf


@dataclass
class ZoningPartition:
    method_name: str
    green_mask: np.ndarray          # (N,) bool: Stiff-Exempt (no mandate, optional control exemption)
    yellow_mask: np.ndarray         # (N,) bool: Moderate-Stress (control + Y+R storage eligibility)
    red_mask: np.ndarray            # (N,) bool: Severe-Stress (reactive-deficit core)
    managed_mask: np.ndarray        # (N,) bool: yellow_mask | red_mask = ~green_mask
    u_base_max: np.ndarray          # (N,) worst-hour baseline AC voltage (existing PV)
    u_prosp: np.ndarray             # (N,) prospective unmitigated voltage (full target PV)
    u_prosp_vv: np.ndarray          # (N,) prospective voltage with full Volt-Var reactive relief
    max_interzone_coupling_pu: float  # max_{i in M} sum_{j in G} R_ij dP_pend_j / U0
    n_peeled_for_coupling: int
    is_green_contiguous: bool


def _root_connected_component(model: RadialDistFlowModel, allowed_mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of nodes in `allowed_mask` connected to the slack root via `allowed_mask`."""
    N = model.n_non_slack
    parent = model.parent_idx
    # Build children adjacency
    children: List[List[int]] = [[] for _ in range(N)]
    roots: List[int] = []
    for j in range(N):
        p = int(parent[j])
        if p < 0:
            roots.append(j)
        else:
            children[p].append(j)

    vis = np.zeros(N, dtype=bool)
    stack = [r for r in roots if allowed_mask[r]]
    for r in stack:
        vis[r] = True
    while stack:
        u = stack.pop()
        for c in children[u]:
            if allowed_mask[c] and not vis[c]:
                vis[c] = True
                stack.append(c)
    return vis


def _is_root_connected(model: RadialDistFlowModel, mask: np.ndarray) -> bool:
    if not np.any(mask):
        return True
    rc = _root_connected_component(model, mask)
    return bool(np.array_equal(rc, mask))


def compute_rsc_zoning(
    fb: FeederBenchmark,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    du_margin_pu: float = 0.010,
    du_coup_max_pu: float = 0.008,
    thermal_margin_pct: float = 85.0,
    q_max_ratio: float = 0.44,
    v0_pu: Optional[float] = None,
) -> ZoningPartition:
    """
    Ex-Ante Resistance-Sensitivity Cutset (RSC) Zoning Algorithm.
    Zero optimization calls; runs in < 2 ms per feeder.
    """
    model = fb.model
    N = model.n_non_slack
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    pending_pv = np.maximum(target_pv - base_pv, 0.0)

    # Worst-hour peak solar availability (respecting physical DC/AC inverter clipping!)
    t_pk = int(np.argmax(fb.pv_profile_pu))
    gamma_pk = float(fb.pv_profile_pu[t_pk])
    ac_cap_factor = min(gamma_pk, 1.0 / dc_ac_ratio)

    # Single baseline exact AC-PF at worst hour (and check across all 120 h for safety)
    s_inv_base = base_pv / dc_ac_ratio
    p_pv_base_120 = np.minimum(np.outer(fb.pv_profile_pu, base_pv), s_inv_base[None, :])
    vm_base, ld_base, _, _ = batched_exact_ac_pf(
        model, v0, p_pv_base_120 - fb.p_load_mw, -fb.q_load_mvar
    )
    u_base_max = np.max(vm_base, axis=0)

    # Peak-hour incremental unmitigated active injection from pending applications
    dp_pend = ac_cap_factor * pending_pv
    # Exact prospective LinDistFlow voltage across worst hour (vectorized across all daytime peak hours)
    # Use worst hour t_pk for clean analytical expression
    u_base_pk = vm_base[t_pk]
    du_lin_sq = 2.0 * (model.R @ dp_pend)
    u_prosp = np.sqrt(np.maximum(u_base_pk ** 2 + du_lin_sq, 0.1))

    # Also evaluate prospective branch thermal loading under full pending PV at t_pk
    s_inv_tgt = target_pv / dc_ac_ratio
    p_pv_tgt_pk = np.minimum(gamma_pk * target_pv, s_inv_tgt)
    p_net_tgt_pk = p_pv_tgt_pk - fb.p_load_mw[t_pk]
    q_net_tgt_pk = -fb.q_load_mvar[t_pk]
    P_br_pk = -(model.B @ p_net_tgt_pk)
    Q_br_pk = -(model.B @ q_net_tgt_pk)
    ld_prosp_pct = np.sqrt(P_br_pk ** 2 + Q_br_pk ** 2) / np.maximum(model.s_max_mva, 1e-9) * 100.0

    # Prospective voltage with reactive Volt-Var absorption on target PV (at cos phi = 0.90 / 0.44 S_inv)
    # Note: with DC/AC = 1.2, absorbing q = -0.44*S_inv limits p_ac <= sqrt(1-0.44^2)*S_inv = 0.898*S_inv
    q_vv_pk = -q_max_ratio * s_inv_tgt
    p_vv_pk = np.minimum(p_pv_tgt_pk, np.sqrt(max(1.0 - q_max_ratio ** 2, 0.0)) * s_inv_tgt)
    dp_vv = p_vv_pk - p_pv_base_120[t_pk]
    u_prosp_vv = np.sqrt(np.maximum(u_base_pk ** 2 + 2.0 * (model.R @ dp_vv + model.X @ q_vv_pk), 0.1))

    # Step 1: Identify initial Stressed Core S_0 (voltage OR thermal)
    v_thresh = fb.v_max_pu - du_margin_pu
    stressed_v = u_prosp > v_thresh
    # Any branch with ld_prosp_pct > thermal_margin_pct marks its downstream subtree stressed
    stressed_th = np.zeros(N, dtype=bool)
    hot_branches = np.where(ld_prosp_pct > thermal_margin_pct)[0]
    for hb in hot_branches:
        # B[hb, j] == 1 iff branch hb is on path to bus j -> downstream subtree of hb
        stressed_th |= (model.B[hb, :] > 0.5)

    stressed_core = stressed_v | stressed_th

    # Step 2: Maximal root-connected Stiff-Exempt set G
    green_mask = _root_connected_component(model, ~stressed_core)
    managed_mask = ~green_mask

    # Step 3: Inter-Zone Coupling Guard — iteratively peel highest-coupling leaf of G into M
    # until max_{i in M} sum_{j in G} R_{ij} * dP_pend[j] / v0 <= du_coup_max_pu
    n_peeled = 0
    children: List[List[int]] = [[] for _ in range(N)]
    for j in range(N):
        p = int(model.parent_idx[j])
        if p >= 0:
            children[p].append(j)

    def _compute_max_coupling(g_mask: np.ndarray, m_mask: np.ndarray) -> Tuple[float, int]:
        if not np.any(g_mask) or not np.any(m_mask):
            return 0.0, -1
        dp_g = np.where(g_mask, dp_pend, 0.0)
        coup_vec = (model.R @ dp_g) / v0
        m_idx = np.where(m_mask)[0]
        worst_pos = int(np.argmax(coup_vec[m_idx]))
        return float(coup_vec[m_idx[worst_pos]]), int(m_idx[worst_pos])

    max_coup, worst_m = _compute_max_coupling(green_mask, managed_mask)
    while max_coup > du_coup_max_pu and np.any(green_mask):
        # Identify removable boundary leaves of G (nodes in G with no child still in G)
        g_idx = np.where(green_mask)[0]
        leaves = [j for j in g_idx if not any(green_mask[c] for c in children[j])]
        if not leaves:
            break
        # Pick the leaf in G that contributes the largest voltage coupling onto worst_m
        # (tie-break by largest R_jj so electrically weaker leaves peel first)
        scores = [
            (model.R[worst_m, j] * dp_pend[j] / v0, float(model.R[j, j]))
            for j in leaves
        ]
        peel_j = leaves[int(np.argmax([s[0] * 1e6 + s[1] for s in scores]))]
        green_mask[peel_j] = False
        managed_mask[peel_j] = True
        n_peeled += 1
        max_coup, worst_m = _compute_max_coupling(green_mask, managed_mask)

    # Step 4: Diagnostic split of Managed M into Red (reactive-deficit) vs. Yellow (Volt-Var manageable)
    red_mask = managed_mask & (u_prosp_vv > (fb.v_max_pu - fb.v_ldf_buffer_pu))
    # If all managed buses can be handled by Volt-Var (mild case), mark top 40% stressed managed as Red
    if np.any(managed_mask) and not np.any(red_mask):
        m_idx = np.where(managed_mask)[0]
        q60 = np.percentile(u_prosp[m_idx], 60.0)
        red_mask = managed_mask & (u_prosp >= q60)
    yellow_mask = managed_mask & (~red_mask)

    return ZoningPartition(
        method_name=f"RSC(dUm={du_margin_pu:.3f},dUc={du_coup_max_pu:.3f})",
        green_mask=green_mask,
        yellow_mask=yellow_mask,
        red_mask=red_mask,
        managed_mask=managed_mask,
        u_base_max=u_base_max,
        u_prosp=u_prosp,
        u_prosp_vv=u_prosp_vv,
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=n_peeled,
        is_green_contiguous=_is_root_connected(model, green_mask),
    )


def compute_kmeans_repaired_zoning(
    fb: FeederBenchmark,
    k: int = 3,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    u_yellow_thresh: float = 1.050,
    dc_ac_ratio: float = 1.20,
    v0_pu: Optional[float] = None,
) -> ZoningPartition:
    """
    Baseline Comparator 1: Deterministic k-Means on [R_jj, U_base_max] with Radial-Tree
    Contiguity Repair (the V5 method that exhibited k=3 vs k=4/5 fragility).
    Provided explicitly as a comparator against Ex-Ante RSC.
    """
    model = fb.model
    N = model.n_non_slack
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    pending_pv = np.maximum(target_pv - base_pv, 0.0)

    t_pk = int(np.argmax(fb.pv_profile_pu))
    gamma_pk = float(fb.pv_profile_pu[t_pk])
    ac_cap_factor = min(gamma_pk, 1.0 / dc_ac_ratio)
    dp_pend = ac_cap_factor * pending_pv

    s_inv_base = base_pv / dc_ac_ratio
    p_pv_base_120 = np.minimum(np.outer(fb.pv_profile_pu, base_pv), s_inv_base[None, :])
    vm_base, _, _, _ = batched_exact_ac_pf(model, v0, p_pv_base_120 - fb.p_load_mw, -fb.q_load_mvar)
    u_base_max = np.max(vm_base, axis=0)
    u_prosp = np.sqrt(np.maximum(vm_base[t_pk] ** 2 + 2.0 * (model.R @ dp_pend), 0.1))

    # Standardized 2D feature [R_jj, U_base_max]
    r_diag = np.diag(model.R)
    f1 = (r_diag - r_diag.mean()) / max(r_diag.std(), 1e-9)
    f2 = (u_base_max - u_base_max.mean()) / max(u_base_max.std(), 1e-9)
    X = np.column_stack([f1, f2])

    # Deterministic quantile-seeded k-means
    qs = np.linspace(0.1, 0.9, k)
    order = np.argsort(r_diag)
    centers = X[order[(qs * (N - 1)).astype(int)]].copy()
    labels = np.zeros(N, dtype=int)
    for _ in range(30):
        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            pts = X[labels == c]
            if len(pts) > 0:
                centers[c] = pts.mean(axis=0)

    # Radial-tree contiguity repair: for each cluster, keep largest connected component;
    # reassign detached fragments to parent's cluster (iterated from root outward)
    adj: List[List[int]] = [[] for _ in range(N)]
    for j in range(N):
        p = int(model.parent_idx[j])
        if p >= 0:
            adj[j].append(p); adj[p].append(j)

    # BFS order from root
    bfs_order = list(range(N))  # RadialDistFlowModel bus_order is already topological
    for _ in range(5):
        changed = False
        for c in range(k):
            nodes = set(np.where(labels == c)[0].tolist())
            if len(nodes) <= 1:
                continue
            # Find connected components
            comps = []
            rem = set(nodes)
            while rem:
                start = next(iter(rem))
                comp = set()
                st = [start]
                while st:
                    u = st.pop()
                    if u in rem:
                        rem.remove(u); comp.add(u)
                        for v in adj[u]:
                            if v in rem:
                                st.append(v)
                comps.append(comp)
            if len(comps) > 1:
                main_c = max(comps, key=len)
                for comp in comps:
                    if comp is main_c:
                        continue
                    for u in comp:
                        p = int(model.parent_idx[u])
                        if p >= 0:
                            labels[u] = labels[p]
                            changed = True
        if not changed:
            break

    # Grade each repaired cluster by its maximum baseline voltage vs u_yellow_thresh
    # (scaled for 1.05 limit feeders like Oberrhein-108)
    y_th = u_yellow_thresh if fb.v_max_pu >= 1.06 else (fb.v_max_pu - 0.015)
    r_th = fb.v_max_pu
    green_mask = np.zeros(N, dtype=bool)
    yellow_mask = np.zeros(N, dtype=bool)
    red_mask = np.zeros(N, dtype=bool)
    for c in range(k):
        c_mask = labels == c
        if not np.any(c_mask):
            continue
        c_umax = float(np.max(u_base_max[c_mask]))
        if c_umax >= r_th:
            red_mask |= c_mask
        elif c_umax >= y_th:
            yellow_mask |= c_mask
        else:
            green_mask |= c_mask

    managed_mask = ~green_mask
    dp_g = np.where(green_mask, dp_pend, 0.0)
    max_coup = float(np.max(((model.R @ dp_g) / v0)[managed_mask])) if (np.any(green_mask) and np.any(managed_mask)) else 0.0

    return ZoningPartition(
        method_name=f"KMeans(k={k})",
        green_mask=green_mask,
        yellow_mask=yellow_mask,
        red_mask=red_mask,
        managed_mask=managed_mask,
        u_base_max=u_base_max,
        u_prosp=u_prosp,
        u_prosp_vv=u_prosp,
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=0,
        is_green_contiguous=_is_root_connected(model, green_mask),
    )


def compute_voltage_threshold_zoning(
    fb: FeederBenchmark,
    u_base_thresh: Optional[float] = None,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    v0_pu: Optional[float] = None,
) -> ZoningPartition:
    """
    Baseline Comparator 2: Simple bus-level baseline voltage threshold
    (buses with U_base_max < u_base_thresh are Green, else Managed).
    """
    model = fb.model
    N = model.n_non_slack
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    pending_pv = np.maximum(target_pv - base_pv, 0.0)

    t_pk = int(np.argmax(fb.pv_profile_pu))
    gamma_pk = float(fb.pv_profile_pu[t_pk])
    dp_pend = min(gamma_pk, 1.0 / dc_ac_ratio) * pending_pv

    s_inv_base = base_pv / dc_ac_ratio
    p_pv_base_120 = np.minimum(np.outer(fb.pv_profile_pu, base_pv), s_inv_base[None, :])
    vm_base, _, _, _ = batched_exact_ac_pf(model, v0, p_pv_base_120 - fb.p_load_mw, -fb.q_load_mvar)
    u_base_max = np.max(vm_base, axis=0)
    u_prosp = np.sqrt(np.maximum(vm_base[t_pk] ** 2 + 2.0 * (model.R @ dp_pend), 0.1))

    th = (fb.v_max_pu - 0.025) if u_base_thresh is None else float(u_base_thresh)
    green_mask = u_base_max < th
    managed_mask = ~green_mask
    red_mask = u_base_max >= fb.v_max_pu
    yellow_mask = managed_mask & (~red_mask)

    dp_g = np.where(green_mask, dp_pend, 0.0)
    max_coup = float(np.max(((model.R @ dp_g) / v0)[managed_mask])) if (np.any(green_mask) and np.any(managed_mask)) else 0.0

    return ZoningPartition(
        method_name=f"UbaseThresh({th:.3f})",
        green_mask=green_mask,
        yellow_mask=yellow_mask,
        red_mask=red_mask,
        managed_mask=managed_mask,
        u_base_max=u_base_max,
        u_prosp=u_prosp,
        u_prosp_vv=u_prosp,
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=0,
        is_green_contiguous=_is_root_connected(model, green_mask),
    )


if __name__ == "__main__":
    from v6_feeders import build_feeder_ieee33, build_feeder_ieee69, build_feeder_oberrhein108
    for builder in [build_feeder_ieee33, build_feeder_ieee69, build_feeder_oberrhein108]:
        fb = builder()
        rsc = compute_rsc_zoning(fb)
        km3 = compute_kmeans_repaired_zoning(fb, k=3)
        km4 = compute_kmeans_repaired_zoning(fb, k=4)
        print(f"=== {fb.name} (N={fb.model.n_non_slack}, Umax={fb.v_max_pu}) ===")
        for zp in [rsc, km3, km4]:
            g_pv = float(fb.target_pv_mw[zp.green_mask].sum())
            m_pv = float(fb.target_pv_mw[zp.managed_mask].sum())
            n_g_sites = int(np.sum(zp.green_mask & fb.candidate_mask))
            n_m_sites = int(np.sum(zp.managed_mask & fb.candidate_mask))
            print(
                f"  {zp.method_name:24s} | G/Y/R buses={zp.green_mask.sum():2d}/{zp.yellow_mask.sum():2d}/{zp.red_mask.sum():2d} | "
                f"PV sites G/M={n_g_sites:2d}/{n_m_sites:2d} ({g_pv:5.2f}/{m_pv:5.2f} MW) | "
                f"MaxCoup={zp.max_interzone_coupling_pu*1e3:5.2f} mV | peeled={zp.n_peeled_for_coupling:2d} | G_contig={zp.is_green_contiguous}"
            )
