"""
V7 Ex-Ante Resistance-Sensitivity Cutset (RSC) Zoning, Queue-Aware & Network-Partitioning
Comparators, Exact Contiguous Oracle Enumeration, and Oberrhein Switching Reconfiguration.

Upgrades over V6:
  1. Clean binary zoning (Stiff-Exempt G vs. Managed M = N \\ G) without vestigial
     diagnostic tiers in the main algorithm; rigorously defines U_prosp_VV for Supplement S1.
  2. Extracts exact cutset boundary roots K = {k in M : p(k) in G} and subtree memberships
     T_k for Lemma 1 (Radial Cutset Uniformity) and Proposition 1 (Primal-Projection Upper Bound).
  3. Full peeling ablation toggle (`enable_peeling`) and parameter grid support
     (dU_m, dU_c, tau_th), logging exact thermal-screen triggers and full runtime breakdown.
  4. Fair SAME-INFORMATION (queue-aware U_prosp) comparators from power-system partitioning
     literature:
       - RSC (No-Peeling ablation)
       - Plain U_prosp Threshold (non-contiguous, no coupling guard)
       - Queue-Aware k-Means on [R_jj, U_prosp] with radial contiguity repair
       - Electrical-Distance Modularity Partitioning (Chai et al., IEEE TPWRS 2018) on U_prosp
       - Spectral Sensitivity Clustering (Sanchez-Garcia et al., IEEE TPWRS 2014) on U_prosp
       - Queue-Blind U_base Threshold (single reference separating queue info vs. algorithm)
  5. Exact exhaustive enumeration of ALL 174 distinct root-connected candidate partitions on IEEE-33.
  6. Authentic radial switching reconfiguration builder for pandapower `mv_oberrhein` Sub. 319.
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.networks as pn

from fast_hc import RadialDistFlowModel, build_radial_distflow
from network_model import build_five_day_profiles
from feeders import FeederBenchmark, batched_exact_ac_pf, build_feeder_oberrhein108


@dataclass
class ZoningPartitionV7:
    method_name: str
    green_mask: np.ndarray            # (N,) bool: Stiff-Exempt G
    managed_mask: np.ndarray          # (N,) bool: Managed M = ~G
    u_base_max: np.ndarray            # (N,) worst-hour baseline AC voltage
    u_prosp: np.ndarray               # (N,) prospective unmitigated voltage under pending queue
    u_prosp_vv: np.ndarray            # (N,) prospective voltage with full Q=-0.44*S_inv relief
    ld_prosp_pct: np.ndarray          # (N,) prospective branch loading (%)
    max_interzone_coupling_pu: float  # max_{i in M} sum_{j in G} R_ij dP_pend_j / U0
    n_peeled_for_coupling: int
    is_green_contiguous: bool
    n_thermal_branches: int
    n_thermal_buses: int
    cutset_roots: List[int]           # K = {k in M : p(k) in G or (p(k)<0 and k in M)}
    subtree_members: Dict[int, np.ndarray]  # k -> boolean mask of subtree T_k inside M
    zoning_only_ms: float
    ac_pf_plus_zoning_ms: float


def _build_children(model: RadialDistFlowModel) -> Tuple[List[int], List[List[int]]]:
    N = model.n_non_slack
    children: List[List[int]] = [[] for _ in range(N)]
    roots: List[int] = []
    for j in range(N):
        p = int(model.parent_idx[j])
        if p < 0:
            roots.append(j)
        else:
            children[p].append(j)
    return roots, children


def _root_connected_component(model: RadialDistFlowModel, allowed_mask: np.ndarray) -> np.ndarray:
    N = model.n_non_slack
    roots, children = _build_children(model)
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
    return bool(np.array_equal(_root_connected_component(model, mask), mask))


def _extract_cutset_subtrees(
    model: RadialDistFlowModel, green_mask: np.ndarray, managed_mask: np.ndarray
) -> Tuple[List[int], Dict[int, np.ndarray]]:
    """
    For any root-connected Green zone G and Managed zone M = N \\ G, extract:
      - cutset roots K = {k in M : p(k) in G or p(k) < 0}
      - subtree masks T_k (every descendant of k, which by root-connectivity of G lies in M)
    """
    N = model.n_non_slack
    _, children = _build_children(model)
    cutset_roots: List[int] = []
    for k in range(N):
        if not managed_mask[k]:
            continue
        p = int(model.parent_idx[k])
        if p < 0 or green_mask[p]:
            cutset_roots.append(k)
    subtrees: Dict[int, np.ndarray] = {}
    for k in cutset_roots:
        sub = np.zeros(N, dtype=bool)
        st = [k]
        while st:
            u = st.pop()
            if managed_mask[u] and not sub[u]:
                sub[u] = True
                for c in children[u]:
                    if managed_mask[c]:
                        st.append(c)
        subtrees[k] = sub
    return cutset_roots, subtrees


def _prospective_state(
    fb: FeederBenchmark,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    q_max_ratio: float = 0.44,
    v0_pu: Optional[float] = None,
) -> Dict:
    """Compute exact baseline AC-PF, prospective unmitigated voltage U_prosp, thermal loading, and U_prosp_VV."""
    t0 = time.perf_counter()
    model = fb.model
    v0 = fb.v0_pu if v0_pu is None else float(v0_pu)
    base_pv = fb.base_pv_mw if base_pv_mw is None else np.asarray(base_pv_mw, dtype=float)
    target_pv = fb.target_pv_mw if target_pv_mw is None else np.asarray(target_pv_mw, dtype=float)
    pending_pv = np.maximum(target_pv - base_pv, 0.0)

    t_pk = int(np.argmax(fb.pv_profile_pu))
    gamma_pk = float(fb.pv_profile_pu[t_pk])
    ac_cap_factor = min(gamma_pk, 1.0 / dc_ac_ratio)

    # Single peak-hour exact AC-PF (fast, ex-ante)
    s_inv_base = base_pv / dc_ac_ratio
    p_pv_base_pk = np.minimum(gamma_pk * base_pv, s_inv_base)
    vm_pk, _, _, _ = batched_exact_ac_pf(
        model, v0, p_pv_base_pk - fb.p_load_mw[t_pk], -fb.q_load_mvar[t_pk]
    )
    u_base_pk = vm_pk[0]
    t_ac = time.perf_counter()

    dp_pend = ac_cap_factor * pending_pv
    u_prosp = np.sqrt(np.maximum(u_base_pk ** 2 + 2.0 * (model.R @ dp_pend), 0.1))

    # Prospective branch thermal loading (%)
    s_inv_tgt = target_pv / dc_ac_ratio
    p_pv_tgt_pk = np.minimum(gamma_pk * target_pv, s_inv_tgt)
    p_net_tgt = p_pv_tgt_pk - fb.p_load_mw[t_pk]
    q_net_tgt = -fb.q_load_mvar[t_pk]
    P_br = -(model.B @ p_net_tgt)
    Q_br = -(model.B @ q_net_tgt)
    ld_prosp_pct = np.sqrt(P_br ** 2 + Q_br ** 2) / np.maximum(model.s_max_mva, 1e-9) * 100.0

    # Rigorously defined U_prosp_VV (full reactive absorption Q = -q_max_ratio * S_inv on target PV)
    q_vv_pk = -q_max_ratio * s_inv_tgt
    p_vv_pk = np.minimum(p_pv_tgt_pk, np.sqrt(max(1.0 - q_max_ratio ** 2, 0.0)) * s_inv_tgt)
    dp_vv = p_vv_pk - p_pv_base_pk
    u_prosp_vv = np.sqrt(np.maximum(u_base_pk ** 2 + 2.0 * (model.R @ dp_vv + model.X @ q_vv_pk), 0.1))

    return {
        "v0": v0,
        "u_base_pk": u_base_pk,
        "dp_pend": dp_pend,
        "u_prosp": u_prosp,
        "u_prosp_vv": u_prosp_vv,
        "ld_prosp_pct": ld_prosp_pct,
        "t0": t0,
        "t_ac": t_ac,
    }


def _max_interzone_coupling(
    model: RadialDistFlowModel, v0: float, dp_pend: np.ndarray, g_mask: np.ndarray, m_mask: np.ndarray
) -> Tuple[float, int]:
    if not np.any(g_mask) or not np.any(m_mask):
        return 0.0, -1
    dp_g = np.where(g_mask, dp_pend, 0.0)
    coup = (model.R @ dp_g) / v0
    m_idx = np.where(m_mask)[0]
    wpos = int(np.argmax(coup[m_idx]))
    return float(coup[m_idx[wpos]]), int(m_idx[wpos])


def compute_rsc_zoning_v7(
    fb: FeederBenchmark,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    du_margin_pu: float = 0.010,
    du_coup_max_pu: float = 0.004,
    thermal_margin_pct: float = 85.0,
    q_max_ratio: float = 0.44,
    v0_pu: Optional[float] = None,
    enable_peeling: bool = True,
) -> ZoningPartitionV7:
    """
    Ex-Ante Resistance-Sensitivity Cutset (RSC) Zoning (Binary Stiff-Exempt G vs. Managed M).
    """
    st = _prospective_state(fb, base_pv_mw, target_pv_mw, dc_ac_ratio, q_max_ratio, v0_pu)
    t_z0 = time.perf_counter()
    model = fb.model
    N = model.n_non_slack
    v0 = st["v0"]
    dp_pend = st["dp_pend"]
    u_prosp = st["u_prosp"]
    ld_prosp_pct = st["ld_prosp_pct"]

    # Step 1: Initial stressed core S_0 (prospective voltage OR prospective branch thermal)
    v_thresh = fb.v_max_pu - du_margin_pu
    stressed_v = u_prosp > v_thresh
    hot_branches = np.where(ld_prosp_pct > thermal_margin_pct)[0]
    stressed_th = np.zeros(N, dtype=bool)
    for hb in hot_branches:
        stressed_th |= (model.B[hb, :] > 0.5)
    stressed_core = stressed_v | stressed_th

    # Step 2: Maximal root-connected Stiff-Exempt set G
    green_mask = _root_connected_component(model, ~stressed_core)
    managed_mask = ~green_mask

    # Step 3: Greedy leaf peeling under inter-zone coupling cap (non-increasing per step, finite termination)
    n_peeled = 0
    _, children = _build_children(model)
    max_coup, worst_m = _max_interzone_coupling(model, v0, dp_pend, green_mask, managed_mask)

    if enable_peeling:
        while max_coup > du_coup_max_pu and np.any(green_mask):
            g_idx = np.where(green_mask)[0]
            leaves = [j for j in g_idx if not any(green_mask[c] for c in children[j])]
            if not leaves:
                break
            scores = [
                (model.R[worst_m, j] * dp_pend[j] / v0, float(model.R[j, j]))
                for j in leaves
            ]
            peel_j = leaves[int(np.argmax([s[0] * 1e6 + s[1] for s in scores]))]
            green_mask[peel_j] = False
            managed_mask[peel_j] = True
            n_peeled += 1
            max_coup, worst_m = _max_interzone_coupling(model, v0, dp_pend, green_mask, managed_mask)

    cutset_roots, subtrees = _extract_cutset_subtrees(model, green_mask, managed_mask)
    t_end = time.perf_counter()

    label = (
        f"RSC(dUm={du_margin_pu*1e3:.0f}mV,dUc={du_coup_max_pu*1e3:.0f}mV)"
        if enable_peeling
        else f"RSC-NoPeel(dUm={du_margin_pu*1e3:.0f}mV)"
    )
    return ZoningPartitionV7(
        method_name=label,
        green_mask=green_mask,
        managed_mask=managed_mask,
        u_base_max=st["u_base_pk"],
        u_prosp=u_prosp,
        u_prosp_vv=st["u_prosp_vv"],
        ld_prosp_pct=ld_prosp_pct,
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=n_peeled,
        is_green_contiguous=_is_root_connected(model, green_mask),
        n_thermal_branches=int(len(hot_branches)),
        n_thermal_buses=int(np.sum(stressed_th)),
        cutset_roots=cutset_roots,
        subtree_members=subtrees,
        zoning_only_ms=(t_end - t_z0) * 1e3,
        ac_pf_plus_zoning_ms=(t_end - st["t0"]) * 1e3,
    )


def _repair_radial_clusters(model: RadialDistFlowModel, labels: np.ndarray, k: int) -> np.ndarray:
    """Repair detached cluster fragments on a radial tree by merging non-dominant components into parent."""
    N = model.n_non_slack
    lab = labels.copy()
    adj: List[List[int]] = [[] for _ in range(N)]
    for j in range(N):
        p = int(model.parent_idx[j])
        if p >= 0:
            adj[j].append(p)
            adj[p].append(j)
    for _ in range(6):
        changed = False
        for c in range(k):
            nodes = set(np.where(lab == c)[0].tolist())
            if len(nodes) <= 1:
                continue
            comps = []
            rem = set(nodes)
            while rem:
                st_n = [next(iter(rem))]
                comp = set()
                while st_n:
                    u = st_n.pop()
                    if u in rem:
                        rem.remove(u)
                        comp.add(u)
                        for v in adj[u]:
                            if v in rem:
                                st_n.append(v)
                comps.append(comp)
            if len(comps) > 1:
                main_c = max(comps, key=len)
                for comp in comps:
                    if comp is main_c:
                        continue
                    for u in comp:
                        p = int(model.parent_idx[u])
                        if p >= 0:
                            lab[u] = lab[p]
                            changed = True
        if not changed:
            break
    return lab


def _grade_clusters_by_uprosp(
    fb: FeederBenchmark, labels: np.ndarray, u_prosp: np.ndarray, du_margin_pu: float = 0.010
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Queue-aware cluster grading (EXACT same threshold as RSC!):
    Any cluster whose worst prospective voltage stays <= U_max - dU_m is classified Green; else Managed.
    """
    N = fb.model.n_non_slack
    v_th = fb.v_max_pu - du_margin_pu
    green_mask = np.zeros(N, dtype=bool)
    for c in np.unique(labels):
        c_mask = labels == c
        if float(np.max(u_prosp[c_mask])) <= v_th:
            green_mask |= c_mask
    return green_mask, ~green_mask


def compute_uprosp_threshold_zoning(
    fb: FeederBenchmark,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    du_margin_pu: float = 0.010,
    v0_pu: Optional[float] = None,
) -> ZoningPartitionV7:
    """Queue-Aware Comparator 1: Plain bus-level U_prosp threshold (no contiguity, no peeling)."""
    st = _prospective_state(fb, base_pv_mw, target_pv_mw, dc_ac_ratio, v0_pu=v0_pu)
    t_z0 = time.perf_counter()
    green_mask = st["u_prosp"] <= (fb.v_max_pu - du_margin_pu)
    managed_mask = ~green_mask
    max_coup, _ = _max_interzone_coupling(fb.model, st["v0"], st["dp_pend"], green_mask, managed_mask)
    cutset_roots, subtrees = _extract_cutset_subtrees(fb.model, green_mask, managed_mask)
    t_end = time.perf_counter()
    return ZoningPartitionV7(
        method_name="Uprosp-Threshold",
        green_mask=green_mask,
        managed_mask=managed_mask,
        u_base_max=st["u_base_pk"],
        u_prosp=st["u_prosp"],
        u_prosp_vv=st["u_prosp_vv"],
        ld_prosp_pct=st["ld_prosp_pct"],
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=0,
        is_green_contiguous=_is_root_connected(fb.model, green_mask),
        n_thermal_branches=0,
        n_thermal_buses=0,
        cutset_roots=cutset_roots,
        subtree_members=subtrees,
        zoning_only_ms=(t_end - t_z0) * 1e3,
        ac_pf_plus_zoning_ms=(t_end - st["t0"]) * 1e3,
    )


def compute_kmeans_uprosp_zoning(
    fb: FeederBenchmark,
    k: int = 3,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    du_margin_pu: float = 0.010,
    v0_pu: Optional[float] = None,
) -> ZoningPartitionV7:
    """Queue-Aware Comparator 2: Deterministic k-Means on [R_jj, U_prosp] with contiguity repair."""
    st = _prospective_state(fb, base_pv_mw, target_pv_mw, dc_ac_ratio, v0_pu=v0_pu)
    t_z0 = time.perf_counter()
    model = fb.model
    N = model.n_non_slack
    r_diag = np.diag(model.R)
    u_prosp = st["u_prosp"]

    f1 = (r_diag - r_diag.mean()) / max(r_diag.std(), 1e-9)
    f2 = (u_prosp - u_prosp.mean()) / max(u_prosp.std(), 1e-9)
    X = np.column_stack([f1, f2])

    qs = np.linspace(0.1, 0.9, k)
    order = np.argsort(u_prosp)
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

    labels = _repair_radial_clusters(model, labels, k)
    green_mask, managed_mask = _grade_clusters_by_uprosp(fb, labels, u_prosp, du_margin_pu)
    max_coup, _ = _max_interzone_coupling(model, st["v0"], st["dp_pend"], green_mask, managed_mask)
    cutset_roots, subtrees = _extract_cutset_subtrees(model, green_mask, managed_mask)
    t_end = time.perf_counter()
    return ZoningPartitionV7(
        method_name=f"kMeans-Uprosp(k={k})",
        green_mask=green_mask,
        managed_mask=managed_mask,
        u_base_max=st["u_base_pk"],
        u_prosp=u_prosp,
        u_prosp_vv=st["u_prosp_vv"],
        ld_prosp_pct=st["ld_prosp_pct"],
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=0,
        is_green_contiguous=_is_root_connected(model, green_mask),
        n_thermal_branches=0,
        n_thermal_buses=0,
        cutset_roots=cutset_roots,
        subtree_members=subtrees,
        zoning_only_ms=(t_end - t_z0) * 1e3,
        ac_pf_plus_zoning_ms=(t_end - st["t0"]) * 1e3,
    )


def compute_modularity_uprosp_zoning(
    fb: FeederBenchmark,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    du_margin_pu: float = 0.010,
    v0_pu: Optional[float] = None,
) -> ZoningPartitionV7:
    """
    Queue-Aware Comparator 3: Electrical-Distance Community Detection / Modularity Partitioning
    (Chai et al., IEEE TPWRS 2018; Cotilla-Sanchez et al., IEEE TPWRS 2013) graded by U_prosp.
    Builds electrical-distance weighted radial graph (edge weight w_e = exp(-r_e / r_med))
    and applies Newman-Clauset-Moore greedy modularity community detection, then grades each
    electrical community against the same prospective threshold U_max - dU_m.
    """
    st = _prospective_state(fb, base_pv_mw, target_pv_mw, dc_ac_ratio, v0_pu=v0_pu)
    t_z0 = time.perf_counter()
    model = fb.model
    N = model.n_non_slack
    r_med = float(np.median(model.r_pu[model.r_pu > 0])) if np.any(model.r_pu > 0) else 1.0

    G = nx.Graph()
    for j in range(N):
        G.add_node(j)
    for j in range(N):
        p = int(model.parent_idx[j])
        if p >= 0:
            # Strong affinity on low-resistance adjacent branches (electrical distance D_pj = sqrt(r_j))
            w = float(np.exp(-model.r_pu[j] / max(r_med, 1e-9)))
            G.add_edge(p, j, weight=max(w, 1e-4))

    comms = list(nx.algorithms.community.greedy_modularity_communities(G, weight="weight"))
    labels = np.zeros(N, dtype=int)
    for cid, cset in enumerate(comms):
        for u in cset:
            labels[u] = cid

    green_mask, managed_mask = _grade_clusters_by_uprosp(fb, labels, st["u_prosp"], du_margin_pu)
    max_coup, _ = _max_interzone_coupling(model, st["v0"], st["dp_pend"], green_mask, managed_mask)
    cutset_roots, subtrees = _extract_cutset_subtrees(model, green_mask, managed_mask)
    t_end = time.perf_counter()
    return ZoningPartitionV7(
        method_name="Modularity-Uprosp",
        green_mask=green_mask,
        managed_mask=managed_mask,
        u_base_max=st["u_base_pk"],
        u_prosp=st["u_prosp"],
        u_prosp_vv=st["u_prosp_vv"],
        ld_prosp_pct=st["ld_prosp_pct"],
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=0,
        is_green_contiguous=_is_root_connected(model, green_mask),
        n_thermal_branches=0,
        n_thermal_buses=0,
        cutset_roots=cutset_roots,
        subtree_members=subtrees,
        zoning_only_ms=(t_end - t_z0) * 1e3,
        ac_pf_plus_zoning_ms=(t_end - st["t0"]) * 1e3,
    )


def compute_spectral_uprosp_zoning(
    fb: FeederBenchmark,
    k: int = 4,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    du_margin_pu: float = 0.010,
    v0_pu: Optional[float] = None,
) -> ZoningPartitionV7:
    """
    Queue-Aware Comparator 4: Normalized-Laplacian Spectral Sensitivity Clustering
    (Sanchez-Garcia et al., IEEE TPWRS 2014) graded by U_prosp.
    Uses electrical-distance affinity W_ij = exp(-D_ij / D_med) where D_ij = sqrt(R_ii + R_jj - 2 R_ij),
    embeds nodes into the k smallest eigenvectors of L_sym, runs deterministic k-means + radial repair,
    and grades clusters against U_max - dU_m.
    """
    st = _prospective_state(fb, base_pv_mw, target_pv_mw, dc_ac_ratio, v0_pu=v0_pu)
    t_z0 = time.perf_counter()
    model = fb.model
    N = model.n_non_slack
    R = model.R
    r_diag = np.diag(R)
    D2 = np.maximum(r_diag[:, None] + r_diag[None, :] - 2.0 * R, 0.0)
    D = np.sqrt(D2)
    pos_d = D[D > 0]
    d_scale = float(np.median(pos_d)) if len(pos_d) > 0 else 1.0
    W = np.exp(-D / max(d_scale, 1e-9))
    np.fill_diagonal(W, 0.0)

    deg = np.sum(W, axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L_sym = np.eye(N) - (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    U = eigvecs[:, :k]
    row_norms = np.linalg.norm(U, axis=1, keepdims=True)
    U = U / np.maximum(row_norms, 1e-12)

    qs = np.linspace(0.1, 0.9, k)
    order = np.argsort(st["u_prosp"])
    centers = U[order[(qs * (N - 1)).astype(int)]].copy()
    labels = np.zeros(N, dtype=int)
    for _ in range(30):
        dists = np.sum((U[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            pts = U[labels == c]
            if len(pts) > 0:
                centers[c] = pts.mean(axis=0)

    labels = _repair_radial_clusters(model, labels, k)
    green_mask, managed_mask = _grade_clusters_by_uprosp(fb, labels, st["u_prosp"], du_margin_pu)
    max_coup, _ = _max_interzone_coupling(model, st["v0"], st["dp_pend"], green_mask, managed_mask)
    cutset_roots, subtrees = _extract_cutset_subtrees(model, green_mask, managed_mask)
    t_end = time.perf_counter()
    return ZoningPartitionV7(
        method_name=f"Spectral-Uprosp(k={k})",
        green_mask=green_mask,
        managed_mask=managed_mask,
        u_base_max=st["u_base_pk"],
        u_prosp=st["u_prosp"],
        u_prosp_vv=st["u_prosp_vv"],
        ld_prosp_pct=st["ld_prosp_pct"],
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=0,
        is_green_contiguous=_is_root_connected(model, green_mask),
        n_thermal_branches=0,
        n_thermal_buses=0,
        cutset_roots=cutset_roots,
        subtree_members=subtrees,
        zoning_only_ms=(t_end - t_z0) * 1e3,
        ac_pf_plus_zoning_ms=(t_end - st["t0"]) * 1e3,
    )


def compute_ubase_threshold_zoning(
    fb: FeederBenchmark,
    base_pv_mw: Optional[np.ndarray] = None,
    target_pv_mw: Optional[np.ndarray] = None,
    dc_ac_ratio: float = 1.20,
    v0_pu: Optional[float] = None,
) -> ZoningPartitionV7:
    """Queue-Blind Reference: static threshold on baseline voltage U_base < U_max - 25 mV."""
    st = _prospective_state(fb, base_pv_mw, target_pv_mw, dc_ac_ratio, v0_pu=v0_pu)
    t_z0 = time.perf_counter()
    th = fb.v_max_pu - 0.025
    green_mask = st["u_base_pk"] < th
    managed_mask = ~green_mask
    max_coup, _ = _max_interzone_coupling(fb.model, st["v0"], st["dp_pend"], green_mask, managed_mask)
    cutset_roots, subtrees = _extract_cutset_subtrees(fb.model, green_mask, managed_mask)
    t_end = time.perf_counter()
    return ZoningPartitionV7(
        method_name="Ubase-Thresh(Blind)",
        green_mask=green_mask,
        managed_mask=managed_mask,
        u_base_max=st["u_base_pk"],
        u_prosp=st["u_prosp"],
        u_prosp_vv=st["u_prosp_vv"],
        ld_prosp_pct=st["ld_prosp_pct"],
        max_interzone_coupling_pu=max_coup,
        n_peeled_for_coupling=0,
        is_green_contiguous=_is_root_connected(fb.model, green_mask),
        n_thermal_branches=0,
        n_thermal_buses=0,
        cutset_roots=cutset_roots,
        subtree_members=subtrees,
        zoning_only_ms=(t_end - t_z0) * 1e3,
        ac_pf_plus_zoning_ms=(t_end - st["t0"]) * 1e3,
    )


def enumerate_root_connected_candidate_partitions(
    fb: FeederBenchmark, candidate_mask: Optional[np.ndarray] = None
) -> List[Tuple[frozenset, np.ndarray]]:
    """
    Exhaustively enumerate ALL mathematically possible root-connected Green subtrees
    that induce distinct subsets of candidate PV sites on a radial tree (174 exact
    partitions on IEEE-33). Returns list of (frozenset(cand_indices_in_G), green_mask).
    """
    model = fb.model
    N = model.n_non_slack
    cand_m = fb.candidate_mask if candidate_mask is None else np.asarray(candidate_mask, dtype=bool)
    cand_set = set(np.where(cand_m)[0].tolist())
    roots, children = _build_children(model)

    anc = set()
    for c in cand_set:
        cur = c
        while cur >= 0:
            anc.add(cur)
            cur = int(model.parent_idx[cur])

    def _dfs(node: int) -> Dict[frozenset, frozenset]:
        res: Dict[frozenset, frozenset] = {frozenset(): frozenset()}
        sub_dicts = [_dfs(ch) for ch in children[node] if ch in anc]
        cur_map: Dict[frozenset, frozenset] = {
            (frozenset([node]) if node in cand_set else frozenset()): frozenset([node])
        }
        for sd in sub_dicts:
            nxt: Dict[frozenset, frozenset] = {}
            for ck1, ns1 in cur_map.items():
                for ck2, ns2 in sd.items():
                    u_ck = ck1 | ck2
                    u_ns = ns1 | ns2
                    if u_ck not in nxt or len(u_ns) < len(nxt[u_ck]):
                        nxt[u_ck] = u_ns
            cur_map = nxt
        for k, v in cur_map.items():
            if k not in res or len(v) < len(res[k]):
                res[k] = v
        return res

    # Combine across root children (IEEE-33 has 1 root child)
    combined: Dict[frozenset, frozenset] = {frozenset(): frozenset()}
    for r in roots:
        if r not in anc:
            continue
        sd = _dfs(r)
        nxt: Dict[frozenset, frozenset] = {}
        for ck1, ns1 in combined.items():
            for ck2, ns2 in sd.items():
                u_ck = ck1 | ck2
                u_ns = ns1 | ns2
                if u_ck not in nxt or len(u_ns) < len(nxt[u_ck]):
                    nxt[u_ck] = u_ns
        combined = nxt

    out: List[Tuple[frozenset, np.ndarray]] = []
    for ck, ns in combined.items():
        gm = np.zeros(N, dtype=bool)
        if ns:
            gm[list(ns)] = True
        assert _is_root_connected(model, gm), "Enumerated Green partition must be root-connected!"
        out.append((ck, gm))
    return out


def build_oberrhein_reconfig_suite(v0_pu: float = 1.02) -> Dict[str, Tuple[FeederBenchmark, Dict[int, int]]]:
    """
    Build the base Oberrhein-108 radial configuration PLUS two genuine tie-switch
    reconfigurations obtained by closing an open normally-open tie switch inside Substation 319's
    108-bus subnetwork and opening an alternative sectionalizing line on the resulting unique cycle.

    Preserves the EXACT SAME 108 buses, loads, 93 baseline DERs, and 24 pending PV applications
    (mapped identically by original pandapower bus ID!).
    Returns dict: config_name -> (FeederBenchmark, {orig_bus_id: idx_in_model}).
    """
    fb_base = build_feeder_oberrhein108(v0_pu=v0_pu)
    net_raw = pn.mv_oberrhein()
    closed_lines = set(net_raw.line[net_raw.line.in_service].index)
    open_tie_lines = []
    for _, sw in net_raw.switch[net_raw.switch.et == "l"].iterrows():
        if not sw.closed:
            closed_lines.discard(int(sw.element))
            open_tie_lines.append(int(sw.element))

    G_base = nx.Graph()
    for idx in closed_lines:
        row = net_raw.line.loc[idx]
        G_base.add_edge(int(row.from_bus), int(row.to_bus), line_idx=int(idx))
    comp = max(nx.connected_components(G_base), key=len)
    root = 319

    # Extract exact base bus-ID mapping and exact base/target PV by original pandapower bus ID
    # Replicate build_feeder_oberrhein108's sorted(comp) bus numbering
    bmap_base: Dict[int, int] = {root: 0}
    cur_id = 1
    for b in sorted(comp):
        if b != root:
            bmap_base[b] = cur_id
            cur_id += 1
    orig_from_new_base = {v: k for k, v in bmap_base.items()}
    orig_to_idx_base = {orig_from_new_base[nb]: j for j, nb in enumerate(fb_base.model.bus_order)}

    base_pv_by_orig = {orig: float(fb_base.base_pv_mw[j]) for orig, j in orig_to_idx_base.items()}
    tgt_pv_by_orig = {orig: float(fb_base.target_pv_mw[j]) for orig, j in orig_to_idx_base.items()}
    lcls_by_orig = {orig: int(fb_base.load_class_idx[j]) for orig, j in orig_to_idx_base.items()}
    p_peak_by_orig = {orig: float(fb_base.p_peak_mw[j]) for orig, j in orig_to_idx_base.items()}
    q_peak_by_orig = {orig: float(fb_base.q_peak_mvar[j]) for orig, j in orig_to_idx_base.items()}

    # Find open tie lines whose BOTH endpoints lie inside `comp` (Substation 319's 108 buses)
    intra_ties = []
    for lidx in open_tie_lines:
        row = net_raw.line.loc[lidx]
        u, v = int(row.from_bus), int(row.to_bus)
        if u in comp and v in comp and not G_base.has_edge(u, v):
            intra_ties.append((lidx, u, v))

    suite: Dict[str, Tuple[FeederBenchmark, Dict[int, int]]] = {"Base": (fb_base, orig_to_idx_base)}

    season_names, _, day_weights, pv_profile_pu, zone_load_profiles = build_five_day_profiles()
    cls_names = ["Zone1", "Zone2", "Zone3"]

    for cfg_idx, (tie_lidx, tu, tv) in enumerate(intra_ties[:2], 1):
        # Adding (tu, tv) to the tree G_base.subgraph(comp) creates a unique cycle.
        # Select the deepest N-0 peak-load-feasible sectionalizing cut (minV >= 0.958 p.u., maxLd <= 85%)
        # so the switching state represents a genuine, operationally valid DSO load transfer!
        T_sub = G_base.subgraph(comp).copy()
        path = nx.shortest_path(T_sub, tu, tv)
        cand_edges = []
        for pos_k, (a, b) in enumerate(zip(path[:-1], path[1:])):
            if a != root and b != root:
                cand_edges.append((pos_k, a, b, T_sub[a][b]["line_idx"]))
        if not cand_edges:
            continue
        best_cut = None
        best_depth = -1
        for pos_k, a, b, op_lidx in cand_edges:
            Tn_chk = T_sub.copy()
            Tn_chk.add_edge(tu, tv, line_idx=tie_lidx)
            Tn_chk.remove_edge(a, b)
            net_chk = pp.create_empty_network(sn_mva=1.0)
            bm_chk = {root: pp.create_bus(net_chk, vn_kv=20.0)}
            pp.create_ext_grid(net_chk, bus=bm_chk[root], vm_pu=v0_pu)
            for bb in sorted(comp):
                if bb != root:
                    bm_chk[bb] = pp.create_bus(net_chk, vn_kv=20.0)
            for eu, ev, d_e in Tn_chk.edges(data=True):
                rr = net_raw.line.loc[d_e["line_idx"]]
                pp.create_line_from_parameters(
                    net_chk, bm_chk[eu], bm_chk[ev], float(rr.length_km),
                    float(rr.r_ohm_per_km), float(rr.x_ohm_per_km), 0.0, float(rr.max_i_ka),
                )
            m_chk = build_radial_distflow(net_chk, sub_s_max_mva=25.0, sub_rev_ratio=0.80, s_base_mva=1.0)
            o2n_chk = {v2: k2 for k2, v2 in bm_chk.items()}
            pm_chk = np.array([[p_peak_by_orig[o2n_chk[nb]] for nb in m_chk.bus_order]])
            qm_chk = np.array([[q_peak_by_orig[o2n_chk[nb]] for nb in m_chk.bus_order]])
            vm_chk, ld_chk, _, _ = batched_exact_ac_pf(m_chk, v0_pu, -pm_chk, -qm_chk)
            if float(vm_chk.min()) >= 0.958 and float(ld_chk.max()) <= 85.0:
                depth_from_tie = min(pos_k + 1, len(path) - 1 - pos_k)
                if depth_from_tie > best_depth:
                    best_depth = depth_from_tie
                    best_cut = (a, b, op_lidx)
        if best_cut is None:
            continue
        open_a, open_b, open_lidx = best_cut

        # Build reconfigured radial tree
        T_new = T_sub.copy()
        T_new.add_edge(tu, tv, line_idx=tie_lidx)
        T_new.remove_edge(open_a, open_b)
        assert nx.is_tree(T_new) and len(T_new) == len(comp), "Reconfiguration must remain a 108-bus tree!"

        net = pp.create_empty_network(sn_mva=1.0)
        bmap: Dict[int, int] = {root: pp.create_bus(net, vn_kv=20.0, name="Sub_319")}
        pp.create_ext_grid(net, bus=bmap[root], vm_pu=v0_pu)
        for b in sorted(comp):
            if b != root:
                bmap[b] = pp.create_bus(net, vn_kv=20.0, name=f"Bus_{b}")
        orig_from_new = {v: k for k, v in bmap.items()}

        line_len_by_edge: Dict[Tuple[int, int], float] = {}
        for u, v, d in T_new.edges(data=True):
            row = net_raw.line.loc[d["line_idx"]]
            nu, nv = bmap[u], bmap[v]
            l_km = float(row.length_km)
            pp.create_line_from_parameters(
                net, from_bus=nu, to_bus=nv, length_km=l_km,
                r_ohm_per_km=float(row.r_ohm_per_km), x_ohm_per_km=float(row.x_ohm_per_km),
                c_nf_per_km=0.0, max_i_ka=float(row.max_i_ka),
            )
            line_len_by_edge[(min(nu, nv), max(nu, nv))] = l_km

        for b in sorted(comp):
            if b == root:
                continue
            if p_peak_by_orig[b] > 0 or q_peak_by_orig[b] > 0:
                pp.create_load(net, bus=bmap[b], p_mw=p_peak_by_orig[b], q_mvar=q_peak_by_orig[b])

        model = build_radial_distflow(net, sub_s_max_mva=25.0, sub_rev_ratio=0.80, s_base_mva=1.0)
        N = model.n_non_slack
        T_len = len(pv_profile_pu)
        orig_to_idx = {orig_from_new[nb]: j for j, nb in enumerate(model.bus_order)}

        branch_length_km = np.zeros(N, dtype=float)
        p_peak = np.zeros(N, dtype=float)
        q_peak = np.zeros(N, dtype=float)
        base_pv = np.zeros(N, dtype=float)
        tgt_pv = np.zeros(N, dtype=float)
        lcls = np.zeros(N, dtype=int)
        p_load_mw = np.zeros((T_len, N), dtype=float)
        q_load_mvar = np.zeros((T_len, N), dtype=float)

        for j, nb in enumerate(model.bus_order):
            orig = orig_from_new[nb]
            pidx = int(model.parent_idx[j])
            pb = model.slack_bus if pidx < 0 else model.bus_order[pidx]
            branch_length_km[j] = line_len_by_edge[(min(nb, pb), max(nb, pb))]
            p_peak[j] = p_peak_by_orig[orig]
            q_peak[j] = q_peak_by_orig[orig]
            base_pv[j] = base_pv_by_orig[orig]
            tgt_pv[j] = tgt_pv_by_orig[orig]
            lcls[j] = lcls_by_orig[orig]
            prof = zone_load_profiles[cls_names[lcls[j]]]
            p_load_mw[:, j] = p_peak[j] * prof
            q_load_mvar[:, j] = q_peak[j] * prof

        fb_rec = FeederBenchmark(
            name=f"Oberrhein-108 Reconfig-{cfg_idx} (close L{tie_lidx}, open L{open_lidx})",
            short_name=f"Oberrhein-Rec{cfg_idx}",
            vn_kv=20.0,
            net=net,
            model=model,
            v0_pu=v0_pu,
            v_min_pu=fb_base.v_min_pu,
            v_max_pu=fb_base.v_max_pu,
            v_ldf_buffer_pu=fb_base.v_ldf_buffer_pu,
            sub_s_max_mva=25.0,
            sub_rev_ratio=0.80,
            season_names=season_names,
            day_weights=day_weights,
            p_load_mw=p_load_mw,
            q_load_mvar=q_load_mvar,
            p_peak_mw=p_peak,
            q_peak_mvar=q_peak,
            load_class_idx=lcls,
            pv_profile_pu=pv_profile_pu,
            base_pv_mw=base_pv,
            target_pv_mw=tgt_pv,
            candidate_mask=(tgt_pv > base_pv + 1e-6),
            branch_length_km=branch_length_km,
            ref_zone_map={},
        )
        suite[f"Reconfig-{cfg_idx}"] = (fb_rec, orig_to_idx)

    return suite


if __name__ == "__main__":
    from feeders import build_feeder_ieee33, build_feeder_ieee69
    for bld in [build_feeder_ieee33, build_feeder_ieee69, build_feeder_oberrhein108]:
        fb = bld()
        cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
        print(f"\n=== {fb.name} (N={fb.model.n_non_slack}, cand={int(cand.sum())}) ===")
        for zp in [
            compute_rsc_zoning_v7(fb, du_coup_max_pu=0.004, enable_peeling=True),
            compute_rsc_zoning_v7(fb, du_coup_max_pu=0.008, enable_peeling=True),
            compute_rsc_zoning_v7(fb, enable_peeling=False),
            compute_uprosp_threshold_zoning(fb),
            compute_kmeans_uprosp_zoning(fb, k=3),
            compute_modularity_uprosp_zoning(fb),
            compute_spectral_uprosp_zoning(fb, k=4),
            compute_ubase_threshold_zoning(fb),
        ]:
            ng = int((zp.green_mask & cand).sum())
            print(
                f"  {zp.method_name:24s} | G_bus={zp.green_mask.sum():2d} | G_sites={ng:2d}/{int(cand.sum()):2d} "
                f"| coup={zp.max_interzone_coupling_pu*1e3:5.2f}mV | peel={zp.n_peeled_for_coupling:2d} "
                f"| contig={str(zp.is_green_contiguous):5s} | th_br={zp.n_thermal_branches} | |K|={len(zp.cutset_roots)} "
                f"| t={zp.zoning_only_ms:.2f}/{zp.ac_pf_plus_zoning_ms:.2f}ms"
            )

    rec_suite = build_oberrhein_reconfig_suite()
    print(f"\n=== Oberrhein Reconfiguration Suite: {list(rec_suite.keys())} ===")
    base_fb, base_map = rec_suite["Base"]
    z_base = compute_rsc_zoning_v7(base_fb, du_coup_max_pu=0.004)
    base_g_orig = {o for o, j in base_map.items() if z_base.green_mask[j]}
    for k, (fbr, mpr) in rec_suite.items():
        zr = compute_rsc_zoning_v7(fbr, du_coup_max_pu=0.004)
        g_orig = {o for o, j in mpr.items() if zr.green_mask[j]}
        jacc = len(base_g_orig & g_orig) / max(len(base_g_orig | g_orig), 1)
        changed = len(base_g_orig ^ g_orig)
        print(f"  {k:12s} ({fbr.name}): G_bus={zr.green_mask.sum()}, coup={zr.max_interzone_coupling_pu*1e3:.2f}mV, Jaccard={jacc:.3f}, changed_buses={changed}")
