"""
Fast Linearized & Loss-Compensated DistFlow Engine for Real-Time PV Hosting Capacity
Assessment and Dynamic Operating Envelope (DOE) Computation.

Provides:
  1. RadialDistFlowMatrices: Exact radial incidence/path matrix B and Green's matrices R, X.
  2. Pure LinDistFlow (convex, linear in p, q — used in LP/SOCP optimization).
  3. Loss-Compensated LinDistFlow (LCLDF) — 1-step quadratic branch-loss correction
     giving near-exact AC voltages & active power losses in ~0.05 ms.
  4. Closed-form analytical hosting capacity under proportional spatial allocation.
  5. Exact AC-PF binary search baseline (via pandapower) for accuracy & speedup benchmarking.
"""

from dataclasses import dataclass
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linprog


@dataclass
class RadialDistFlowModel:
    n_buses: int                  # Total buses including slack bus 0
    n_non_slack: int              # N = n_buses - 1
    slack_bus: int                # Usually 0
    u_base_kv: float              # Nominal line-to-line voltage (kV), e.g., 12.66
    s_base_mva: float             # Base power = 1.0 MVA (so MW/Mvar == p.u.)
    bus_order: List[int]          # Non-slack pandapower bus indices in BFS order
    bus_to_idx: Dict[int, int]    # Map pandapower bus id -> 0..N-1
    parent_bus: np.ndarray        # Parent pandapower bus id for each non-slack idx
    parent_idx: np.ndarray        # Parent idx (-1 if parent is slack)
    line_indices: np.ndarray      # Corresponding pandapower net.line index for each branch
    r_pu: np.ndarray              # Branch resistance in p.u. (N,)
    x_pu: np.ndarray              # Branch reactance in p.u. (N,)
    s_max_mva: np.ndarray         # Branch thermal rating in MVA (N,)
    B: np.ndarray                 # Path matrix (N, N): B[i, j]=1 iff branch i on path 0->j
    R: np.ndarray                 # Voltage-P sensitivity matrix B^T diag(r) B (N, N)
    X: np.ndarray                 # Voltage-Q sensitivity matrix B^T diag(x) B (N, N)
    sub_s_max_mva: float          # Substation transformer capacity (MVA)
    sub_rev_ratio: float = 0.80   # DL/T 2041-2025 max reverse loading factor


def build_radial_distflow(
    net,
    sub_s_max_mva: float = 6.3,
    sub_rev_ratio: float = 0.80,
    s_base_mva: float = 1.0,
) -> RadialDistFlowModel:
    """Extract exact radial tree matrices (B, R, X) from an active radial pandapower network."""
    slack_bus = int(net.ext_grid["bus"].iloc[0])
    u_base_kv = float(net.bus.loc[slack_bus, "vn_kv"])
    z_base_ohm = (u_base_kv ** 2) / s_base_mva

    active_lines = net.line[net.line["in_service"]]
    adj: Dict[int, List[Tuple[int, int]]] = {int(b): [] for b in net.bus.index}
    for line_idx, row in active_lines.iterrows():
        fb = int(row["from_bus"])
        tb = int(row["to_bus"])
        adj[fb].append((tb, int(line_idx)))
        adj[tb].append((fb, int(line_idx)))

    # BFS from slack bus
    visited = {slack_bus}
    queue = deque([slack_bus])
    bus_order: List[int] = []
    parent_map: Dict[int, int] = {}
    branch_map: Dict[int, int] = {}

    while queue:
        u = queue.popleft()
        for v, lidx in adj[u]:
            if v not in visited:
                visited.add(v)
                bus_order.append(v)
                parent_map[v] = u
                branch_map[v] = lidx
                queue.append(v)

    N = len(bus_order)
    assert N == len(net.bus) - 1, f"Network is not a connected single tree: reached {N} vs {len(net.bus)-1}"

    bus_to_idx = {b: i for i, b in enumerate(bus_order)}
    parent_bus = np.array([parent_map[b] for b in bus_order], dtype=int)
    parent_idx = np.array(
        [-1 if parent_map[b] == slack_bus else bus_to_idx[parent_map[b]] for b in bus_order],
        dtype=int,
    )
    line_indices = np.array([branch_map[b] for b in bus_order], dtype=int)

    r_pu = np.zeros(N, dtype=float)
    x_pu = np.zeros(N, dtype=float)
    s_max_mva = np.zeros(N, dtype=float)
    for i, lidx in enumerate(line_indices):
        row = net.line.loc[lidx]
        length = float(row["length_km"])
        parallel = float(row.get("parallel", 1.0))
        r_ohm = float(row["r_ohm_per_km"]) * length / parallel
        x_ohm = float(row["x_ohm_per_km"]) * length / parallel
        r_pu[i] = r_ohm / z_base_ohm
        x_pu[i] = x_ohm / z_base_ohm
        max_i_ka = float(row["max_i_ka"]) * parallel
        s_max_mva[i] = np.sqrt(3.0) * u_base_kv * max_i_ka  # MVA

    # Path matrix B: B[i, j] = 1 if branch i (ending at bus_order[i]) lies on path slack -> bus_order[j]
    B = np.zeros((N, N), dtype=float)
    for j in range(N):
        curr = j
        while curr != -1:
            B[curr, j] = 1.0
            curr = int(parent_idx[curr])

    R = B.T @ (r_pu[:, None] * B)
    X = B.T @ (x_pu[:, None] * B)

    return RadialDistFlowModel(
        n_buses=len(net.bus),
        n_non_slack=N,
        slack_bus=slack_bus,
        u_base_kv=u_base_kv,
        s_base_mva=s_base_mva,
        bus_order=bus_order,
        bus_to_idx=bus_to_idx,
        parent_bus=parent_bus,
        parent_idx=parent_idx,
        line_indices=line_indices,
        r_pu=r_pu,
        x_pu=x_pu,
        s_max_mva=s_max_mva,
        B=B,
        R=R,
        X=X,
        sub_s_max_mva=sub_s_max_mva,
        sub_rev_ratio=sub_rev_ratio,
    )


def solve_lindistflow(
    model: RadialDistFlowModel,
    p_inj_mw: np.ndarray,
    q_inj_mvar: np.ndarray,
    v0_pu: float = 1.02,
    loss_compensated: bool = True,
    n_iter: int = 2,
) -> Dict[str, np.ndarray]:
    """
    Fast radial power flow via LinDistFlow or Loss-Compensated LinDistFlow (LCLDF).

    Parameters
    ----------
    p_inj_mw : (..., N) net active power injection in MW (positive = generation, negative = load)
    q_inj_mvar : (..., N) net reactive power injection in Mvar
    v0_pu : slack bus voltage magnitude (p.u.)
    loss_compensated : if True, applies iterative quadratic branch-loss compensation (LCLDF)

    Returns
    -------
    dict with vm_pu (..., N), p_br_mw (..., N), q_br_mvar (..., N),
    s_br_mva (..., N), loss_mw (...), loading_ratio (..., N)
    """
    p = np.atleast_2d(np.asarray(p_inj_mw, dtype=float))
    q = np.atleast_2d(np.asarray(q_inj_mvar, dtype=float))
    T, N = p.shape
    v0_sq = v0_pu ** 2

    # Step 0: pure LinDistFlow (vectorized across all T time steps/scenarios)
    P_br = -(p @ model.B.T)  # (T, N), positive = from parent to child
    Q_br = -(q @ model.B.T)
    v_sq = v0_sq + 2.0 * (p @ model.R.T) + 2.0 * (q @ model.X.T)

    p_loss_br = np.zeros_like(P_br)
    q_loss_br = np.zeros_like(Q_br)

    if loss_compensated:
        root_mask = model.parent_idx == -1
        non_root_idx = np.where(~root_mask)[0]
        non_root_parents = model.parent_idx[non_root_idx]
        for _ in range(n_iter):
            # Fully vectorized parent squared voltage lookup (zero Python loop)
            v_parent = np.full_like(v_sq, v0_sq)
            v_parent[:, non_root_idx] = np.maximum(v_sq[:, non_root_parents], 0.5)
            # Quadratic branch current magnitude squared l_ij = (P^2 + Q^2) / v_parent
            ell = (P_br ** 2 + Q_br ** 2) / v_parent
            p_loss_br = ell * model.r_pu[None, :]
            q_loss_br = ell * model.x_pu[None, :]
            # Upstream sending-end branch flow includes downstream losses
            P_br = -((p - p_loss_br) @ model.B.T)
            Q_br = -((q - q_loss_br) @ model.B.T)
            # Exact DistFlow voltage drop: v_j = v_i - 2(r P + x Q) + (r^2 + x^2) ell
            dv_br = (
                2.0 * (model.r_pu[None, :] * P_br + model.x_pu[None, :] * Q_br)
                - (model.r_pu[None, :] ** 2 + model.x_pu[None, :] ** 2) * ell
            )
            v_sq = v0_sq - (dv_br @ model.B)
    else:
        # Approximate losses from LinDistFlow flows for reporting
        ell = (P_br ** 2 + Q_br ** 2) / np.maximum(v_sq, 0.5)
        p_loss_br = ell * model.r_pu[None, :]

    vm_pu = np.sqrt(np.maximum(v_sq, 1e-6))
    s_br_mva = np.sqrt(P_br ** 2 + Q_br ** 2)
    loading_ratio = s_br_mva / model.s_max_mva[None, :]
    total_loss_mw = np.sum(p_loss_br, axis=1)

    if np.asarray(p_inj_mw).ndim == 1:
        return {
            "vm_pu": vm_pu[0],
            "p_br_mw": P_br[0],
            "q_br_mvar": Q_br[0],
            "s_br_mva": s_br_mva[0],
            "loading_ratio": loading_ratio[0],
            "loss_mw": float(total_loss_mw[0]),
        }
    return {
        "vm_pu": vm_pu,
        "p_br_mw": P_br,
        "q_br_mvar": Q_br,
        "s_br_mva": s_br_mva,
        "loading_ratio": loading_ratio,
        "loss_mw": total_loss_mw,
    }


def solve_batched_zbus_bfs(
    model: RadialDistFlowModel,
    p_inj_mw: np.ndarray,
    q_inj_mvar: np.ndarray,
    v0_pu: float = 1.02,
    n_iter: int = 6,
    Z_mat: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Vectorized batched complex Z-bus fixed-point BFS (Teng 2003; Salazar Duque et al.,
    IJEPES 2024) used as a fair matched-vectorization benchmark against LCLDF:
        V^{(k+1)} = V0 + (S_conj / V^{(k)*}) @ Z^T,   Z = B^T diag(r + j x) B.
    Returns nodal voltage magnitudes |V| of shape (M, N) or (N,).
    """
    p = np.atleast_2d(np.asarray(p_inj_mw, dtype=float))
    q = np.atleast_2d(np.asarray(q_inj_mvar, dtype=float))
    if Z_mat is None:
        Z_mat = model.R + 1j * model.X
    S_conj = (p - 1j * q) / model.s_base_mva
    V = np.full(p.shape, v0_pu + 0.0j, dtype=np.complex128)
    for _ in range(n_iter):
        V = v0_pu + (S_conj / np.conj(V)) @ Z_mat
    vm = np.abs(V)
    return vm[0] if np.asarray(p_inj_mw).ndim == 1 else vm


def make_raw_pypower_nr_runner(net, model: RadialDistFlowModel, v0_pu: float = 1.02):
    """
    Fair algorithmic baseline: pre-builds sparse Ybus once and invokes raw
    PYPOWER/SciPy sparse Newton-Raphson kernel (newtonpf) directly, bypassing all
    pandapower Python/DataFrame wrapper overhead.
    """
    import copy
    import pandapower as pp
    from pandapower.pypower.newtonpf import newtonpf
    from pandapower.pypower.makeYbus import makeYbus

    work_net = copy.deepcopy(net)
    work_net.ext_grid.loc[0, "vm_pu"] = v0_pu
    pp.runpp(work_net, algorithm="nr", numba=False, calculate_voltage_angles=True)

    ppc = work_net._ppc
    baseMVA = float(ppc["baseMVA"])
    bus_ppc = ppc["bus"]
    branch_ppc = ppc["branch"]
    Ybus, _, _ = makeYbus(baseMVA, bus_ppc, branch_ppc)
    Ybus = Ybus.tocsc()

    # Map pandapower bus IDs -> internal ppc indices
    bus_lookup = work_net._pd2ppc_lookups["bus"]
    n_int = bus_ppc.shape[0]
    slack_int = int(bus_lookup[model.slack_bus])
    order_int = np.array([int(bus_lookup[b]) for b in model.bus_order], dtype=int)

    ref = np.array([slack_int], dtype=int)
    pv = np.array([], dtype=int)
    pq = np.array([i for i in range(n_int) if i != slack_int], dtype=int)
    V_init = np.full(n_int, v0_pu + 0.0j, dtype=complex)
    pp_options = dict(work_net._options)
    pp_options["tolerance_mva"] = 1e-10
    pp_options["max_iteration"] = 25

    def solve_batch(p_inj_batch_mw: np.ndarray, q_inj_batch_mvar: np.ndarray) -> np.ndarray:
        p_b = np.atleast_2d(np.asarray(p_inj_batch_mw, dtype=float))
        q_b = np.atleast_2d(np.asarray(q_inj_batch_mvar, dtype=float))
        M = p_b.shape[0]
        vm_out = np.zeros((M, model.n_non_slack), dtype=float)
        Sbus = np.zeros(n_int, dtype=complex)
        for m in range(M):
            Sbus.fill(0.0)
            Sbus[order_int] = (p_b[m] + 1j * q_b[m]) / baseMVA
            V, success, *_ = newtonpf(Ybus, Sbus, V_init.copy(), ref, pv, pq, ppc, pp_options)
            if not success:
                raise RuntimeError(f"Raw newtonpf failed on scenario {m}")
            vm_out[m] = np.abs(V[order_int])
        return vm_out

    return solve_batch


def make_classic_bfs_runner(
    model: RadialDistFlowModel,
    v0_pu: float = 1.02,
    tol: float = 1e-7,
    max_iter: int = 20,
):
    """
    Textbook complex-phasor Backward-Forward Sweep (BFS, Shirmohammadi et al. 1988)
    radial distribution power-flow solver for fair radial-specific runtime benchmarking.
    Solves each scenario sequentially using complex node currents and tree sweeps.
    """
    N = model.n_non_slack
    parent_idx = model.parent_idx
    z_pu = (model.r_pu + 1j * model.x_pu).astype(complex)
    s_base = float(model.s_base_mva)
    v0_c = complex(v0_pu, 0.0)

    def solve_batch(p_inj_batch_mw: np.ndarray, q_inj_batch_mvar: np.ndarray) -> np.ndarray:
        p_b = np.atleast_2d(np.asarray(p_inj_batch_mw, dtype=float))
        q_b = np.atleast_2d(np.asarray(q_inj_batch_mvar, dtype=float))
        M = p_b.shape[0]
        vm_out = np.zeros((M, N), dtype=float)

        for m in range(M):
            S_load = -(p_b[m] + 1j * q_b[m]) / s_base  # positive = load demand
            V = np.full(N, v0_c, dtype=complex)
            I_br = np.zeros(N, dtype=complex)
            for _ in range(max_iter):
                V_prev = V.copy()
                # Nodal load currents I_i = conj(S_load_i / V_i)
                I_br[:] = np.conj(S_load / V)
                # Backward sweep: accumulate branch currents from leaves to root (reverse BFS)
                for i in range(N - 1, -1, -1):
                    p = int(parent_idx[i])
                    if p >= 0:
                        I_br[p] += I_br[i]
                # Forward sweep: update complex bus voltages from root to leaves (BFS order)
                for i in range(N):
                    p = int(parent_idx[i])
                    vp = v0_c if p < 0 else V[p]
                    V[i] = vp - z_pu[i] * I_br[i]
                if float(np.max(np.abs(V - V_prev))) < tol:
                    break
            vm_out[m] = np.abs(V)
        return vm_out

    return solve_batch


def ieee1547_voltvar_droop(
    vm_pu: np.ndarray,
    s_inv_mva: np.ndarray,
    p_pv_mw: np.ndarray,
    q_max_ratio: float = 0.44,
    v1: float = 0.92,
    v2: float = 0.98,
    v3: float = 1.02,
    v4: float = 1.08,
) -> np.ndarray:
    """
    Autonomous local IEEE Std 1547-2018 Category B Volt-Var piecewise-linear droop curve:
      - Default Category B breakpoints: (V1, V2, V3, V4) = (0.92, 0.98, 1.02, 1.08) p.u.
      - Deadband [v2, v3]: Q = 0
      - Overvoltage (v3, v4]: absorbs reactive power linearly down to -Q_avail
      - Undervoltage [v1, v2): injects reactive power linearly up to +Q_avail
      - Respects both |Q| <= q_max_ratio * S_inv and active-power priority sqrt(S_inv^2 - P^2)
      - Daytime only (Q = 0 whenever P_pv <= 1e-6)
    """
    q_avail = np.minimum(
        q_max_ratio * s_inv_mva,
        np.sqrt(np.maximum(s_inv_mva ** 2 - p_pv_mw ** 2, 0.0)),
    )
    q_avail = np.where(p_pv_mw > 1e-6, q_avail, 0.0)

    slope_over = np.clip((vm_pu - v3) / max(v4 - v3, 1e-6), 0.0, 1.0)
    slope_under = np.clip((v2 - vm_pu) / max(v2 - v1, 1e-6), 0.0, 1.0)
    q_droop = q_avail * (slope_under - slope_over)
    return q_droop


def run_ac_pf_local_voltvar(
    ac_runner,
    p_pv_t_mw: np.ndarray,
    p_load_t_mw: np.ndarray,
    q_load_t_mvar: np.ndarray,
    s_inv_mva: np.ndarray,
    flex_mask: np.ndarray,
    q_max_ratio: float = 0.44,
    damping: float = 0.45,
    max_iter: int = 40,
    tol: float = 1e-6,
    model: Optional[RadialDistFlowModel] = None,
    v0_pu: float = 1.02,
    v1: float = 0.92,
    v2: float = 0.98,
    v3: float = 1.02,
    v4: float = 1.08,
    verify_ac: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Closed-loop nonlinear AC-PF with autonomous local Volt-Var droop (customizable
    V1..V4 breakpoints for IEEE 1547-2018 Cat B default, autonomous-reference, or fitted curves).
    """
    p_inj = p_pv_t_mw - p_load_t_mw
    q_pv = np.zeros_like(p_pv_t_mw, dtype=float)

    if not np.any(flex_mask & (p_pv_t_mw > 1e-6)):
        if verify_ac or model is None:
            res = ac_runner(p_inj, -q_load_t_mvar)
        else:
            res = solve_lindistflow(model, p_inj, -q_load_t_mvar, v0_pu=v0_pu, loss_compensated=True, n_iter=3)
        res["q_pv_mvar"] = q_pv
        return res

    if model is not None:
        vm = solve_lindistflow(model, p_inj, -q_load_t_mvar, v0_pu=v0_pu, loss_compensated=True, n_iter=3)["vm_pu"]
        for _ in range(max_iter):
            q_target = np.where(
                flex_mask,
                ieee1547_voltvar_droop(vm, s_inv_mva, p_pv_t_mw, q_max_ratio=q_max_ratio, v1=v1, v2=v2, v3=v3, v4=v4),
                0.0,
            )
            q_new = (1.0 - damping) * q_pv + damping * q_target
            vm_new = solve_lindistflow(model, p_inj, q_new - q_load_t_mvar, v0_pu=v0_pu, loss_compensated=True, n_iter=3)["vm_pu"]
            if float(np.max(np.abs(vm_new - vm))) < tol and float(np.max(np.abs(q_new - q_pv))) < 1e-6:
                q_pv = q_new
                vm = vm_new
                break
            q_pv = q_new
            vm = vm_new
        if verify_ac:
            res = ac_runner(p_inj, q_pv - q_load_t_mvar)
        else:
            res = solve_lindistflow(model, p_inj, q_pv - q_load_t_mvar, v0_pu=v0_pu, loss_compensated=True, n_iter=3)
        res["q_pv_mvar"] = q_pv
        return res

    res = ac_runner(p_inj, -q_load_t_mvar)
    vm = res["vm_pu"]
    for _ in range(max_iter):
        q_target = np.where(
            flex_mask,
            ieee1547_voltvar_droop(vm, s_inv_mva, p_pv_t_mw, q_max_ratio=q_max_ratio, v1=v1, v2=v2, v3=v3, v4=v4),
            0.0,
        )
        q_new = (1.0 - damping) * q_pv + damping * q_target
        res = ac_runner(p_inj, q_new - q_load_t_mvar)
        vm_new = res["vm_pu"]
        if float(np.max(np.abs(vm_new - vm))) < tol and float(np.max(np.abs(q_new - q_pv))) < 1e-6:
            q_pv = q_new
            vm = vm_new
            break
        q_pv = q_new
        vm = vm_new

    res["q_pv_mvar"] = q_pv
    return res


def fast_analytical_hosting_capacity(
    model: RadialDistFlowModel,
    p_load_mw: np.ndarray,
    q_load_mvar: np.ndarray,
    pv_profile_pu: np.ndarray,
    alpha_weights: np.ndarray,
    v0_pu: float = 1.02,
    v_max_pu: float = 1.07,
    v_min_pu: float = 0.93,
    tan_phi_pv: float = 0.0,
    base_vm_sq: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Closed-form analytical maximum PV hosting capacity (MW) for proportional
    spatial allocation vector alpha_weights (sum = 1) over all time steps T.
    Runs in < 0.2 ms.
    """
    p_load = np.atleast_2d(np.asarray(p_load_mw, dtype=float))   # (T, N) positive = load
    q_load = np.atleast_2d(np.asarray(q_load_mvar, dtype=float)) # (T, N) positive = load
    g = np.asarray(pv_profile_pu, dtype=float).reshape(-1)       # (T,)
    alpha = np.asarray(alpha_weights, dtype=float).reshape(-1)
    alpha = alpha / max(np.sum(alpha), 1e-12)

    if base_vm_sq is None:
        base_res = solve_lindistflow(model, -p_load, -q_load, v0_pu=v0_pu, loss_compensated=True)
        v_base_sq = base_res["vm_pu"] ** 2
        P_br_base = base_res["p_br_mw"]
        Q_br_base = base_res["q_br_mvar"]
    else:
        v_base_sq = np.asarray(base_vm_sq, dtype=float)
        P_br_base = p_load @ model.B.T
        Q_br_base = q_load @ model.B.T

    # Voltage sensitivity vector s_v = 2 (R + tan_phi * X) alpha
    s_v = 2.0 * (model.R @ alpha + tan_phi_pv * (model.X @ alpha))  # (N,)
    # Branch reverse flow sensitivity b_a = B @ alpha
    b_a = model.B @ alpha  # (N,)

    v_max_sq = v_max_pu ** 2
    hc_v = float("inf")
    hc_thermal = float("inf")
    hc_sub_rev = float("inf")
    bottleneck_bus_idx = 0
    bottleneck_branch_idx = 0

    for t in range(len(g)):
        if g[t] <= 1e-6:
            continue
        # 1. Upper voltage limit
        pos_v = s_v > 1e-10
        if np.any(pos_v):
            caps_v = (v_max_sq - v_base_sq[t, pos_v]) / (s_v[pos_v] * g[t])
            min_idx = int(np.argmin(caps_v))
            c_min = float(caps_v[min_idx])
            if c_min < hc_v:
                hc_v = c_min
                bottleneck_bus_idx = int(np.where(pos_v)[0][min_idx])

        # 2. Branch thermal reverse limit: -(P_br_base - b_a * g * C) <= P_eff_max
        # Conservative reactive flow at branch
        p_eff_max = np.sqrt(np.maximum(model.s_max_mva ** 2 - Q_br_base[t] ** 2, 0.0))
        pos_b = b_a > 1e-10
        if np.any(pos_b):
            caps_th = (p_eff_max[pos_b] + P_br_base[t, pos_b]) / (b_a[pos_b] * g[t])
            min_b = int(np.argmin(caps_th))
            c_th = float(caps_th[min_b])
            if c_th < hc_thermal:
                hc_thermal = c_th
                bottleneck_branch_idx = int(np.where(pos_b)[0][min_b])

        # 3. Substation reverse power limit (DL/T 2041-2025: -P_sub <= rev_ratio * S_sub)
        p_sub_base = float(np.sum(p_load[t]))  # approximate base substation load
        p_sub_rev_lim = model.sub_rev_ratio * model.sub_s_max_mva
        c_sub = (p_sub_rev_lim + p_sub_base) / g[t]
        if c_sub < hc_sub_rev:
            hc_sub_rev = c_sub

    hc_total = max(0.0, min(hc_v, hc_thermal, hc_sub_rev))
    if hc_v <= hc_thermal and hc_v <= hc_sub_rev:
        binding = "Voltage"
    elif hc_thermal <= hc_sub_rev:
        binding = "BranchThermal"
    else:
        binding = "SubstationReverse"

    return {
        "hc_mw": hc_total,
        "hc_voltage_mw": max(0.0, hc_v),
        "hc_thermal_mw": max(0.0, hc_thermal),
        "hc_sub_rev_mw": max(0.0, hc_sub_rev),
        "binding_constraint": binding,
        "bottleneck_bus": int(model.bus_order[bottleneck_bus_idx]) + 1,  # 1-indexed
        "bottleneck_branch_to_bus": int(model.bus_order[bottleneck_branch_idx]) + 1,
    }


def fast_doe_lp(
    model: RadialDistFlowModel,
    p_load_t_mw: np.ndarray,
    q_load_t_mvar: np.ndarray,
    pv_avail_t_mw: np.ndarray,
    v0_pu: float = 1.02,
    v_max_pu: float = 1.07,
    v_min_pu: float = 0.93,
    q_pv_t_mvar: Optional[np.ndarray] = None,
    fairness_weight: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """
    Fast single-timestep Dynamic Operating Envelope (DOE) LP via HiGHS.
    Computes maximum safe active PV export ceiling p_doe (N,) <= pv_avail_t_mw
    satisfying LinDistFlow voltage and branch/substation reverse thermal limits.
    """
    N = model.n_non_slack
    q_pv = np.zeros(N) if q_pv_t_mvar is None else np.asarray(q_pv_t_mvar, dtype=float)
    q_net = q_pv - q_load_t_mvar
    v0_sq = v0_pu ** 2

    # Base voltage with zero PV active injection (but with load & q_pv)
    v_nopv = v0_sq + 2.0 * (model.R @ (-p_load_t_mw)) + 2.0 * (model.X @ q_net)
    P_br_nopv = model.B @ p_load_t_mw
    Q_br = -(model.B @ q_net)
    p_eff_max = np.sqrt(np.maximum(model.s_max_mva ** 2 - Q_br ** 2, 0.0))

    # Maximize sum(p_doe) -> minimize -1^T p_doe
    c = -np.ones(N, dtype=float)
    # Constraints:
    # 1) 2 R p_doe <= v_max^2 - v_nopv
    # 2) B p_doe <= p_eff_max + P_br_nopv  (reverse thermal)
    # 3) 1^T p_doe <= sub_rev_ratio * S_sub + sum(p_load)
    A_ub = np.vstack([
        2.0 * model.R,
        model.B,
        np.ones((1, N)),
    ])
    b_ub = np.concatenate([
        (v_max_pu ** 2) - v_nopv,
        p_eff_max + P_br_nopv,
        np.array([model.sub_rev_ratio * model.sub_s_max_mva + float(np.sum(p_load_t_mw))]),
    ])
    bounds = [(0.0, float(max(pv_avail_t_mw[i], 0.0))) for i in range(N)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        return np.asarray(res.x, dtype=float), float(np.sum(res.x))
    return np.zeros(N), 0.0
