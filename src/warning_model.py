"""
Dual-Layer Red/Yellow/Green Early Warning Model for Distributed PV Hosting Capacity.

Aligned with GB/T 12325 (10 kV voltage deviation +/-7%) and DL/T 2041-2025
(Evaluation Guide for Distributed Generation Hosting Capacity):
  - Layer 1: Hard physical safety grading (Green / Yellow / Red) with strict
    veto logic so critical local violations are never masked by averaging.
  - Layer 2: Continuous multi-dimensional risk score R in [0, 1] using
    Game-Theoretic Combined Weighting (AHP + Entropy Weight + CRITIC).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import minimize


# Saaty Random Index table for n = 1..10
SAATY_RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}


@dataclass
class WarningThresholds:
    """Physical thresholds aligned with GB/T 12325 and DL/T 2041-2025."""
    u_nom: float = 1.00          # Nominal voltage (p.u.)
    du_max: float = 0.07         # Max allowable voltage deviation (+/-7% for 10 kV)
    yellow_u_ratio: float = 0.72 # ~1.0504 p.u. operational warning limit
    yellow_i_ratio: float = 0.75 # 75% of reverse thermal/line limit -> Yellow
    yellow_hc_ratio: float = 0.80 # 80% of hosting capacity utilized -> Yellow
    red_ratio: float = 1.00      # >= 100% of physical limit -> Red


@dataclass
class ZoneWarningResult:
    zone_name: str
    grade: str                   # "Green", "Yellow", "Red"
    grade_cn: str                # "绿区", "黄区", "红区"
    delta_u: float               # Max voltage deviation stress ratio
    delta_i: float               # Max thermal / reverse loading stress ratio
    rho_hc: float                # Hosting capacity utilization ratio
    raw_indicators: np.ndarray   # [x1_voltage, x2_thermal, x3_loss, x4_mismatch] in [0, 1]
    risk_score: float            # Continuous risk score in [0, 1]
    bottleneck_bus: int          # 1-indexed bus with worst voltage
    max_voltage_pu: float        # Peak nodal voltage (p.u.)
    min_voltage_pu: float        # Minimum nodal voltage (p.u.)
    max_line_loading_pct: float  # Max branch loading (%)
    limiting_factor: str         # Primary driver ("Voltage", "Thermal", "Balanced", etc.)


def compute_ahp_weights(pairwise_matrix: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Compute AHP weights and consistency ratio CR via principal eigenvector."""
    A = np.asarray(pairwise_matrix, dtype=float)
    n = A.shape[0]
    eigvals, eigvecs = np.linalg.eig(A)
    max_idx = int(np.argmax(np.real(eigvals)))
    lambda_max = float(np.real(eigvals[max_idx]))
    w = np.real(eigvecs[:, max_idx])
    w = np.abs(w) / np.sum(np.abs(w))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = SAATY_RI.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return w, lambda_max, cr


def compute_entropy_weights(X: np.ndarray) -> np.ndarray:
    """Compute Entropy Weight Method (EWM) objective weights from sample matrix X (M x K)."""
    X = np.asarray(X, dtype=float)
    M, K = X.shape
    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    span = np.where(col_max - col_min > 1e-12, col_max - col_min, 1.0)
    Z = (X - col_min) / span

    eps = 1e-12
    P = (Z + eps) / np.sum(Z + eps, axis=0, keepdims=True)
    e = -np.sum(P * np.log(P), axis=0) / np.log(max(M, 2))
    d = np.maximum(1.0 - e, 0.0)
    if np.sum(d) < 1e-12:
        return np.ones(K) / K
    return d / np.sum(d)


def compute_critic_weights(X: np.ndarray) -> np.ndarray:
    """Compute CRITIC objective weights capturing contrast intensity & inter-criteria conflict."""
    X = np.asarray(X, dtype=float)
    M, K = X.shape
    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    span = np.where(col_max - col_min > 1e-12, col_max - col_min, 1.0)
    Z = (X - col_min) / span

    sigma = np.std(Z, axis=0, ddof=1 if M > 1 else 0)
    # Safe Pearson correlation matrix
    corr = np.eye(K)
    for i in range(K):
        for j in range(K):
            if i != j and sigma[i] > 1e-12 and sigma[j] > 1e-12:
                corr[i, j] = np.corrcoef(Z[:, i], Z[:, j])[0, 1]
    conflict = np.sum(1.0 - corr, axis=1)
    C = sigma * conflict
    if np.sum(C) < 1e-12:
        return np.ones(K) / K
    return C / np.sum(C)


def compute_game_theoretic_weights(weight_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Game-Theoretic Combination Weighting (Nash equilibrium minimizing each
    constituent weighting method's deviation from the combined vector):
        (W^T W) alpha = diag(W^T W),   alpha_l* = alpha_l / sum(alpha)
    Uses non-negative least squares fallback if any unconstrained alpha_l <= 0.
    """
    from scipy.optimize import nnls

    W = np.column_stack(weight_list)  # (K, L)
    G = W.T @ W                       # (L, L) Gram matrix
    rhs = np.diag(G).copy()           # (L,)

    try:
        alpha = np.linalg.solve(G, rhs)
    except np.linalg.LinAlgError:
        alpha = np.ones(W.shape[1])

    if np.any(alpha <= 1e-6):
        # Constrained non-negative Nash equilibrium fallback
        alpha, _ = nnls(G, rhs)
        if np.sum(alpha) <= 1e-12:
            alpha = np.ones(W.shape[1])
        else:
            # Ensure small floor only if completely degenerate, otherwise keep exact nnls
            alpha = np.maximum(alpha, 0.0)

    alpha = alpha / np.sum(alpha)
    w_star = W @ alpha
    w_star = w_star / np.sum(w_star)
    return w_star, alpha


def default_ahp_matrix() -> np.ndarray:
    """
    Pairwise judgment matrix for 4 risk indicators aligned with DL/T 2041-2025:
      0: Voltage limit stress (x1)
      1: Reverse thermal / transformer loading stress (x2)
      2: Active network loss deterioration (x3)
      3: Source-load mismatch / curtailment stress (x4)
    """
    return np.array([
        [1.0,   1.0,   3.0,   2.0],
        [1.0,   1.0,   3.0,   2.0],
        [1/3.0, 1/3.0, 1.0,   0.5],
        [0.5,   0.5,   2.0,   1.0],
    ], dtype=float)


def grade_zone(
    delta_u: float,
    delta_i: float,
    rho_hc: float,
    thresholds: WarningThresholds = WarningThresholds(),
) -> Tuple[str, str, str]:
    """
    Layer-1 physical safety grading (strict veto logic, aligned with DL/T 2041-2025).
    Returns (grade_en, grade_cn, limiting_factor).
    """
    if delta_u >= thresholds.red_ratio or delta_i >= thresholds.red_ratio or rho_hc >= thresholds.red_ratio:
        grade_en, grade_cn = "Red", "红区"
    elif (
        delta_u >= thresholds.yellow_u_ratio
        or delta_i >= thresholds.yellow_i_ratio
        or rho_hc >= thresholds.yellow_hc_ratio
    ):
        grade_en, grade_cn = "Yellow", "黄区"
    else:
        grade_en, grade_cn = "Green", "绿区"

    factors = {"Voltage": delta_u, "Thermal/Reverse": delta_i, "Capacity": rho_hc}
    limiting_factor = max(factors, key=factors.get)
    return grade_en, grade_cn, limiting_factor


def build_risk_indicators(
    max_v_pu: float,
    min_v_pu: float,
    max_line_loading_ratio: float,
    loss_ratio_vs_base: float,
    reverse_energy_ratio: float,
    thresholds: WarningThresholds = WarningThresholds(),
) -> np.ndarray:
    """
    Construct 4 strictly risk-monotonic dimensionless indicators clipped to [0, 1]:
      x1: Voltage deviation stress = max(|U - 1.0|) / 0.07
      x2: Thermal / reverse loading stress = max_line_loading_ratio
      x3: Network loss deterioration = clip((loss_ratio - 0.8) / 1.2, 0, 1)
          (0 when loss <= 80% of base loss, rising to 1 at 200% of base loss)
      x4: Source-load mismatch / reverse surplus ratio in [0, 1]
    """
    du = max(max_v_pu - thresholds.u_nom, thresholds.u_nom - min_v_pu, 0.0)
    x1 = float(np.clip(du / thresholds.du_max, 0.0, 1.0))
    x2 = float(np.clip(max_line_loading_ratio, 0.0, 1.0))
    x3 = float(np.clip((loss_ratio_vs_base - 0.8) / 1.2, 0.0, 1.0))
    x4 = float(np.clip(reverse_energy_ratio, 0.0, 1.0))
    return np.array([x1, x2, x3, x4], dtype=float)
