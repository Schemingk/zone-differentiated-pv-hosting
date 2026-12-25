"""
Statistical confidence-interval and correlated AR(1) forecast-error utilities.
"""

from typing import Optional, Tuple
import numpy as np
from scipy.stats import beta as beta_dist


def clopper_pearson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval (%)."""
    if n <= 0:
        return 0.0, 100.0
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1) * 100.0)
    hi = 100.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k) * 100.0)
    return lo, hi


def bootstrap_ratio_ci95(num: np.ndarray, den: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    """Paired bootstrap 95% CI for ratio-of-sums (sum(num) / sum(den) * 100%)."""
    rng = np.random.default_rng(seed)
    n = len(num)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.sum(num[idx], axis=1) / np.maximum(np.sum(den[idx], axis=1), 1e-12) * 100.0
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def generate_ar1_trajectories(
    n_traj: int,
    H: int,
    N: int,
    seed: int = 2026,
    rho_ar: float = 0.75,
    sigma_pv: float = 0.12,
    sigma_ld: float = 0.06,
    spatial_corr: float = 0.70,
    df_t: Optional[float] = None,
    corr_pv_ld: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate spatially and temporally correlated AR(1) PV and load multiplier trajectories
    and their exact 1-step-ahead causal AR(1) forecasts.
    """
    rng = np.random.default_rng(seed)
    innov_scale = np.sqrt(1.0 - rho_ar ** 2)
    w_com = np.sqrt(spatial_corr)
    w_ind = np.sqrt(1.0 - spatial_corr)

    def _draw(shape):
        if df_t is None:
            return rng.standard_normal(shape)
        return rng.standard_t(df_t, size=shape) * np.sqrt((df_t - 2.0) / df_t)

    e_pv = np.zeros((n_traj, H, N), dtype=float)
    e_ld = np.zeros((n_traj, H, N), dtype=float)
    e_pv_fcst = np.zeros((n_traj, H, N), dtype=float)
    e_ld_fcst = np.zeros((n_traj, H, N), dtype=float)

    pv_lo, pv_hi = (0.05, 1.45) if df_t is not None else (0.05, 1.35)
    ld_lo, ld_hi = (0.60, 1.45) if df_t is not None else (0.65, 1.40)

    for h in range(H):
        z_pv_c = _draw((n_traj, 1))
        z_pv_i = _draw((n_traj, N))
        z_pv = w_com * z_pv_c + w_ind * z_pv_i

        z_ld_raw_c = _draw((n_traj, 1))
        z_ld_c = corr_pv_ld * z_pv_c + np.sqrt(max(1.0 - corr_pv_ld ** 2, 0.0)) * z_ld_raw_c
        z_ld_i = _draw((n_traj, N))
        z_ld = w_com * z_ld_c + w_ind * z_ld_i

        if h == 0:
            e_pv_fcst[:, 0, :] = 0.0
            e_ld_fcst[:, 0, :] = 0.0
            e_pv[:, 0, :] = sigma_pv * z_pv
            e_ld[:, 0, :] = sigma_ld * z_ld
        else:
            e_pv_fcst[:, h, :] = rho_ar * e_pv[:, h - 1, :]
            e_ld_fcst[:, h, :] = rho_ar * e_ld[:, h - 1, :]
            e_pv[:, h, :] = e_pv_fcst[:, h, :] + innov_scale * sigma_pv * z_pv
            e_ld[:, h, :] = e_ld_fcst[:, h, :] + innov_scale * sigma_ld * z_ld

    pv_real = np.clip(1.0 + e_pv, pv_lo, pv_hi)
    ld_real = np.clip(1.0 + e_ld, ld_lo, ld_hi)
    pv_fcst = np.clip(1.0 + e_pv_fcst, pv_lo, pv_hi)
    ld_fcst = np.clip(1.0 + e_ld_fcst, ld_lo, ld_hi)
    return pv_real, ld_real, pv_fcst, ld_fcst
