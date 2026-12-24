"""
Techno-Economic Evaluation Module for Distributed PV & BESS under Post-2025 Marketized Tariffs.

Captures China's post-Document 136 (2025) pricing environment:
  - Differentiated Time-of-Use (TOU) retail electricity tariff (valley / flat / morning & evening peak)
  - Marketized lower midday surplus feed-in tariff
  - PV & LFP BESS lifecycle capex, O&M, battery replacement, CRF, NPV, IRR, LCOE, and payback period.
"""

from dataclasses import dataclass, field
from typing import Dict
import numpy as np
from scipy.optimize import brentq


def crf(rate: float, years: int) -> float:
    """Capital Recovery Factor: r(1+r)^N / ((1+r)^N - 1)."""
    if rate <= 1e-12:
        return 1.0 / years
    factor = (1.0 + rate) ** years
    return rate * factor / (factor - 1.0)


def default_tou_retail_tariff() -> np.ndarray:
    """
    24-hour benchmark commercial/industrial TOU retail tariff (CNY/kWh)
    reflecting eastern/central China post-2025 duck-curve pricing.
    """
    tariff = np.zeros(24, dtype=float)
    for h in range(24):
        if h in (0, 1, 2, 3, 4, 5, 6, 23):
            tariff[h] = 0.38   # Night valley
        elif h in (8, 9, 10):
            tariff[h] = 0.90   # Morning peak
        elif h in (11, 12, 13, 14):
            tariff[h] = 0.58   # Midday PV-softened flat
        elif h in (17, 18, 19, 20, 21):
            tariff[h] = 1.02   # Evening peak
        else:
            tariff[h] = 0.68   # Normal flat
    return tariff


def zone_retail_tariffs_24h() -> Dict[str, np.ndarray]:
    """
    Zone-differentiated 24-hour retail tariffs (CNY/kWh) matching real 2025 Chinese feeders:
      - Zone 1 (Industrial): C&I TOU (0.38 night / 0.58–0.68 flat / 0.90–1.02 peak)
      - Zone 2 (Commercial/Mixed): commercial TOU (0.40 night / 0.61–0.71 flat / 0.93–1.05 peak)
      - Zone 3 (County/Rural Mixed): valley 0.40, daytime 0.58, evening peak 0.88
    """
    z1 = default_tou_retail_tariff()
    z2 = np.clip(z1 + 0.03, 0.40, 1.05)
    z3 = np.full(24, 0.58, dtype=float)
    for h in (0, 1, 2, 3, 4, 5, 6, 23):
        z3[h] = 0.40
    for h in (18, 19, 20, 21):
        z3[h] = 0.88
    return {"Zone1": z1, "Zone2": z2, "Zone3": z3}


def default_export_tariff(midday_price: float = 0.25) -> np.ndarray:
    """
    24-hour surplus PV feed-in tariff (CNY/kWh) under marketized pricing (post-Document 136).
    Midday surplus price is depressed; shoulder hours slightly higher but strictly below retail.
    """
    tariff = np.full(24, min(midday_price + 0.05, 0.35), dtype=float)
    for h in range(10, 16):
        tariff[h] = midday_price
    return tariff


@dataclass
class EconomicParams:
    # Capex (2025-2026 China turnkey EPC benchmarks)
    pv_capex_cny_per_kw: float = 3200.0        # 3.20 CNY/W distributed PV EPC
    bess_e_capex_cny_per_kwh: float = 650.0    # Energy + BOS block (CNY/kWh)
    bess_p_capex_cny_per_kw: float = 300.0     # PCS / power block (CNY/kW); 2h all-in = 0.80 CNY/Wh
    # Lifetimes & Finance
    project_life_yr: int = 25
    bess_life_yr: int = 12                     # Replaced once at year 12 at 70% capex
    bess_replacement_ratio: float = 0.70
    discount_rate: float = 0.06                # 6% WACC
    # O&M
    pv_om_rate: float = 0.015                  # 1.5%/yr of PV capex
    bess_om_rate: float = 0.020                # 2.0%/yr of BESS capex
    # Degradation & Grid loss valuation
    pv_annual_degradation: float = 0.005       # 0.5%/yr linear degradation in cash flow
    loss_cost_cny_per_kwh: float = 0.55        # Grid marginal cost of active power losses
    curtail_penalty_cny_per_kwh: float = 0.10  # Optional soft penalty in dispatch
    # Tariffs
    retail_tariff_24h: np.ndarray = field(default_factory=default_tou_retail_tariff)
    export_tariff_24h: np.ndarray = field(default_factory=lambda: default_export_tariff(0.25))

    def annualized_pv_cost_per_kw(self) -> float:
        return self.pv_capex_cny_per_kw * (crf(self.discount_rate, self.project_life_yr) + self.pv_om_rate)

    def _bess_pv_multiplier(self) -> float:
        """Exact 25-yr present-value multiplier for initial BESS + year-12 replacement."""
        return 1.0 + self.bess_replacement_ratio / ((1.0 + self.discount_rate) ** self.bess_life_yr)

    def annualized_bess_e_cost_per_kwh(self) -> float:
        return self.bess_e_capex_cny_per_kwh * (
            self._bess_pv_multiplier() * crf(self.discount_rate, self.project_life_yr) + self.bess_om_rate
        )

    def annualized_bess_p_cost_per_kw(self) -> float:
        return self.bess_p_capex_cny_per_kw * (
            self._bess_pv_multiplier() * crf(self.discount_rate, self.project_life_yr) + self.bess_om_rate
        )


def evaluate_project_economics(
    pv_kw: float,
    bess_kwh: float,
    bess_kw: float,
    annual_self_consumed_kwh: float,
    annual_exported_kwh: float,
    annual_pv_available_kwh: float,
    annual_bill_saving_cny: float,
    annual_export_revenue_cny: float,
    params: EconomicParams = EconomicParams(),
    annual_loss_mwh: float = 0.0,
    base_loss_mwh: float = 0.0,
) -> Dict[str, float]:
    """
    Full 25-year discounted cash-flow techno-economic evaluation:
      - Investor Project NPV (`npv_wan`): bill savings + export revenue minus PV/BESS capex & O&M
      - Loss-Inclusive Social NPV (`social_npv_wan`): Project NPV plus 25-yr discounted DSO
        network active-loss cost savings (base_loss_mwh - annual_loss_mwh) * loss_cost,
        consistent with the social-planner objective F.
    """
    pv_capex = pv_kw * params.pv_capex_cny_per_kw
    bess_capex = bess_kwh * params.bess_e_capex_cny_per_kwh + bess_kw * params.bess_p_capex_cny_per_kw
    total_capex = pv_capex + bess_capex

    annual_om = pv_capex * params.pv_om_rate + bess_capex * params.bess_om_rate
    yr1_gross_rev = annual_bill_saving_cny + annual_export_revenue_cny

    N = params.project_life_yr
    cf = np.zeros(N + 1, dtype=float)
    cf[0] = -total_capex
    discounted_energy = 0.0
    discounted_cost = total_capex
    annuity_factor = sum((1.0 + params.discount_rate) ** (-y) for y in range(1, N + 1))

    for y in range(1, N + 1):
        deg = (1.0 - params.pv_annual_degradation) ** (y - 1)
        rev_y = yr1_gross_rev * deg
        cost_y = annual_om
        if bess_capex > 0 and y == params.bess_life_yr:
            cost_y += bess_capex * params.bess_replacement_ratio
        cf[y] = rev_y - cost_y

        df = (1.0 + params.discount_rate) ** (-y)
        delivered_y = (annual_self_consumed_kwh + annual_exported_kwh) * deg
        discounted_energy += delivered_y * df
        discounted_cost += cost_y * df

    years = np.arange(N + 1)
    npv = float(np.sum(cf / ((1.0 + params.discount_rate) ** years)))
    # Loss-inclusive Social NPV: adds 25-yr PV of DSO loss savings relative to zero-PV base feeder
    ann_loss_saving_cny = (base_loss_mwh - annual_loss_mwh) * 1000.0 * params.loss_cost_cny_per_kwh
    social_npv = npv + ann_loss_saving_cny * annuity_factor

    cum_dcf = np.cumsum(cf / ((1.0 + params.discount_rate) ** years))
    dpp = float("inf")
    for y in range(1, N + 1):
        if cum_dcf[y] >= 0:
            prev = cum_dcf[y - 1]
            curr = cum_dcf[y]
            dpp = (y - 1) + (-prev) / max(curr - prev, 1e-12)
            break

    def npv_at_r(r):
        return float(np.sum(cf / ((1.0 + r) ** years)))

    irr = float("nan")
    if total_capex > 1e-6:
        try:
            if npv_at_r(-0.5) * npv_at_r(2.0) < 0:
                irr = brentq(npv_at_r, -0.5, 2.0) * 100.0
        except ValueError:
            irr = float("nan")

    lcoe = discounted_cost / max(discounted_energy, 1e-6)

    ann_capex_om = (
        pv_kw * params.annualized_pv_cost_per_kw()
        + bess_kwh * params.annualized_bess_e_cost_per_kwh()
        + bess_kw * params.annualized_bess_p_cost_per_kw()
    )
    ann_net_benefit = yr1_gross_rev - ann_capex_om
    ann_social_net_benefit = ann_net_benefit + ann_loss_saving_cny

    curtail_rate = 1.0 - (annual_self_consumed_kwh + annual_exported_kwh) / max(annual_pv_available_kwh, 1e-6)
    self_use_rate = annual_self_consumed_kwh / max(annual_self_consumed_kwh + annual_exported_kwh, 1e-6)

    return {
        "pv_kw": float(pv_kw),
        "bess_kwh": float(bess_kwh),
        "bess_kw": float(bess_kw),
        "pv_capex_wan": float(pv_capex / 1e4),
        "bess_capex_wan": float(bess_capex / 1e4),
        "total_capex_wan": float(total_capex / 1e4),
        "annual_om_wan": float(annual_om / 1e4),
        "ann_capex_om_wan": float(ann_capex_om / 1e4),
        "yr1_revenue_wan": float(yr1_gross_rev / 1e4),
        "ann_net_benefit_wan": float(ann_net_benefit / 1e4),
        "ann_social_net_benefit_wan": float(ann_social_net_benefit / 1e4),
        "npv_wan": float(npv / 1e4),
        "social_npv_wan": float(social_npv / 1e4),
        "irr_pct": float(irr),
        "dpp_yr": float(dpp),
        "lcoe_cny_kwh": float(lcoe),
        "curtail_rate_pct": float(max(curtail_rate, 0.0) * 100.0),
        "self_use_rate_pct": float(np.clip(self_use_rate, 0.0, 1.0) * 100.0),
    }
