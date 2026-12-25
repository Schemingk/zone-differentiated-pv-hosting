# Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](requirements.txt)

Open-source reproducible code, network models, frozen numerical datasets, publication-grade vector figures, and compiled LaTeX manuscript for the *Electric Power Systems Research (EPSR)* submission:

> **Fengrong Gu**, *"Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders"*, School of Electrical and Electronic Engineering, Nanyang Technological University, Singapore (`fengrong.gu@e.ntu.edu.sg`).

---

## Key Highlights

- **Ex-Ante Resistance–Sensitivity Cutset (RSC) Zoning (`src/v6_exante_zoning.py`)**: Runs in `<2 ms` without OPF, guarantees a 100% root-contiguous Stiff-Exempt Green zone without post-hoc repair, caps aggregate Green-to-Managed inter-zone voltage coupling at `≤8 mV` via greedy leaf peeling, and admits a convex-duality upper bound on network-coupling regret.
- **Three Radial Benchmark Feeders (`src/v6_feeders.py`)**:
  - **IEEE 33-bus (12.66 kV)**: 3.72 MW peak load, 3.85 MW existing + 4.35 MW pending PV, `[0.93, 1.07]` p.u. (GB/T 12325–2008).
  - **IEEE 69-bus (12.66 kV)**: 3.80 MW peak load, 4.55 MW existing + 3.65 MW pending PV, `[0.93, 1.07]` p.u.
  - **Oberrhein 108-bus (20 kV)**: Unmodified realistic European MV sub-feeder from `pandapower.networks.mv_oberrhein` (Substation 319, 63.8 km, 21.96 MW load, 93 authentic legacy DERs = 12.17 MW + 24 pending MV applicants = 19.97 MW), `[0.95, 1.05]` p.u. (EN 50160).
- **Exact Nonlinear AC Power Flow Cross-Check**: Vectorized backward–forward sweep matches `pandapower` Newton–Raphson to `≤3.1e-10` p.u. voltage error and `≤1.5e-7%` branch loading error across all three feeders.
- **Like-for-Like Regulatory Evaluation & Telemetry Break-Even (`src/v6_planning.py`)**: Evaluates 5 zero-telemetry first-line DSO baselines (including 2-step diurnal OLTC, Fixed PF 0.95 absorbing, Volt–Watt only, and line reconductoring across `U0 ∈ [1.00, 1.03]` p.u.) plus 7 flexible/storage policies with mandates strictly on **new PV capacity only**, realistic `DC/AC = 1.20` vertex-exact inner-secant inverter limits, separate Incremental Investor ΔNPV/IRR and DSO NPV accounts, explicit RTU/DOE telemetry costs (`25 kCNY/site + 2.5 kCNY/site/yr`, break-even `c_tel* = 2.7–8.0 kCNY/site`), multi-feeder capex phase transition (`0.98–1.14 CNY/Wh`), and 13 OFAT sensitivities (including zero-retail-transfer Wholesale-Only valuation).
- **300-Deployment Monte Carlo (`src/v6_montecarlo.py`)**: 100 randomized brownfield deployments per feeder across 4 spatial concentration archetypes comparing RSC against $k$-means ($k=3,4$) and static $U_{\mathrm{base}}$ threshold rules.
- **Causal Forecast-Based Stochastic Audit & 8,760-h Annual Verification (`src/v6_stochastic.py`)**: 1,000 unclipped AR(1) trajectories with 1-step-ahead causal forecasts, 2 mV RTU measurement noise, budget-capped DOE curtailment, IEEE 1547-2018 compliant local droop (`20 mV` droop width), distinct sunrise (`h=6`) `SOC0` stress tests, and 8,760-h continuous-SOC exact AC-PF verification across all three feeders (0/8,760 violations, Year-1 revenue within `-3.3%` to `-4.4%` of 5-day planning).

---

## Repository Structure

```text
.
├── reproduce_all.py           # Single-command figure/table regeneration, audit & optional full rerun
├── requirements.txt           # Pinned Python dependencies
├── manuscripts/
│   ├── paper_en.pdf           # Compiled <=14-page double-column EPSR manuscript (PDF)
│   ├── paper_en.tex           # Main LaTeX source
│   ├── supplementary.pdf      # Compiled 3-page Supplementary Material (S1-S4)
│   ├── supplementary.tex      # Supplementary Material LaTeX source
│   └── references.bib         # 37 verified bibliography entries (2021-2027 focus)
├── src/
│   ├── v6_feeders.py          # IEEE-33, IEEE-69, Oberrhein-108 builders + exact AC-PF + 8,760-h profiles
│   ├── v6_exante_zoning.py    # Ex-Ante RSC Algorithm 1 & k-Means / U_base comparators
│   ├── v6_planning.py         # Multi-period convex QP, baselines, stakeholder DCF, 8,760-h audit
│   ├── v6_stochastic.py       # Causal forecast-based recourse & IEEE 1547 local droop (N=1,000)
│   ├── v6_montecarlo.py       # 300-deployment randomized brownfield Monte Carlo & KKT bound
│   ├── v6_run_all.py          # Master simulation driver (full or modular block/chunk execution)
│   ├── v6_figures.py          # Publication-grade 6-figure PDF/PNG generator
│   ├── v6_tables.py           # 7 compact Elsevier booktabs LaTeX table generator
│   └── v6_audit.py            # Automated end-to-end numerical, AC-PF & manuscript audit
├── results/                   # Frozen CSV/JSON results (incl. per-bus results/bus_capacities.csv)
├── figures/                   # 6 vector PDF + 300-DPI PNG publication figures
└── tables/                    # 7 modular Elsevier LaTeX tables
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Fast verification: regenerate all 6 figures, 7 LaTeX tables, and run full audit from frozen results/
python reproduce_all.py

# 2. Full from-scratch re-computation (all 3 feeders, 300-run MC, stochastic & 8,760-h audits)
python reproduce_all.py --full-rerun --workers 4
```

---

## License & Citation

Released under the [MIT License](LICENSE). If you use this code or dataset, please cite the accompanying *Electric Power Systems Research* manuscript.
